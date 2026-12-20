#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fine-tune the Muse Glimmer DFlash-2 drafter from xe-serve EATS64 traces.

The trainer is a PyTorch mirror of the deployed five-layer bidirectional DFlash-2
backbone.  EXL3 matrices are decoded with the exact mul1 trellis reader and are frozen;
the tap-mixing fc matrix, grouped-conv coefficient projections, and unquantized norm /
base-conv tensors are fine-tuned.  Trained matrices are exported as ordinary BF16
``.weight`` tensors, which xe-serve's mixed-format Muse loader accepts while all untouched
EXL3 tensors remain byte-identical.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantize_glm5_mtp_exl3 as exl3_codec


TOP_K = 64
BLOCK = 16
NL = 5
H = 6656
I = 19968
HQ = 32
HKV = 8
HD = 128
RANK = 256
G = H // 16
ROW_META = np.dtype([
    ("seq_id", "<u4"), ("position", "<u4"), ("depth", "<u2"), ("known_count", "<u2"),
    ("flags", "<u4"), ("group", "<u4"), ("prompt_len", "<u4"), ("seed_lo", "<u4"),
    ("input_token", "<u4"), ("target_token", "<u4"), ("row_crc32", "<u4"),
])


def read_eats64(path: Path):
    b = path.read_bytes()
    magic, version, hsz, rows, vocab, hidden, ntaps, topk, block, flags = struct.unpack_from("<8sIIQIIIIII", b, 0)
    tapslots = struct.unpack_from("<8i", b, 48)
    if magic != b"EATS64\0\1" or version != 1 or hsz != 128 or topk != TOP_K:
        raise ValueError(f"{path}: not an EATS64 v1 top-64 shard")
    fb = b[-128:]
    if fb[:8] != b"EATFEND\0":
        raise ValueError(f"{path}: missing EATFEND footer")
    vals = struct.unpack_from("<8sI7Q4I", fb, 0)
    off_meta, off_ids, off_lp, off_tail, off_taps = vals[2:7]
    meta = np.frombuffer(b, ROW_META, rows, off_meta).copy()
    ids = np.frombuffer(b, "<i4", rows * TOP_K, off_ids).reshape(rows, TOP_K).copy()
    lps = np.frombuffer(b, "<f2", rows * TOP_K, off_lp).reshape(rows, TOP_K).copy()
    tail = np.frombuffer(b, "<f4", rows, off_tail).copy()
    taps = np.frombuffer(b, "<f2", rows * ntaps * hidden, off_taps).reshape(rows, ntaps, hidden).copy()
    order = np.argsort(meta["position"], kind="stable")
    return {
        "meta": meta[order], "ids": ids[order], "lps": lps[order], "tail": tail[order],
        "taps": taps[order], "vocab": vocab, "hidden": hidden, "tap_ids": list(tapslots[:ntaps]),
        "path": str(path),
    }


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def rope_half(x, pos, inv_freq):
    x0, x1 = x[..., :64], x[..., 64:]
    ang = pos.to(x.dtype)[..., None, None] * inv_freq.to(x.dtype)[None, None, None, :]
    cs, sn = torch.cos(ang), torch.sin(ang)
    return torch.cat((x0 * cs - x1 * sn, x1 * cs + x0 * sn), -1)


def perhead_rms_rope(x, nw, pos, inv_freq, eps=1e-5):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * nw
    return rope_half(y, pos, inv_freq)


def np_tensor(st, name):
    arr = st.get_tensor(name)
    # EXL3 trellis is declared int16 but its bitstream must be interpreted as uint16.
    if name.endswith(".trellis") or name.endswith(".qweight"):
        arr = np.ascontiguousarray(arr).view(np.uint16)
    return arr


def exl3_weight(st, base):
    """Decode one EXL3 matrix directly to BF16 with bounded row chunks.

    The transform is block-diagonal 128x128 Hadamard work, not a whole-axis Hadamard.
    Chunking keeps the 1.35B-parameter target lm_head decode below host memory limits.
    """
    tr = np_tensor(st, base + ".trellis")
    suh = st.get_tensor(base + ".suh").astype(np.float32)
    svh = st.get_tensor(base + ".svh").astype(np.float32)
    bits2 = tr.shape[-1] // 8
    k, n = int(suh.shape[0]), int(svh.shape[0])
    rows_per = max(128, (64 * 1024 * 1024 // max(1, n * 4) // 128) * 128)
    out = torch.empty((k, n), dtype=torch.bfloat16)
    for r0 in range(0, k, rows_per):
        r1 = min(k, r0 + rows_per)
        rows = r1 - r0
        trc = tr[r0 // 16:r1 // 16]
        t = exl3_codec.decode_trellis_t(trc, rows, n, bits2)
        w = exl3_codec.h_transform(t)
        w *= suh[r0:r1, None]
        w *= svh[None, :]
        out[r0:r1].copy_(torch.from_numpy(np.ascontiguousarray(w)))
    return out


def assistant_exl3_bases():
    out = ["fc"]
    for l in range(NL):
        p = f"layers.{l}."
        out += [
            p + "attention_conv.kernel_projection",
            p + "mlp_conv.kernel_projection",
            p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj", p + "self_attn.o_proj",
            p + "mlp.gate_proj", p + "mlp.up_proj", p + "mlp.down_proj",
        ]
    return out


def small_tensor_names():
    out = ["hidden_norm.weight", "norm.weight"]
    for l in range(NL):
        p = f"layers.{l}."
        out += [
            p + "input_layernorm.weight", p + "post_attention_layernorm.weight",
            p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight",
            p + "attention_conv.base_kernel", p + "mlp_conv.base_kernel",
        ]
    return out


def decode_assistant_cache(assistant_dir: Path, cache_dir: Path, device):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "muse_dflash_exl3_fp16_cache.pt"
    bases = assistant_exl3_bases()
    if cache.exists():
        blob = torch.load(cache, map_location="cpu", weights_only=True)
        if blob.get("version") == 1 and all(("w/" + b) in blob for b in bases):
            print(f"[cache] loaded decoded EXL3 tensors from {cache}")
            return blob
    st_path = assistant_dir / "model.safetensors"
    if not st_path.exists():
        raise RuntimeError(f"missing assistant weights: {st_path}")
    blob = {"version": 1}
    t0 = time.time()
    with safe_open(str(st_path), framework="np") as st, safe_open(str(st_path), framework="pt") as stt:
        for i, base in enumerate(bases):
            w = exl3_weight(st, base)
            blob["w/" + base] = w
            print(f"[decode] {i + 1}/{len(bases)} {base} {tuple(w.shape)}", flush=True)
            del w
        for n in small_tensor_names():
            blob["s/" + n] = stt.get_tensor(n).cpu()
    torch.save(blob, cache)
    print(f"[cache] wrote {cache} in {time.time() - t0:.1f}s")
    return blob


def keyed(n):
    return n.replace(".", "__")


class MuseDFlashTorch(torch.nn.Module):
    def __init__(self, decoded, device, train_fc=True):
        super().__init__()
        self.eps = 1e-5
        self.train_fc = train_fc
        self.params = torch.nn.ParameterDict()
        self.bufs = {}
        train = set(small_tensor_names())
        for l in range(NL):
            train.add(f"layers.{l}.attention_conv.kernel_projection")
            train.add(f"layers.{l}.mlp_conv.kernel_projection")
        if train_fc:
            train.add("fc")
        self.train_names = sorted(train)
        for base in assistant_exl3_bases():
            if base in train:
                src = decoded["w/" + base].float()
                self.params[keyed("w/" + base)] = torch.nn.Parameter(src.to(device))
            else:
                # xe-serve's deployed activation path is BF16.  Keep frozen EXL3 matrices
                # in BF16 so the 2.3B-parameter mirror fits comfortably beside the target
                # embedding/head on one 32 GB XPU; trained matrices remain FP32 masters.
                src = decoded["w/" + base].bfloat16()
                name = keyed("w/" + base)
                self.register_buffer(name, src.to(device))
                self.bufs[name] = getattr(self, name)
        for n in small_tensor_names():
            src = decoded["s/" + n].float()
            if n in train:
                self.params[keyed("s/" + n)] = torch.nn.Parameter(src.to(device))
            else:
                name = keyed("s/" + n)
                self.register_buffer(name, src.to(device))
                self.bufs[name] = getattr(self, name)
        inv = 1.0 / (500000.0 ** (torch.arange(64, dtype=torch.float32) * 2.0 / 128.0))
        self.register_buffer("inv_freq", inv.to(device))

    def w(self, base):
        n = keyed("w/" + base)
        return self.params[n] if n in self.params else getattr(self, n)

    @staticmethod
    def lin(x, w):
        # Deployment runs these projections in BF16.  Master weights remain FP32 when
        # trainable, but the forward matmul uses the deployed dtype on both sides.
        return (x.bfloat16() @ w.bfloat16()).float()

    def s(self, name):
        n = keyed("s/" + name)
        return self.params[n] if n in self.params else getattr(self, n)

    def gconv(self, x, coeff, base, side):
        wb, bb, hh = x.shape
        gg = hh // 16
        co = coeff.reshape(wb, bb, 2, 2, gg)[:, :, side]
        b0 = base[side, 0].reshape(1, 1, gg, 16)
        b1 = base[side, 1].reshape(1, 1, gg, 16)
        xr = x.reshape(wb, bb, gg, 16)
        prev = torch.cat((torch.zeros_like(xr[:, :1]), xr[:, :-1]), 1)
        return ((b0 + co[:, :, 0, :, None]) * xr + (b1 + co[:, :, 1, :, None]) * prev).reshape(wb, bb, hh)

    def forward(self, ctx_taps, emb0, ctx_pos, ctx_valid, blk_pos):
        # ctx_taps [W,C,5H], emb0 [W,H]; positions [W,C], [W,16]; valid [W,C] bool.
        wn, cn, _ = ctx_taps.shape
        ctx = rms(self.lin(ctx_taps.reshape(wn, cn, 5 * H), self.w("fc")), self.s("hidden_norm.weight"), self.eps)
        # Rows 1..15 are the learned mask-token embedding at deployment.  emb0 is passed
        # as [anchor_embedding, mask_embedding]; caller packs them in the first two columns.
        x = torch.cat((emb0[:, 0:1, :], emb0[:, 1:2, :].expand(wn, BLOCK - 1, H)), 1)
        mask_keys = torch.cat((ctx_valid, torch.ones(wn, BLOCK, dtype=torch.bool, device=x.device)), 1)
        for l in range(NL):
            lp = f"layers.{l}."
            layer_in = x
            hn = rms(x, self.s(lp + "input_layernorm.weight"), self.eps)
            coeff = self.lin(hn, self.w(lp + "attention_conv.kernel_projection"))
            ac = self.gconv(hn, coeff, self.s(lp + "attention_conv.base_kernel"), 0)
            q = self.lin(ac, self.w(lp + "self_attn.q_proj")).reshape(wn, BLOCK, HQ, HD)
            kb = self.lin(ac, self.w(lp + "self_attn.k_proj")).reshape(wn, BLOCK, HKV, HD)
            vb = self.lin(ac, self.w(lp + "self_attn.v_proj")).reshape(wn, BLOCK, HKV, HD)
            q = perhead_rms_rope(q, self.s(lp + "self_attn.q_norm.weight"), blk_pos, self.inv_freq, self.eps)
            kb = perhead_rms_rope(kb, self.s(lp + "self_attn.k_norm.weight"), blk_pos, self.inv_freq, self.eps)
            ck = self.lin(ctx, self.w(lp + "self_attn.k_proj")).reshape(wn, cn, HKV, HD)
            cv = self.lin(ctx, self.w(lp + "self_attn.v_proj")).reshape(wn, cn, HKV, HD)
            ck = perhead_rms_rope(ck, self.s(lp + "self_attn.k_norm.weight"), ctx_pos, self.inv_freq, self.eps)
            k = torch.cat((ck, kb), 1).repeat_interleave(HQ // HKV, dim=2)
            v = torch.cat((cv, vb), 1).repeat_interleave(HQ // HKV, dim=2)
            scores = torch.einsum("wqhd,wthd->whqt", q, k) / math.sqrt(HD)
            scores = scores.masked_fill(~mask_keys[:, None, None, :], -1.0e30)
            att = torch.softmax(scores, -1) @ v.permute(0, 2, 1, 3)
            att = att.permute(0, 2, 1, 3).reshape(wn, BLOCK, HQ * HD)
            ao = self.lin(att, self.w(lp + "self_attn.o_proj"))
            post = self.gconv(ao, coeff, self.s(lp + "attention_conv.base_kernel"), 1)
            x = layer_in + post

            hn = rms(x, self.s(lp + "post_attention_layernorm.weight"), self.eps)
            coeff = self.lin(hn, self.w(lp + "mlp_conv.kernel_projection"))
            mc = self.gconv(hn, coeff, self.s(lp + "mlp_conv.base_kernel"), 0)
            gate = self.lin(mc, self.w(lp + "mlp.gate_proj"))
            up = self.lin(mc, self.w(lp + "mlp.up_proj"))
            mo = self.lin(F.silu(gate) * up, self.w(lp + "mlp.down_proj"))
            post = self.gconv(mo, coeff, self.s(lp + "mlp_conv.base_kernel"), 1)
            x = x + post
        return rms(x, self.s("norm.weight"), self.eps)


def validate_live_teacher_logits(live_path: str, shard_path: str):
    """Fail-closed parity check of EATS row-0 teacher Top-64 against an
    independent live xe-serve --dump-logits run for the same prompt.  EATS64
    stores the exact T=1.0/top-k=64/top-p=0.95 filtered sampler distribution,
    so this reproduces that filtering from raw live logits before comparing."""
    live = np.fromfile(live_path, dtype=np.float32)
    if live.size != 202048:
        raise RuntimeError(f"live logits shape mismatch: got {live.size}, expected 202048")
    raw = read_eats64(Path(shard_path))
    meta = raw["meta"]
    plen = int(meta["prompt_len"][0])
    row = int(np.nonzero(meta["position"] == plen - 1)[0][0])

    ord_ids = sorted(range(202048), key=lambda t: (-float(live[t]), t))[:TOP_K]
    vals = live[ord_ids].astype(np.float32)
    mx = float(np.max(vals))
    cutoff = mx - 30.0
    active = []
    for tok, val in zip(ord_ids, vals):
        v = float(val)
        if np.isfinite(v) and v > cutoff:
            active.append((int(tok), float(np.exp((v - mx)))))
    if not active:
        active = [(int(ord_ids[0]), 1.0)]
    active.sort(key=lambda kv: (-kv[1], kv[0]))
    total = float(sum(v for _, v in active))
    keep = len(active)
    if len(active) > 1:
        cum = 0.0
        thresh = 0.95 * total
        keep = 0
        for _, v in active:
            cum += v
            keep += 1
            if cum >= thresh:
                break
        total = cum
    live_ids = np.array([t for t, _ in active[:keep]], dtype=np.int32)
    live_lps = np.log(np.maximum(np.array([v / total for _, v in active[:keep]], dtype=np.float32), 1e-45))

    got_ids = raw["ids"][row]
    got_lps = raw["lps"][row].astype(np.float32)
    nvalid = int(np.sum(got_ids >= 0))
    exact = int(np.sum(live_ids == got_ids[:len(live_ids)])) if len(live_ids) == nvalid else -1
    lpdiff = float(np.max(np.abs(live_lps.astype(np.float16).astype(np.float32) - got_lps[:len(live_lps)]))) if len(live_ids) == nvalid else float("inf")
    tail_live = max(0.0, 1.0 - float(np.exp(live_lps).sum())) if len(live_ids) == nvalid else float("inf")
    taildiff = abs(tail_live - float(raw["tail"][row]))
    print(f"[eat-train] live-logits parity ids={exact}/{nvalid} lp_maxdiff={lpdiff:.6g} taildiff={taildiff:.6g}", flush=True)
    if exact != nvalid or nvalid <= 0 or lpdiff > 0.01 or taildiff > 1e-4:
        raise RuntimeError("Fail-closed: EATS64 teacher distribution does not match independent live xe-serve logits")


def tensor_from_target(target_dir: Path, key):
    for f in sorted(target_dir.glob("model-*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            if key in st.keys():
                return st.get_tensor(key)
    raise RuntimeError(f"target tensor not found: {key}")


def decode_target_lm_head(target_dir: Path, device, cache_dir: Path | None = None):
    cache = None if cache_dir is None else cache_dir / "muse_target_lmhead_bf16_cache.pt"
    if cache is not None and cache.exists():
        out = torch.load(cache, map_location="cpu", weights_only=True)
        if isinstance(out, torch.Tensor) and tuple(out.shape) == (202048, H):
            return out.to(device)
    for f in sorted(target_dir.glob("model-*.safetensors")):
        with safe_open(str(f), framework="np") as st:
            if "lm_head.trellis" in st.keys():
                w = exl3_weight(st, "lm_head")
                out = w[:, :202048].transpose(0, 1).contiguous()
                del w
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(out, cache)
                return out.to(device)
    raise RuntimeError("target lm_head.trellis not found")


class ShardData:
    def __init__(self, raw):
        self.raw = raw
        meta = raw["meta"]
        self.pos_to_i = {int(p): i for i, p in enumerate(meta["position"])}
        self.prompt_len = int(meta["prompt_len"][0])
        self.anchors = []
        max_pos = int(meta["position"][-1])
        for i, p in enumerate(meta["position"]):
            p = int(p)
            if (meta["flags"][i] & 1) or p < self.prompt_len:
                continue
            if p + BLOCK - 2 <= max_pos and all((p + d) in self.pos_to_i for d in range(BLOCK - 1)):
                self.anchors.append(p)
        if not self.anchors:
            raise RuntimeError(f"{raw['path']}: no complete generated DFlash training anchors")

    def row(self, pos):
        i = self.pos_to_i[int(pos)]
        return {k: self.raw[k][i] for k in ("ids", "lps", "tail", "taps")}, self.raw["meta"][i]


def make_batch(shards, rng, device, ctx_len, train_depth, anchors_override=None):
    wn = len(shards)
    taps = np.zeros((wn, ctx_len, 5 * H), dtype=np.float16)
    ctx_pos = np.zeros((wn, ctx_len), dtype=np.int64)
    ctx_valid = np.zeros((wn, ctx_len), dtype=bool)
    emb_ids = np.zeros((wn, 2), dtype=np.int64)
    blk_pos = np.zeros((wn, BLOCK), dtype=np.int64)
    tids = np.zeros((wn, train_depth, TOP_K), dtype=np.int64)
    tlps = np.zeros((wn, train_depth, TOP_K), dtype=np.float32)
    target = np.zeros((wn, train_depth), dtype=np.int64)
    used_anchors = []
    for wi, sh in enumerate(shards):
        if anchors_override is None:
            a = rng.choice(sh.anchors)
        else:
            a = anchors_override[wi]
        used_anchors.append(a)
        row0, meta0 = sh.row(a)
        emb_ids[wi, 0] = int(meta0["input_token"])
        emb_ids[wi, 1] = 201818
        blk_pos[wi] = np.arange(a, a + BLOCK, dtype=np.int64)
        c0 = max(0, a - ctx_len)
        positions = list(range(c0, a))
        off = ctx_len - len(positions)
        for j, p in enumerate(positions):
            _, pm = sh.row(p)
            # Context rows may be metadata-only prompt rows; their taps are always present.
            ii = sh.pos_to_i[p]
            taps[wi, off + j] = sh.raw["taps"][ii].reshape(5 * H)
            ctx_pos[wi, off + j] = p
            ctx_valid[wi, off + j] = True
        for d in range(train_depth):
            rr, mm = sh.row(a + d)
            tids[wi, d] = rr["ids"]
            tlps[wi, d] = rr["lps"].astype(np.float32)
            target[wi, d] = int(mm["target_token"])
    return {
        "taps": torch.from_numpy(taps).to(device).float(),
        "ctx_pos": torch.from_numpy(ctx_pos).to(device),
        "ctx_valid": torch.from_numpy(ctx_valid).to(device),
        "emb_ids": torch.from_numpy(emb_ids).to(device),
        "blk_pos": torch.from_numpy(blk_pos).to(device),
        "tids": torch.from_numpy(tids).to(device),
        "tlps": torch.from_numpy(tlps).to(device),
        "target": torch.from_numpy(target).to(device),
        "anchors": used_anchors,
    }


def logits_and_loss(hidden, lm_head, batch, train_depth):
    # hidden [W,16,H]; deployment consumes mask rows 1..15, where row d+1 predicts
    # the token after teacher position anchor+d.
    hs = hidden[:, 1:1 + train_depth, :].reshape(-1, H)
    logits_parts = []
    chunk = 32
    for i in range(0, hs.shape[0], chunk):
        logits_parts.append((hs[i:i + chunk].bfloat16() @ lm_head.T).float())
    logits = torch.cat(logits_parts, 0).reshape(hidden.shape[0], train_depth, -1)
    logq = F.log_softmax(logits, -1)
    ids = batch["tids"]
    lp = batch["tlps"]
    gathered = torch.gather(logq, 2, ids.clamp_min(0))
    teacher_lp = lp.masked_fill(ids < 0, -30.0)
    teacher_p = teacher_lp.exp()
    kl = (teacher_p * (teacher_lp - gathered)).sum(-1)
    ce = -torch.gather(logq, 2, batch["target"][:, :, None]).squeeze(-1)
    depths = torch.arange(train_depth, device=hidden.device, dtype=torch.float32)
    weights = (0.88 ** depths)[None, :]
    return logits, ((0.70 * kl + 0.30 * ce) * weights).sum() / weights.sum()


@torch.no_grad()
def evaluate(model, lm_head, shards, device, ctx_len, train_depth, max_windows=64):
    model.eval()
    anchors = []
    owners = []
    for sh in shards:
        for a in sh.anchors[:max_windows]:
            anchors.append(a)
            owners.append(sh)
    correct = total = 0
    loss_sum = loss_n = 0.0
    bs = 2
    for st in range(0, min(len(anchors), max_windows), bs):
        aa = anchors[st:st + bs]
        ss = owners[st:st + bs]
        batch = make_batch(ss, random.Random(0), device, ctx_len, train_depth, aa)
        emb = model.embed_weight[batch["emb_ids"]].float()
        hidden = model(batch["taps"], emb, batch["ctx_pos"], batch["ctx_valid"], batch["blk_pos"])
        logits, loss = logits_and_loss(hidden, lm_head, batch, train_depth)
        pred = logits.argmax(-1)
        correct += (pred == batch["tids"][:, :, 0]).sum().item()
        total += pred.numel()
        loss_sum += loss.item() * pred.numel()
        loss_n += pred.numel()
    model.train()
    return correct / max(1, total), loss_sum / max(1, loss_n), total


def copy_export(decoded, model, assistant_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = load_file(str(assistant_dir / "model.safetensors"))
    trained_dense = {"fc"} if model.train_fc else set()
    for l in range(NL):
        trained_dense.add(f"layers.{l}.attention_conv.kernel_projection")
        trained_dense.add(f"layers.{l}.mlp_conv.kernel_projection")
    for base in trained_dense:
        for suffix in (".trellis", ".suh", ".svh", ".mul1", ".qweight"):
            tensors.pop(base + suffix, None)
        w = model.w(base).detach().cpu()
        tensors[base + ".weight"] = w.T.contiguous().to(torch.bfloat16)  # xe-serve linears are [N,K]
    for n in small_tensor_names():
        if n not in tensors:
            continue
        val = model.s(n).detach().cpu().to(tensors[n].dtype)
        tensors[n] = val.contiguous()
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for name in os.listdir(assistant_dir):
        if name.endswith(".json") or name in ("tokenizer.model", "tokenizer.json", "generation_config.json"):
            src = assistant_dir / name
            if src.is_file() and not (out_dir / name).exists():
                (out_dir / name).write_bytes(src.read_bytes())
    manifest = {
        "format": "muse-dflash-eat-v1",
        "trained_dense_bf16": sorted(trained_dense),
        "untouched_exl3_tensors": "byte-identical copies",
        "small_tensors": small_tensor_names(),
    }
    (out_dir / "eat_export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant-dir", required=True)
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--device", default="xpu:1")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-windows", type=int, default=2)
    ap.add_argument("--ctx-len", type=int, default=1024)
    ap.add_argument("--train-depth", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--min-init-top1", type=float, default=0.25)
    ap.add_argument("--live-logits", default="")
    ap.add_argument("--live-shard", default="")
    ap.add_argument("--no-train-fc", action="store_true")
    args = ap.parse_args()

    if args.train_depth < 1 or args.train_depth > BLOCK - 1:
        raise RuntimeError("--train-depth must be in 1..15")
    random.seed(args.seed)
    np.random.seed(args.seed)
    if bool(args.live_logits) != bool(args.live_shard):
        raise RuntimeError("--live-logits and --live-shard must be provided together")
    if args.live_logits:
        validate_live_teacher_logits(args.live_logits, args.live_shard)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    shards = [ShardData(read_eats64(Path(p))) for p in args.shards]
    if len(shards) < 2:
        raise RuntimeError("need at least two disjoint EATS64 shards (last shard is held out)")
    train_shards, eval_shards = shards[:-1], shards[-1:]
    print(f"[data] train_shards={len(train_shards)} eval_shards={len(eval_shards)} anchors_train={sum(len(s.anchors) for s in train_shards)} anchors_eval={sum(len(s.anchors) for s in eval_shards)}")

    decoded = decode_assistant_cache(Path(args.assistant_dir), Path(args.cache_dir), device)
    model = MuseDFlashTorch(decoded, device, train_fc=not args.no_train_fc)
    decoded.clear()
    emb = tensor_from_target(Path(args.target_dir), "model.language_model.embed_tokens.weight").to(device)
    model.embed_weight = emb
    lm_head = decode_target_lm_head(Path(args.target_dir), device, Path(args.cache_dir))
    print(f"[model] trainable_parameters={sum(p.numel() for p in model.parameters())}")

    init_top1, init_loss, eval_n = evaluate(model, lm_head, eval_shards, device, args.ctx_len, args.train_depth)
    print(f"[eval-init] top1={init_top1:.4f} loss={init_loss:.4f} n={eval_n} gate={args.min_init_top1:.4f}")
    if init_top1 < args.min_init_top1:
        raise RuntimeError(f"fail-closed eval-init parity gate: top1 {init_top1:.4f} < {args.min_init_top1:.4f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ss = [rng.choice(train_shards) for _ in range(args.batch_windows)]
        batch = make_batch(ss, rng, device, args.ctx_len, args.train_depth)
        emb_rows = model.embed_weight[batch["emb_ids"]].float()
        hidden = model(batch["taps"], emb_rows, batch["ctx_pos"], batch["ctx_valid"], batch["blk_pos"])
        _, loss = logits_and_loss(hidden, lm_head, batch, args.train_depth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 25 == 0:
            print(f"[train] step={step}/{args.steps} loss={loss.item():.4f} elapsed={time.time() - t0:.1f}s")

    final_top1, final_loss, eval_n = evaluate(model, lm_head, eval_shards, device, args.ctx_len, args.train_depth)
    delta = final_top1 - init_top1
    print(f"[eval-final] top1={final_top1:.4f} loss={final_loss:.4f} n={eval_n} delta_top1={delta:+.4f}")
    copy_export(decoded, model, Path(args.assistant_dir), Path(args.out))
    result = {
        "init_top1": init_top1, "init_loss": init_loss,
        "final_top1": final_top1, "final_loss": final_loss, "delta_top1": delta,
        "eval_rows": eval_n, "steps": args.steps, "train_depth": args.train_depth,
        "ctx_len": args.ctx_len, "lr": args.lr,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "export": str(args.out),
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
