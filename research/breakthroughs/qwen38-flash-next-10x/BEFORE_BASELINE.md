# Qwen3.8-Flash-Next T6 BEFORE Baseline

Status: **locked BEFORE receipt**. The 180B checkpoint is intentionally not substituted into the live baseline because the lab disk did not have a 180B checkpoint when the track started. As directed, live end-to-end measurements use `Qwen4-35B-A3B-EXL3-4.17bpw`, the exact shared `Qwen4Engine` path, with every offload result explicitly labeled as a **VRAM-cap simulation on B70**. Kernel conformance is measured directly at the 180B geometry and needs no model weights.

## 1. Locked measurement contract

* Engine: `xe-serve 0.18.0`, kernel pack `v0.18.0`, SHA-256 `a2c1b5ecb1ae257c8dbd07b041f4f09b78d61fadfcd66452a2d7922be1df0314`.
* Branch base: current `main` before T6 changes.
* GPU access: exclusive `flock` serialization; no lock breaking and no sibling process termination.
* Sampling for speed: real model-card sampling, `T=1.0`, `top-p=0.95`, `top-k=20`, alternating AB/BA order, n=3 median per arm.
* Greedy/temp-zero output: correctness-only `ndiff` parity, never a speed headline.
* Prompt construction: exact token counts through `--prompt-ids`; varied natural C++ design prose, not repeated random token IDs. The first 2x PP/TP failure probe used an earlier repetitive exact-token prompt before the generator was corrected; any retained result is marked accordingly.
* Environment hygiene: all `XE_*` variables are cleared by the harness except explicitly recorded profiling toggles.

## 2. Measured hardware facts

| item | locked measurement |
|---|---|
| CPU | AMD Ryzen 7 5700X3D, 8 cores / 16 threads |
| CPU ISA | AVX2, FMA, BMI1/2; **zero AVX-512 flags; zero AMX flags** |
| Host RAM | 60 GiB total |
| GPUs | 2 x Intel Arc Pro B70 (`bmg_g31`), 32 GiB class, 608 GB/s peak DRAM each |
| Level Zero visible memory | 30.30 GiB per GPU on the installed compute runtime; engine prints the `<26.44` 95% exposure hint |
| PCIe measured link | both GPU root links at **16 GT/s x8**, although capable of 32 GT/s x16 |
| PCIe roofline used | approximately **13 GB/s per direction** before protocol overhead |
| NVMe sequential read, `O_DIRECT`, io_uring, 1 MiB blocks, QD32 | **3,886,251 KiB/s = 3.980 GB/s = 3.706 GiB/s**, 3,795.17 IOPS, mean latency 8.401 ms |
| PLE residency in live offload runs | NVMe `O_DIRECT` sidecar table, 256 MiB row cache |

The lack of AVX-512/AMX is material: the requested AVX-512 CPU-cold expert configuration is a roofline design point only and cannot be validated on this host.

## 3. Kernel conformance at the 180B geometry

Invocation shape: current bmg_g31 AOT kernel directory versus pre-port `cae1aad` baseline binaries, device 0, exclusive GPU lock. No model weights involved.

**Headline BEFORE result: `980 checks passed, 242 failed`.**

Passing groups included the new parameterized bucket sort, generic router, reduction, INT8 decode, SiLU activation quantization, HC generic combine/tail, group table, and PLE chain coverage. Failures are concentrated in four areas:

| test group | failures | representative BEFORE failure |
|---|---:|---|
| `[4] down_red` | 2 | `qwen4_moe_x4_down_red_prerot_sh top_k=8` differs from the pre-port binary in 1001/1024 elements at K=512 and 760/768 at K=640 |
| `[10] grouped verify family` | 135 | grouped `down_red_prerot_grp` differs from `_sh` in roughly 5,070/5,120 elements at E=512/H=640/M=8/top_k=10; XMX grouped down differs from the x4 reference in thousands of elements beyond 2 ulp |
| `[11] hyper-connection kernels at H=2560` | 104 | `hc_comb_norm_inj` norm words differ even at the H=2048 regression control and are not bit-identical to the pre-port binary; BF16 HC chain low-rank output is zero in the failing configurations |
| `[13] QSA attention` | 1 | GQA-8 prefill v2 differs from the pre-change binary in 3/86,016 BF16 elements |

The H=2048 control failures are important: they mean at least part of the HC failure cluster is a regression/port-harness incompatibility rather than a purely new-H=2560 geometry failure. This BEFORE receipt therefore blocks any claim that the 180B kernel port is correct until these groups are fixed and re-measured. The negative-control invocation was queued under the same lock discipline; its exact output is recorded in the JSON when complete.

## 4. Live end-to-end BEFORE regimes

### 4.1 1x B70, explicitly labeled VRAM-cap simulation

Configuration lock:

```text
Qwen4-35B-A3B-EXL3-4.17bpw
1 x B70, --vram-cap 11.2 --moe-cache-slots auto --moe-host-gb 4
--ngram-residency nvme --kv-quant int8 --max-seq 32768
--no-vision --no-prefix-cache --no-update-check
4K and 16K exact-token prompts, 128 sampled output tokens
serial (--no-mtp) versus embedded-MTP sidecar MTP-K2
T=1.0, top-p=0.95, top-k=20, n=3 AB/BA median
```

**Result status: pending completion of the serialized GPU queue at the time this file was first authored.** The final committed JSON is the authoritative machine-readable receipt.

### 4.2 2x B70 PP2 versus TP2

Configuration lock:

```text
Qwen4-35B-A3B-EXL3-4.17bpw
2 x B70, locks taken in gpu0-before-gpu1 order
--devices 0,1 --kv-quant int8 --max-seq 32768 --ngram-residency nvme
--no-vision --no-prefix-cache --no-update-check --no-mtp
--pp 2 versus --tp 2
4K exact-token prompt, 128 sampled output tokens
T=1.0, top-p=0.95, top-k=20, n=3 AB/BA median
```

**PP2 BEFORE result: fail-closed before serving.** The engine initializes both pipeline stages and then exits with:

```text
Fail-closed: native EXL3 checkpoints do not yet support --pp pipeline parallelism
```

Thus there is no valid EXL3 PP2 speed or greedy parity number on this BEFORE build. The correct baseline is **unsupported/fail-closed**, not zero and not an extrapolation.

TP2 sampling completed with n=3 at the locked 4K configuration:

| arm | seed 801 | seed 802 | seed 803 | median |
|---|---:|---:|---:|---:|
| TP2 prefill tok/s | 9,337.0 | 7,334.8 | 10,306.2 | **9,337.0** |
| TP2 decode tok/s | 111.74 | 99.00 | 108.30 | **108.30** |

Caveats: these three TP2 runs used the initial repetitive exact-token prompt. Because TP2 keeps all experts resident, prompt repetition does not create an offload/cache-hit artifact, but it is still not the final varied-prompt corpus. First-use cold model loading is excluded from prefill/decode but is itself a major BEFORE bottleneck: rank-0 TP2 load took **485.59 s** and rank-1 **302.25 s** while safetensors were demand-paged from NVMe; a warm-cache later process completed the whole sampled run in **42.63 s** wall. PP2 fail-closed runs take about **1.3-11.7 s** depending on cache state and produce no inference.

## 5. `[TS-MBU]` attribution

A dedicated profiling run uses `XE_SERVE_TS_PROFILE=1` and `XE_SERVE_TS_MBU_GBPS=608` on a short exact-token prompt with only two decode tokens. This is attribution-only because profiling alters graph replay. The run is queued behind the same GPU lock as the throughput measurements. The final JSON stores the raw projection rows and derived medians.

## 6. Current blocking observations

1. Native EXL3 `--pp 2` is absent by design on this BEFORE build and fails closed.
2. The 180B kernel conformance harness is not clean: 242/1,222 checks fail, concentrated in grouped verify and HC.
3. The host CPU cannot validate the AVX-512 CPU-cold-expert design point.
4. PCIe is degraded to Gen4 x8 per GPU; no roofline may use x16 or Gen5 numbers.
5. Installed Level Zero exposes 30.30 GiB rather than the updated 31.25+ GiB per card.

## 7. Reproduction artifacts

Machine-readable measurements and exact command lines are in `before_baseline.json`. Raw stdout/stderr logs remain outside the commit because they include local filesystem paths; the JSON redacts them to relative artifact names and records the complete non-private flag vectors.
