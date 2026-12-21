# Q38-W5-T: `2x Arc Pro B70` `180B` `TP=2` MTP `commit_verify` Batching & Draft Host Overhead

- **Model:** `Qwen3.8-Flash-Next-EXL3-2.50bpw` (`180B`, `48L`, `H=2560`, `E=512`, `top_k=10`, `TP=2`, `bmg_g31`, `608 GB/s` GDDR6/GPU, direct P2P VRAM)
- **Base commit:** `ebe780be` (`perf(qwen4): fuse TP=2 top-10 MoE reduce into HC P2P AR, GDN EXL3 rot/asum, and 1-wave router (#324)`)
- **Branch:** `perf/q38-w5t-mtp-draft-commit-replay-turbo`
- **Launch config:** `--tp 2 --devices 0,1 --kv-quant k8v4 --max-seq 65536 --no-vision --no-prefix-cache --ngram-residency nvme`, `XE_GDN_SSTATE=bf16`
- **Sampling (all speed headlines):** `temperature=1.0, top_p=0.95, top_k=20`, `n=3` medians (`max_tokens=128`, `max_concurrent=1`). `--greedy` (`temp=0`, `max_tokens=64`) is used strictly for `ndiff = 0` parity.
- **Status:**
  - **Round 1** (batched all-layer GDN `commit_verify` + `skip_argmax` on sampled GPU top-K MTP drafts): **live-verified on `2x Arc Pro B70`**, `0 B` spills (`bmg_g21`/`bmg_g31`), `Float64=0`, Release CMake `0` warnings, static/CPU gates PASS, greedy parity exact vs baseline.
  - **Round 2** (vectorized `qwen4_mtp_pre_fc_norms_bf16` + `allow_full_m1` in `q4_exl3_mtp_cols`): **build/0-spill/CPU-verified only** (`qwen4_ops` `155/155`, `qwen4_ops_decode128` `139/139`, `0 B` spills, `Float64=0`, `0` CMake warnings, `test_qwen4_verify_rows_cpu` PASS). Live GPU benchmark sweep and rebase onto latest `main` (`e1411e86`+) are pending `2x Arc Pro B70` system recovery (unreachable over SSH/Tailscale at session end).

## Immediate Win: Batched All-Layer GDN `commit_verify` (Round 1, Live `2x B70`)

| Metric (`TS-PROFILE commit`) | Before (`ebe780be`, `n=2/3/4`) | After (`opt`, `n=2/3/4`) | Delta |
|---|---:|---:|---:|
| Kernel launches per commit | `73` | **`3`** | **`-70` (`24.3x` fewer)** |
| `gpu_active` (ms) | `0.291 / 0.303 / 0.316` | **`0.090 / 0.099 / 0.104`** | **`3.0x–3.2x` faster** |
| `gpu_span` (ms) | `2.340 / 0.399 / 0.412` | **`0.096 / 0.104 / 0.110`** | **`3.7x–24.4x` faster** |
| Inter-kernel `gaps` (ms) | `2.048 / 0.097 / 0.096` | **`0.006 / 0.006 / 0.006`** | **`16x` lower** |
| `host_wall` (`TS`, ms) | `3.446 / 1.080 / 1.277` | **`0.918 / 0.587 / 0.541`** | **`1.8x–3.8x` faster** |
| CLI MTP-K3 `commit=` (ms/step) | `1.32` | **`0.55`** | **`2.40x` faster (`-0.77 ms/step`)** |

## Live `serve` AB/BA Medians (`T=1.0, P=0.95, K=20`, `n=3`, Round 1)

> **Important measurement disclosure:** Concurrent disk I/O caused massive synchronous `--ngram-residency nvme` (`io_uring-128qd`, `o_direct=yes`, `lru=256 MiB`) `gather=` spikes during parts of the AB/BA sweep (`36–42 ms` baseline, spiking to **`238–1,884 ms`**, up to `68.5%` of total decode wall on `opt_k6` `prose_16k`). Both raw `serve` medians and `[HOST-PROFILE]` `sync=` (GPU wait time, independent of NVMe stalls) are reported below.

| Config | Prompt | Baseline `tok/s` (`trials`) | Opt `tok/s` (`trials`) | Accept % (`rounds`) | Notes |
|---|---|---:|---:|---:|---|
| `MTP-K3` | `prose_4k` | `174.24` (`174.24, 179.13, 149.88`) | `170.05` (`170.05, 173.86, 146.02`) | `70.83%` (`40`) | Clean `sync=`: `717.60 -> 713.05 ms` (`-4.55 ms`) |
| `MTP-K3` | `prose_16k` | `165.91` (`168.14, 165.91, 161.99`) | `165.30` (`165.30, 167.98, 163.02`) | `69.67%` (`41`) | Clean `sync=`: `691.67 -> 688.67 ms` (`-3.00 ms`) |
| `MTP-K4` | `prose_4k` | `110.35` (`110.35, 113.26, 96.32`) | `170.40` (`175.50, 170.40, 166.13`) | `62.94%` (`36`) | `base` had `gather=575.65–680.65 ms`; `sync=`: `733.43 -> 710.18 ms` (`-23.25 ms`) |
| `MTP-K4` | `prose_16k` | `100.19` (`85.32, 132.31, 100.19`) | `146.45` (`146.45, 155.87, 132.15`) | `53.80%` (`40`) | `base` had `gather=400.75 ms`; `sync=`: `775.47 -> 762.69 ms` (`-12.78 ms`) |
| `MTP-K5` | `prose_4k` | `112.71` (`117.20, 112.71, 100.36`) | `114.67` (`114.67, 121.89, 100.69`) | `55.76%` (`34`) | Both contended (`gather=227–416 ms`) |
| `MTP-K5` | `prose_16k` | `128.13` (`94.85, 134.37, 128.13`) | `115.23` (`95.83, 117.92, 115.23`) | `40.29%` (`42`) | Both contended (`gather=227–384 ms`) |
| `MTP-K6` | `prose_4k` | `109.74` (`109.19, 124.99, 109.74`) | `101.02` (`105.87, 73.44, 101.02`) | `43.69%` (`35`) | Both contended (`gather=273–418 ms`) |
| `MTP-K6` | `prose_16k` | `94.12` (`87.00, 94.12, 108.53`) | `48.08` (`46.15, 48.08, 48.36`) | `43.96%` (`35`) | `opt` hit `gather=1,790–1,884 ms` NVMe stall; `sync=`: `839.22 -> 824.95 ms` |
| `MTP-K4 + suffix 5` | `code` | `131.87` (`81.81, 131.87, 152.19`) | `187.53` (`159.18, 211.74, 187.53`) | `61.59%` (`33`) | `base` had `gather=239–808 ms`; `opt` trial 1 `sync=492.24 ms` (`260.0 tok/s` pure GPU) |
| `MTP-K5 + suffix 5` | `code` | `183.35` (`169.20, 183.35, 186.19`) | `160.02` (`130.51, 192.83, 160.02`) | `59.63%` (`30`) | `opt` hit `gather=128–247 ms` & `submit=33–114 ms` |

## Greedy Parity (`ndiff = 0` vs Baseline `ebe780be`, `max_tokens=64`)

| Run | Exact Match vs Baseline Counterpart | Chars |
|---|---|---:|
| `opt_plain` vs `base_plain` | `True` | `351 / 351` |
| `opt_k3` vs `base_k3` | `True` | `344 / 344` |
| `opt_k5` vs `base_k5` | `True` | `344 / 344` |
| `opt_code_k5_s5` vs `base_code_k5_s5` | `True` | `344 / 344` |

*(Pre-existing on baseline `ebe780be`: `base_plain` vs `base_k3` diverges at char 288, `351` vs `344` chars; opt matches baseline byte-for-byte in every mode.)*

## `mtp_forward()` `TS-PROFILE` Breakdown (Round 1, Before Round 2 Vectorization)

- `M=1 from_h=0 bkt=0 lmh=1`: `launches=54` | `gpu_active=0.928 ms` | `gpu_span=1.017 ms` | `gaps=0.089 ms` | `host_wall=1.065 ms` (baseline had `56` launches including `argmax_f32_stage1` + `argmax_reduce_stage2`).
- `M=1 from_h=1 bkt=0 lmh=1`: `launches=54` | `gpu_active=0.914 ms` | `gpu_span=1.001 ms` | `gaps=0.087 ms` | `host_wall=1.685 ms`.
- `M=3 from_h=1 bkt=0 lmh=1`: `launches=57` | `gpu_active=1.062 ms` | `gpu_span=1.177 ms` | `gaps=0.116 ms` | `host_wall=1.231 ms`.
- Top kernels (`M=1 from_h=0`):
  1. `exl3_mul1_lmhead_dec_b12_ha`: **`0.472 ms` (`50.9%`)**
  2. `exl3_mul1_dense_dec_b12` (`x2`): `0.064 ms` (`6.9%`)
  3. `exl3_mul1_dense_dec_sk_b12` (`x5`): `0.059 ms` (`6.3%`)
  4. `qwen4_topk64_s1_fast`: `0.043 ms` (`4.6%`)
  5. `exl3_mul1_moe_dec_b8`: `0.037 ms` (`3.9%`)
  6. `qwen4_mtp_pre_fc_norms_bf16`: **`0.035 ms` (`3.7%`)** (vectorized in Round 2; live GPU delta pending)
  7. `qwen4_topk64_s2_fast`: `0.026 ms` (`2.8%`)

## Key Diagnostic Findings

1. **Non-contiguous ASCII density in `Qwen3.8-Flash-Next` vocab:** Rank 0 holds `124,160` cols of `lm_head.exl3`, where `[98304..124160)` (`25,856` tokens = `20.8%`) is `0.0%` ASCII/code-like while `[0..81920)` is `95.8%–97.1%` and `[81920..98304)` is `80.1%`. Round 2 relaxes `q4_exl3_mtp_cols` when `allow_full_m1 = !mtp_batch_draft_` so `XE_EXL3_MTP_COLS=95232` can be swept live without hitting the prior `vocab_local_/2 = 62080` cap. No default was changed yet pending live acceptance measurement.
2. **Hidden I/O bottleneck:** Synchronous `--ngram-residency nvme` `gather=` took `36–42 ms` per 128-token decode even when quiet (`~1.0–1.4 ms`/step) and spiked to `238–1,884 ms` under concurrent I/O. Async/prefetch or host-RAM PLE is required for stable `230–350+ tok/s` end-to-end throughput.

## Changes Shipped & Rollback Flags

1. **Batched all-layer GDN `commit_verify` (`kernels/qwen4_ops.cl`, `kernels/build_all.sh`, `src/qwen4_model.{hpp,cpp}`):**
   - Adds `qwen4_gdn_conv_silu_commit_all_bf16`, `qwen4_gdn_step_commit_all_f32`, and `qwen4_gdn_step_commit_all_bf16s` using an indirect `[n_lin * 7]` `ulong` pointer table (`0` extra VRAM for conv scratch; reuses `d_qkv_conv_`).
   - Collapses `72` per-layer commit launches into `2` launches (`73 -> 3` total including PLE conv). Lazy `ensure_gdn_commit_ptrs()` runs outside `begin_record()` (`G2`-clean).
   - Rollback: `XE_NO_FAST_COMMIT_VERIFY=1`.
2. **Skip redundant `argmax` on sampled GPU top-K MTP drafts (`src/qwen4_model.{hpp,cpp}`, `src/main.cpp`):**
   - Passes `nullptr` for `out_next_tok` when `sample_draft && use_gpu_topk`; adds `skip_argmax` mode slot (`[2] -> [3]`) to `graph_mtp{0,1}_` and drops `k_argmax_s1_`/`k_argmax_s2_` + `d2h(h_out_tok_)` (`-2` launches/draft).
   - Rollback: `XE_NO_MTP_DRAFT_OPT=1`.
3. **Round 2 (build/0-spill/CPU-verified, live GPU sweep pending):**
   - Vectorized single-pass `qwen4_mtp_pre_fc_norms_bf16` (`intel_sub_group_block_read_us8`, 1-barrier `sg_sq[5][16]` reduction for `(H & 127) == 0 && H <= 4096`, scalar fallback retained).
   - `allow_full_m1 = !mtp_batch_draft_` parameter on `q4_exl3_mtp_cols()` (`src/qwen4_verify_rows.hpp`).
   - Opt-in `XE_TS_MTP=1` timestamp profiling block around `enqueue_mtp_body()`.

## Verification Gates

- `ONLY_STEMS=qwen4_ops,qwen4_ops_decode128 ./kernels/build_all.sh` (Round 2 tree): `qwen4_ops` `155/155` (`0` spills `bmg_g21` & `bmg_g31`, `Float64=0`), `qwen4_ops_decode128` `139/139` (`0` spills `bmg_g21` & `bmg_g31`, `Float64=0`).
- Release CMake build (Round 2 tree): `100%`, `0` warnings.
- `test_kernel_manifest.py`, `test_engine_parity_matrix.py`, `test_kernel_spill_gate.py`, `test_qwen4_verify_rows_cpu`: PASS (Round 2 tree).
- `audit_static.py` (13 non-git gates) + `add_spdx_headers.py --check` + `cpu_suites.py --group cpp,py -j 4`: PASS on Round 1 (`230/231` parallel + `test_muse_batch_cpu` `1/1` solo). Re-run pending after rebase onto latest `main`.

## Remaining Work (Pending `2x Arc Pro B70` Recovery)

1. Rebase `perf/q38-w5t-mtp-draft-commit-replay-turbo` onto latest `github-release/main` (`e1411e86`+) and re-run `ocloc` 0-spill + Release CMake + full CPU/static gates.
2. Run Round 2 live `2x Arc Pro B70` sweep (`ts_diag` for vectorized `qwen4_mtp_pre_fc_norms_bf16`, `cols`/`cols_code` sweep for `XE_EXL3_MTP_COLS=0,95232,62080,49152,32768`, and clean low-contention `ab`).
3. Clean up the temporary build directory once the `2x Arc Pro B70` machine is reachable.
