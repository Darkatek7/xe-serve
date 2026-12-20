# Qwen3.8-Flash-Next 180B Roofline Model (T6 BEFORE)

Status: locked BEFORE model for `qwen4_exp` / Qwen3.8-Flash-Next 180B. All byte counts are decimal bytes unless a column says GiB. Bandwidth ceilings use the vendor DRAM rating in decimal GB/s. These are hard one-read upper bounds, not predicted measured throughput.

## 1. Geometry and inspected checkpoints

Exact text geometry:

| quantity | value |
|---|---:|
| hidden `H` | 2,560 |
| hyper-connection width | `4H = 10,240`, low rank `HC = 320`, `hc_count = 4` |
| layers | 48: 36 GDN + 12 QSA, QSA at zero-based layers 3, 7, ..., 47 |
| GDN | `K heads=16 x 128`, `V heads=48 x 128`; qkv `2560 -> 10240`, z `2560 -> 6144`, out `6144 -> 2560` |
| QSA | GQA 12: `Hq=24`, `Hkv=2`, `D=256`; q `2560 -> 12288`, k/v `2560 -> 512` each, o `6144 -> 2560`; indexer qk `2560 -> 640` |
| MoE | 512 experts, top-k 10, `I_moe=640`; gate/up `2560 -> 640`, down `640 -> 2560` |
| shared expert | `I_sh=640`, same projection shapes as one routed expert |
| PLE | one layer, `ple_dim=2560 = 16 x 160`; table is bigram+trigram, 8 heads per order |
| vocab | 248,320 |
| MTP | one full transformer layer plus two `2560 -> 2560` fc projections |

Inspected public EXL3 checkpoint: `r0b0tlab/Qwen3.8-Flash-Next-EXL3-2.50bpw` (mul1, 6 model shards). The model safetensors payload is **44,539,059,100 B = 41.480231 GiB**. Split:

| component | bytes | GiB |
|---|---:|---:|
| language trunk without embedding | 40,868,616,160 | 38.061865 |
| embedding table | 1,271,398,400 | 1.184082 |
| quantized lm_head | 477,276,164 | 0.444498 |
| MTP checkpoint resident payload | 1,360,486,952 | 1.267052 |
| vision tower | 561,281,424 | 0.522734 |
| text, no vision, no MTP | **42,617,290,724** | **39.690445** |

The embedded EXL3 n-gram payload is approximately the advertised **18.48 GiB** PLE artifact. The runtime serving table used by the current engine is the converted LM4 row-160 table: `320,001,536 rows x 80 B + 4,096 B = 25,600,122,880 B = 23.847012 GiB` (rounded in the brief to 23.84 GiB).

The XeBit3 size used here is the pinned tier definition in `tools/quantize_qwen38_flashnext.py`: routed experts at 3 bpw, dense projections at 4 bpw, HC stored BF16 in the checkpoint and converted to runtime INT8-g32. Its advertised checkpoint total is **53.19 GiB** plus the same **23.84 GiB** LM4 table.

## 2. Measured host facts grounding the model

Measured on the dual-B70 system before benchmarking:

| fact | measurement |
|---|---|
| CPU | AMD Ryzen 7 5700X3D, 8C/16T |
| CPU vector ISA | AVX2/FMA present; **no AVX-512 and no AMX** |
| RAM | 60 GiB total |
| GPU DRAM | 2 x Arc Pro B70, 32 GiB class, 608 GB/s each |
| PCIe endpoint links | both GPU root complex links run **16 GT/s x8** although capable of 32 GT/s x16 |
| practical PCIe ceiling used | **13 GB/s per direction** (measured topology ceiling, not the nominal 15 GB/s x8 ideal) |
| NVMe sequential read | **3.706 GiB/s** (`O_DIRECT`, io_uring, 1 MiB blocks, QD32; exact fio receipt is in the baseline JSON) |

Consequence: the AVX-512 CPU-cold-expert row below is a **design ceiling**, not a measurable configuration on this host. This host can only measure the AVX2/FMA version.

## 3. Exact decode weight/state bytes per target token

EXL3 runtime packed bytes use the engine contract `4 * (K/128) * (2*bits2) * N + 2*(K+N)`, where `bits2 = 2 x bpw`. The inspected checkpoint has all main dense spine matrices at 4 bpw, routed experts mixed 2/3 bpw, and lm_head at 6 bpw. Routed traffic below is exact expectation under uniform expert choice: `(sum of all 512 experts) x 10/512`. Real routing is nonuniform; cache hit rate changes residency, not the bytes of a resident expert once executed on GPU.

| component | bytes/token | MiB/token | exact basis |
|---|---:|---:|---|
| routed experts, expected top-10 x 48L | 740,352,000 | 706.055 | 2/3 bpw mixture; gate/up/down each contribute 246,784,000 B |
| GDN qkv projections | 472,780,800 | 450.879 | 36 layers, 4 bpw EXL3 |
| GDN z projections | 283,742,208 | 270.598 | 36 layers |
| GDN out projections | 283,742,208 | 270.598 | 36 layers |
| QSA q/k/v/o/index projections | 309,464,064 | 295.128 | 12 layers |
| shared experts | 118,886,400 | 113.379 | 48 layers |
| lm_head | 477,276,160 | 455.166 | 6 bpw EXL3 |
| HC down/up, runtime INT8-g32 | 675,430,400 | 644.141 | `97 modules x 2 x 320 x 10240 x 1.0625 B` |
| router, norms, small dense, conv, PLE projections | 222,263,040 | 211.967 | exact safetensors census, excluding input-mix HF16 storage |
| embedding row + PLE LM4 rows | 6,400 | 0.006 | one 5,120 B embedding row + `16 x 80 B` PLE rows |
| **subtotal before GDN state/KV** | **3,583,943,680** | **3,417.915** | 3.337808 GiB |
| GDN recurrent state, FP32 default | 226,492,416 | 216.000 | read+write `36 x 48 x 128 x 128 x 4 B` |
| **target forward, FP32 state, excluding QSA KV/index scan** | **3,810,436,096** | **3,633.915** | **3.548745 GiB** |
| target forward, optional BF16 state boundary | 3,697,189,888 | 3,525.915 | saves exactly 113,246,208 B/token |

Important correction to an intuitive MoE-only model: the routed experts are only **19.4%** of target-forward bytes. HC (17.7%), lm_head (12.5%), dense GDN/QSA spine (35.7% combined), router/PLE/small dense (5.8%), and GDN state (5.9%) dominate the rest. A kernel or cache optimization that only attacks experts cannot deliver a 10x end-to-end speedup.

### XeBit3 comparison

Using the exact XeBit packing `q_pack + u_pack + d_row`:

| component | bytes/token |
|---|---:|
| routed experts, expected top-10 x 48L | 965,836,800 |
| shared experts | 126,074,880 |
| GDN qkv/z/out dense spine | 1,105,698,816 |
| QSA q/k/v/o dense spine | 318,283,776 |
| lm_head | 338,708,480 |
| indexer qk (unquantized BF16) | 39,321,600 |
| HC/router/small/PLE/embedding rows | same as EXL3 |
| **XeBit3 forward before GDN state/KV** | **3,791,624,192** |
| **XeBit3 forward with FP32 GDN, before QSA KV/index scan** | **4,018,116,608** |

XeBit3's smaller lm_head almost exactly offsets its larger routed experts, so the single-token memory roofline is only **5.2% worse** than EXL3. The offload picture is different: XeBit3 routed residency is about **46.05 GiB** versus EXL3 **35.30 GiB**, so equal VRAM cache capacity has a much lower uniform-routing hit rate and much more PCIe traffic.

## 4. Exact FLOPs per target token

The exact dense matrix-multiplication count is **13,329,367,040 FLOPs/token** (2 x K x N per matrix use). This includes GDN projections, QSA projections, HC down/up, router, shared expert, 10 routed experts, PLE key/value projections, and lm_head. It excludes scalar RMSNorm/SiLU/rotations, embedding lookup, recurrent state elementwise recurrence, and attention score/value work because those are context- or implementation-dependent.

Additional context-dependent attention FLOPs:

* sparse QSA score+value at the 2,048-token budget: `12 x 4 x 24 x 256 x 2048 = 603,979,776 FLOPs/token`;
* indexer scan: approximately `3,072 x S` FLOPs/token at context `S` across 12 QSA layers (`12 x 2 x 4 x 128 x S/4`);
* GDN recurrence is linear in `36 x 48 x 128 x 128` state elements but small next to the exact matrix total.

Thus at long context attention is not negligible, but weight/state traffic remains the primary single-stream decode constraint.

## 5. QSA KV and index bytes versus context

Engine-exact sparse-row rules:

* before position 2,051, QSA reads `p+1` rows;
* afterward it reads `2048 + ((p+1) mod 4)` rows;
* BF16 K+V cost is 2,048 B/token/layer;
* symmetric INT8 K+V cost is 1,040 B/token/layer;
* asymmetric `k8v4` cost is `(256+4 + 128+4) x 2 heads = 784 B/token/layer`;
* indexer scan reads `floor((p+1)/4) x 256 B` compressed keys per QSA layer.

The table adds those bytes to the FP32-GDN target-forward subtotal and divides by raw DRAM bandwidth. It assumes every selected row is read once and ignores cache reuse; it is therefore a hard one-pass roofline, not a kernel forecast.

| KV format | context | KV+index bytes/token | EXL3 1x ceiling | EXL3 2x TP ceiling | XeBit3 1x ceiling |
|---|---:|---:|---:|---:|---:|
| BF16 | 4K | 53.477 MB | 157.35 tok/s | 314.71 tok/s | 149.33 tok/s |
| BF16 | 16K | 62.915 MB | 156.97 | 313.94 | 148.98 |
| BF16 | 32K | 75.497 MB | 156.46 | 312.92 | 148.52 |
| BF16 | 64K | 100.663 MB | 155.46 | 310.91 | 147.62 |
| BF16 | 256K | 251.658 MB | 149.68 | 299.35 | 142.40 |
| INT8 | 4K | 28.705 MB | 158.37 | 316.74 | 150.24 |
| INT8 | 16K | 38.142 MB | 157.98 | 315.96 | 149.89 |
| INT8 | 32K | 50.725 MB | 157.47 | 314.93 | 149.43 |
| INT8 | 64K | 75.891 MB | 156.45 | 312.89 | 148.51 |
| INT8 | 256K | 226.886 MB | 150.59 | 301.19 | 143.23 |
| k8v4 | 4K | 22.413 MB | 158.63 | 317.26 | 150.48 |
| k8v4 | 16K | 31.850 MB | 158.24 | 316.48 | 150.12 |
| k8v4 | 32K | 44.433 MB | 157.72 | 315.45 | 149.66 |
| k8v4 | 64K | 69.599 MB | 156.70 | 313.40 | 148.74 |
| k8v4 | 256K | 220.594 MB | 150.83 | 301.66 | 143.44 |

Two immediate conclusions:

1. `k8v4` is a fit/capacity win more than a large single-stream decode roofline win at 4K-64K, because weights dominate.
2. Index scan, not selected KV rows, is the growing long-context term. At 256K it contributes 201.3 MB/token of the totals above. A 7.53x smaller compressed-index representation would remove up to 174.6 MB/token, raising the ideal EXL3 1x ceiling from about 150.6 to 170.1 tok/s at 256K. That is necessary for long-context scaling but still not a 10x lever by itself.

## 6. 1x B70 residency and offload roofline

Text EXL3 without vision/MTP is **39.69 GiB**, while one B70 exposes at most about 31-32 GiB before KV/scratch. Routed experts alone are **35.303 GiB**; the non-routed text working set is only **4.387 GiB**. Therefore the natural layout is:

* GPU-resident: non-routed spine + as large a routed-expert cache as fits;
* Tier-2 host RAM: pinned routed-expert mirror/slots;
* Tier-3 NVMe: cold spill.

With a notional 24 GiB routed cache in VRAM, uniform random routing gives at most `24/35.303 = 67.98%` hits. Real expert popularity improves this; the hit rate is workload-dependent and must be measured, not assumed.

At 4K INT8 KV, GPU-resident work consumes `3.839141 GB/token` of DRAM traffic even when all experts hit. At 608 GB/s that is **6.314 ms/token (158.37 tok/s)**. Let `h` be the routed hit fraction, `R=740.352 MB` routed bytes/token, and `B_P=13 GB/s` the measured PCIe topology ceiling. The simple serialized offload model is

```text
T_serial(h)  = 3.839141/608  +  R(1-h)/13        seconds
T_overlap(h) = max(3.839141/608, R(1-h)/13)      seconds
```

`T_overlap` is the ideal `io_uring + BCS1 exclusive-slab` ceiling: perfect prefetch/compute overlap, zero bubbles, zero allocation churn, and no host synchronization. It is a bound, not an implementation promise.

| routed hit rate | PCIe miss MB/token | serialized ceiling | perfect-overlap ceiling |
|---:|---:|---:|---:|
| 67.98% (24 GiB uniform upper bound) | 237.0 | 40.74 tok/s | 54.84 tok/s |
| 80% | 148.1 | 56.48 | 87.80 |
| 90% | 74.0 | 83.27 | 158.37 |
| 95% | 37.0 | 109.15 | 158.37 |
| 98% | 14.8 | 134.17 | 158.37 |
| 100% | 0 | 158.37 | 158.37 |

The break-even hit rate for perfect overlap is approximately **89.2%**: below it PCIe is the critical path; above it local DRAM is. If misses spill to NVMe at 3.706 GiB/s rather than pinned RAM/PCIe, every additional 100 MB/token of Tier-3 traffic costs 26.9 ms serialized. Even at 90% VRAM hit, putting all remaining misses on NVMe caps serialized plain decode near **38 tok/s** before overlap (about **50 tok/s** under perfect overlap). This is why a pinned Tier-2 mirror and async BCS pipeline are mandatory.

### CPU-cold RAM expert ceiling

One routed expert invocation is about 1.542 MB of weights and 9.8304 MFLOP. CPU-cold execution avoids PCIe H2D traffic but pays host memory bandwidth and CPU vector throughput. On a hypothetical AVX-512 host at 150 GFLOP/s sustained and 60 GB/s memory bandwidth, executing a miss share `m=R(1-h)` has a lower bound of roughly `m/60` memory seconds and `(m/1.542 MB)*9.8304 MFLOP /150 GFLOP/s` compute seconds; the larger applies. At the 68% uniform-hit example (237 MB/token of misses), that is about **4.0 ms memory / 10.1 ms compute**, so CPU-cold execution can beat a serialized 18.2 ms PCIe copy path but not a perfectly overlapped BCS pipeline. On the measured Ryzen 5700X3D there is no AVX-512; AVX2/FMA makes the compute term worse and this path is not a valid lab receipt for the AVX-512 design point.

## 7. Prefill roofline and 1-sweep budget

The exact matrix work is **13.329 GFLOP/token**. The hard chip-level upper bounds are:

| mode | assumption | 1x hard ceiling | 2x hard ceiling |
|---|---|---:|---:|
| INT8 DPAS dense/expert prefill | 314 TOPS/GPU, every matrix uses INT8 | 23,562 tok/s | 47,124 tok/s |
| FP16/BF16-equivalent matrix path | half that rate | 11,781 tok/s | 23,562 tok/s |

These are unreachable upper bounds because attention, routing, recurrence, HC, memory staging, PLE gather, kernel launch shape, and collective overheads are excluded. A useful engineering budget is therefore efficiency-relative: at 30% sustained INT8-matrix efficiency the ceilings are **7,069 tok/s (1x)** and **14,137 tok/s (2x)** before attention/context terms.

A true **1-sweep prefill** means every weight byte is read once per prompt chunk and no layer is re-read for pipeline bubbles, expert revalidation, MTP warm-up, or KV reconstruction. Its minimum weight traffic is the resident forward weight set amortized over the prompt batch. For a 16K prompt, even reading the full 3.58 GB active weight set once costs only 0.224 MB/token amortized; the design center is matrix throughput and attention, not repeated weight traffic. Any implementation that performs multiple sweeps pays a direct multiplicative penalty: two sweeps halve the prefill ceiling, three sweeps divide it by three.

## 8. MTP and SoloSpec multiplicative decode model

The active MTP draft layer is much cheaper than its resident checkpoint size suggests. Per drafted token it reads approximately:

| MTP active component | bytes/token |
|---|---:|
| top-10 routed experts in the single MTP MoE layer | 24,768,000 |
| QSA projections | 38,240,512 |
| shared expert | 3,705,600 |
| fc_hidden + fc_embedding | 8,212,480 |
| HC/small dense/router | about 23.2 MB |
| **total active MTP draft layer** | **about 98.7 MB** |

Because a target verify step reuses almost all target weights across `K+1` rows, its marginal weight-traffic cost is close to one target token, not `K+1` target tokens. Ignoring small attention/scratch growth:

```text
MTP speedup ~= tau / (1 + K * 98.7/3839.1)
             = tau / (1 + 0.02570 K)
```

where `tau` is mean emitted tokens per target verify (accepted drafts plus bonus). This gives the following lossless-roofline multipliers:

| configuration | denominator | multiplier at tau=1.8 | at tau=2.2 | at tau=2.6 |
|---|---:|---:|---:|---:|
| MTP K=2 | 1.0514 | 1.71x | 2.09x | 2.47x |
| MTP K=3 | 1.0771 | 1.67x | 2.04x | 2.41x |

These are multiplicative only after correctness (`ndiff = 0`) and after the offload/cache term. They are not additive bandwidth. SoloSpec has near-zero draft-model GPU weight traffic because it reuses exact context n-gram memory; in the same model its upper multiplier is approximately `tau`, bounded by host lookup/verification overhead and measured acceptance. It is the only drafting path that can approach a 3x speculation multiplier without paying a second model layer, but its `tau` is workload-dependent and must be measured.

## 9. 2x B70 configurations across 4K-256K

### Raw memory-roofline ordering

| configuration | single-stream decode model | ceiling interpretation |
|---|---|---|
| `--pp 2` current baseline, no MTP | layers split in sequence; one token does not use both stages concurrently | approximately the **1x** memory ceiling minus pipeline overlap; 148-158 tok/s EXL3 depending context/KV |
| `--pp 2 + P2P + MTP` | same pipeline-serial memory ceiling, but P2P removes host relay and MTP multiplies emitted tokens | 1x PP ceiling x MTP multiplier, bounded about 2.0-2.5x |
| `--tp 2` | each layer is sharded and both GPUs work on the same token | approximately the **2x** memory ceiling: 286-317 tok/s EXL3 across the KV/context table |
| `--ep 2 + MTP` | expert shards parallelize, but dense spine/HC/lm_head replication decide the ceiling | between pp2 and tp2; if non-expert weights are replicated, routed-only scaling cannot exceed the dense-spine bottleneck |

Using the EXL3 component split, routed experts are only 740 MB of the 3.81 GB target-forward traffic. Even perfect EP elimination of half the expert time leaves at least 3.07 GB/token of dense/head/HC/state work. A naive replicated-dense EP2 design therefore has a hard single-stream ceiling near `2 x 608 / (2 x 3.07 + 0.74) GB = 176 tok/s` at short context, far below TP2's 317 tok/s. EP2 only becomes competitive if the dense spine/head/HC are also sharded or if batching/expert parallelism is the target rather than single-stream latency.

### Context table, EXL3 INT8 KV hard memory ceilings

| context | pp2 / single-stream upper | pp2+P2P+MTP at tau=2.2,K=2 (no dual-card memory scaling) | tp2 | replicated-dense ep2 upper before MTP |
|---:|---:|---:|---:|---:|
| 4K | 158.37 | 331.2 | 316.74 | about 176 |
| 16K | 157.98 | 330.4 | 315.96 | about 175.7 |
| 32K | 157.47 | 329.3 | 314.93 | about 175.2 |
| 64K | 156.45 | 327.2 | 312.89 | about 174.3 |
| 256K | 150.59 | 314.9 | 301.19 | about 168.4 |

The PP2+MTP column is deliberately not a naive 2x multiplication: it multiplies only the pipeline-serial single-card memory ceiling by the MTP acceptance factor. A pipeline-serial target forward cannot simultaneously enjoy full dual-card memory scaling. The honest ordering for single-stream latency is therefore **`--tp 2` first**, then `--pp 2 + P2P + MTP`, then current `--pp 2`; `--ep 2 + MTP` needs a sharded-dense design before it can beat TP2 at C=1. PP2 remains useful for capacity/heterogeneous memory and for batched wave throughput, not as the fastest C=1 decode fabric.

## 10. The multiplicative 5x-10x stack

The credible stack is multiplicative because each term attacks a different serial fraction:

1. **Offload residency and overlap:** uniform/unoptimized 67.98% hit serialized ceiling **40.74 tok/s** -> 95% hot-working-set hit with perfect BCS/io_uring overlap **up to 158.37 tok/s**. This is **3.89x**; even 90% hit gives **2.04x** serialized and removes the PCIe critical path under overlap.
2. **Speculation:** MTP K=2 at `tau=2.2` gives **2.09x**; SoloSpec at similar effective tau gives up to **2.2x** because it removes draft weight traffic.
3. **Long-context index compression:** at 256K a 7.53x smaller sparse-index scan adds up to **1.13x** end-to-end in the weight-dominated one-pass model, and much more once weight traffic is optimized or cached.
4. **BF16 GDN state boundary:** exact traffic reduction is 108 MB/token, a hard **1.061x** decode ceiling gain when enabled and verified.
5. **TP2 fabric:** for two cards, moving from pipeline-serial PP2 to sharded TP2 is a **2.00x** memory-roofline multiplier before speculation.

Example bounds, not predictions:

* 1x B70: `40.74 -> 158.37` from hot-cache/overlap (**3.89x**), then MTP K=2/tau 2.2 (**2.09x**) gives a **8.13x** hard-roofline product versus the cold serialized baseline. SoloSpec at tau 2.6 would be a **10.1x** product. These are upper-bound products; implementation overhead and measured acceptance decide the real result.
* 2x B70: PP2 baseline near 158 tok/s hard memory ceiling -> TP2 near 317 tok/s (**2x**), then MTP K=2/tau 2.2 (**2.09x**) gives a **4.18x** upper product versus no-MTP PP2. A >5x claim on 2x requires either a higher measured tau/SoloSpec, batching/wave utilization, or removing part of the dense/HC/lm_head memory traffic; it cannot come from MoE offload alone.

The dominant honest conclusion is that **dense spine + HC + lm_head + state are the wall after MoE offload is fixed**. Any 10x plan must combine cache/overlap, speculation, dual-card sharding or batching, and long-context index compression; a MoE-only optimization saturates well below 10x because routed experts are under one fifth of target-forward bytes.

## 11. Explicit limitations

* All throughput numbers above are roofline ceilings at full bandwidth. They exclude launch overhead, synchronization, ECC/DRAM efficiency, cache interference, routing imbalance, host page-cache effects, and kernel occupancy.
* Real routing is not uniform. The uniform cache-hit examples are capacity upper bounds for random routing, while production prompts often have strong hot-expert reuse. The BEFORE baseline must measure `[moe-cache]` hit/miss/Tier-3 counters rather than infer them.
* The AVX-512 CPU-cold row is not testable on the measured host because the CPU has no AVX-512/AMX.
* MTP acceptance `tau` is workload-dependent. No speculative speed figure is valid without real model-card sampling and `ndiff = 0` parity.
* EXL3 embedded n-gram trellis payload and the engine's LM4 row-160 serving table are different artifacts. The runtime traffic model uses the serving table format (`80 B x 16 rows/token`).
