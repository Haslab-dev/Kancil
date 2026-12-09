# Engineering Summary & Empirical Findings (Apple M1, 8 GB)

All measurements below were observed on an **Apple M1 MacBook Air (8 GB Unified Memory, `recommendedMaxWorkingSetSize` = 5.33 GiB)** running macOS Command Line Tools (`Apple clang 14.0.3`, no Xcode/`xcrun metal` installed).

## 1. Model Verification & Architecture Subtlety (`modeling_qwen3_5.py`)

Inspecting Hugging Face's `modeling_qwen3_5.py` and `models/qwen3.5-4b/config.json` revealed three critical architectural details:
1. **Two distinct RMSNorm formulas**:
   - `Qwen3_5RMSNorm` (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, final `norm`) is zero-centered: `(x * inv_rms) * (1.0 + weight)`.
   - `Qwen3_5RMSNormGated` (`linear_attn.norm`, shape `[128]`) uses `weight` directly (no `1.0 +`): `(x * inv_rms * weight) * silu(gate)`.
2. **Interleaved per-head `q_proj` gate**:
   - With `attn_output_gate = true`, `q_proj` (`[8192, 2560]`) is laid out as `16` heads of `512` elements (`[q(256), gate(256)]` per head), **not** all 4096 Q elements followed by all 4096 gate elements.
3. **GPT-4/Qwen pre-tokenizer behavior**:
   - `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` groups leading punctuation such as `(` with the following word (`"(a"` as a single chunk), while `\p{N}` splits digits one character at a time.

### Packing & Memory Footprint
- [`scripts/pack_weights.py`](../scripts/pack_weights.py) built `models/qwen3.5-4b/model.bin` in **69.7 s** (`2,372,782,464` bytes / **2.373 GB** / **2.210 GiB**).
- Round-trip Q4_0 dequantization cosine similarity:
  - `embed_tokens[:256]`: `0.996148` (`max_abs_err = 0.00891`)
  - `layer0.dn_out_proj`: `0.995966` (`max_abs_err = 0.02515`)
  - `layer3.attn_o_proj`: `0.995937` (`max_abs_err = 0.02441`)
  - `layer31.mlp_down`: `0.995748` (`max_abs_err = 0.02222`)
- Total runtime Metal allocation (4K context): **2.39 GiB** (`2446.31 MiB` `currentAllocatedSize`), comprising `2.21 GiB` weights + `49.1 MiB` DeltaNet states + `128 MiB` FP16 KV cache + `5.7 MiB` scratch.

### Numerical Accuracy (vs. NumPy FP16 Reference)
- `q4_gemv_8t` `[9216, 2560]` vs. FP64 CPU reference: `max_diff = 0.000108`.
- `q4_gemm_prefill` `[6, 64, 2560]` vs. FP64 CPU reference: `max_diff = 0.000160`.
- Prompt `"def add(a, b):"` (6 tokens): exact **top-1 through top-4 greedy token ID agreement** (`198, 317, 460, 695`) with [`scripts/verify_reference.py`](../scripts/verify_reference.py).
- Prompt `"def"` (1 token): full 248,320-logit cosine similarity (Q4 Metal vs. FP16 NumPy reference) = **0.980425**.
- End-to-end streaming generation verified on single-token (`"def"` -> `is_prime(n)`), chat-formatted C++ (`int add(int a, int b)`), and a 292-token multi-chunk prefill + split-KV attention prompt (`prefill = 34.2 tok/s`, coherent `SpscRing` C++17 completion).

---

## 2. Metal Kernel & Memory Findings on Apple M1

### Finding A: Large Threadgroup Arrays Crush M1 Occupancy
- Allocating `threadgroup half x_sh[9216]` (`18 KB`) in the initial `fused_rmsnorm_q4_gemv` dropped `[9216, 2560]` throughput to **6.88 GB/s** (`4.58 GB/s` at `eps=0`). Even a `5 KB` `x_sh[2560]` dropped throughput to **24.69–30.64 GB/s**.
- Reading `x` directly from `constant half4*` (cached in L1/constant cache) with zero `x_sh` array restored high occupancy.

### Finding B: Write-Only `y` vs. Read-Modify-Write Hazard Stalls (`2.34×` Delta)
- Having `y[row] = p.add_res ? half(float(y[row]) + acc) : half(acc)` in `q4_gemv_8t` forced Metal to treat `y` as read-write, dropping `[9216, 2560]` throughput from **53.41 GB/s (`248.89 ms`)** down to **22.82 GB/s (`582.50 ms`)** even when `add_res == 0`.
- Solution: keep every GEMV output buffer strictly **write-only** (`res_tmp_buf`) and fuse residual addition into the subsequent `rmsnorm_f16` kernel (all 64 `rmsnorm_f16` calls combined add only `~2.6 ms`).

### Finding C: MLX Zero-Shift Unpacking + 2× Unrolled `uint4` + Shape Dispatch
- Using `0x000F / 0x00F0 / 0x0F00 / 0xF000` masks with pre-scaled `float4(1, 1/16, 1/256, 1/4096)` and `sum(u*x) - 8*sum(x)` with 2× unrolled `uint4` loads (`64` threads/TG, `8` rows/TG) raised `[9216, 2560]` Q4 GEMV from `~20 GB/s` to **54.95 GB/s** (`80.8%` of 68 GB/s) in microbenchmarks and **55.8 GB/s** on `lm_head` (`[248320, 2560]`, `6.41 ms`).
- For `M = 2560` outputs (`mlp_down` `[2560, 9216]` and `out_proj` `[2560, 4096]`), `8` threads/row (`320` TGs) under-occupied the GPU (`12.71–12.90 GB/s`). Dispatching `q4_gemv_32t` (`[2560, 9216]` -> **53.10 GB/s**) and `q4_gemv_16t` (`[2560, 4096]` -> **32.05 GB/s**) resolved the occupancy cliff.
- Fusing gate/up GEMV + SwiGLU (`fused_swiglu_q4_gemv`, `sg_id 0` = gate, `sg_id 1` = up) achieved **48.09 GB/s** vs. `17.26 GB/s` for `q4_gemv_8t` on `[18432, 2560]`.
- Evaluating all 129 `model.bin` Q4 GEMVs in one Metal encoder peaked at **39.17 ms (60.33 GB/s)**.

### Finding D: `maxTotalThreadsPerThreadgroup` Limit on Register-Heavy Prefill Kernels
- `deltanet_recurrence_prefill` initially held `float s_reg[32]` per thread (`512` threads/TG), which exceeded Apple M1's compiled `maxTotalThreadsPerThreadgroup = 448` and caused Metal to silently drop all 24 DeltaNet prefill dispatches. Switching to `128` threads/TG (`DN_HEAD_DIM`) resolved prefill accuracy immediately.

### Finding E: Serial Encoder vs. Concurrent + `memoryBarrierWithScope`
- On Apple M1, `MTLDispatchTypeConcurrent` with explicit `memoryBarrierWithScope:MTLBarrierScopeBuffers` ran slower than a standard serial `MTLComputeCommandEncoder` both in synthetic `uint4` streaming (`44.97 GB/s` vs. `63.13 GB/s`) and full 32-layer decode (`76.08 ms` vs. `67.98 ms` best GPU time).

### Finding F: 8 GB Unified Memory Paging (`mmap` vs. `mlock`) & Host Contention
- On this 8 GB M1 host (~5.5 GB already active/compressed before launch, plus `StorageManagementService` running >100% CPU), pure `MAP_SHARED` `mmap` of `2.37 GB` triggered `+118,821` 16-KB `Pageins` (~`1.95 GB`) over 32 tokens (`5.24 tok/s`, spikes up to `704.53 ms`).
- Adding `mlock(mmap_ptr, file_size)` (`ulimit -l` unlimited; `mlock(2262 MB) = 0`) eliminated `majflt` (`0`) and cut 10-token prefill from `2169.35 ms` down to `295–349 ms`.
- Under sustained thermal and host memory contention at the end of the session, final post-edit runs measured:
  - `--bench-gemv`: **19.13 GB/s** (`694.93 ms`, vs. `53.35–54.95 GB/s` when unthrottled)
  - `--bench-decode` (64 tokens): **avg 7.46 tok/s** (`p50 = 110.47 ms / 9.05 tok/s`, `best = 75.73 ms / 13.20 tok/s / 31.33 GB/s`), below the `>= 24 tok/s` M1 target.

## 3. Phase 5: Decode Profiling, Optimization & Head-to-Head Benchmarks

### 3.1 Isolated Per-Kernel Breakdown (`--profile-decode`)
Fixing `--profile-decode` to time the active fused kernels exposed the true decode bottleneck (`107.74 ms` baseline total, `minflt = 11`, `majflt = 0`):
- **FFN Gate/Up (`ffn_gu`, 32×)**: **55.84 ms** (`849 MB -> 15.2 GB/s`, **51.8% of total latency**) because `fused_swiglu_q4_gemv` had `sg 0` and `sg 1` reading `11.8 MB` apart per threadgroup.
- **FFN Down (`ffn_dn`, 32×, `q4_gemv_32t`)**: `12.22 ms` (`425 MB -> 34.8 GB/s`).
- **DeltaNet Out (`dn_out`, 24×, `q4_gemv_16t`)**: `10.44 ms` (`142 MB -> 13.6 GB/s`).
- **Gated DeltaNet step (`dn_rec`, 24×)**: only **2.13 ms** total across all 24 layers (FP32 state preserved for numerical safety).
- **Attention (`attn_qk + attn_dec`, 8×)**: **0.13 ms** combined.
- **LM Head + Argmax (`248320 × 2560`)**: `6.46 ms` (`358 MB -> 55.4 GB/s`) + **0.21 ms** (`logits_argmax_p1 + p2` = `0.08–0.10 ms` post-tuning, making logit fusion unnecessary).

### 3.2 Optimizations Applied
1. **Replaced `fused_swiglu_q4_gemv` with contiguous `[18432, 2560]` `q4_gemv_8t` + vectorized `half4` `swiglu_act`** ([`src/main.mm`](../src/main.mm), [`src/shaders/gemv_fused.metal`](../src/shaders/gemv_fused.metal)):
   - Isolated 849 MB microbenchmark measured `[18432, 2560]` `q4_gemv_8t` at **14.00 ms (`60.7 GB/s`)** vs. `23.74 ms` for split `2 × [9216, 2560]`.
   - Cut `--profile-decode` `ffn_gu` from `55.84 ms` down to **14.60 ms (`58.2 GB/s`)**, bringing unthrottled single-token `--profile-decode` total from `107.74 ms` down to **58.22 ms** (`lm_head` at `5.72 ms / 62.5 GB/s`, `ffn_dn` at `9.26 ms / 45.9 GB/s`).
2. **Unified `encode_q4_gemv` on `q4_gemv_8t` across all shapes**:
   - Real `model.bin` / multi-slot benchmarks showed `q4_gemv_8t` beat `16t` and `32t` across all decode projections (`dn_qkvz [12288, 2560]`: `7.14 ms / 59.5 GB/s`; `dn_out [2560, 4096]`: `2.51 ms / 56.3 GB/s`; `ffn_dn [2560, 9216]`: `8.59 ms / 49.5 GB/s`).
3. **Eliminated GPU Page-Table / Residency Stalls via `MTLResidencySet`**:
   - Even with `mlock(mmap_ptr, file_size) == 0`, unpinned `newBufferWithBytesNoCopy:` suffered cold-start stalls (`warmup[0] = 170.08 ms`, `warmup[4] = 186.18 ms`) and mid-decode tail spikes (`p50 = 94.18 ms`, `p90 = 163.85 ms`, max `308.8 ms`).
   - Attaching `weights_buf` and all pre-allocated state/scratch buffers to a macOS 15+ `MTLResidencySet` (`requestResidency` + `addResidencySet:` via dynamic Objective-C runtime dispatch) eliminated cold-start stalls (`warmup[0] = 57.63 ms`) and tightened steady-state variance (`p50 = 66.86 ms` vs `best = 63.01 ms`, `6.1%` spread in clean run).

### 3.3 Post-Optimization Results & Head-to-Head vs. `llama.cpp` (Apple M1, 8 GB)

All comparisons ran sequentially on the same Apple M1 MacBook Air (`8 GB` Unified Memory, macOS `27.2.1`):

| Metric | Kancil (Baseline) | Kancil (Phase 5 Final) | `llama.cpp` 1.1.1 (`ggml` 1.2.0 Metal, `Qwen3.5-4B-Q4_K_M.gguf`) |
| :--- | :--- | :--- | :--- |
| **Model Footprint / GPU Alloc** | `2.373 GB` / `2.39 GiB` | `2.373 GB` / **`2.39 GiB`** | `2.81 GiB` (weights only) |
| **Chat CLI (`int add`, `-n 128`, 23 gen toks)** | `9.78 tok/s` (`52.5 tok/s` pp31) | **`13.77 tok/s`** (`86.4 tok/s` pp31) | — |
| **Raw CLI (`-n 128`, `-c 4096`, `--temp 0`)** | — | **`14.67 tok/s`** (`128 tok in 8.72 s`) | `8.47 tok/s` (`118.06 ms/tok`, `127 runs`; pp18 `52.72 tok/s`) |
| **Microbenchmark (`--bench-decode` vs `llama-bench`)** | `7.46–8.82 tok/s` (`p50 = 94–110 ms`) | **`13.29–14.08 tok/s`** avg (`p50 = 66.86–73.38 ms`, `best = 62.80 ms / 15.92 tok/s`) | `tg64 = 5.33 ± 0.55 tok/s`, `tg128 = 4.79 ± 0.39 tok/s` (`pp32 = 36.03`, `pp256 = 58.46`) |
| **Accuracy (`"def add(a, b):"` Top-1..4)** | `198, 317, 460, 695` | **`198, 317, 460, 695`** (exact match vs. FP16 NumPy) | — |

- **Speedup over `llama.cpp`**: **1.73× faster** on raw `-n 128` CLI (`14.67` vs. `8.47 tok/s`) and **2.5×–2.8× faster** on sustained decode microbenchmarks (`13.29–14.08` vs. `4.79–5.33 tok/s`) while using **~430 MiB less memory** (`2.39 GiB` total GPU allocation vs. `2.81 GiB` GGUF weights alone).
- **`sglang` status on this host**: Standard `pip install sglang` fails dependency resolution on macOS arm64 (pulls CUDA `flashinfer_python` / `flashinfer_cubin` and `apache-tvm-ffi` source builds fail); SGLang's official Apple Silicon MLX backend (`SGLANG_USE_MLX=1` + `sgl-kernel` AOT Metal kernels) requires full Xcode (`/Applications/Xcode.app` + `xcrun -sdk macosx metal`), which is unavailable on this Command Line Tools-only (`/Library/Developer/CommandLineTools`) machine.

## 4. Remaining Gaps & Items Not Verified in This Environment
- **Target `>= 24 tok/s` on M1**: Achieved `13.29–15.92 tok/s` sustained end-to-end (`58.22 ms` / `17.2 tok/s` isolated `--profile-decode` sum), beating `llama.cpp` cleanly while remaining short of the idealized `24 tok/s` (`41.6 ms/tok`) goal due to live 8 GB desktop contention (`StorageManagementService`, compressed memory) and fanless M1 thermal throttling limiting realized multi-pass DRAM bandwidth to `~32–42 GB/s` (vs. `60–62.5 GB/s` peak on single dispatches).
- **Apple M3 benchmarks**: Verified on Apple M3 (8 GB); see Section 5 below.
- **Xcode Instruments (Metal System Trace)**: `xcrun` / Xcode are absent on this CommandLineTools-only system.

---

## 5. Apple M3 (8 GB) Empirical Benchmarks

Measured on **Apple M3 (8 GB Unified Memory, macOS `26.3`, `Apple clang version 17.0.0`)** with zero code changes (`models/model.bin` packed in **47.3 s** to `2,372,782,464` bytes / **2.373 GB** / **2.210 GiB**, total GPU allocation **2.39 GiB** / `2446.39 MiB`).

| Benchmark / Run | Apple M1 (8 GB, Phase 5) | Apple M3 (8 GB) |
| :--- | :--- | :--- |
| **`--bench-gemv` (`[9216, 2560]` × 1000)** | `54.95 GB/s` | **`83.25 GB/s` wall / `83.53 GB/s` GPU** (`159.70 ms` / `159.16 ms`, `max_diff = 0.000108`) |
| **Chat CLI (`int add`, `-n 128`, 31 pp / 23 gen)** | `86.4 tok/s` pp31 \| `13.77 tok/s` decode | **`144.1 tok/s` pp31 (`215.1 ms`) \| `32.15 tok/s` decode (`0.72 s`)** |
| **`--bench-decode` (64 toks)** | `13.29–14.08 tok/s` avg (`p50 = 66.86–73.38 ms`, `best = 62.80 ms / 15.92 tok/s`) | **`32.50 tok/s` avg (`77.11 GB/s`)** \| `p50 = 29.50 ms` (**`33.90 tok/s`**) \| `p90 = 32.86 ms` \| `best = 27.90 ms` (**`35.85 tok/s`**, `85.06 GB/s`) |
| **`--bench-decode` Prefill (10 toks)** | — | **`63.4 tok/s`** (`157.83 ms`) |
| **`--profile-decode` (1 tok isolated GPU sum)** | `58.22 ms` (`17.2 tok/s`) | **`32.28 ms` (`~31.0 tok/s`)**, `minflt=12`, `majflt=0` |

### M3 `--profile-decode` Per-Kernel Breakdown (`32.28 ms` total)
- `ffn_gu (32x)`: `9.84 ms` (`849 MB -> 86.3 GB/s`)
- `ffn_dn (32x)`: `5.05 ms` (`425 MB -> 84.0 GB/s`)
- `dn_qkvz (24x)`: `4.91 ms` (`425 MB -> 86.4 GB/s`)
- `lm_head (1x)`: `4.28 ms` (`358 MB -> 83.6 GB/s`)
- `rmsnorm (64x)`: `2.62 ms`
- `dn_out (24x)`: `2.34 ms` (`142 MB -> 60.6 GB/s`)
- `attn_qkv (8x)`: `1.38 ms` (`118 MB -> 85.5 GB/s`)
- `dn_rec (24x)`: `0.93 ms`
- `attn_o (8x)`: `0.62 ms` (`47 MB -> 76.1 GB/s`)
- `dn_ab (24x)`: `0.23 ms`
- `attn_qk (8x)` + `attn_dec (8x)` + `argmax (1x)`: `0.03 ms` each (`0.09 ms` combined)

### M3 Post-Autotune & `rmsnorm_f16` Optimization
- **Startup multi-layer GEMV autotune** ([`src/main.mm`](../src/main.mm)): Automatically selected `16t` for `2560×4096` and `2560×9216` on M3 (preserving `8t` safety on M1 without hardcoding), lifting `dn_out` to `2.25 ms` (`62.9 GB/s`), `attn_o` to `0.58 ms` (`81.5 GB/s`), and `ffn_dn` to `4.94 ms` (`86.0 GB/s`).
- **`rmsnorm_f16` register caching** ([`src/shaders/gemv_fused.metal`](../src/shaders/gemv_fused.metal)): Cached up to 3 `float4` vectors per thread in `v_reg[3]` (`k4 <= 768`), eliminating the second global read of `hidden` (`0.31 ms` across 64 dispatches).
- **Result**: Chat CLI `decode = 32.72 tok/s` (`prefill = 167.3 tok/s`), `--bench-decode` `avg = 32.34 tok/s` (`p90 = 32.55 ms`, `best = 27.89 ms / 35.86 tok/s / 85.09 GB/s`) — right at the M3 Q4_0 memory-bandwidth ceiling (~36 tok/s). Breaking past ~36 tok/s requires **MTP (`mtp.*`) speculative decoding** or smaller bit-width quantization.
