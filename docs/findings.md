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

## 3. Items Not Verified in This Environment
- **MacBook Air M3 benchmarks**: M3 hardware was not available.
- **Xcode Instruments (Metal System Trace)**: `xcrun` / Xcode are absent on this CommandLineTools-only system.
- **`llama.cpp` (`Q4_K_M`) comparison**: `llama-cli` is not installed on this machine.
