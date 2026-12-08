# Kancil — Bare-Metal Metal Inference Engine for Qwen3.5-4B

Zero-dependency C++ / Objective-C++ and Metal Shading Language (MSL) inference engine tailored specifically to `Qwen/Qwen3.5-4B` (text/coding only; vision encoder and MTP head stripped).

## Architecture Overview

- **Compile-time model specialization** ([`src/config.h`](../src/config.h)):
  - `HIDDEN_DIM = 2560`, `FFN_DIM = 9216`, `NUM_LAYERS = 32`, `VOCAB_SIZE = 248320`, `RMS_NORM_EPS = 1e-6`
  - Hybrid 3:1 schedule (`8` blocks of `3×` Gated DeltaNet + `1×` Gated Attention):
    - **Gated DeltaNet** (24 layers): `16` QK heads, `32` V heads, `head_dim = 128`, `conv1d_kernel = 4`, FP32 recurrent state `S[32, 128, 128]`
    - **Gated Attention** (8 layers: `3, 7, ..., 31`): `16` Q heads, `4` KV heads (GQA), `head_dim = 256`, partial RoPE (`64` dims, `theta = 1e7`), interleaved `q_proj` output gate (`attn_output_gate = true`)
- **Offline Q4 SoA Packer** ([`scripts/pack_weights.py`](../scripts/pack_weights.py)):
  - Stream-reads `models/qwen3.5-4b/*.safetensors` via `mmap`.
  - Drops `model.visual.*` and `mtp.*`.
  - Concatenates shared-input projections (`[in_proj_qkv; in_proj_z]`, `[in_proj_a; in_proj_b]`, `[q_proj; k_proj; v_proj]`, `[gate_proj; up_proj]`).
  - Quantizes linear weights and tied `embed_tokens` to Q4_0 SoA (8 nibbles per `uint32_t` with contiguous `fp16` scale per 32 weights) and keeps RMSNorms, `conv1d`, `in_proj_a/b` (FP16) and `A_log`/`dt_bias` (FP32) unquantized, aligned to 128-byte boundaries.
- **Zero-Allocation Single-Encoder Decode** ([`src/main.mm`](../src/main.mm)):
  - `mmap()`s `models/qwen3.5-4b/model.bin` into a shared `MTLBuffer` via `newBufferWithBytesNoCopy:`, pins memory with `MADV_WILLNEED` + `mlock()` and attaches allocations to an `MTLResidencySet` (macOS 15+ via dynamic Objective-C runtime lookup), pre-allocates all DeltaNet states, 4K FP16 KV cache, and scratch buffers once at startup, encodes all 32 layers + tied LM head + GPU argmax/top-p sampling into one `MTLComputeCommandEncoder` and one `commit()`, and reads back only 4 bytes (`int32_t` token ID).
  - Compiles `.metal` shaders at runtime via `newLibraryWithSource:` (no Xcode `xcrun metal` toolchain required).

## Key Files

| File | Role |
| :--- | :--- |
| [`src/config.h`](../src/config.h) | Shared C++ / MSL model constants and 128B-aligned `model.bin` descriptors |
| [`src/main.mm`](../src/main.mm) | Metal host, zero-copy `mmap` loader, prefill/decode orchestrator, CLI & benchmarks |
| [`src/tokenizer.h`](../src/tokenizer.h), [`src/tokenizer.cpp`](../src/tokenizer.cpp) | Dependency-free C++17 BPE tokenizer (`tokenizer.json`) + Qwen3.5 chat template |
| [`src/shaders/gemv_fused.metal`](../src/shaders/gemv_fused.metal) | `q4_gemv_8t` (active decode GEMV), `half4` `swiglu_act`, `rmsnorm_f16`, `fp16_gemv_64`, `embed_q4_lookup` |
| [`src/shaders/deltanet.metal`](../src/shaders/deltanet.metal) | `fused_gated_deltanet_step` (decode) + `deltanet_conv1d_silu_prefill` / `deltanet_recurrence_prefill` |
| [`src/shaders/attention.metal`](../src/shaders/attention.metal) | `attn_qk_norm_rope_kv_append`, `fused_gated_attention_decode`, split-KV decode (`kv_len >= 128`), prefill kernels |
| [`src/shaders/lm_head.metal`](../src/shaders/lm_head.metal) | 2-stage GPU `logits_argmax_p1` / `logits_argmax_p2` (greedy & top-p) |
| [`src/shaders/gemm_prefill.metal`](../src/shaders/gemm_prefill.metal) | `simdgroup_matrix` tiled `q4_gemm_prefill` and batched prefill helpers |
| [`scripts/pack_weights.py`](../scripts/pack_weights.py) | Streaming safetensors -> `model.bin` packer + round-trip verification |
| [`scripts/verify_reference.py`](../scripts/verify_reference.py) | Pure-NumPy FP16 reference forward pass for logit verification |

## Build & Usage

```bash
# 1. Pack Qwen/Qwen3.5-4B safetensors -> models/qwen3.5-4b/model.bin
/usr/local/bin/python3 scripts/pack_weights.py

# 2. Build engine (Apple Clang + Metal/Foundation frameworks)
make

# 3. Microbenchmark & Decode throughput
./engine --bench-gemv
./engine --bench-decode
./engine --profile-decode

# 4. Run inference
./engine -p "Write a C++ function int add(int a, int b) that returns a + b." -n 128
./engine --raw -p "def" -n 32
```
