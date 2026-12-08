# Kancil

Bare-metal Metal inference engine for **Qwen/Qwen3.5-4B** (text/coding) written in C++ / Objective-C++ and Metal Shading Language (MSL) with zero external inference frameworks (`clang++`, `Foundation`, `Metal`).

## Highlights

- **Single-model compile-time specialization** ([`src/config.h`](src/config.h)): Hardcoded Qwen3.5-4B dimensions (`2560` hidden, `9216` FFN, `32` layers = 8× `[3× Gated DeltaNet, 1× Gated Attention]`, `248320` tied vocab).
- **Streaming Q4 SoA packer** ([`scripts/pack_weights.py`](scripts/pack_weights.py)): Packs `models/qwen3.5-4b/*.safetensors` into a 128-byte aligned `model.bin` (**2.373 GB / 2.210 GiB**), stripping vision and MTP weights.
- **Zero-allocation decode**: `mmap()` + `newBufferWithBytesNoCopy:` (`2.39 GiB` total Metal allocation at 4K context), encoding all 32 layers, tied LM head, and GPU argmax/top-p sampling into one `MTLComputeCommandEncoder` and one `commit()` per token.
- **Fused Metal kernels** ([`src/shaders/`](src/shaders/)): MLX-style zero-shift Q4 GEMV (`q4_gemv_8t/16t/32t`), `fused_swiglu_q4_gemv`, `fused_gated_deltanet_step`, split-KV `fused_gated_attention_decode`, `simdgroup_matrix` prefill GEMM, and GPU argmax/top-p sampler.
- **Dependency-free C++17 BPE tokenizer** ([`src/tokenizer.cpp`](src/tokenizer.cpp)): Loads `tokenizer.json` directly with Qwen3.5 chat formatting and UTF-8 streaming output.

## Quick Start

```bash
# 1. Pack downloaded Qwen/Qwen3.5-4B safetensors -> models/qwen3.5-4b/model.bin
/usr/local/bin/python3 scripts/pack_weights.py

# 2. Build engine
make

# 3. Run inference
./engine -p "Write a C++ function int add(int a, int b) that returns a + b." -n 128

# 4. Benchmarks & diagnostics
./engine --bench-gemv
./engine --bench-decode
./engine --profile-decode
```

## Documentation

- [Architecture & Usage Guide](docs/README.md)
- [Apple M1 Empirical Findings & Benchmarks](docs/findings.md)
