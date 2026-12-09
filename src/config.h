#pragma once

#ifndef __METAL_VERSION__
#include <cstdint>
#include <cstddef>
#endif

// ============================================================================
// Qwen/Qwen3.5-4B Compile-Time Architecture Constants
// Shared between Host C++/Objective-C++ and Metal Shading Language (.metal)
// ============================================================================

#define QWEN_MAGIC          0x35335751u  // "QW35"
#define QWEN_FORMAT_VERSION 1u

#define HIDDEN_DIM          2560
#define FFN_DIM             9216
#define NUM_LAYERS          32
#define VOCAB_SIZE          248320
#define RMS_NORM_EPS        1e-6f

// Hybrid block schedule: 8 blocks of [3x Gated DeltaNet, 1x Gated Attention]
#define FULL_ATTN_INTERVAL  4
#define LAYER_IS_FULL_ATTN(idx) (((idx) % FULL_ATTN_INTERVAL) == (FULL_ATTN_INTERVAL - 1))

// Gated DeltaNet (24 layers)
#define DN_NUM_K_HEADS      16
#define DN_NUM_V_HEADS      32
#define DN_HEAD_DIM         128
#define DN_GQA_FACTOR       2            // DN_NUM_V_HEADS / DN_NUM_K_HEADS
#define DN_KEY_DIM          2048         // 16 * 128
#define DN_VAL_DIM          4096         // 32 * 128
#define DN_QKV_DIM          8192         // 2048 + 2048 + 4096
#define DN_QKVZ_DIM         12288        // 8192 + 4096
#define DN_CONV_KERNEL      4
#define DN_CONV_STATE_LEN   3            // DN_CONV_KERNEL - 1
#define DN_NUM_LAYERS       24

// Gated Full Attention (8 layers: 3, 7, 11, 15, 19, 23, 27, 31)
#define ATTN_NUM_Q_HEADS    16
#define ATTN_NUM_KV_HEADS   4
#define ATTN_GQA_FACTOR     4            // 16 / 4
#define ATTN_HEAD_DIM       256
#define ATTN_ROPE_DIM       64           // partial_rotary_factor = 0.25 * 256
#define ATTN_ROPE_HALF      32
#define ATTN_ROPE_THETA     10000000.0f
#define ATTN_Q_DIM          4096         // 16 * 256
#define ATTN_QGATE_DIM      8192         // 16 * 256 * 2 (interleaved Q, Gate per head)
#define ATTN_KV_DIM         1024         // 4 * 256
#define ATTN_QKV_DIM        10240        // 8192 + 1024 + 1024
#define ATTN_NUM_LAYERS     8

// Quantization & Memory Alignment
#define Q4_GROUP_SIZE       32
#define Q4_WEIGHTS_PER_U32  8
#define ALIGN_BYTES         128
#define MAX_CTX_LEN         16384

// Sampling defaults
#define DEFAULT_MAX_TOKENS  512

#ifndef __METAL_VERSION__

// Binary model.bin structures (all offsets in bytes from file start, 128-byte aligned)
struct Q4TensorDesc {
    uint64_t q_offset;   // Offset to packed uint32_t nibbles [rows, cols/8]
    uint64_t s_offset;   // Offset to fp16 group scales [rows, cols/32]
    uint32_t rows;
    uint32_t cols;
};

struct RawTensorDesc {
    uint64_t offset;     // Offset to fp16 or fp32 data
    uint32_t count;      // Number of elements
    uint32_t elem_bytes; // 2 for fp16, 4 for fp32
};

struct LayerWeightDescs {
    uint32_t is_full_attn; // 0 = DeltaNet, 1 = Full Attention
    uint32_t attn_idx;     // 0..23 for DeltaNet, 0..7 for Full Attention

    RawTensorDesc input_layernorm;          // [2560] fp16 (zero-centered: 1 + w)
    RawTensorDesc post_attention_layernorm; // [2560] fp16 (zero-centered: 1 + w)

    // FFN (all layers)
    Q4TensorDesc  mlp_gate_up;              // [2*9216, 2560] Q4
    Q4TensorDesc  mlp_down;                 // [2560, 9216] Q4

    // DeltaNet (valid when is_full_attn == 0)
    Q4TensorDesc  dn_in_proj_qkvz;          // [12288, 2560] Q4 (q:2048, k:2048, v:4096, z:4096)
    Q4TensorDesc  dn_out_proj;              // [2560, 4096] Q4
    RawTensorDesc dn_in_proj_ab;            // [64, 2560] fp16 (a:32, b:32)
    RawTensorDesc dn_conv1d;                // [8192, 4] fp16
    RawTensorDesc dn_A_log;                 // [32] fp32
    RawTensorDesc dn_dt_bias;               // [32] fp32
    RawTensorDesc dn_norm;                  // [128] fp16 (standard gated norm: w)

    // Full Attention (valid when is_full_attn == 1)
    Q4TensorDesc  attn_qkv;                 // [10240, 2560] Q4 (q_gate:8192, k:1024, v:1024)
    Q4TensorDesc  attn_o_proj;              // [2560, 4096] Q4
    RawTensorDesc attn_q_norm;              // [256] fp16 (zero-centered: 1 + w)
    RawTensorDesc attn_k_norm;              // [256] fp16 (zero-centered: 1 + w)
};

struct ModelHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint64_t total_file_bytes;
    Q4TensorDesc  embed_tokens; // [248320, 2560] Q4 (tied with lm_head)
    RawTensorDesc final_norm;   // [2560] fp16 (zero-centered: 1 + w)
    LayerWeightDescs layers[NUM_LAYERS];
};

static_assert(sizeof(Q4TensorDesc) == 24, "Q4TensorDesc size check");
static_assert(sizeof(RawTensorDesc) == 16, "RawTensorDesc size check");

#endif // !__METAL_VERSION__

// Shared uniform / parameter structs passed via setBytes to Metal kernels
struct GemvParams {
    uint32_t M;
    uint32_t K;
    float    eps;
    uint32_t add_residual;
};

struct DeltaNetParams {
    uint32_t layer_idx;
    uint32_t dn_idx;
    float    eps;
};

struct AttnParams {
    uint32_t layer_idx;
    uint32_t attn_idx;
    uint32_t pos;       // current token position (0-indexed)
    uint32_t kv_len;    // pos + 1
    uint32_t max_ctx;
    float    scale;     // 1.0f / sqrt(256.0f) = 0.0625f
    float    eps;
    float    rope_theta;
};

struct PrefillAttnParams {
    uint32_t seq_len;
    uint32_t start_pos;
    uint32_t attn_idx;
    uint32_t max_ctx;
    float    scale;
    float    eps;
    float    rope_theta;
};

struct SampleParams {
    uint32_t vocab_size;
    float    temperature;
    float    top_p;
    uint32_t seed;
};
