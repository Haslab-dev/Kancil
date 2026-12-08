#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef QWEN_MAGIC
#include "config.h"
#endif

// ============================================================================
// Phase 4: Batched Prefill Kernels (seq_len > 1)
// - Tiled simdgroup_matrix Q4 GEMM (BM=16, BN=32, BK=32)
// - Batched RMSNorm (with optional fused residual add)
// - Batched SwiGLU, FP16 GEMM (for in_proj_ab), Q4 embedding lookup
// ============================================================================

// Batched Q4 Embedding Lookup: grid = (HIDDEN_DIM/8 = 320, seq_len, 1)
kernel void embed_q4_lookup_prefill(
    device const uint*  W_q    [[buffer(0)]],
    device const half*  W_s    [[buffer(1)]],
    device half*        out    [[buffer(2)]], // [seq_len, HIDDEN_DIM]
    device const int*   tokens [[buffer(3)]], // [seq_len]
    uint2               gid    [[thread_position_in_grid]]
) {
    const uint w_idx = gid.x;
    const uint tok   = gid.y;
    const uint words_per_row = HIDDEN_DIM >> 3;
    if (w_idx >= words_per_row) return;

    uint tid_tok = uint(tokens[tok]);
    uint q = W_q[tid_tok * words_per_row + w_idx];
    float s = float(W_s[tid_tok * (HIDDEN_DIM >> 5) + (w_idx >> 2)]);
    uint base = tok * HIDDEN_DIM + (w_idx << 3);
    for (uint b = 0; b < 8; ++b) {
        int nibble = int((q >> (4 * b)) & 0xFu) - 8;
        out[base + b] = half(float(nibble) * s);
    }
}

// Batched Zero-Centered RMSNorm (with optional residual add):
// Dispatch: grid = (seq_len, 1, 1), threads = (256, 1, 1)
kernel void rmsnorm_f16_prefill(
    device half4*        hidden  [[buffer(0)]], // [seq_len, K]
    device const half4*  res_in  [[buffer(1)]], // [seq_len, K]
    device const half4*  norm_w  [[buffer(2)]], // [K]
    device half4*        out     [[buffer(3)]], // [seq_len, K]
    constant GemvParams& p       [[buffer(4)]], // K=dim, eps, add_residual
    uint                 tok     [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    const uint k4 = p.K >> 2;
    const uint off = tok * k4;

    float ssq = 0.0f;
    if (p.add_residual) {
        for (uint i = tid; i < k4; i += 256) {
            float4 v = float4(hidden[off + i]) + float4(res_in[off + i]);
            hidden[off + i] = half4(v);
            ssq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < k4; i += 256) {
            float4 v = float4(hidden[off + i]);
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane_id == 0) tg_sum[sg_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    for (uint s = 0; s < 8; ++s) tot += tg_sum[s];
    float inv_rms = rsqrt(tot / float(p.K) + p.eps);

    for (uint i = tid; i < k4; i += 256) {
        float4 v = float4(hidden[off + i]) * inv_rms * (1.0f + float4(norm_w[i]));
        out[off + i] = half4(v);
    }
}

// Batched SwiGLU: gate_up is [seq_len, 2 * FFN_DIM], out is [seq_len, FFN_DIM]
// Dispatch: grid = (FFN_DIM, seq_len, 1)
kernel void swiglu_act_prefill(
    device const half* gate_up [[buffer(0)]],
    device half*       out     [[buffer(1)]],
    uint2              gid     [[thread_position_in_grid]]
) {
    uint f = gid.x;
    uint tok = gid.y;
    if (f >= FFN_DIM) return;
    uint in_base = tok * (2 * FFN_DIM);
    float g = float(gate_up[in_base + f]);
    float u = float(gate_up[in_base + FFN_DIM + f]);
    out[tok * FFN_DIM + f] = half((g / (1.0f + exp(-g))) * u);
}

// Tiled simdgroup_matrix Q4 GEMM:
//   C[B, M] = A[B, K] @ W_q4[M, K]^T
//   Tile: BM = 16 (tokens), BN = 32 (output rows), BK = 32 (1 exact Q4 scale group)
//   Threadgroup: 128 threads (4 SIMD groups), arranged as 2x2 grid of 8x16 output tiles per SG?
//   Wait: 16x32 = 2x4 tiles of 8x8 -> 4 SIMD groups arranged 2 (in M/tok) x 2 (in N/row):
//     sg_m = sg_id >> 1 (0..1, 8 tokens each)
//     sg_n = sg_id & 1  (0..1, 16 rows = two 8x8 tiles each)
//   Dispatch: grid = ((M + 31)/32, (B + 15)/16, 1), threads = (128, 1, 1)
kernel void q4_gemm_prefill(
    device const uint*  W_q [[buffer(0)]], // [M, K/8]
    device const half*  W_s [[buffer(1)]], // [M, K/32]
    device const half*  A   [[buffer(2)]], // [B, K]
    device half*        C   [[buffer(3)]], // [B, M]
    constant uint&      B   [[buffer(4)]], // seq_len
    constant uint&      M   [[buffer(5)]],
    constant uint&      K   [[buffer(6)]],
    uint2               tgpig   [[threadgroup_position_in_grid]],
    uint                tid     [[thread_index_in_threadgroup]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half A_sh[16 * 32]; // 1 KB
    threadgroup half B_sh[32 * 32]; // 2 KB (stored as [K=32][N=32] for fast non-transposed load!)
    threadgroup float C_sh[16 * 32]; // 2 KB

    const uint n0 = tgpig.x * 32;
    const uint m0 = tgpig.y * 16;

    const uint sg_m = sg_id >> 1; // 0..1 (8 rows of A)
    const uint sg_n = sg_id & 1;  // 0..1 (16 cols of B = 2 tiles of 8)

    simdgroup_float8x8 acc0(0.0f);
    simdgroup_float8x8 acc1(0.0f);

    const uint groups = K >> 5;
    const uint u_per_row = K >> 3;

    for (uint g = 0; g < groups; ++g) {
        const uint k_base = g << 5;

        // 1. Load A_sh[16][32] = 512 halves with 128 threads (4 halves/thread)
        for (uint idx = tid; idx < 512; idx += 128) {
            uint r = idx >> 5;   // 0..15
            uint c = idx & 31;   // 0..31
            uint tok = m0 + r;
            A_sh[idx] = (tok < B) ? A[tok * K + k_base + c] : 0.0h;
        }

        // 2. Dequantize B_sh[32][32] = 32 rows of W x 32 K-cols with 128 threads:
        //    Each thread handles 1 uint32_t (8 weights) -> 32 rows * 4 words/row = 128 threads!
        {
            uint row_in_tile = tid >> 2; // 0..31
            uint word_in_blk = tid & 3;  // 0..3
            uint row = n0 + row_in_tile;
            if (row < M) {
                uint q = W_q[row * u_per_row + (g << 2) + word_in_blk];
                float s = float(W_s[row * groups + g]);
                uint k_off = word_in_blk << 3;
                for (uint b = 0; b < 8; ++b) {
                    int nib = int((q >> (4 * b)) & 0xFu) - 8;
                    B_sh[(k_off + b) * 32 + row_in_tile] = half(float(nib) * s);
                }
            } else {
                uint k_off = word_in_blk << 3;
                for (uint b = 0; b < 8; ++b) {
                    B_sh[(k_off + b) * 32 + row_in_tile] = 0.0h;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 4 steps of K=8 simdgroup_multiply_accumulate
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma,  A_sh + (sg_m * 8) * 32 + kk, 32);
            simdgroup_load(mb0, B_sh + kk * 32 + (sg_n * 16 + 0), 32);
            simdgroup_load(mb1, B_sh + kk * 32 + (sg_n * 16 + 8), 32);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, C_sh + (sg_m * 8) * 32 + (sg_n * 16 + 0), 32);
    simdgroup_store(acc1, C_sh + (sg_m * 8) * 32 + (sg_n * 16 + 8), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512; idx += 128) {
        uint r = idx >> 5;
        uint c = idx & 31;
        uint tok = m0 + r;
        uint row = n0 + c;
        if (tok < B && row < M) {
            C[tok * M + row] = half(C_sh[idx]);
        }
    }
}

// Batched FP16 GEMM for small in_proj_ab [64, 2560]: C[B, M] = A[B, K] @ W[M, K]^T
// Dispatch: grid = (M, B, 1), threads = (32, 1, 1)
kernel void fp16_gemm_prefill(
    device const half4* W [[buffer(0)]],
    device const half4* A [[buffer(1)]],
    device half*        C [[buffer(2)]],
    constant uint&      B [[buffer(3)]],
    constant uint&      M [[buffer(4)]],
    constant uint&      K [[buffer(5)]],
    uint2               tgpig   [[threadgroup_position_in_grid]],
    uint                lane_id [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig.x;
    const uint tok = tgpig.y;
    if (row >= M || tok >= B) return;
    const uint k4 = K >> 2;
    device const half4* Wr = W + row * k4;
    device const half4* Ar = A + tok * k4;
    float acc = 0.0f;
    for (uint i = lane_id; i < k4; i += 32) {
        acc += dot(float4(Wr[i]), float4(Ar[i]));
    }
    acc = simd_sum(acc);
    if (lane_id == 0) C[tok * M + row] = half(acc);
}
