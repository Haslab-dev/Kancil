#include <metal_stdlib>
using namespace metal;

#ifndef QWEN_MAGIC
#include "config.h"
#endif

// MLX-style zero-shift 4-bit nibble unpack + dot product with 8 half inputs.
inline float dot_u32_q4(uint q, half4 hx0, half4 hx1, thread float& xsum) {
    float4 x0 = float4(hx0);
    float4 x1 = float4(hx1);
    xsum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    uint lo = q & 0xFFFFu;
    uint hi = q >> 16;
    float4 w0 = float4(lo & 0x000Fu, lo & 0x00F0u, lo & 0x0F00u, lo & 0xF000u);
    float4 w1 = float4(hi & 0x000Fu, hi & 0x00F0u, hi & 0x0F00u, hi & 0xF000u);
    const float4 sc = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    return dot(w0, x0 * sc) + dot(w1, x1 * sc);
}

// ============================================================================
// Standalone / Residual-Fused Zero-Centered Qwen3_5RMSNorm:
//   If add_residual != 0: hidden[i] += res_in[i]
//   out[i] = (hidden[i] / sqrt(mean(hidden^2) + eps)) * (1.0 + norm_w[i])
// Dispatched as 1 threadgroup of 256 threads (~2 us).
// ============================================================================
kernel void rmsnorm_f16(
    device half4*        hidden   [[buffer(0)]],
    device const half4*  res_in   [[buffer(1)]],
    device const half4*  norm_w   [[buffer(2)]],
    device half4*        out      [[buffer(3)]],
    constant GemvParams& p        [[buffer(4)]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 sg_id    [[simdgroup_index_in_threadgroup]],
    uint                 lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    const uint k4 = p.K >> 2;

    float ssq = 0.0f;
    if (k4 <= 768) {
        float4 v_reg[3];
        if (p.add_residual) {
            for (uint iter = 0, i = tid; i < k4; ++iter, i += 256) {
                float4 v = float4(hidden[i]) + float4(res_in[i]);
                hidden[i] = half4(v);
                v_reg[iter] = v;
                ssq += dot(v, v);
            }
        } else {
            for (uint iter = 0, i = tid; i < k4; ++iter, i += 256) {
                float4 v = float4(hidden[i]);
                v_reg[iter] = v;
                ssq += dot(v, v);
            }
        }

        ssq = simd_sum(ssq);
        if (lane_id == 0) tg_sum[sg_id] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint s = 0; s < 8; ++s) total_sq += tg_sum[s];
        float inv_rms = rsqrt(total_sq / float(p.K) + p.eps);

        for (uint iter = 0, i = tid; i < k4; ++iter, i += 256) {
            out[i] = half4(v_reg[iter] * inv_rms * (1.0f + float4(norm_w[i])));
        }
    } else {
        if (p.add_residual) {
            for (uint i = tid; i < k4; i += 256) {
                float4 v = float4(hidden[i]) + float4(res_in[i]);
                hidden[i] = half4(v);
                ssq += dot(v, v);
            }
        } else {
            for (uint i = tid; i < k4; i += 256) {
                float4 v = float4(hidden[i]);
                ssq += dot(v, v);
            }
        }

        ssq = simd_sum(ssq);
        if (lane_id == 0) tg_sum[sg_id] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint s = 0; s < 8; ++s) total_sq += tg_sum[s];
        float inv_rms = rsqrt(total_sq / float(p.K) + p.eps);

        for (uint i = tid; i < k4; i += 256) {
            float4 v = float4(hidden[i]) * inv_rms * (1.0f + float4(norm_w[i]));
            out[i] = half4(v);
        }
    }
}

// ============================================================================
// High-bandwidth Write-Only Q4 SoA GEMV kernels:
//   Keep y purely write-only (no read-modify-write!) so Metal disables write-hazard
//   stalls and achieves >= 80% DRAM bandwidth. Residual add is fused into the
//   subsequent rmsnorm_f16 dispatch (or residual_add_f16 for the final layer).
// ============================================================================
kernel void q4_gemv_8t(
    device const uint4*  W_q [[buffer(0)]],
    device const half*   W_s [[buffer(1)]],
    constant     half4*  x   [[buffer(2)]],
    device half*         y   [[buffer(3)]],
    constant uint&       M   [[buffer(4)]],
    constant uint&       K   [[buffer(5)]],
    uint                 tgpig   [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    const uint sub_id   = lane_id >> 3;
    const uint sub_lane = lane_id & 7;
    const uint row = tgpig * 8 + sg_id * 4 + sub_id;
    if (row >= M) return;

    const uint u4_per_row = K >> 5;
    device const uint4* Wq = W_q + row * u4_per_row;
    device const half*  Ws = W_s + row * u4_per_row;

    float acc = 0.0f;
    uint idx = sub_lane;
    for (; idx + 8 < u4_per_row; idx += 16) {
        uint4 qa = Wq[idx];
        uint4 qb = Wq[idx + 8];
        float sa = float(Ws[idx]);
        float sb = float(Ws[idx + 8]);
        {
            uint xb = idx << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
            acc += sa * (d - 8.0f * xs);
        }
        {
            uint xb = (idx + 8) << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qb.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qb.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qb.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qb.w, x[xb + 6], x[xb + 7], xs);
            acc += sb * (d - 8.0f * xs);
        }
    }
    for (; idx < u4_per_row; idx += 8) {
        uint4 qa = Wq[idx];
        float sa = float(Ws[idx]);
        uint xb = idx << 3;
        float xs = 0.0f;
        float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
        acc += sa * (d - 8.0f * xs);
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub_lane == 0) {
        y[row] = half(acc);
    }
}

kernel void q4_gemv_16t(
    device const uint4*  W_q [[buffer(0)]],
    device const half*   W_s [[buffer(1)]],
    constant     half4*  x   [[buffer(2)]],
    device half*         y   [[buffer(3)]],
    constant uint&       M   [[buffer(4)]],
    constant uint&       K   [[buffer(5)]],
    uint                 tgpig   [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    const uint sub_id   = lane_id >> 4;
    const uint sub_lane = lane_id & 15;
    const uint row = tgpig * 4 + sg_id * 2 + sub_id;
    if (row >= M) return;

    const uint u4_per_row = K >> 5;
    device const uint4* Wq = W_q + row * u4_per_row;
    device const half*  Ws = W_s + row * u4_per_row;

    float acc = 0.0f;
    uint idx = sub_lane;
    for (; idx + 16 < u4_per_row; idx += 32) {
        uint4 qa = Wq[idx];
        uint4 qb = Wq[idx + 16];
        float sa = float(Ws[idx]);
        float sb = float(Ws[idx + 16]);
        {
            uint xb = idx << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
            acc += sa * (d - 8.0f * xs);
        }
        {
            uint xb = (idx + 16) << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qb.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qb.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qb.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qb.w, x[xb + 6], x[xb + 7], xs);
            acc += sb * (d - 8.0f * xs);
        }
    }
    for (; idx < u4_per_row; idx += 16) {
        uint4 qa = Wq[idx];
        float sa = float(Ws[idx]);
        uint xb = idx << 3;
        float xs = 0.0f;
        float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
        acc += sa * (d - 8.0f * xs);
    }

    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sub_lane == 0) {
        y[row] = half(acc);
    }
}

kernel void q4_gemv_32t(
    device const uint4*  W_q [[buffer(0)]],
    device const half*   W_s [[buffer(1)]],
    constant     half4*  x   [[buffer(2)]],
    device half*         y   [[buffer(3)]],
    constant uint&       M   [[buffer(4)]],
    constant uint&       K   [[buffer(5)]],
    uint                 tgpig   [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig * 2 + sg_id;
    if (row >= M) return;

    const uint u4_per_row = K >> 5;
    device const uint4* Wq = W_q + row * u4_per_row;
    device const half*  Ws = W_s + row * u4_per_row;

    float acc = 0.0f;
    uint idx = lane_id;
    for (; idx + 32 < u4_per_row; idx += 64) {
        uint4 qa = Wq[idx];
        uint4 qb = Wq[idx + 32];
        float sa = float(Ws[idx]);
        float sb = float(Ws[idx + 32]);
        {
            uint xb = idx << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
            acc += sa * (d - 8.0f * xs);
        }
        {
            uint xb = (idx + 32) << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qb.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qb.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qb.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qb.w, x[xb + 6], x[xb + 7], xs);
            acc += sb * (d - 8.0f * xs);
        }
    }
    for (; idx < u4_per_row; idx += 32) {
        uint4 qa = Wq[idx];
        float sa = float(Ws[idx]);
        uint xb = idx << 3;
        float xs = 0.0f;
        float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
        acc += sa * (d - 8.0f * xs);
    }

    acc = simd_sum(acc);
    if (lane_id == 0) {
        y[row] = half(acc);
    }
}

// Fused SwiGLU + Q4 GEMV over concatenated [gate_proj(FFN_DIM, 2560); up_proj(FFN_DIM, 2560)]:
// sg_id == 0 computes 4 gate rows, sg_id == 1 computes the matching 4 up rows,
// then combines silu(gate) * up -> y[FFN_DIM] directly with zero intermediate write!
kernel void fused_swiglu_q4_gemv(
    device const uint4*  W_q [[buffer(0)]],
    device const half*   W_s [[buffer(1)]],
    constant     half4*  x   [[buffer(2)]],
    device half*         y   [[buffer(3)]],
    constant uint&       M   [[buffer(4)]], // FFN_DIM (9216)
    constant uint&       K   [[buffer(5)]], // HIDDEN_DIM (2560)
    uint                 tgpig   [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float gate_sh[4];

    const uint sub_id   = lane_id >> 3;
    const uint sub_lane = lane_id & 7;
    const uint out_row  = tgpig * 4 + sub_id;
    if (out_row >= M) return;

    const uint mat_row  = (sg_id == 0) ? out_row : (out_row + M);
    const uint u4_per_row = K >> 5;
    device const uint4* Wq = W_q + mat_row * u4_per_row;
    device const half*  Ws = W_s + mat_row * u4_per_row;

    float acc = 0.0f;
    uint idx = sub_lane;
    for (; idx + 8 < u4_per_row; idx += 16) {
        uint4 qa = Wq[idx];
        uint4 qb = Wq[idx + 8];
        float sa = float(Ws[idx]);
        float sb = float(Ws[idx + 8]);
        {
            uint xb = idx << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
            acc += sa * (d - 8.0f * xs);
        }
        {
            uint xb = (idx + 8) << 3;
            float xs = 0.0f;
            float d = dot_u32_q4(qb.x, x[xb + 0], x[xb + 1], xs)
                    + dot_u32_q4(qb.y, x[xb + 2], x[xb + 3], xs)
                    + dot_u32_q4(qb.z, x[xb + 4], x[xb + 5], xs)
                    + dot_u32_q4(qb.w, x[xb + 6], x[xb + 7], xs);
            acc += sb * (d - 8.0f * xs);
        }
    }
    for (; idx < u4_per_row; idx += 8) {
        uint4 qa = Wq[idx];
        float sa = float(Ws[idx]);
        uint xb = idx << 3;
        float xs = 0.0f;
        float d = dot_u32_q4(qa.x, x[xb + 0], x[xb + 1], xs)
                + dot_u32_q4(qa.y, x[xb + 2], x[xb + 3], xs)
                + dot_u32_q4(qa.z, x[xb + 4], x[xb + 5], xs)
                + dot_u32_q4(qa.w, x[xb + 6], x[xb + 7], xs);
        acc += sa * (d - 8.0f * xs);
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (sg_id == 0 && sub_lane == 0) {
        gate_sh[sub_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 1 && sub_lane == 0) {
        float g = gate_sh[sub_id];
        float silu_g = g / (1.0f + exp(-g));
        y[out_row] = half(silu_g * acc);
    }
}

// SwiGLU elementwise activation (vectorized half4): gate_up is [2 * FFN_DIM], writes silu(gate) * up -> out[FFN_DIM]
kernel void swiglu_act(
    device const half4* gate_up [[buffer(0)]],
    device half4*       out     [[buffer(1)]],
    uint                gid     [[thread_position_in_grid]]
) {
    const uint n4 = FFN_DIM >> 2;
    if (gid >= n4) return;
    float4 g = float4(gate_up[gid]);
    float4 u = float4(gate_up[n4 + gid]);
    float4 silu_g = g / (1.0f + exp(-g));
    out[gid] = half4(silu_g * u);
}

// Residual vector add: dst[i] += src[i]
kernel void residual_add_f16(
    device half4*       dst [[buffer(0)]],
    device const half4* src [[buffer(1)]],
    constant uint&      n4  [[buffer(2)]],
    uint                gid [[thread_position_in_grid]]
) {
    if (gid >= n4) return;
    dst[gid] = half4(float4(dst[gid]) + float4(src[gid]));
}

// FP16 GEMV for small matrices like dn_in_proj_ab [64, 2560]
kernel void fp16_gemv_64(
    device const half4*  W   [[buffer(0)]],
    constant     half4*  x   [[buffer(1)]],
    device half*         y   [[buffer(2)]],
    constant uint&       M   [[buffer(3)]],
    constant uint&       K   [[buffer(4)]],
    uint                 tgpig   [[threadgroup_position_in_grid]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig;
    if (row >= M) return;
    const uint k4 = K >> 2;
    device const half4* Wr = W + row * k4;
    float acc = 0.0f;
    for (uint i = lane_id; i < k4; i += 32) {
        acc += dot(float4(Wr[i]), float4(x[i]));
    }
    acc = simd_sum(acc);
    if (lane_id == 0) y[row] = half(acc);
}

// Q4 embedding lookup: dequantize row `token_id` of [VOCAB_SIZE, HIDDEN_DIM] into hidden[HIDDEN_DIM]
kernel void embed_q4_lookup(
    device const uint*  W_q      [[buffer(0)]],
    device const half*  W_s      [[buffer(1)]],
    device half*        out      [[buffer(2)]],
    constant uint&      token_id [[buffer(3)]],
    uint                gid      [[thread_position_in_grid]]
) {
    const uint words_per_row = HIDDEN_DIM >> 3;
    if (gid >= words_per_row) return;
    uint q = W_q[token_id * words_per_row + gid];
    float s = float(W_s[token_id * (HIDDEN_DIM >> 5) + (gid >> 2)]);
    uint base = gid << 3;
    for (uint b = 0; b < 8; ++b) {
        int nibble = int((q >> (4 * b)) & 0xFu) - 8;
        out[base + b] = half(float(nibble) * s);
    }
}
