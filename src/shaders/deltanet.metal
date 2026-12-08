#include <metal_stdlib>
using namespace metal;

#ifndef QWEN_MAGIC
#include "config.h"
#endif

// ============================================================================
// Phase 3A: Gated DeltaNet Single-Token Decode Step
//   1. deltanet_conv1d_silu: depthwise conv1d (kernel=4) on qkv[8192] + SiLU
//   2. deltanet_recurrence_norm: Q/K L2-norm, GVA repeat, decay/beta gating,
//      128x128 delta-rule state update (FP32), and RMSNormGated(out, z)
// ============================================================================

// Fused single-token Gated DeltaNet Step:
// Conv1d state update (kernel=4) + SiLU + Q/K L2-norm + decay/beta +
// 128x128 delta-rule state update + RMSNormGated(out, z) in ONE kernel!
// Dispatch: 16 threadgroups (1 per QK head qk_h = 0..15), 256 threads/TG
// (sub_h=0 handles V-head 2*qk_h and Q conv; sub_h=1 handles V-head 2*qk_h+1 and K conv).
kernel void fused_gated_deltanet_step(
    device const half*    qkvz       [[buffer(0)]], // [12288]
    device const half*    ab         [[buffer(1)]], // [64]
    device half*          conv_state [[buffer(2)]], // [8192, 3]
    device const half*    conv_w     [[buffer(3)]], // [8192, 4]
    device const float*   A_log      [[buffer(4)]], // [32]
    device const float*   dt_bias    [[buffer(5)]], // [32]
    device const half*    norm_w     [[buffer(6)]], // [128]
    device float*         S_all      [[buffer(7)]], // [32, 128, 128]
    device half*          out        [[buffer(8)]], // [4096]
    constant DeltaNetParams& p       [[buffer(9)]],
    uint                  qk_h       [[threadgroup_position_in_grid]],
    uint                  tid        [[thread_index_in_threadgroup]],
    uint                  sg_id      [[simdgroup_index_in_threadgroup]],
    uint                  lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float q_sh[DN_HEAD_DIM];
    threadgroup float k_sh[DN_HEAD_DIM];
    threadgroup float tg_sum[8];
    threadgroup float tg_decay[2];
    threadgroup float tg_beta[2];

    const uint sub_h = tid >> 7;   // 0 or 1
    const uint d     = tid & 127;  // 0..127
    const uint v_h   = qk_h * 2 + sub_h;

    // 1. Causal Conv1d + SiLU on Q (sub_h=0), K (sub_h=1), and V[v_h] (both)
    const uint qk_c = (sub_h == 0) ? (qk_h * DN_HEAD_DIM + d) : (DN_KEY_DIM + qk_h * DN_HEAD_DIM + d);
    float qk_silu;
    {
        const uint sb = qk_c * DN_CONV_STATE_LEN;
        float s0 = float(conv_state[sb + 0]);
        float s1 = float(conv_state[sb + 1]);
        float s2 = float(conv_state[sb + 2]);
        float x  = float(qkvz[qk_c]);
        device const half* w = conv_w + qk_c * DN_CONV_KERNEL;
        float acc = float(w[0]) * s0 + float(w[1]) * s1 + float(w[2]) * s2 + float(w[3]) * x;
        conv_state[sb + 0] = half(s1);
        conv_state[sb + 1] = half(s2);
        conv_state[sb + 2] = half(x);
        qk_silu = acc / (1.0f + exp(-acc));
    }

    const uint v_c = DN_KEY_DIM * 2 + v_h * DN_HEAD_DIM + d;
    float v_val;
    {
        const uint sb = v_c * DN_CONV_STATE_LEN;
        float s0 = float(conv_state[sb + 0]);
        float s1 = float(conv_state[sb + 1]);
        float s2 = float(conv_state[sb + 2]);
        float x  = float(qkvz[v_c]);
        device const half* w = conv_w + v_c * DN_CONV_KERNEL;
        float acc = float(w[0]) * s0 + float(w[1]) * s1 + float(w[2]) * s2 + float(w[3]) * x;
        conv_state[sb + 0] = half(s1);
        conv_state[sb + 1] = half(s2);
        conv_state[sb + 2] = half(x);
        v_val = acc / (1.0f + exp(-acc));
    }

    // 2. L2-norm Q (sub_h=0, sg 0..3) & K (sub_h=1, sg 4..7) in parallel
    float qk_sq = simd_sum(qk_silu * qk_silu);
    if (lane_id == 0) tg_sum[sg_id] = qk_sq;
    if (d == 0) {
        float a_val = float(ab[v_h]);
        float b_val = float(ab[DN_NUM_V_HEADS + v_h]);
        float sp_in = a_val + dt_bias[v_h];
        float softplus = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        tg_decay[sub_h] = exp(-exp(A_log[v_h]) * softplus);
        tg_beta[sub_h]  = 1.0f / (1.0f + exp(-b_val));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sub_h == 0) {
        float tot_q = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
        q_sh[d] = qk_silu * rsqrt(tot_q + p.eps) * 0.08838834764831844f;
    } else {
        float tot_k = tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7];
        k_sh[d] = qk_silu * rsqrt(tot_k + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = tg_decay[sub_h];
    const float beta  = tg_beta[sub_h];
    device float* S_h = S_all + v_h * (DN_HEAD_DIM * DN_HEAD_DIM);

    float kv_mem = 0.0f;
    for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
        float s0 = S_h[(k + 0) * DN_HEAD_DIM + d] * decay;
        float s1 = S_h[(k + 1) * DN_HEAD_DIM + d] * decay;
        float s2 = S_h[(k + 2) * DN_HEAD_DIM + d] * decay;
        float s3 = S_h[(k + 3) * DN_HEAD_DIM + d] * decay;
        kv_mem += s0 * k_sh[k + 0] + s1 * k_sh[k + 1] + s2 * k_sh[k + 2] + s3 * k_sh[k + 3];
    }

    float delta = (v_val - kv_mem) * beta;

    float out_v = 0.0f;
    for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
        float s0 = S_h[(k + 0) * DN_HEAD_DIM + d] * decay + k_sh[k + 0] * delta;
        float s1 = S_h[(k + 1) * DN_HEAD_DIM + d] * decay + k_sh[k + 1] * delta;
        float s2 = S_h[(k + 2) * DN_HEAD_DIM + d] * decay + k_sh[k + 2] * delta;
        float s3 = S_h[(k + 3) * DN_HEAD_DIM + d] * decay + k_sh[k + 3] * delta;
        S_h[(k + 0) * DN_HEAD_DIM + d] = s0;
        S_h[(k + 1) * DN_HEAD_DIM + d] = s1;
        S_h[(k + 2) * DN_HEAD_DIM + d] = s2;
        S_h[(k + 3) * DN_HEAD_DIM + d] = s3;
        out_v += s0 * q_sh[k + 0] + s1 * q_sh[k + 1] + s2 * q_sh[k + 2] + s3 * q_sh[k + 3];
    }

    float osq = simd_sum(out_v * out_v);
    if (lane_id == 0) tg_sum[sg_id] = osq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = sub_h * 4;
    float tot_o = tg_sum[sg_base + 0] + tg_sum[sg_base + 1] + tg_sum[sg_base + 2] + tg_sum[sg_base + 3];
    float inv_rms = rsqrt(tot_o / float(DN_HEAD_DIM) + p.eps);
    float z_val = float(qkvz[DN_QKV_DIM + v_h * DN_HEAD_DIM + d]);
    float silu_z = z_val / (1.0f + exp(-z_val));
    out[v_h * DN_HEAD_DIM + d] = half((out_v * inv_rms * float(norm_w[d])) * silu_z);
}

kernel void deltanet_conv1d_silu(
    device half*        qkvz       [[buffer(0)]], // [12288], first 8192 updated in-place
    device half*        conv_state [[buffer(1)]], // [8192, 3] for this layer
    device const half*  conv_w     [[buffer(2)]], // [8192, 4]
    uint                gid        [[thread_position_in_grid]]
) {
    if (gid >= DN_QKV_DIM) return;
    const uint sb = gid * DN_CONV_STATE_LEN;
    float s0 = float(conv_state[sb + 0]);
    float s1 = float(conv_state[sb + 1]);
    float s2 = float(conv_state[sb + 2]);
    float x  = float(qkvz[gid]);

    device const half* w = conv_w + gid * DN_CONV_KERNEL;
    float acc = float(w[0]) * s0 + float(w[1]) * s1 + float(w[2]) * s2 + float(w[3]) * x;

    conv_state[sb + 0] = half(s1);
    conv_state[sb + 1] = half(s2);
    conv_state[sb + 2] = half(x);

    float silu = acc / (1.0f + exp(-acc));
    qkvz[gid] = half(silu);
}

// 32 threadgroups (1 per V-head h = 0..31), 128 threads/TG (1 thread per dim d = 0..127)
kernel void deltanet_recurrence_norm(
    device const half*    qkvz    [[buffer(0)]], // [12288]
    device const half*    ab      [[buffer(1)]], // [64] (a[0..31], b[32..63])
    device const float*   A_log   [[buffer(2)]], // [32]
    device const float*   dt_bias [[buffer(3)]], // [32]
    device const half*    norm_w  [[buffer(4)]], // [128]
    device float*         S_all   [[buffer(5)]], // [32, 128, 128] for this layer
    device half*          out     [[buffer(6)]], // [4096]
    constant DeltaNetParams& p    [[buffer(7)]],
    uint                  h       [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]],
    uint                  sg_id   [[simdgroup_index_in_threadgroup]],
    uint                  lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float q_sh[DN_HEAD_DIM];
    threadgroup float k_sh[DN_HEAD_DIM];
    threadgroup float tg_sum[4];
    threadgroup float tg_decay;
    threadgroup float tg_beta;

    const uint qk_h = h >> 1; // 16 QK heads -> 32 V heads (repeat_interleave 2)
    const float q_raw = float(qkvz[qk_h * DN_HEAD_DIM + tid]);
    const float k_raw = float(qkvz[DN_KEY_DIM + qk_h * DN_HEAD_DIM + tid]);
    const float v_val = float(qkvz[DN_KEY_DIM * 2 + h * DN_HEAD_DIM + tid]);
    const float z_val = float(qkvz[DN_QKV_DIM + h * DN_HEAD_DIM + tid]);

    // L2 normalize Q and K (in fp32, eps=1e-6), and scale Q by 1/sqrt(128)
    float q_sq = simd_sum(q_raw * q_raw);
    float k_sq = simd_sum(k_raw * k_raw);
    if (lane_id == 0) tg_sum[sg_id] = q_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
    if (lane_id == 0) tg_sum[sg_id] = k_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_k = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];

    float inv_nq = rsqrt(tot_q + p.eps) * 0.08838834764831844f; // 1 / sqrt(128)
    float inv_nk = rsqrt(tot_k + p.eps);
    q_sh[tid] = q_raw * inv_nq;
    k_sh[tid] = k_raw * inv_nk;

    if (tid == 0) {
        float a_val = float(ab[h]);
        float b_val = float(ab[DN_NUM_V_HEADS + h]);
        float sp_in = a_val + dt_bias[h];
        float softplus = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        float g = -exp(A_log[h]) * softplus;
        tg_decay = exp(g);
        tg_beta  = 1.0f / (1.0f + exp(-b_val));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = tg_decay;
    const float beta  = tg_beta;

    device float* S_h = S_all + h * (DN_HEAD_DIM * DN_HEAD_DIM);

    // Column `tid` of S_h[k, tid] is independent across threads tid=0..127 and coalesced!
    float kv_mem = 0.0f;
    for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
        float s0 = S_h[(k + 0) * DN_HEAD_DIM + tid] * decay;
        float s1 = S_h[(k + 1) * DN_HEAD_DIM + tid] * decay;
        float s2 = S_h[(k + 2) * DN_HEAD_DIM + tid] * decay;
        float s3 = S_h[(k + 3) * DN_HEAD_DIM + tid] * decay;
        kv_mem += s0 * k_sh[k + 0] + s1 * k_sh[k + 1] + s2 * k_sh[k + 2] + s3 * k_sh[k + 3];
    }

    float delta = (v_val - kv_mem) * beta;

    float out_v = 0.0f;
    for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
        float s0 = S_h[(k + 0) * DN_HEAD_DIM + tid] * decay + k_sh[k + 0] * delta;
        float s1 = S_h[(k + 1) * DN_HEAD_DIM + tid] * decay + k_sh[k + 1] * delta;
        float s2 = S_h[(k + 2) * DN_HEAD_DIM + tid] * decay + k_sh[k + 2] * delta;
        float s3 = S_h[(k + 3) * DN_HEAD_DIM + tid] * decay + k_sh[k + 3] * delta;
        S_h[(k + 0) * DN_HEAD_DIM + tid] = s0;
        S_h[(k + 1) * DN_HEAD_DIM + tid] = s1;
        S_h[(k + 2) * DN_HEAD_DIM + tid] = s2;
        S_h[(k + 3) * DN_HEAD_DIM + tid] = s3;
        out_v += s0 * q_sh[k + 0] + s1 * q_sh[k + 1] + s2 * q_sh[k + 2] + s3 * q_sh[k + 3];
    }

    // Qwen3_5RMSNormGated(out_v, z_val): standard weight (NOT 1 + weight) * silu(z)
    float osq = simd_sum(out_v * out_v);
    if (lane_id == 0) tg_sum[sg_id] = osq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_o = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
    float inv_rms = rsqrt(tot_o / float(DN_HEAD_DIM) + p.eps);
    float silu_z = z_val / (1.0f + exp(-z_val));
    float res = (out_v * inv_rms * float(norm_w[tid])) * silu_z;
    out[h * DN_HEAD_DIM + tid] = half(res);
}

// ============================================================================
// Batched Prefill DeltaNet Kernels (for prompt seq_len > 1)
// ============================================================================

// Depthwise conv1d + SiLU across seq_len tokens for all 8192 channels
kernel void deltanet_conv1d_silu_prefill(
    device half*       qkvz_all   [[buffer(0)]], // [seq_len, 12288]
    device half*       conv_state [[buffer(1)]], // [8192, 3]
    device const half* conv_w     [[buffer(2)]], // [8192, 4]
    constant uint&     seq_len    [[buffer(3)]],
    uint               c          [[thread_position_in_grid]]
) {
    if (c >= DN_QKV_DIM) return;
    const uint sb = c * DN_CONV_STATE_LEN;
    float s0 = float(conv_state[sb + 0]);
    float s1 = float(conv_state[sb + 1]);
    float s2 = float(conv_state[sb + 2]);

    device const half* w = conv_w + c * DN_CONV_KERNEL;
    const float w0 = float(w[0]);
    const float w1 = float(w[1]);
    const float w2 = float(w[2]);
    const float w3 = float(w[3]);

    for (uint t = 0; t < seq_len; ++t) {
        uint off = t * DN_QKVZ_DIM + c;
        float x = float(qkvz_all[off]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1; s1 = s2; s2 = x;
        qkvz_all[off] = half(acc / (1.0f + exp(-acc)));
    }
    conv_state[sb + 0] = half(s0);
    conv_state[sb + 1] = half(s1);
    conv_state[sb + 2] = half(s2);
}

// Batched DeltaNet prefill scan:
// 32 threadgroups (1 per V-head h = 0..31), 128 threads/TG (1 thread per v-column)
kernel void deltanet_recurrence_prefill(
    device const half*  qkvz_all [[buffer(0)]], // [seq_len, 12288]
    device const half*  ab_all   [[buffer(1)]], // [seq_len, 64]
    device const float* A_log    [[buffer(2)]], // [32]
    device const float* dt_bias  [[buffer(3)]], // [32]
    device const half*  norm_w   [[buffer(4)]], // [128]
    device float*       S_all    [[buffer(5)]], // [32, 128, 128]
    device half*        out_all  [[buffer(6)]], // [seq_len, 4096]
    constant uint&      seq_len  [[buffer(7)]],
    constant float&     eps      [[buffer(8)]],
    uint                h        [[threadgroup_position_in_grid]],
    uint                tid      [[thread_index_in_threadgroup]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float q_sh[DN_HEAD_DIM];
    threadgroup float k_sh[DN_HEAD_DIM];
    threadgroup float tg_sum[4];
    threadgroup float tg_decay;
    threadgroup float tg_beta;

    const uint qk_h = h >> 1;
    const float nw_v = float(norm_w[tid]);
    device float* S_h = S_all + h * (DN_HEAD_DIM * DN_HEAD_DIM);

    for (uint t = 0; t < seq_len; ++t) {
        device const half* qkvz = qkvz_all + t * DN_QKVZ_DIM;
        device const half* ab   = ab_all + t * (DN_NUM_V_HEADS * 2);

        const float q_raw = float(qkvz[qk_h * DN_HEAD_DIM + tid]);
        const float k_raw = float(qkvz[DN_KEY_DIM + qk_h * DN_HEAD_DIM + tid]);
        const float v_val = float(qkvz[DN_KEY_DIM * 2 + h * DN_HEAD_DIM + tid]);
        const float z_val = float(qkvz[DN_QKV_DIM + h * DN_HEAD_DIM + tid]);

        float q_sq = simd_sum(q_raw * q_raw);
        float k_sq = simd_sum(k_raw * k_raw);
        if (lane_id == 0) tg_sum[sg_id] = q_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
        if (lane_id == 0) tg_sum[sg_id] = k_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_k = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];

        q_sh[tid] = q_raw * rsqrt(tot_q + eps) * 0.08838834764831844f;
        k_sh[tid] = k_raw * rsqrt(tot_k + eps);

        if (tid == 0) {
            float a_val = float(ab[h]);
            float b_val = float(ab[DN_NUM_V_HEADS + h]);
            float sp_in = a_val + dt_bias[h];
            float softplus = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
            tg_decay = exp(-exp(A_log[h]) * softplus);
            tg_beta  = 1.0f / (1.0f + exp(-b_val));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float decay = tg_decay;
        const float beta  = tg_beta;

        float kv_mem = 0.0f;
        for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
            float s0 = S_h[(k + 0) * DN_HEAD_DIM + tid] * decay;
            float s1 = S_h[(k + 1) * DN_HEAD_DIM + tid] * decay;
            float s2 = S_h[(k + 2) * DN_HEAD_DIM + tid] * decay;
            float s3 = S_h[(k + 3) * DN_HEAD_DIM + tid] * decay;
            kv_mem += s0 * k_sh[k + 0] + s1 * k_sh[k + 1] + s2 * k_sh[k + 2] + s3 * k_sh[k + 3];
        }

        float delta = (v_val - kv_mem) * beta;

        float out_v = 0.0f;
        for (uint k = 0; k < DN_HEAD_DIM; k += 4) {
            float s0 = S_h[(k + 0) * DN_HEAD_DIM + tid] * decay + k_sh[k + 0] * delta;
            float s1 = S_h[(k + 1) * DN_HEAD_DIM + tid] * decay + k_sh[k + 1] * delta;
            float s2 = S_h[(k + 2) * DN_HEAD_DIM + tid] * decay + k_sh[k + 2] * delta;
            float s3 = S_h[(k + 3) * DN_HEAD_DIM + tid] * decay + k_sh[k + 3] * delta;
            S_h[(k + 0) * DN_HEAD_DIM + tid] = s0;
            S_h[(k + 1) * DN_HEAD_DIM + tid] = s1;
            S_h[(k + 2) * DN_HEAD_DIM + tid] = s2;
            S_h[(k + 3) * DN_HEAD_DIM + tid] = s3;
            out_v += s0 * q_sh[k + 0] + s1 * q_sh[k + 1] + s2 * q_sh[k + 2] + s3 * q_sh[k + 3];
        }

        float osq = simd_sum(out_v * out_v);
        if (lane_id == 0) tg_sum[sg_id] = osq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_o = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
        float inv_rms = rsqrt(tot_o / float(DN_HEAD_DIM) + eps);
        float silu_z = z_val / (1.0f + exp(-z_val));
        out_all[t * DN_VAL_DIM + h * DN_HEAD_DIM + tid] = half((out_v * inv_rms * nw_v) * silu_z);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
