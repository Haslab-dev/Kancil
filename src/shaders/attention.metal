#include <metal_stdlib>
using namespace metal;

#ifndef QWEN_MAGIC
#include "config.h"
#endif

// ============================================================================
// Phase 3B: Gated Attention (Full Attention Layers 3, 7, ..., 31)
// - qkv buffer layout per token [10240]:
//     [0..8191]     = q_proj output (16 heads * 512: [q(256), gate(256)] per head)
//     [8192..9215]  = k_proj output (4 kv_heads * 256)
//     [9216..10239] = v_proj output (4 kv_heads * 256)
// - Zero-centered Q/K RMSNorm (1 + weight)
// - Partial RoPE on first 64 dims (theta = 1e7)
// - FP16 KV cache: [8, 4, max_ctx, 256]
// - Online-softmax GQA attention + output * sigmoid(gate)
// ============================================================================

inline float apply_partial_rope_d(
    float val,
    threadgroup const float* rot_sh,
    uint d,
    uint pos,
    float rope_theta
) {
    if (d >= ATTN_ROPE_DIM) return val;
    uint j = d & (ATTN_ROPE_HALF - 1);
    float inv_freq = 1.0f / pow(rope_theta, float(2 * j) / float(ATTN_ROPE_DIM));
    float theta = float(pos) * inv_freq;
    float c = cos(theta);
    float s = sin(theta);
    if (d < ATTN_ROPE_HALF) {
        return val * c - rot_sh[d + ATTN_ROPE_HALF] * s;
    } else {
        return val * c + rot_sh[d - ATTN_ROPE_HALF] * s;
    }
}

// Kernel 1: Q/K RMSNorm + Partial RoPE + KV Cache Append (single token)
// Dispatch: 20 threadgroups (0..15 = Q heads, 16..19 = KV heads), 256 threads/TG
kernel void attn_qk_norm_rope_kv_append(
    device const half*  qkv      [[buffer(0)]], // [10240]
    device const half*  q_norm_w [[buffer(1)]], // [256]
    device const half*  k_norm_w [[buffer(2)]], // [256]
    device half*        q_rot    [[buffer(3)]], // [16 * 256 = 4096]
    device half*        k_cache  [[buffer(4)]], // [8, 4, max_ctx, 256]
    device half*        v_cache  [[buffer(5)]], // [8, 4, max_ctx, 256]
    constant AttnParams& p       [[buffer(6)]],
    uint                tgpig    [[threadgroup_position_in_grid]],
    uint                d        [[thread_index_in_threadgroup]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup float rot_sh[ATTN_ROPE_DIM];

    const bool is_q = (tgpig < ATTN_NUM_Q_HEADS);
    const uint h = is_q ? tgpig : (tgpig - ATTN_NUM_Q_HEADS);

    float raw = is_q
        ? float(qkv[h * (ATTN_HEAD_DIM * 2) + d])
        : float(qkv[ATTN_QGATE_DIM + h * ATTN_HEAD_DIM + d]);

    float ssq = simd_sum(raw * raw);
    if (lane_id == 0) tg_sum[sg_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < 8; ++s) total_sq += tg_sum[s];
    float inv_rms = rsqrt(total_sq / float(ATTN_HEAD_DIM) + p.eps);

    float nw = is_q ? float(q_norm_w[d]) : float(k_norm_w[d]);
    float normed = raw * inv_rms * (1.0f + nw);

    if (d < ATTN_ROPE_DIM) rot_sh[d] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float final_val = apply_partial_rope_d(normed, rot_sh, d, p.pos, p.rope_theta);

    if (is_q) {
        q_rot[h * ATTN_HEAD_DIM + d] = half(final_val);
    } else {
        uint kv_off = ((p.attn_idx * ATTN_NUM_KV_HEADS + h) * p.max_ctx + p.pos) * ATTN_HEAD_DIM + d;
        k_cache[kv_off] = half(final_val);
        v_cache[kv_off] = qkv[ATTN_QGATE_DIM + ATTN_KV_DIM + h * ATTN_HEAD_DIM + d];
    }
}

// Kernel 2A: Single-pass Fused Gated Attention Decode (used when kv_len < 128)
// Dispatch: 16 threadgroups (1 per Q head), 256 threads/TG
kernel void fused_gated_attention_decode(
    device const half*  q_rot    [[buffer(0)]], // [16 * 256]
    device const half*  qkv      [[buffer(1)]], // [10240] (reads gate from q_proj)
    device const half*  k_cache  [[buffer(2)]], // [8, 4, max_ctx, 256]
    device const half*  v_cache  [[buffer(3)]], // [8, 4, max_ctx, 256]
    device half*        attn_out [[buffer(4)]], // [4096]
    constant AttnParams& p       [[buffer(5)]],
    uint                h        [[threadgroup_position_in_grid]],
    uint                d        [[thread_index_in_threadgroup]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];

    const uint kv_h = h / ATTN_GQA_FACTOR;
    const float q_val = float(q_rot[h * ATTN_HEAD_DIM + d]);
    const uint kv_base = (p.attn_idx * ATTN_NUM_KV_HEADS + kv_h) * p.max_ctx * ATTN_HEAD_DIM;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = 0; t < p.kv_len; ++t) {
        uint off = kv_base + t * ATTN_HEAD_DIM + d;
        float k_val = float(k_cache[off]);
        float prod = simd_sum(q_val * k_val);
        if (lane_id == 0) tg_sum[sg_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_qk = 0.0f;
        for (uint s = 0; s < 8; ++s) dot_qk += tg_sum[s];
        float score = dot_qk * p.scale;

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float p_val = exp(score - m_new);
        l = l * alpha + p_val;
        float v_val = float(v_cache[off]);
        acc = acc * alpha + p_val * v_val;
        m = m_new;
    }

    float out_val = acc / l;
    float gate_val = float(qkv[h * (ATTN_HEAD_DIM * 2) + ATTN_HEAD_DIM + d]);
    float sig_gate = 1.0f / (1.0f + exp(-gate_val));
    attn_out[h * ATTN_HEAD_DIM + d] = half(out_val * sig_gate);
}

// Kernel 2B: Split-KV Gated Attention Decode (used when kv_len >= 128 for high GPU occupancy)
// Dispatch: grid = (16, ATTN_KV_SPLITS, 1), threads = (256, 1, 1)
#define ATTN_KV_SPLITS 8

kernel void attn_decode_split(
    device const half*  q_rot    [[buffer(0)]],
    device const half*  k_cache  [[buffer(1)]],
    device const half*  v_cache  [[buffer(2)]],
    device float*       partials [[buffer(3)]], // [16, ATTN_KV_SPLITS, 258] (256 acc + m + l)
    constant AttnParams& p       [[buffer(4)]],
    uint2               tgpig    [[threadgroup_position_in_grid]],
    uint                d        [[thread_index_in_threadgroup]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    const uint h = tgpig.x;
    const uint sp = tgpig.y;
    const uint kv_h = h / ATTN_GQA_FACTOR;
    const uint kv_base = (p.attn_idx * ATTN_NUM_KV_HEADS + kv_h) * p.max_ctx * ATTN_HEAD_DIM;

    const uint chunk = (p.kv_len + ATTN_KV_SPLITS - 1) / ATTN_KV_SPLITS;
    const uint t0 = sp * chunk;
    const uint t1 = min(t0 + chunk, p.kv_len);

    const float q_val = float(q_rot[h * ATTN_HEAD_DIM + d]);
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = t0; t < t1; ++t) {
        uint off = kv_base + t * ATTN_HEAD_DIM + d;
        float prod = simd_sum(q_val * float(k_cache[off]));
        if (lane_id == 0) tg_sum[sg_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_qk = 0.0f;
        for (uint s = 0; s < 8; ++s) dot_qk += tg_sum[s];
        float score = dot_qk * p.scale;

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float p_val = exp(score - m_new);
        l = l * alpha + p_val;
        acc = acc * alpha + p_val * float(v_cache[off]);
        m = m_new;
    }

    device float* dst = partials + (h * ATTN_KV_SPLITS + sp) * (ATTN_HEAD_DIM + 2);
    dst[d] = acc;
    if (d == 0) {
        dst[ATTN_HEAD_DIM]     = m;
        dst[ATTN_HEAD_DIM + 1] = l;
    }
}

kernel void attn_decode_reduce_gate(
    device const float* partials [[buffer(0)]],
    device const half*  qkv      [[buffer(1)]],
    device half*        attn_out [[buffer(2)]],
    uint                h        [[threadgroup_position_in_grid]],
    uint                d        [[thread_index_in_threadgroup]]
) {
    float m_global = -1e30f;
    for (uint sp = 0; sp < ATTN_KV_SPLITS; ++sp) {
        device const float* src = partials + (h * ATTN_KV_SPLITS + sp) * (ATTN_HEAD_DIM + 2);
        if (src[ATTN_HEAD_DIM + 1] > 0.0f) {
            m_global = max(m_global, src[ATTN_HEAD_DIM]);
        }
    }

    float l_global = 0.0f;
    float acc_global = 0.0f;
    for (uint sp = 0; sp < ATTN_KV_SPLITS; ++sp) {
        device const float* src = partials + (h * ATTN_KV_SPLITS + sp) * (ATTN_HEAD_DIM + 2);
        float l_sp = src[ATTN_HEAD_DIM + 1];
        if (l_sp > 0.0f) {
            float w = exp(src[ATTN_HEAD_DIM] - m_global);
            l_global += l_sp * w;
            acc_global += src[d] * w;
        }
    }

    float out_val = acc_global / l_global;
    float gate_val = float(qkv[h * (ATTN_HEAD_DIM * 2) + ATTN_HEAD_DIM + d]);
    float sig_gate = 1.0f / (1.0f + exp(-gate_val));
    attn_out[h * ATTN_HEAD_DIM + d] = half(out_val * sig_gate);
}

// ============================================================================
// Batched Prefill Attention Kernels (for prompt seq_len > 1)
// ============================================================================

// Dispatch: grid = (20, seq_len, 1), threads = (256, 1, 1)
kernel void attn_prefill_qk_norm_rope(
    device const half*       qkv_all  [[buffer(0)]], // [seq_len, 10240]
    device const half*       q_norm_w [[buffer(1)]],
    device const half*       k_norm_w [[buffer(2)]],
    device half*             q_rot_all [[buffer(3)]], // [seq_len, 16 * 256]
    device half*             k_cache  [[buffer(4)]],
    device half*             v_cache  [[buffer(5)]],
    constant PrefillAttnParams& p     [[buffer(6)]],
    uint2                    tgpig    [[threadgroup_position_in_grid]],
    uint                     d        [[thread_index_in_threadgroup]],
    uint                     sg_id    [[simdgroup_index_in_threadgroup]],
    uint                     lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup float rot_sh[ATTN_ROPE_DIM];

    const uint head_idx = tgpig.x;
    const uint tok = tgpig.y;
    const uint pos = p.start_pos + tok;
    const bool is_q = (head_idx < ATTN_NUM_Q_HEADS);
    const uint h = is_q ? head_idx : (head_idx - ATTN_NUM_Q_HEADS);

    device const half* qkv = qkv_all + tok * ATTN_QKV_DIM;
    float raw = is_q
        ? float(qkv[h * (ATTN_HEAD_DIM * 2) + d])
        : float(qkv[ATTN_QGATE_DIM + h * ATTN_HEAD_DIM + d]);

    float ssq = simd_sum(raw * raw);
    if (lane_id == 0) tg_sum[sg_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < 8; ++s) total_sq += tg_sum[s];
    float inv_rms = rsqrt(total_sq / float(ATTN_HEAD_DIM) + p.eps);

    float nw = is_q ? float(q_norm_w[d]) : float(k_norm_w[d]);
    float normed = raw * inv_rms * (1.0f + nw);

    if (d < ATTN_ROPE_DIM) rot_sh[d] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float final_val = apply_partial_rope_d(normed, rot_sh, d, pos, p.rope_theta);

    if (is_q) {
        q_rot_all[tok * ATTN_Q_DIM + h * ATTN_HEAD_DIM + d] = half(final_val);
    } else {
        uint kv_off = ((p.attn_idx * ATTN_NUM_KV_HEADS + h) * p.max_ctx + pos) * ATTN_HEAD_DIM + d;
        k_cache[kv_off] = half(final_val);
        v_cache[kv_off] = qkv[ATTN_QGATE_DIM + ATTN_KV_DIM + h * ATTN_HEAD_DIM + d];
    }
}

// Dispatch: grid = (16, seq_len, 1), threads = (256, 1, 1)
kernel void attn_prefill_causal(
    device const half*       q_rot_all [[buffer(0)]],
    device const half*       qkv_all   [[buffer(1)]],
    device const half*       k_cache   [[buffer(2)]],
    device const half*       v_cache   [[buffer(3)]],
    device half*             out_all   [[buffer(4)]], // [seq_len, 4096]
    constant PrefillAttnParams& p      [[buffer(5)]],
    uint2                    tgpig     [[threadgroup_position_in_grid]],
    uint                     d         [[thread_index_in_threadgroup]],
    uint                     sg_id     [[simdgroup_index_in_threadgroup]],
    uint                     lane_id   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    const uint kv_len = p.start_pos + tok + 1;
    const uint kv_h = h / ATTN_GQA_FACTOR;
    const uint kv_base = (p.attn_idx * ATTN_NUM_KV_HEADS + kv_h) * p.max_ctx * ATTN_HEAD_DIM;

    const float q_val = float(q_rot_all[tok * ATTN_Q_DIM + h * ATTN_HEAD_DIM + d]);
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = 0; t < kv_len; ++t) {
        uint off = kv_base + t * ATTN_HEAD_DIM + d;
        float prod = simd_sum(q_val * float(k_cache[off]));
        if (lane_id == 0) tg_sum[sg_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_qk = 0.0f;
        for (uint s = 0; s < 8; ++s) dot_qk += tg_sum[s];
        float score = dot_qk * p.scale;

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float p_val = exp(score - m_new);
        l = l * alpha + p_val;
        acc = acc * alpha + p_val * float(v_cache[off]);
        m = m_new;
    }

    float out_val = acc / l;
    float gate_val = float(qkv_all[tok * ATTN_QKV_DIM + h * (ATTN_HEAD_DIM * 2) + ATTN_HEAD_DIM + d]);
    float sig_gate = 1.0f / (1.0f + exp(-gate_val));
    out_all[tok * ATTN_Q_DIM + h * ATTN_HEAD_DIM + d] = half(out_val * sig_gate);
}
