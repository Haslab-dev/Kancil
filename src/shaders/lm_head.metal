#include <metal_stdlib>
using namespace metal;

#ifndef QWEN_MAGIC
#include "config.h"
#endif

// ============================================================================
// Phase 3D: Tied LM Head Argmax / Top-P Sampling on GPU
// Only the final 4-byte token ID is read back by CPU.
// ============================================================================

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Stage 1: 256 threadgroups x 256 threads reduce VOCAB_SIZE (248320) logits
// into 256 (max_val, max_idx) candidates.
kernel void logits_argmax_p1(
    device const half* logits   [[buffer(0)]],
    device float*      part_val [[buffer(1)]],
    device uint*       part_idx [[buffer(2)]],
    constant SampleParams& p    [[buffer(3)]],
    uint               tgpig    [[threadgroup_position_in_grid]],
    uint               tid      [[thread_index_in_threadgroup]],
    uint               sg_id    [[simdgroup_index_in_threadgroup]],
    uint               lane_id  [[thread_index_in_simdgroup]],
    uint               num_tgs  [[threadgroups_per_grid]]
) {
    threadgroup float tg_val[8];
    threadgroup uint  tg_idx[8];

    const uint stride = num_tgs * 256;
    float best_v = -1e30f;
    uint  best_i = 0;

    for (uint i = tgpig * 256 + tid; i < p.vocab_size; i += stride) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Intra-SIMD argmax reduction
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float other_v = simd_shuffle_xor(best_v, offset);
        uint  other_i = simd_shuffle_xor(best_i, offset);
        if (other_v > best_v || (other_v == best_v && other_i < best_i)) {
            best_v = other_v;
            best_i = other_i;
        }
    }
    if (lane_id == 0) {
        tg_val[sg_id] = best_v;
        tg_idx[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fv = tg_val[0];
        uint  fi = tg_idx[0];
        for (uint s = 1; s < 8; ++s) {
            if (tg_val[s] > fv || (tg_val[s] == fv && tg_idx[s] < fi)) {
                fv = tg_val[s];
                fi = tg_idx[s];
            }
        }
        part_val[tgpig] = fv;
        part_idx[tgpig] = fi;
    }
}

// Stage 2: 1 threadgroup of 256 threads computes final argmax (greedy) or
// temperature + top-p nucleus sampling over the 256 candidates, writing 4 bytes.
kernel void logits_argmax_p2(
    device const float*    part_val [[buffer(0)]],
    device const uint*     part_idx [[buffer(1)]],
    device int*            out_tok  [[buffer(2)]],
    constant SampleParams& p        [[buffer(3)]],
    uint                   tid      [[thread_index_in_threadgroup]]
) {
    threadgroup float vals[256];
    threadgroup uint  idxs[256];

    vals[tid] = part_val[tid];
    idxs[tid] = part_idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        if (p.temperature <= 0.0f) {
            float best_v = vals[0];
            uint  best_i = idxs[0];
            for (uint i = 1; i < 256; ++i) {
                if (vals[i] > best_v || (vals[i] == best_v && idxs[i] < best_i)) {
                    best_v = vals[i];
                    best_i = idxs[i];
                }
            }
            *out_tok = int(best_i);
        } else {
            // Sort top 64 by descending logit (insertion/selection top-64) then top-p sample
            float inv_t = 1.0f / p.temperature;
            for (uint i = 0; i < 64; ++i) {
                uint best_j = i;
                for (uint j = i + 1; j < 256; ++j) {
                    if (vals[j] > vals[best_j]) best_j = j;
                }
                if (best_j != i) {
                    float tv = vals[i]; vals[i] = vals[best_j]; vals[best_j] = tv;
                    uint  ti = idxs[i]; idxs[i] = idxs[best_j]; idxs[best_j] = ti;
                }
            }
            float max_v = vals[0];
            float probs[64];
            float sum_p = 0.0f;
            for (uint i = 0; i < 64; ++i) {
                float e = exp((vals[i] - max_v) * inv_t);
                probs[i] = e;
                sum_p += e;
            }
            float inv_s = 1.0f / sum_p;
            float cum = 0.0f;
            uint cutoff = 1;
            for (uint i = 0; i < 64; ++i) {
                probs[i] *= inv_s;
                cum += probs[i];
                cutoff = i + 1;
                if (cum >= p.top_p) break;
            }
            uint r_bits = pcg_hash(p.seed);
            float u = (float(r_bits & 0x00FFFFFFu) / float(0x01000000u)) * cum;
            float acc = 0.0f;
            uint chosen = idxs[0];
            for (uint i = 0; i < cutoff; ++i) {
                acc += probs[i];
                if (u <= acc) {
                    chosen = idxs[i];
                    break;
                }
            }
            *out_tok = int(chosen);
        }
    }
}
