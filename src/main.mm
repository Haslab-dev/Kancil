#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "config.h"
#include "server.h"
#include "tokenizer.h"

static constexpr uint32_t PREFILL_CHUNK = 64;
static constexpr uint32_t ATTN_KV_SPLITS = 8;

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        fprintf(stderr, "Failed to open file: %s\n", path.c_str());
        exit(1);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

static id<MTLLibrary> compile_metal_shaders(id<MTLDevice> device, const std::vector<std::string>& shader_paths) {
    std::string combined = read_text_file("src/config.h") + "\n";
    for (const auto& p : shader_paths) {
        combined += "\n// --- " + p + " ---\n";
        combined += read_text_file(p);
    }
    NSString* src = [NSString stringWithUTF8String:combined.c_str()];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal shader compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> device, id<MTLLibrary> lib, const char* name) {
    NSString* fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        fprintf(stderr, "Missing Metal function: %s\n", name);
        exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "PSO error for %s: %s\n", name, [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return pso;
}

// ============================================================================
// Phase 2: Standalone Q4 GEMV Microbenchmark
// ============================================================================
static int run_bench_gemv(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib) {
    const uint32_t M = FFN_DIM;    // 9216
    const uint32_t K = HIDDEN_DIM; // 2560
    const int N_ITERS = 1000;

    printf("=== Q4 SoA GEMV Microbenchmark [%u, %u] x %d dispatches ===\n", M, K, N_ITERS);
    printf("Device: %s\n", [device.name UTF8String]);

    const size_t q_bytes = (size_t)M * (K / 8) * sizeof(uint32_t);
    const size_t s_bytes = (size_t)M * (K / 32) * sizeof(uint16_t);
    const size_t x_bytes = (size_t)K * sizeof(uint16_t);
    const size_t y_bytes = (size_t)M * sizeof(uint16_t);

    id<MTLBuffer> buf_q = [device newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_s = [device newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_x = [device newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_y = [device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    uint32_t* h_q = (uint32_t*)buf_q.contents;
    uint16_t* h_s = (uint16_t*)buf_s.contents;
    __fp16* h_x = (__fp16*)buf_x.contents;
    __fp16* h_y = (__fp16*)buf_y.contents;

    for (size_t i = 0; i < q_bytes / 4; ++i) h_q[i] = (uint32_t)((i * 2654435761u) ^ 0x9A8B7C6Du);
    for (size_t i = 0; i < s_bytes / 2; ++i) {
        float val = 0.01f * ((float)(i % 13) - 6.0f);
        *(__fp16*)(h_s + i) = (__fp16)val;
    }
    for (uint32_t k = 0; k < K; ++k) {
        h_x[k] = (__fp16)(0.05f * sinf((float)k * 0.013f));
    }

    const double bytes_per_dispatch = (double)(q_bytes + s_bytes + x_bytes + y_bytes);
    const double total_gb = (bytes_per_dispatch * N_ITERS) / 1e9;

    id<MTLComputePipelineState> pso = make_pso(device, lib, "q4_gemv_8t");
    MTLSize tpg = MTLSizeMake(64, 1, 1);
    MTLSize grid = MTLSizeMake(M / 8, 1, 1);

    // Warmup
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:buf_s offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&M length:sizeof(M) atIndex:4];
        [enc setBytes:&K length:sizeof(K) atIndex:5];
        for (int i = 0; i < 100; ++i) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    // Timed 1000 dispatches in one encoder
    auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:buf_q offset:0 atIndex:0];
    [enc setBuffer:buf_s offset:0 atIndex:1];
    [enc setBuffer:buf_x offset:0 atIndex:2];
    [enc setBuffer:buf_y offset:0 atIndex:3];
    [enc setBytes:&M length:sizeof(M) atIndex:4];
    [enc setBytes:&K length:sizeof(K) atIndex:5];
    for (int i = 0; i < N_ITERS; ++i) {
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    auto t1 = std::chrono::steady_clock::now();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    double gpu_sec = cb.GPUEndTime - cb.GPUStartTime;
    printf("  q4_gemv_8t: wall=%.2f ms (%.2f GB/s) | gpu=%.2f ms (%.2f GB/s)\n",
           sec * 1000.0, total_gb / sec, gpu_sec * 1000.0, total_gb / gpu_sec);

    // Numerical verification against CPU FP64 reference
    double max_diff = 0.0;
    for (uint32_t r = 0; r < M; r += 317) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k += 8) {
            uint32_t q = h_q[r * (K / 8) + (k / 8)];
            double sc = (double)(float)(*(__fp16*)(h_s + r * (K / 32) + (k / 32)));
            for (int b = 0; b < 8; ++b) {
                int nibble = (int)((q >> (4 * b)) & 0xFu) - 8;
                double xv = (double)(float)h_x[k + b];
                acc += sc * (double)nibble * xv;
            }
        }
        double diff = fabs(acc - (double)(float)h_y[r]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("  Numerical check max_diff = %.6f\n", max_diff);
    return (max_diff < 0.01) ? 0 : 1;
}

// ============================================================================
// Bare-Metal Qwen3.5-4B Metal Inference Engine
// ============================================================================
struct QwenEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed_decode = nil;
    id<MTLComputePipelineState> pso_embed_prefill = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_prefill = nil;
    id<MTLComputePipelineState> pso_gemv_8t = nil;
    id<MTLComputePipelineState> pso_gemv_16t = nil;
    id<MTLComputePipelineState> pso_gemv_32t = nil;
    id<MTLComputePipelineState> pso_gemm_prefill = nil;
    id<MTLComputePipelineState> pso_fp16_gemv_64 = nil;
    id<MTLComputePipelineState> pso_fp16_gemm_prefill = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_fused_swiglu_gemv = nil;
    id<MTLComputePipelineState> pso_swiglu_prefill = nil;

    id<MTLComputePipelineState> pso_dn_fused_decode = nil;
    id<MTLComputePipelineState> pso_dn_conv_decode = nil;
    id<MTLComputePipelineState> pso_dn_rec_decode = nil;
    id<MTLComputePipelineState> pso_dn_conv_prefill = nil;
    id<MTLComputePipelineState> pso_dn_rec_prefill = nil;

    id<MTLComputePipelineState> pso_attn_qk_decode = nil;
    id<MTLComputePipelineState> pso_attn_decode_single = nil;
    id<MTLComputePipelineState> pso_attn_decode_split = nil;
    id<MTLComputePipelineState> pso_attn_decode_reduce = nil;
    id<MTLComputePipelineState> pso_attn_qk_prefill = nil;
    id<MTLComputePipelineState> pso_attn_causal_prefill = nil;

    id<MTLComputePipelineState> pso_logits_p1 = nil;
    id<MTLComputePipelineState> pso_logits_p2 = nil;

    // mmap weights
    int fd = -1;
    void* mmap_ptr = nullptr;
    size_t mmap_len = 0;
    ModelHeader hdr{};
    id<MTLBuffer> weights_buf = nil;

    // Pre-allocated state & scratch buffers (zero-allocation decode loop)
    id<MTLBuffer> dn_conv_state = nil;
    id<MTLBuffer> dn_rec_state = nil;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;

    id<MTLBuffer> hidden_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> proj_buf = nil;
    id<MTLBuffer> ab_buf = nil;
    id<MTLBuffer> attn_in_buf = nil;  // holds q_rot at offset 0 and attn_out at offset 4096*2*PREFILL_CHUNK
    id<MTLBuffer> ffn_act_buf = nil;
    id<MTLBuffer> res_tmp_buf = nil;
    id<MTLBuffer> attn_partials = nil;
    id<MTLBuffer> logits_buf = nil;
    id<MTLBuffer> part_val_buf = nil;
    id<MTLBuffer> part_idx_buf = nil;
    id<MTLBuffer> out_tok_buf = nil;
    id<MTLBuffer> prefill_toks_buf = nil;

    size_t total_gpu_bytes = 0;
    uint32_t cur_pos = 0;
    double last_gpu_ms = 0.0;
    uint32_t gemv_2560_4096_threads = 8;
    uint32_t gemv_2560_9216_threads = 8;
    id residency_set = nil;

    ~QwenEngine() {
        if (residency_set && [queue respondsToSelector:NSSelectorFromString(@"removeResidencySet:")]) {
            ((void(*)(id, SEL, id))objc_msgSend)(queue, NSSelectorFromString(@"removeResidencySet:"), residency_set);
        }
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            munmap(mmap_ptr, mmap_len);
        }
        if (fd >= 0) close(fd);
    }

    bool init(const std::string& model_bin_path, id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> library) {
        device = dev;
        queue = q;
        lib = library;

        // 1. mmap model.bin with zero-copy MTLBuffer
        fd = open(model_bin_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "Cannot open %s\n", model_bin_path.c_str());
            return false;
        }
        struct stat st{};
        fstat(fd, &st);
        size_t file_size = static_cast<size_t>(st.st_size);
        size_t page_sz = static_cast<size_t>(getpagesize());
        mmap_len = (file_size + page_sz - 1) & ~(page_sz - 1);

        mmap_ptr = mmap(nullptr, mmap_len, PROT_READ, MAP_SHARED, fd, 0);
        if (mmap_ptr == MAP_FAILED) {
            perror("mmap");
            return false;
        }
        madvise(mmap_ptr, file_size, MADV_WILLNEED);
        mlock(mmap_ptr, file_size); // Keep model.bin resident if OS allows; safe no-op if ENOMEM

        memcpy(&hdr, mmap_ptr, sizeof(ModelHeader));
        if (hdr.magic != QWEN_MAGIC || hdr.version != QWEN_FORMAT_VERSION ||
            hdr.hidden_dim != HIDDEN_DIM || hdr.ffn_dim != FFN_DIM ||
            hdr.num_layers != NUM_LAYERS || hdr.vocab_size != VOCAB_SIZE ||
            hdr.total_file_bytes != file_size) {
            fprintf(stderr, "Invalid model.bin header or dimension mismatch.\n");
            return false;
        }

        weights_buf = [device newBufferWithBytesNoCopy:mmap_ptr
                                                length:mmap_len
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
        if (!weights_buf) {
            fprintf(stderr, "newBufferWithBytesNoCopy failed!\n");
            return false;
        }

        // 2. Compile pipeline states
        pso_embed_decode       = make_pso(device, lib, "embed_q4_lookup");
        pso_embed_prefill      = make_pso(device, lib, "embed_q4_lookup_prefill");
        pso_rmsnorm            = make_pso(device, lib, "rmsnorm_f16");
        pso_rmsnorm_prefill    = make_pso(device, lib, "rmsnorm_f16_prefill");
        pso_gemv_8t            = make_pso(device, lib, "q4_gemv_8t");
        pso_gemv_16t           = make_pso(device, lib, "q4_gemv_16t");
        pso_gemv_32t           = make_pso(device, lib, "q4_gemv_32t");
        pso_gemm_prefill       = make_pso(device, lib, "q4_gemm_prefill");
        pso_fp16_gemv_64       = make_pso(device, lib, "fp16_gemv_64");
        pso_fp16_gemm_prefill  = make_pso(device, lib, "fp16_gemm_prefill");
        pso_swiglu             = make_pso(device, lib, "swiglu_act");
        pso_fused_swiglu_gemv  = make_pso(device, lib, "fused_swiglu_q4_gemv");
        pso_swiglu_prefill     = make_pso(device, lib, "swiglu_act_prefill");
        pso_dn_fused_decode    = make_pso(device, lib, "fused_gated_deltanet_step");
        pso_dn_conv_decode     = make_pso(device, lib, "deltanet_conv1d_silu");
        pso_dn_rec_decode      = make_pso(device, lib, "deltanet_recurrence_norm");
        pso_dn_conv_prefill    = make_pso(device, lib, "deltanet_conv1d_silu_prefill");
        pso_dn_rec_prefill     = make_pso(device, lib, "deltanet_recurrence_prefill");
        pso_attn_qk_decode     = make_pso(device, lib, "attn_qk_norm_rope_kv_append");
        pso_attn_decode_single = make_pso(device, lib, "fused_gated_attention_decode");
        pso_attn_decode_split  = make_pso(device, lib, "attn_decode_split");
        pso_attn_decode_reduce = make_pso(device, lib, "attn_decode_reduce_gate");
        pso_attn_qk_prefill    = make_pso(device, lib, "attn_prefill_qk_norm_rope");
        pso_attn_causal_prefill= make_pso(device, lib, "attn_prefill_causal");
        pso_logits_p1          = make_pso(device, lib, "logits_argmax_p1");
        pso_logits_p2          = make_pso(device, lib, "logits_argmax_p2");

        // 3. Pre-allocate all persistent state and scratch buffers once
        auto alloc_buf = [&](size_t bytes) -> id<MTLBuffer> {
            total_gpu_bytes += bytes;
            return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };

        total_gpu_bytes = file_size;
        dn_conv_state   = alloc_buf((size_t)DN_NUM_LAYERS * DN_QKV_DIM * DN_CONV_STATE_LEN * sizeof(uint16_t));
        dn_rec_state    = alloc_buf((size_t)DN_NUM_LAYERS * DN_NUM_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * sizeof(float));
        k_cache         = alloc_buf((size_t)ATTN_NUM_LAYERS * ATTN_NUM_KV_HEADS * MAX_CTX_LEN * ATTN_HEAD_DIM * sizeof(uint16_t));
        v_cache         = alloc_buf((size_t)ATTN_NUM_LAYERS * ATTN_NUM_KV_HEADS * MAX_CTX_LEN * ATTN_HEAD_DIM * sizeof(uint16_t));

        hidden_buf      = alloc_buf((size_t)PREFILL_CHUNK * HIDDEN_DIM * sizeof(uint16_t));
        norm_buf        = alloc_buf((size_t)PREFILL_CHUNK * HIDDEN_DIM * sizeof(uint16_t));
        proj_buf        = alloc_buf((size_t)PREFILL_CHUNK * (2 * FFN_DIM) * sizeof(uint16_t));
        ab_buf          = alloc_buf((size_t)PREFILL_CHUNK * (DN_NUM_V_HEADS * 2) * sizeof(uint16_t));
        attn_in_buf     = alloc_buf((size_t)PREFILL_CHUNK * ATTN_Q_DIM * 2 * sizeof(uint16_t));
        ffn_act_buf     = alloc_buf((size_t)PREFILL_CHUNK * FFN_DIM * sizeof(uint16_t));
        res_tmp_buf     = alloc_buf((size_t)PREFILL_CHUNK * HIDDEN_DIM * sizeof(uint16_t));
        attn_partials   = alloc_buf((size_t)ATTN_NUM_Q_HEADS * ATTN_KV_SPLITS * (ATTN_HEAD_DIM + 2) * sizeof(float));
        logits_buf      = alloc_buf((size_t)VOCAB_SIZE * sizeof(uint16_t));
        part_val_buf    = alloc_buf(256 * sizeof(float));
        part_idx_buf    = alloc_buf(256 * sizeof(uint32_t));
        out_tok_buf     = alloc_buf(sizeof(int32_t));
        prefill_toks_buf= alloc_buf((size_t)PREFILL_CHUNK * sizeof(int32_t));

        // Pin weights and scratch buffers in a Metal Residency Set (macOS 15+)
        // to eliminate per-command-buffer residency checks and GPU page-table stalls.
        Class rdesc_cls = NSClassFromString(@"MTLResidencySetDescriptor");
        SEL new_rset_sel = NSSelectorFromString(@"newResidencySetWithDescriptor:error:");
        if (rdesc_cls && [device respondsToSelector:new_rset_sel]) {
            NSError* rerr = nil;
            id rdesc = [rdesc_cls new];
            ((void(*)(id, SEL, NSUInteger))objc_msgSend)(rdesc, NSSelectorFromString(@"setInitialCapacity:"), 24);
            residency_set = ((id(*)(id, SEL, id, NSError**))objc_msgSend)(device, new_rset_sel, rdesc, &rerr);
            if (residency_set) {
                SEL add_sel = NSSelectorFromString(@"addAllocation:");
                id<MTLBuffer> bufs[] = {
                    weights_buf, dn_conv_state, dn_rec_state, k_cache, v_cache,
                    hidden_buf, norm_buf, proj_buf, ab_buf, attn_in_buf, ffn_act_buf,
                    res_tmp_buf, attn_partials, logits_buf, part_val_buf, part_idx_buf,
                    out_tok_buf, prefill_toks_buf
                };
                for (id<MTLBuffer> b : bufs) {
                    if (b) ((void(*)(id, SEL, id))objc_msgSend)(residency_set, add_sel, b);
                }
                ((void(*)(id, SEL))objc_msgSend)(residency_set, NSSelectorFromString(@"commit"));
                ((void(*)(id, SEL))objc_msgSend)(residency_set, NSSelectorFromString(@"requestResidency"));
                ((void(*)(id, SEL, id))objc_msgSend)(queue, NSSelectorFromString(@"addResidencySet:"), residency_set);
            }
        }

        reset_state();
        std::vector<Q4TensorDesc> dn_out_descs, mlp_dn_descs;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            if (!hdr.layers[l].is_full_attn && dn_out_descs.size() < 8) dn_out_descs.push_back(hdr.layers[l].dn_out_proj);
            if (mlp_dn_descs.size() < 8) mlp_dn_descs.push_back(hdr.layers[l].mlp_down);
        }
        gemv_2560_4096_threads = autotune_gemv_shape(dn_out_descs, attn_in_buf, res_tmp_buf);
        gemv_2560_9216_threads = autotune_gemv_shape(mlp_dn_descs, ffn_act_buf, res_tmp_buf);
        return true;
    }

    uint32_t autotune_gemv_shape(const std::vector<Q4TensorDesc>& ws, id<MTLBuffer> x, id<MTLBuffer> y) const {
        if (ws.empty()) return 8;
        const uint32_t M = ws[0].rows;
        const uint32_t K = ws[0].cols;
        const uint32_t candidates[3] = {8, 16, 32};
        id<MTLComputePipelineState> psos[3] = {pso_gemv_8t, pso_gemv_16t, pso_gemv_32t};
        const uint32_t rows_per_tg[3] = {8, 4, 2};
        uint32_t best_t = 8;
        double best_ms = 1e9;

        for (int c = 0; c < 3; ++c) {
            for (int pass = 0; pass < 2; ++pass) {
                size_t count = (pass == 0) ? 1 : ws.size();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[c]];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:y offset:0 atIndex:3];
                [enc setBytes:&M length:sizeof(M) atIndex:4];
                [enc setBytes:&K length:sizeof(K) atIndex:5];
                MTLSize grid = MTLSizeMake((M + rows_per_tg[c] - 1) / rows_per_tg[c], 1, 1);
                MTLSize tg   = MTLSizeMake(64, 1, 1);
                for (size_t r = 0; r < count; ++r) {
                    [enc setBuffer:weights_buf offset:ws[r].q_offset atIndex:0];
                    [enc setBuffer:weights_buf offset:ws[r].s_offset atIndex:1];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (pass == 1) {
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_t = candidates[c];
                    }
                }
            }
        }
        return best_t;
    }

    void reset_state() {
        memset(dn_conv_state.contents, 0, dn_conv_state.length);
        memset(dn_rec_state.contents, 0, dn_rec_state.length);
        cur_pos = 0;
    }

    void encode_q4_gemv(id<MTLComputeCommandEncoder> enc, const Q4TensorDesc& w,
                        id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off) const {
        const uint32_t M = w.rows;
        const uint32_t K = w.cols;
        uint32_t threads_per_row = 8;
        if (M == HIDDEN_DIM && K == DN_VAL_DIM) threads_per_row = gemv_2560_4096_threads;
        else if (M == HIDDEN_DIM && K == FFN_DIM) threads_per_row = gemv_2560_9216_threads;

        id<MTLComputePipelineState> pso = pso_gemv_8t;
        uint32_t rows_per_tg = 8;
        if (threads_per_row == 16) {
            pso = pso_gemv_16t;
            rows_per_tg = 4;
        } else if (threads_per_row == 32) {
            pso = pso_gemv_32t;
            rows_per_tg = 2;
        }

        [enc setComputePipelineState:pso];
        [enc setBuffer:weights_buf offset:w.q_offset atIndex:0];
        [enc setBuffer:weights_buf offset:w.s_offset atIndex:1];
        [enc setBuffer:x offset:x_off atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&M length:sizeof(M) atIndex:4];
        [enc setBytes:&K length:sizeof(K) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((M + rows_per_tg - 1) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // Encode combined [2*FFN_DIM, HIDDEN_DIM] = [18432, 2560] gate+up GEMV via q4_gemv_8t (~60 GB/s),
    // then run elementwise SwiGLU activation into ffn_act_buf.
    void encode_ffn_gate_up(id<MTLComputeCommandEncoder> enc, const Q4TensorDesc& gate_up) const {
        encode_q4_gemv(enc, gate_up, norm_buf, 0, proj_buf, 0);
        [enc setComputePipelineState:pso_swiglu];
        [enc setBuffer:proj_buf offset:0 atIndex:0];
        [enc setBuffer:ffn_act_buf offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((FFN_DIM / 4) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_q4_gemm(id<MTLComputeCommandEncoder> enc, const Q4TensorDesc& w,
                        id<MTLBuffer> A, id<MTLBuffer> C, uint32_t B) {
        const uint32_t M = w.rows;
        const uint32_t K = w.cols;
        [enc setComputePipelineState:pso_gemm_prefill];
        [enc setBuffer:weights_buf offset:w.q_offset atIndex:0];
        [enc setBuffer:weights_buf offset:w.s_offset atIndex:1];
        [enc setBuffer:A offset:0 atIndex:2];
        [enc setBuffer:C offset:0 atIndex:3];
        [enc setBytes:&B length:sizeof(B) atIndex:4];
        [enc setBytes:&M length:sizeof(M) atIndex:5];
        [enc setBytes:&K length:sizeof(K) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (B + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Single-token decode: all 32 layers + LM head + sampling in ONE encoder + ONE commit!
    int32_t decode_step(int32_t token_id, float temperature, float top_p, uint32_t seed) {
        const uint32_t pos = cur_pos;
        const uint32_t kv_len = pos + 1;
        const uint32_t u_tok = static_cast<uint32_t>(token_id);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Embedding lookup
        [enc setComputePipelineState:pso_embed_decode];
        [enc setBuffer:weights_buf offset:hdr.embed_tokens.q_offset atIndex:0];
        [enc setBuffer:weights_buf offset:hdr.embed_tokens.s_offset atIndex:1];
        [enc setBuffer:hidden_buf offset:0 atIndex:2];
        [enc setBytes:&u_tok length:sizeof(u_tok) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((HIDDEN_DIM / 8 + 63) / 64, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        const uint64_t attn_out_off = (uint64_t)PREFILL_CHUNK * ATTN_Q_DIM * sizeof(uint16_t);

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const LayerWeightDescs& lw = hdr.layers[l];

            // 1. Input RMSNorm (fused with previous layer's mlp_down residual add when l > 0)
            GemvParams np_in{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, (l > 0) ? 1u : 0u};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:hidden_buf offset:0 atIndex:0];
            [enc setBuffer:res_tmp_buf offset:0 atIndex:1];
            [enc setBuffer:weights_buf offset:lw.input_layernorm.offset atIndex:2];
            [enc setBuffer:norm_buf offset:0 atIndex:3];
            [enc setBytes:&np_in length:sizeof(np_in) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Token Mixer
            if (!lw.is_full_attn) {
                const uint64_t conv_off = (uint64_t)lw.attn_idx * DN_QKV_DIM * DN_CONV_STATE_LEN * sizeof(uint16_t);
                const uint64_t rec_off  = (uint64_t)lw.attn_idx * DN_NUM_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * sizeof(float);

                encode_q4_gemv(enc, lw.dn_in_proj_qkvz, norm_buf, 0, proj_buf, 0);

                uint32_t abM = lw.dn_in_proj_ab.count / HIDDEN_DIM;
                uint32_t abK = HIDDEN_DIM;
                [enc setComputePipelineState:pso_fp16_gemv_64];
                [enc setBuffer:weights_buf offset:lw.dn_in_proj_ab.offset atIndex:0];
                [enc setBuffer:norm_buf offset:0 atIndex:1];
                [enc setBuffer:ab_buf offset:0 atIndex:2];
                [enc setBytes:&abM length:sizeof(abM) atIndex:3];
                [enc setBytes:&abK length:sizeof(abK) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(abM, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // Fused Conv1d + SiLU + QK L2-norm + Delta-rule + RMSNormGated
                DeltaNetParams dp{l, lw.attn_idx, RMS_NORM_EPS};
                [enc setComputePipelineState:pso_dn_fused_decode];
                [enc setBuffer:proj_buf offset:0 atIndex:0];
                [enc setBuffer:ab_buf offset:0 atIndex:1];
                [enc setBuffer:dn_conv_state offset:conv_off atIndex:2];
                [enc setBuffer:weights_buf offset:lw.dn_conv1d.offset atIndex:3];
                [enc setBuffer:weights_buf offset:lw.dn_A_log.offset atIndex:4];
                [enc setBuffer:weights_buf offset:lw.dn_dt_bias.offset atIndex:5];
                [enc setBuffer:weights_buf offset:lw.dn_norm.offset atIndex:6];
                [enc setBuffer:dn_rec_state offset:rec_off atIndex:7];
                [enc setBuffer:attn_in_buf offset:0 atIndex:8];
                [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(DN_NUM_K_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_q4_gemv(enc, lw.dn_out_proj, attn_in_buf, 0, res_tmp_buf, 0);
            } else {
                encode_q4_gemv(enc, lw.attn_qkv, norm_buf, 0, proj_buf, 0);

                AttnParams ap{l, lw.attn_idx, pos, kv_len, MAX_CTX_LEN, 1.0f / sqrtf((float)ATTN_HEAD_DIM), RMS_NORM_EPS, ATTN_ROPE_THETA};
                [enc setComputePipelineState:pso_attn_qk_decode];
                [enc setBuffer:proj_buf offset:0 atIndex:0];
                [enc setBuffer:weights_buf offset:lw.attn_q_norm.offset atIndex:1];
                [enc setBuffer:weights_buf offset:lw.attn_k_norm.offset atIndex:2];
                [enc setBuffer:attn_in_buf offset:0 atIndex:3];
                [enc setBuffer:k_cache offset:0 atIndex:4];
                [enc setBuffer:v_cache offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS + ATTN_NUM_KV_HEADS, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];

                if (kv_len < 128) {
                    [enc setComputePipelineState:pso_attn_decode_single];
                    [enc setBuffer:attn_in_buf offset:0 atIndex:0];
                    [enc setBuffer:proj_buf offset:0 atIndex:1];
                    [enc setBuffer:k_cache offset:0 atIndex:2];
                    [enc setBuffer:v_cache offset:0 atIndex:3];
                    [enc setBuffer:attn_in_buf offset:attn_out_off atIndex:4];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_attn_decode_split];
                    [enc setBuffer:attn_in_buf offset:0 atIndex:0];
                    [enc setBuffer:k_cache offset:0 atIndex:1];
                    [enc setBuffer:v_cache offset:0 atIndex:2];
                    [enc setBuffer:attn_partials offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS, ATTN_KV_SPLITS, 1)
                        threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];

                    [enc setComputePipelineState:pso_attn_decode_reduce];
                    [enc setBuffer:attn_partials offset:0 atIndex:0];
                    [enc setBuffer:proj_buf offset:0 atIndex:1];
                    [enc setBuffer:attn_in_buf offset:attn_out_off atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];
                }

                encode_q4_gemv(enc, lw.attn_o_proj, attn_in_buf, attn_out_off, res_tmp_buf, 0);
            }

            // 3. Post-Attention RMSNorm (fused with token mixer residual add)
            GemvParams np_post{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, 1u};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:hidden_buf offset:0 atIndex:0];
            [enc setBuffer:res_tmp_buf offset:0 atIndex:1];
            [enc setBuffer:weights_buf offset:lw.post_attention_layernorm.offset atIndex:2];
            [enc setBuffer:norm_buf offset:0 atIndex:3];
            [enc setBytes:&np_post length:sizeof(np_post) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 4. Split Gate/Up Q4 GEMV + SwiGLU -> ffn_act_buf -> Down Q4 GEMV
            encode_ffn_gate_up(enc, lw.mlp_gate_up);

            encode_q4_gemv(enc, lw.mlp_down, ffn_act_buf, 0, res_tmp_buf, 0);
        }

        // Final RMSNorm (fused with layer 31's residual add)
        GemvParams np_fin{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, 1u};
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:hidden_buf offset:0 atIndex:0];
        [enc setBuffer:res_tmp_buf offset:0 atIndex:1];
        [enc setBuffer:weights_buf offset:hdr.final_norm.offset atIndex:2];
        [enc setBuffer:norm_buf offset:0 atIndex:3];
        [enc setBytes:&np_fin length:sizeof(np_fin) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Tied LM Head GEMV -> logits[VOCAB_SIZE] -> GPU argmax/top-p sampling
        encode_q4_gemv(enc, hdr.embed_tokens, norm_buf, 0, logits_buf, 0);

        SampleParams sp{VOCAB_SIZE, temperature, top_p, seed};
        [enc setComputePipelineState:pso_logits_p1];
        [enc setBuffer:logits_buf offset:0 atIndex:0];
        [enc setBuffer:part_val_buf offset:0 atIndex:1];
        [enc setBuffer:part_idx_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_logits_p2];
        [enc setBuffer:part_val_buf offset:0 atIndex:0];
        [enc setBuffer:part_idx_buf offset:0 atIndex:1];
        [enc setBuffer:out_tok_buf offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        last_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        cur_pos += 1;
        return *((int32_t*)out_tok_buf.contents);
    }

    // Batched prefill for prompt tokens, returning the next predicted token ID
    int32_t prefill(const std::vector<int32_t>& tokens, float temperature, float top_p, uint32_t seed) {
        if (tokens.empty()) return -1;
        if (tokens.size() == 1) {
            return decode_step(tokens[0], temperature, top_p, seed);
        }

        const uint32_t total = static_cast<uint32_t>(tokens.size());
        int32_t next_tok = -1;

        for (uint32_t offset = 0; offset < total; offset += PREFILL_CHUNK) {
            const uint32_t B = std::min(PREFILL_CHUNK, total - offset);
            const bool is_last_chunk = (offset + B == total);
            if (B == 1 && is_last_chunk) {
                return decode_step(tokens[offset], temperature, top_p, seed);
            }

            memcpy(prefill_toks_buf.contents, tokens.data() + offset, B * sizeof(int32_t));
            const uint32_t start_pos = cur_pos;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Batched embedding lookup
            [enc setComputePipelineState:pso_embed_prefill];
            [enc setBuffer:weights_buf offset:hdr.embed_tokens.q_offset atIndex:0];
            [enc setBuffer:weights_buf offset:hdr.embed_tokens.s_offset atIndex:1];
            [enc setBuffer:hidden_buf offset:0 atIndex:2];
            [enc setBuffer:prefill_toks_buf offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((HIDDEN_DIM / 8 + 63) / 64, B, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            const uint64_t attn_out_off = (uint64_t)PREFILL_CHUNK * ATTN_Q_DIM * sizeof(uint16_t);

            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                const LayerWeightDescs& lw = hdr.layers[l];

                GemvParams np_in{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, (l > 0) ? 1u : 0u};
                [enc setComputePipelineState:pso_rmsnorm_prefill];
                [enc setBuffer:hidden_buf offset:0 atIndex:0];
                [enc setBuffer:res_tmp_buf offset:0 atIndex:1];
                [enc setBuffer:weights_buf offset:lw.input_layernorm.offset atIndex:2];
                [enc setBuffer:norm_buf offset:0 atIndex:3];
                [enc setBytes:&np_in length:sizeof(np_in) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!lw.is_full_attn) {
                    const uint64_t conv_off = (uint64_t)lw.attn_idx * DN_QKV_DIM * DN_CONV_STATE_LEN * sizeof(uint16_t);
                    const uint64_t rec_off  = (uint64_t)lw.attn_idx * DN_NUM_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * sizeof(float);

                    encode_q4_gemm(enc, lw.dn_in_proj_qkvz, norm_buf, proj_buf, B);

                    uint32_t abM = lw.dn_in_proj_ab.count / HIDDEN_DIM;
                    uint32_t abK = HIDDEN_DIM;
                    [enc setComputePipelineState:pso_fp16_gemm_prefill];
                    [enc setBuffer:weights_buf offset:lw.dn_in_proj_ab.offset atIndex:0];
                    [enc setBuffer:norm_buf offset:0 atIndex:1];
                    [enc setBuffer:ab_buf offset:0 atIndex:2];
                    [enc setBytes:&B length:sizeof(B) atIndex:3];
                    [enc setBytes:&abM length:sizeof(abM) atIndex:4];
                    [enc setBytes:&abK length:sizeof(abK) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(abM, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_dn_conv_prefill];
                    [enc setBuffer:proj_buf offset:0 atIndex:0];
                    [enc setBuffer:dn_conv_state offset:conv_off atIndex:1];
                    [enc setBuffer:weights_buf offset:lw.dn_conv1d.offset atIndex:2];
                    [enc setBytes:&B length:sizeof(B) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(DN_QKV_DIM / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    float eps = RMS_NORM_EPS;
                    [enc setComputePipelineState:pso_dn_rec_prefill];
                    [enc setBuffer:proj_buf offset:0 atIndex:0];
                    [enc setBuffer:ab_buf offset:0 atIndex:1];
                    [enc setBuffer:weights_buf offset:lw.dn_A_log.offset atIndex:2];
                    [enc setBuffer:weights_buf offset:lw.dn_dt_bias.offset atIndex:3];
                    [enc setBuffer:weights_buf offset:lw.dn_norm.offset atIndex:4];
                    [enc setBuffer:dn_rec_state offset:rec_off atIndex:5];
                    [enc setBuffer:attn_in_buf offset:0 atIndex:6];
                    [enc setBytes:&B length:sizeof(B) atIndex:7];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(DN_NUM_V_HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(DN_HEAD_DIM, 1, 1)];

                    encode_q4_gemm(enc, lw.dn_out_proj, attn_in_buf, res_tmp_buf, B);
                } else {
                    encode_q4_gemm(enc, lw.attn_qkv, norm_buf, proj_buf, B);

                    PrefillAttnParams pap{B, start_pos, lw.attn_idx, MAX_CTX_LEN, 1.0f / sqrtf((float)ATTN_HEAD_DIM), RMS_NORM_EPS, ATTN_ROPE_THETA};
                    [enc setComputePipelineState:pso_attn_qk_prefill];
                    [enc setBuffer:proj_buf offset:0 atIndex:0];
                    [enc setBuffer:weights_buf offset:lw.attn_q_norm.offset atIndex:1];
                    [enc setBuffer:weights_buf offset:lw.attn_k_norm.offset atIndex:2];
                    [enc setBuffer:attn_in_buf offset:0 atIndex:3];
                    [enc setBuffer:k_cache offset:0 atIndex:4];
                    [enc setBuffer:v_cache offset:0 atIndex:5];
                    [enc setBytes:&pap length:sizeof(pap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS + ATTN_NUM_KV_HEADS, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];

                    [enc setComputePipelineState:pso_attn_causal_prefill];
                    [enc setBuffer:attn_in_buf offset:0 atIndex:0];
                    [enc setBuffer:proj_buf offset:0 atIndex:1];
                    [enc setBuffer:k_cache offset:0 atIndex:2];
                    [enc setBuffer:v_cache offset:0 atIndex:3];
                    [enc setBuffer:attn_in_buf offset:attn_out_off atIndex:4];
                    [enc setBytes:&pap length:sizeof(pap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_NUM_Q_HEADS, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(ATTN_HEAD_DIM, 1, 1)];

                    // Note: o_proj reads from attn_in_buf + attn_out_off; q4_gemm_prefill takes A at offset 0,
                    // so we pass offset via setBuffer! Let's bind attn_in_buf at attn_out_off cleanly:
                    [enc setComputePipelineState:pso_gemm_prefill];
                    const uint32_t oM = lw.attn_o_proj.rows;
                    const uint32_t oK = lw.attn_o_proj.cols;
                    [enc setBuffer:weights_buf offset:lw.attn_o_proj.q_offset atIndex:0];
                    [enc setBuffer:weights_buf offset:lw.attn_o_proj.s_offset atIndex:1];
                    [enc setBuffer:attn_in_buf offset:attn_out_off atIndex:2];
                    [enc setBuffer:res_tmp_buf offset:0 atIndex:3];
                    [enc setBytes:&B length:sizeof(B) atIndex:4];
                    [enc setBytes:&oM length:sizeof(oM) atIndex:5];
                    [enc setBytes:&oK length:sizeof(oK) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((oM + 31) / 32, (B + 15) / 16, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                GemvParams np_post{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, 1u};
                [enc setComputePipelineState:pso_rmsnorm_prefill];
                [enc setBuffer:hidden_buf offset:0 atIndex:0];
                [enc setBuffer:res_tmp_buf offset:0 atIndex:1];
                [enc setBuffer:weights_buf offset:lw.post_attention_layernorm.offset atIndex:2];
                [enc setBuffer:norm_buf offset:0 atIndex:3];
                [enc setBytes:&np_post length:sizeof(np_post) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_q4_gemm(enc, lw.mlp_gate_up, norm_buf, proj_buf, B);

                [enc setComputePipelineState:pso_swiglu_prefill];
                [enc setBuffer:proj_buf offset:0 atIndex:0];
                [enc setBuffer:ffn_act_buf offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(FFN_DIM / 128, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_q4_gemm(enc, lw.mlp_down, ffn_act_buf, res_tmp_buf, B);
            }

            if (is_last_chunk) {
                // Only normalize the last token (offset (B - 1) * HIDDEN_DIM * 2) and run LM head
                const uint64_t last_off = (uint64_t)(B - 1) * HIDDEN_DIM * sizeof(uint16_t);
                GemvParams np_fin{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, 1u};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:hidden_buf offset:last_off atIndex:0];
                [enc setBuffer:res_tmp_buf offset:last_off atIndex:1];
                [enc setBuffer:weights_buf offset:hdr.final_norm.offset atIndex:2];
                [enc setBuffer:norm_buf offset:0 atIndex:3];
                [enc setBytes:&np_fin length:sizeof(np_fin) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_q4_gemv(enc, hdr.embed_tokens, norm_buf, 0, logits_buf, 0);

                SampleParams sp{VOCAB_SIZE, temperature, top_p, seed};
                [enc setComputePipelineState:pso_logits_p1];
                [enc setBuffer:logits_buf offset:0 atIndex:0];
                [enc setBuffer:part_val_buf offset:0 atIndex:1];
                [enc setBuffer:part_idx_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_logits_p2];
                [enc setBuffer:part_val_buf offset:0 atIndex:0];
                [enc setBuffer:part_idx_buf offset:0 atIndex:1];
                [enc setBuffer:out_tok_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cur_pos += B;

            if (is_last_chunk) {
                next_tok = *((int32_t*)out_tok_buf.contents);
            }
        }
        return next_tok;
    }
};

// ============================================================================
// Main CLI
// ============================================================================
int main(int argc, char** argv) {
    @autoreleasepool {
        bool bench_gemv = false;
        bool bench_decode = false;
        bool profile_decode = false;
        bool dump_logits = false;
        bool raw_mode = false;
        bool enable_thinking = false;
        bool serve_mode = false;
        std::string bind_host  = "127.0.0.1";
        int bind_port          = 8080;
        std::string model_path = "models/qwen3.5-4b/model.bin";
        std::string tok_path   = "models/qwen3.5-4b/tokenizer.json";
        std::string prompt     = "Write a fast C++ implementation of binary search.";
        int max_tokens         = DEFAULT_MAX_TOKENS;
        float temperature      = 0.0f;
        float top_p            = 0.9f;
        uint32_t seed          = 42;

        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "--bench-gemv") == 0) bench_gemv = true;
            else if (strcmp(argv[i], "--bench-decode") == 0) bench_decode = true;
            else if (strcmp(argv[i], "--profile-decode") == 0) profile_decode = true;
            else if (strcmp(argv[i], "--dump-logits") == 0) dump_logits = true;
            else if (strcmp(argv[i], "--raw") == 0) raw_mode = true;
            else if (strcmp(argv[i], "--think") == 0) enable_thinking = true;
            else if (strcmp(argv[i], "--serve") == 0) serve_mode = true;
            else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) bind_host = argv[++i];
            else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) bind_port = atoi(argv[++i]);
            else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) model_path = argv[++i];
            else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--tokenizer") == 0) && i + 1 < argc) tok_path = argv[++i];
            else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) prompt = argv[++i];
            else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--max-tokens") == 0) && i + 1 < argc) max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temperature = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)atoi(argv[++i]);
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "Metal is not supported on this system.\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> lib = compile_metal_shaders(device, {
            "src/shaders/gemv_fused.metal",
            "src/shaders/deltanet.metal",
            "src/shaders/attention.metal",
            "src/shaders/lm_head.metal",
            "src/shaders/gemm_prefill.metal",
        });

        if (bench_gemv) {
            return run_bench_gemv(device, queue, lib);
        }

        BPETokenizer tokenizer;
        if (!tokenizer.load(tok_path)) {
            fprintf(stderr, "Failed to load tokenizer from %s\n", tok_path.c_str());
            return 1;
        }

        QwenEngine engine;
        if (!engine.init(model_path, device, queue, lib)) {
            fprintf(stderr, "Failed to initialize QwenEngine from %s\n", model_path.c_str());
            return 1;
        }

        if (serve_mode) {
            return kancil_http::run_openai_server(engine, tokenizer, bind_host, bind_port);
        }

        fprintf(stderr, "Loaded %s on %s | GPU memory: %.2f GiB (%.2f GB) | Allocated current: %.2f MiB\n",
                model_path.c_str(),
                [device.name UTF8String],
                (double)engine.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)engine.total_gpu_bytes / 1e9,
                (double)[device currentAllocatedSize] / (1024.0 * 1024.0));

        if (profile_decode) {
            // Warm up 2 steps
            int32_t tok = engine.decode_step(747, 0.0f, 1.0f, seed);
            tok = engine.decode_step(tok, 0.0f, 1.0f, seed);

            struct rusage r0{}, r1{};
            getrusage(RUSAGE_SELF, &r0);

            double t_norm = 0, t_dn_qkvz = 0, t_dn_ab = 0, t_dn_conv = 0, t_dn_rec = 0, t_dn_out = 0;
            double t_at_qkv = 0, t_at_qk = 0, t_at_dec = 0, t_at_o = 0;
            double t_ffn_gu = 0, t_ffn_act = 0, t_ffn_dn = 0, t_lm = 0, t_arg = 0;

            auto time_cb = [&](void (^fn)(id<MTLComputeCommandEncoder>)) -> double {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            };

            const uint64_t attn_out_off = (uint64_t)PREFILL_CHUNK * ATTN_Q_DIM * sizeof(uint16_t);
            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                const LayerWeightDescs& lw = engine.hdr.layers[l];
                t_norm += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                    GemvParams np{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, (l > 0) ? 1u : 0u};
                    [enc setComputePipelineState:engine.pso_rmsnorm];
                    [enc setBuffer:engine.hidden_buf offset:0 atIndex:0];
                    [enc setBuffer:engine.res_tmp_buf offset:0 atIndex:1];
                    [enc setBuffer:engine.weights_buf offset:lw.input_layernorm.offset atIndex:2];
                    [enc setBuffer:engine.norm_buf offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                });
                if (!lw.is_full_attn) {
                    const uint64_t conv_off = (uint64_t)lw.attn_idx * DN_QKV_DIM * DN_CONV_STATE_LEN * sizeof(uint16_t);
                    const uint64_t rec_off  = (uint64_t)lw.attn_idx * DN_NUM_V_HEADS * DN_HEAD_DIM * DN_HEAD_DIM * sizeof(float);
                    t_dn_qkvz += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, lw.dn_in_proj_qkvz, engine.norm_buf, 0, engine.proj_buf, 0); });
                    t_dn_ab += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                        uint32_t abM = lw.dn_in_proj_ab.count / HIDDEN_DIM, abK = HIDDEN_DIM;
                        [enc setComputePipelineState:engine.pso_fp16_gemv_64];
                        [enc setBuffer:engine.weights_buf offset:lw.dn_in_proj_ab.offset atIndex:0];
                        [enc setBuffer:engine.norm_buf offset:0 atIndex:1];
                        [enc setBuffer:engine.ab_buf offset:0 atIndex:2];
                        [enc setBytes:&abM length:4 atIndex:3]; [enc setBytes:&abK length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(abM,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                    });
                    t_dn_rec += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                        DeltaNetParams dp{l, lw.attn_idx, RMS_NORM_EPS};
                        [enc setComputePipelineState:engine.pso_dn_fused_decode];
                        [enc setBuffer:engine.proj_buf offset:0 atIndex:0];
                        [enc setBuffer:engine.ab_buf offset:0 atIndex:1];
                        [enc setBuffer:engine.dn_conv_state offset:conv_off atIndex:2];
                        [enc setBuffer:engine.weights_buf offset:lw.dn_conv1d.offset atIndex:3];
                        [enc setBuffer:engine.weights_buf offset:lw.dn_A_log.offset atIndex:4];
                        [enc setBuffer:engine.weights_buf offset:lw.dn_dt_bias.offset atIndex:5];
                        [enc setBuffer:engine.weights_buf offset:lw.dn_norm.offset atIndex:6];
                        [enc setBuffer:engine.dn_rec_state offset:rec_off atIndex:7];
                        [enc setBuffer:engine.attn_in_buf offset:0 atIndex:8];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(DN_NUM_K_HEADS,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    });
                    t_dn_out += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, lw.dn_out_proj, engine.attn_in_buf, 0, engine.res_tmp_buf, 0); });
                } else {
                    AttnParams ap{l, lw.attn_idx, engine.cur_pos, engine.cur_pos + 1, MAX_CTX_LEN, 1.0f / sqrtf((float)ATTN_HEAD_DIM), RMS_NORM_EPS, ATTN_ROPE_THETA};
                    t_at_qkv += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, lw.attn_qkv, engine.norm_buf, 0, engine.proj_buf, 0); });
                    t_at_qk += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:engine.pso_attn_qk_decode];
                        [enc setBuffer:engine.proj_buf offset:0 atIndex:0];
                        [enc setBuffer:engine.weights_buf offset:lw.attn_q_norm.offset atIndex:1];
                        [enc setBuffer:engine.weights_buf offset:lw.attn_k_norm.offset atIndex:2];
                        [enc setBuffer:engine.attn_in_buf offset:0 atIndex:3];
                        [enc setBuffer:engine.k_cache offset:0 atIndex:4];
                        [enc setBuffer:engine.v_cache offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(20,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    });
                    t_at_dec += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:engine.pso_attn_decode_single];
                        [enc setBuffer:engine.attn_in_buf offset:0 atIndex:0];
                        [enc setBuffer:engine.proj_buf offset:0 atIndex:1];
                        [enc setBuffer:engine.k_cache offset:0 atIndex:2];
                        [enc setBuffer:engine.v_cache offset:0 atIndex:3];
                        [enc setBuffer:engine.attn_in_buf offset:attn_out_off atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    });
                    t_at_o += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, lw.attn_o_proj, engine.attn_in_buf, attn_out_off, engine.res_tmp_buf, 0); });
                }
                t_norm += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                    GemvParams np{HIDDEN_DIM, HIDDEN_DIM, RMS_NORM_EPS, 1u};
                    [enc setComputePipelineState:engine.pso_rmsnorm];
                    [enc setBuffer:engine.hidden_buf offset:0 atIndex:0];
                    [enc setBuffer:engine.res_tmp_buf offset:0 atIndex:1];
                    [enc setBuffer:engine.weights_buf offset:lw.post_attention_layernorm.offset atIndex:2];
                    [enc setBuffer:engine.norm_buf offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                });
                t_ffn_gu += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_ffn_gate_up(enc, lw.mlp_gate_up); });
                t_ffn_dn += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, lw.mlp_down, engine.ffn_act_buf, 0, engine.res_tmp_buf, 0); });
            }
            t_lm += time_cb(^(id<MTLComputeCommandEncoder> enc) { engine.encode_q4_gemv(enc, engine.hdr.embed_tokens, engine.norm_buf, 0, engine.logits_buf, 0); });
            t_arg += time_cb(^(id<MTLComputeCommandEncoder> enc) {
                SampleParams sp{VOCAB_SIZE, 0.0f, 1.0f, 42};
                [enc setComputePipelineState:engine.pso_logits_p1];
                [enc setBuffer:engine.logits_buf offset:0 atIndex:0];
                [enc setBuffer:engine.part_val_buf offset:0 atIndex:1];
                [enc setBuffer:engine.part_idx_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc setComputePipelineState:engine.pso_logits_p2];
                [enc setBuffer:engine.part_val_buf offset:0 atIndex:0];
                [enc setBuffer:engine.part_idx_buf offset:0 atIndex:1];
                [enc setBuffer:engine.out_tok_buf offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            });
            getrusage(RUSAGE_SELF, &r1);
            double sum = t_norm+t_dn_qkvz+t_dn_ab+t_dn_conv+t_dn_rec+t_dn_out+t_at_qkv+t_at_qk+t_at_dec+t_at_o+t_ffn_gu+t_ffn_act+t_ffn_dn+t_lm+t_arg;
            printf("=== Decode Profile (1 token, isolated GPU kernel times; 2560x4096=%ut, 2560x9216=%ut) ===\n",
                   engine.gemv_2560_4096_threads, engine.gemv_2560_9216_threads);
            printf("  rmsnorm (64x)  : %6.2f ms\n", t_norm);
            printf("  dn_qkvz (24x)  : %6.2f ms (425 MB -> %.1f GB/s)\n", t_dn_qkvz, 424.67 / t_dn_qkvz);
            printf("  dn_ab   (24x)  : %6.2f ms\n", t_dn_ab);
            printf("  dn_conv (24x)  : %6.2f ms\n", t_dn_conv);
            printf("  dn_rec  (24x)  : %6.2f ms\n", t_dn_rec);
            printf("  dn_out  (24x)  : %6.2f ms (142 MB -> %.1f GB/s)\n", t_dn_out, 141.56 / t_dn_out);
            printf("  attn_qkv (8x)  : %6.2f ms (118 MB -> %.1f GB/s)\n", t_at_qkv, 117.96 / t_at_qkv);
            printf("  attn_qk  (8x)  : %6.2f ms\n", t_at_qk);
            printf("  attn_dec (8x)  : %6.2f ms\n", t_at_dec);
            printf("  attn_o   (8x)  : %6.2f ms ( 47 MB -> %.1f GB/s)\n", t_at_o, 47.19 / t_at_o);
            printf("  ffn_gu  (32x)  : %6.2f ms (849 MB -> %.1f GB/s)\n", t_ffn_gu, 849.35 / t_ffn_gu);
            printf("  ffn_act (32x)  : %6.2f ms\n", t_ffn_act);
            printf("  ffn_dn  (32x)  : %6.2f ms (425 MB -> %.1f GB/s)\n", t_ffn_dn, 424.67 / t_ffn_dn);
            printf("  lm_head  (1x)  : %6.2f ms (358 MB -> %.1f GB/s)\n", t_lm, 357.58 / t_lm);
            printf("  argmax   (1x)  : %6.2f ms\n", t_arg);
            printf("  TOTAL          : %6.2f ms | minflt=%ld majflt=%ld\n", sum, r1.ru_minflt - r0.ru_minflt, r1.ru_majflt - r0.ru_majflt);
            return 0;
        }

        if (bench_decode) {
            // Warmup + 128-token timed decode benchmark
            std::vector<int32_t> prompt_ids = tokenizer.encode(prompt);
            if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.im_start_id());
            auto tp0 = std::chrono::steady_clock::now();
            int32_t tok = engine.prefill(prompt_ids, 0.0f, 1.0f, seed);
            auto tp1 = std::chrono::steady_clock::now();
            double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            // Warmup 8 decode steps to prime Metal caches and clocks
            for (int i = 0; i < 8; ++i) {
                tok = engine.decode_step(tok, 0.0f, 1.0f, seed + i);
            }

            const int N_DEC = 64;
            std::vector<double> gpu_ms(N_DEC);
            auto td0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N_DEC; ++i) {
                tok = engine.decode_step(tok, 0.0f, 1.0f, seed + 100 + i);
                gpu_ms[i] = engine.last_gpu_ms;
            }
            auto td1 = std::chrono::steady_clock::now();
            double dec_sec = std::chrono::duration<double>(td1 - td0).count();
            std::sort(gpu_ms.begin(), gpu_ms.end());
            double best_ms = gpu_ms.front();
            double p50_ms  = gpu_ms[N_DEC / 2];
            double p90_ms  = gpu_ms[(N_DEC * 9) / 10];
            double tok_s   = N_DEC / dec_sec;
            double gb_per_tok = (double)engine.hdr.total_file_bytes / 1e9;
            printf("Prefill (%zu toks): %.2f ms (%.1f tok/s)\n", prompt_ids.size(), prefill_ms, prompt_ids.size() * 1000.0 / prefill_ms);
            printf("Decode  (%d toks): avg=%.2f tok/s (eff BW ~ %.2f GB/s) | p50=%.2f ms (%.2f tok/s) | p90=%.2f ms | best=%.2f ms (%.2f tok/s, %.2f GB/s)\n",
                   N_DEC, tok_s, tok_s * gb_per_tok,
                   p50_ms, 1000.0 / p50_ms,
                   p90_ms,
                   best_ms, 1000.0 / best_ms, (1000.0 / best_ms) * gb_per_tok);
            printf("Metal currentAllocatedSize: %.2f GiB\n", (double)[device currentAllocatedSize] / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }

        std::string full_prompt = raw_mode ? prompt : tokenizer.format_chat(prompt, enable_thinking);
        std::vector<int32_t> prompt_ids = tokenizer.encode(full_prompt);
        fprintf(stderr, "Prompt tokens: %zu\n", prompt_ids.size());

        auto tp0 = std::chrono::steady_clock::now();
        int32_t tok = engine.prefill(prompt_ids, temperature, top_p, seed);
        auto tp1 = std::chrono::steady_clock::now();

        if (dump_logits) {
            const __fp16* logits = (const __fp16*)engine.logits_buf.contents;
            std::vector<std::pair<float, int32_t>> top;
            top.reserve(VOCAB_SIZE);
            for (int32_t i = 0; i < VOCAB_SIZE; ++i) {
                top.emplace_back((float)logits[i], i);
            }
            std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            printf("Top-10 logits after prefill:\n");
            for (int i = 0; i < 10; ++i) {
                printf("  rank %d: id=%6d logit=%8.4f piece=%s\n",
                       i, top[i].second, top[i].first, tokenizer.decode_token(top[i].second).c_str());
            }
            return 0;
        }

        // Stream generated tokens (UTF-8 buffered)
        std::string utf8_buf;
        auto emit_token = [&](int32_t t) {
            utf8_buf += tokenizer.decode_token(t);
            // Flush complete UTF-8 sequences
            size_t valid_len = utf8_buf.size();
            while (valid_len > 0) {
                unsigned char c = (unsigned char)utf8_buf[valid_len - 1];
                if (c < 0x80) break;
                // Check if trailing sequence is incomplete
                size_t start = valid_len - 1;
                while (start > 0 && ((unsigned char)utf8_buf[start] & 0xC0) == 0x80) --start;
                unsigned char lead = (unsigned char)utf8_buf[start];
                size_t expected = (lead >= 0xF0) ? 4 : (lead >= 0xE0) ? 3 : (lead >= 0xC0) ? 2 : 1;
                if (valid_len - start < expected) {
                    valid_len = start;
                }
                break;
            }
            if (valid_len > 0) {
                fwrite(utf8_buf.data(), 1, valid_len, stdout);
                fflush(stdout);
                utf8_buf.erase(0, valid_len);
            }
        };

        auto td0 = std::chrono::steady_clock::now();
        int gen_count = 0;
        for (int step = 0; step < max_tokens; ++step) {
            if (tok == tokenizer.eos_token_id() || tok == tokenizer.im_end_id()) break;
            emit_token(tok);
            gen_count++;
            if (engine.cur_pos >= MAX_CTX_LEN - 1) break;
            tok = engine.decode_step(tok, temperature, top_p, seed + static_cast<uint32_t>(step) + 1);
        }
        auto td1 = std::chrono::steady_clock::now();
        if (!utf8_buf.empty()) { fwrite(utf8_buf.data(), 1, utf8_buf.size(), stdout); }
        printf("\n");

        double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double decode_sec = std::chrono::duration<double>(td1 - td0).count();
        fprintf(stderr, "\n[perf] prefill=%zu tok in %.1f ms (%.1f tok/s) | decode=%d tok in %.2f s (%.2f tok/s)\n",
                prompt_ids.size(), prefill_ms, prompt_ids.size() * 1000.0 / prefill_ms,
                gen_count, decode_sec, (decode_sec > 0.0) ? (gen_count / decode_sec) : 0.0);
    }
    return 0;
}
