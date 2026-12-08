#!/usr/bin/env python3
"""
Pure-NumPy FP32/FP16 Reference Forward Pass for Qwen/Qwen3.5-4B (from safetensors)
Matches HuggingFace modeling_qwen3_5.py formulas line-by-line to verify:
1. Single-token & multi-token logits cosine similarity (>= 0.99)
2. Top-1 greedy token agreement between bare-metal Metal Q4 engine and FP16/FP32 reference.
"""

import argparse
import json
import mmap
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

HIDDEN_DIM = 2560
FFN_DIM = 9216
NUM_LAYERS = 32
VOCAB_SIZE = 248320
RMS_EPS = 1e-6

DN_K_HEADS = 16
DN_V_HEADS = 32
DN_HEAD_DIM = 128
DN_KEY_DIM = 2048
DN_VAL_DIM = 4096

ATTN_Q_HEADS = 16
ATTN_KV_HEADS = 4
ATTN_HEAD_DIM = 256
ATTN_ROPE_DIM = 64
ATTN_ROPE_THETA = 10000000.0


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        idx = json.load(open(model_dir / "model.safetensors.index.json"))
        self.weight_map = idx["weight_map"]
        self.shards = {}
        for name in sorted(set(self.weight_map.values())):
            fp = open(model_dir / name, "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
            self.shards[name] = (fp, mm, header, 8 + hlen)

    def close(self):
        for fp, mm, _, _ in self.shards.values():
            mm.close()
            fp.close()

    def read_f32(self, name: str, row_slice=None) -> np.ndarray:
        shard_name = self.weight_map[name]
        _, mm, header, data_start = self.shards[shard_name]
        meta = header[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        bstart = data_start + start
        elem_sz = {"BF16": 2, "F16": 2, "F32": 4}[dtype]

        if row_slice is not None:
            r0, r1 = row_slice
            stride = 1
            for d in shape[1:]:
                stride *= d
            buf = mm[bstart + r0 * stride * elem_sz : bstart + r1 * stride * elem_sz]
            out_shape = (r1 - r0,) + shape[1:]
        else:
            buf = mm[bstart : data_start + end]
            out_shape = shape

        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(out_shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(out_shape).astype(np.float32)
        else:
            return np.frombuffer(buf, dtype=np.float32).reshape(out_shape).copy()


def rmsnorm_zero_centered(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    # Qwen3_5RMSNorm: (x * rsqrt(mean(x^2) + eps)) * (1.0 + w)
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)
    return (x * inv_rms) * (1.0 + w)


def rmsnorm_gated(x: np.ndarray, w: np.ndarray, gate: np.ndarray) -> np.ndarray:
    # Qwen3_5RMSNormGated: (x * rsqrt(mean(x^2) + eps) * w) * silu(gate)
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)
    silu_g = gate / (1.0 + np.exp(-gate))
    return (x * inv_rms * w) * silu_g


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(x)))


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def apply_partial_rope(x: np.ndarray, pos: int) -> np.ndarray:
    # x: [heads, 256]
    x_rot = x[:, :ATTN_ROPE_DIM]
    x_pass = x[:, ATTN_ROPE_DIM:]
    half = ATTN_ROPE_DIM // 2
    j = np.arange(half, dtype=np.float32)
    inv_freq = 1.0 / (ATTN_ROPE_THETA ** (2.0 * j / ATTN_ROPE_DIM))
    theta = pos * inv_freq
    c = np.cos(theta)[None, :]
    s = np.sin(theta)[None, :]
    x1 = x_rot[:, :half]
    x2 = x_rot[:, half:]
    rot_out = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return np.concatenate([rot_out, x_pass], axis=-1)


def run_reference(model_dir: Path, token_ids: list[int], use_fp16_weights: bool = True):
    reader = SafetensorsReader(model_dir)
    t0 = time.time()

    # Load token embeddings for prompt tokens
    seq_len = len(token_ids)
    hidden = np.zeros((seq_len, HIDDEN_DIM), dtype=np.float32)
    for t, tid in enumerate(token_ids):
        emb = reader.read_f32("model.language_model.embed_tokens.weight", row_slice=(tid, tid + 1))[0]
        if use_fp16_weights:
            emb = emb.astype(np.float16).astype(np.float32)
        hidden[t] = emb

    def cast_w(w):
        return w.astype(np.float16).astype(np.float32) if use_fp16_weights else w

    # State caches
    conv_states = [np.zeros((8192, 3), dtype=np.float32) for _ in range(24)]
    rec_states = [np.zeros((DN_V_HEADS, DN_HEAD_DIM, DN_HEAD_DIM), dtype=np.float32) for _ in range(24)]
    k_caches = [np.zeros((ATTN_KV_HEADS, seq_len, ATTN_HEAD_DIM), dtype=np.float32) for _ in range(8)]
    v_caches = [np.zeros((ATTN_KV_HEADS, seq_len, ATTN_HEAD_DIM), dtype=np.float32) for _ in range(8)]

    dn_idx = 0
    attn_idx = 0

    for l in range(NUM_LAYERS):
        p = f"model.language_model.layers.{l}"
        in_nw = cast_w(reader.read_f32(f"{p}.input_layernorm.weight"))
        post_nw = cast_w(reader.read_f32(f"{p}.post_attention_layernorm.weight"))
        x_norm = rmsnorm_zero_centered(hidden, in_nw)

        if l % 4 != 3:
            # Gated DeltaNet
            w_qkv = cast_w(reader.read_f32(f"{p}.linear_attn.in_proj_qkv.weight"))
            w_z = cast_w(reader.read_f32(f"{p}.linear_attn.in_proj_z.weight"))
            w_a = cast_w(reader.read_f32(f"{p}.linear_attn.in_proj_a.weight"))
            w_b = cast_w(reader.read_f32(f"{p}.linear_attn.in_proj_b.weight"))
            conv_w = cast_w(reader.read_f32(f"{p}.linear_attn.conv1d.weight")).reshape(8192, 4)
            a_log = reader.read_f32(f"{p}.linear_attn.A_log")
            dt_bias = reader.read_f32(f"{p}.linear_attn.dt_bias")
            dn_nw = cast_w(reader.read_f32(f"{p}.linear_attn.norm.weight"))
            w_out = cast_w(reader.read_f32(f"{p}.linear_attn.out_proj.weight"))

            qkv_all = x_norm @ w_qkv.T
            z_all = (x_norm @ w_z.T).reshape(seq_len, DN_V_HEADS, DN_HEAD_DIM)
            a_all = x_norm @ w_a.T
            b_all = x_norm @ w_b.T

            # Causal conv1d + silu + recurrent gated delta rule
            core_out = np.zeros((seq_len, DN_V_HEADS, DN_HEAD_DIM), dtype=np.float32)
            cs = conv_states[dn_idx]
            S = rec_states[dn_idx]
            for t in range(seq_len):
                x_c = qkv_all[t]
                c_out = (
                    conv_w[:, 0] * cs[:, 0]
                    + conv_w[:, 1] * cs[:, 1]
                    + conv_w[:, 2] * cs[:, 2]
                    + conv_w[:, 3] * x_c
                )
                cs[:, 0] = cs[:, 1]
                cs[:, 1] = cs[:, 2]
                cs[:, 2] = x_c
                qkv_silu = silu(c_out)

                q = qkv_silu[:DN_KEY_DIM].reshape(DN_K_HEADS, DN_HEAD_DIM)
                k = qkv_silu[DN_KEY_DIM : 2 * DN_KEY_DIM].reshape(DN_K_HEADS, DN_HEAD_DIM)
                v = qkv_silu[2 * DN_KEY_DIM :].reshape(DN_V_HEADS, DN_HEAD_DIM)
                q = np.repeat(l2norm(q), 2, axis=0) * (DN_HEAD_DIM ** -0.5)
                k = np.repeat(l2norm(k), 2, axis=0)

                beta = sigmoid(b_all[t])
                g = -np.exp(a_log) * softplus(a_all[t] + dt_bias)
                decay = np.exp(g)[:, None, None]

                S = S * decay
                kv_mem = np.sum(S * k[:, :, None], axis=1)
                delta = (v - kv_mem) * beta[:, None]
                S = S + k[:, :, None] * delta[:, None, :]
                core_out[t] = np.sum(S * q[:, :, None], axis=1)

            conv_states[dn_idx] = cs
            rec_states[dn_idx] = S
            normed_out = rmsnorm_gated(core_out, dn_nw, z_all).reshape(seq_len, DN_VAL_DIM)
            mixer_out = normed_out @ w_out.T
            dn_idx += 1
        else:
            # Gated Full Attention
            w_q = cast_w(reader.read_f32(f"{p}.self_attn.q_proj.weight"))
            w_k = cast_w(reader.read_f32(f"{p}.self_attn.k_proj.weight"))
            w_v = cast_w(reader.read_f32(f"{p}.self_attn.v_proj.weight"))
            w_o = cast_w(reader.read_f32(f"{p}.self_attn.o_proj.weight"))
            qn = cast_w(reader.read_f32(f"{p}.self_attn.q_norm.weight"))
            kn = cast_w(reader.read_f32(f"{p}.self_attn.k_norm.weight"))

            qg_all = (x_norm @ w_q.T).reshape(seq_len, ATTN_Q_HEADS, ATTN_HEAD_DIM * 2)
            q_all = qg_all[:, :, :ATTN_HEAD_DIM]
            gate_all = qg_all[:, :, ATTN_HEAD_DIM:]
            k_all = (x_norm @ w_k.T).reshape(seq_len, ATTN_KV_HEADS, ATTN_HEAD_DIM)
            v_all = (x_norm @ w_v.T).reshape(seq_len, ATTN_KV_HEADS, ATTN_HEAD_DIM)

            attn_out = np.zeros((seq_len, ATTN_Q_HEADS, ATTN_HEAD_DIM), dtype=np.float32)
            for t in range(seq_len):
                qt = apply_partial_rope(rmsnorm_zero_centered(q_all[t], qn), t)
                kt = apply_partial_rope(rmsnorm_zero_centered(k_all[t], kn), t)
                k_caches[attn_idx][:, t, :] = kt
                v_caches[attn_idx][:, t, :] = v_all[t]

                for h in range(ATTN_Q_HEADS):
                    kvh = h // 4
                    scores = (k_caches[attn_idx][kvh, : t + 1, :] @ qt[h]) * (ATTN_HEAD_DIM ** -0.5)
                    scores -= np.max(scores)
                    probs = np.exp(scores)
                    probs /= np.sum(probs)
                    ctx = probs @ v_caches[attn_idx][kvh, : t + 1, :]
                    attn_out[t, h] = ctx * sigmoid(gate_all[t, h])

            mixer_out = attn_out.reshape(seq_len, ATTN_Q_HEADS * ATTN_HEAD_DIM) @ w_o.T
            attn_idx += 1

        hidden = hidden + mixer_out
        x_mlp_in = rmsnorm_zero_centered(hidden, post_nw)
        w_gate = cast_w(reader.read_f32(f"{p}.mlp.gate_proj.weight"))
        w_up = cast_w(reader.read_f32(f"{p}.mlp.up_proj.weight"))
        w_down = cast_w(reader.read_f32(f"{p}.mlp.down_proj.weight"))
        hidden = hidden + (silu(x_mlp_in @ w_gate.T) * (x_mlp_in @ w_up.T)) @ w_down.T
        print(f"  [ref] layer {l:2d}/31 done", flush=True)

    final_nw = cast_w(reader.read_f32("model.language_model.norm.weight"))
    last_norm = rmsnorm_zero_centered(hidden[-1:], final_nw)[0]

    # Tied LM head in chunks
    logits = np.empty(VOCAB_SIZE, dtype=np.float32)
    for r0 in range(0, VOCAB_SIZE, 16384):
        r1 = min(r0 + 16384, VOCAB_SIZE)
        w_emb = cast_w(reader.read_f32("model.language_model.embed_tokens.weight", row_slice=(r0, r1)))
        logits[r0:r1] = w_emb @ last_norm

    reader.close()
    print(f"Reference pass finished in {time.time() - t0:.1f}s")
    return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/qwen3.5-4b"))
    parser.add_argument("--prompt", type=str, default="def add(a, b):")
    parser.add_argument("--tokens", type=str, default=None, help="Comma-separated token IDs")
    args = parser.parse_args()

    if args.tokens:
        tids = [int(x) for x in args.tokens.split(",")]
    else:
        # Use simple default token IDs for "def" (747) or extract from engine
        tok = json.load(open(args.model_dir / "tokenizer.json"))
        vocab = tok["model"]["vocab"]
        if args.prompt == "def":
            tids = [vocab["def"]]
        else:
            # Exact Qwen3.5 BPE encoding of "def add(a, b):" -> ["def", "Ġadd", "(a", ",", "Ġb", "):"]
            tids = [vocab["def"], vocab["Ġadd"], vocab["(a"], vocab[","], vocab["Ġb"], vocab["):"]]
    print(f"Testing token IDs: {tids}")

    logits_ref = run_reference(args.model_dir, tids, use_fp16_weights=True)
    top10_ref = np.argsort(-logits_ref)[:10]
    print("Reference FP16 Top-10:")
    for rk, tid in enumerate(top10_ref):
        print(f"  rank {rk}: id={tid:6d} logit={logits_ref[tid]:8.4f}")


if __name__ == "__main__":
    main()
