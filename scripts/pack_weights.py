#!/usr/bin/env python3
"""
Streaming Offline Weight Packer for Qwen/Qwen3.5-4B -> model.bin (Q4 SoA).

Features:
- Stream-reads safetensors via mmap() tensor-by-tensor (< 250 MB host RAM).
- Drops all vision encoder (model.visual.*) and MTP (mtp.*) weights.
- Concatenates shared-input projections:
  - DeltaNet: [in_proj_qkv; in_proj_z] (Q4), [in_proj_a; in_proj_b] (FP16)
  - Full Attn: [q_proj; k_proj; v_proj] (Q4)
  - FFN: [gate_proj; up_proj] (Q4)
- Quantizes linear weights & tied embed_tokens to Q4 Structure-of-Arrays (SoA):
  - 8 symmetric 4-bit weights packed per uint32_t (nibble u = q + 8, q in [-8, 7])
  - Separate contiguous fp16 scale array (1 scale per 32 weights, Q4_0 signed max/-8)
- Aligns header and every tensor's weight/scale offset to 128-byte boundaries.
- Runs a round-trip dequantization verification check on sample rows & blocks.
"""

import argparse
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np

# Must match src/config.h exactly
QWEN_MAGIC = 0x35335751
QWEN_FORMAT_VERSION = 1
HIDDEN_DIM = 2560
FFN_DIM = 9216
NUM_LAYERS = 32
VOCAB_SIZE = 248320

DN_NUM_K_HEADS = 16
DN_NUM_V_HEADS = 32
DN_HEAD_DIM = 128
DN_KEY_DIM = 2048
DN_VAL_DIM = 4096
DN_QKV_DIM = 8192
DN_QKVZ_DIM = 12288
DN_CONV_KERNEL = 4

ATTN_NUM_Q_HEADS = 16
ATTN_NUM_KV_HEADS = 4
ATTN_HEAD_DIM = 256
ATTN_QGATE_DIM = 8192
ATTN_KV_DIM = 1024
ATTN_QKV_DIM = 10240

Q4_GROUP_SIZE = 32
ALIGN_BYTES = 128

# Struct formats matching src/config.h
Q4_DESC_FMT = "<QQII"      # 24 bytes: q_offset, s_offset, rows, cols
RAW_DESC_FMT = "<QII"      # 16 bytes: offset, count, elem_bytes
LAYER_DESC_FMT = (
    "<II"                  # is_full_attn, attn_idx
    + "QII" * 2            # input_layernorm, post_attention_layernorm
    + "QQII" * 2           # mlp_gate_up, mlp_down
    + "QQII" * 2           # dn_in_proj_qkvz, dn_out_proj
    + "QII" * 5            # dn_in_proj_ab, dn_conv1d, dn_A_log, dn_dt_bias, dn_norm
    + "QQII" * 2           # attn_qkv, attn_o_proj
    + "QII" * 2            # attn_q_norm, attn_k_norm
)
HEADER_PREFIX_FMT = "<IIIIIIQ" + "QQII" + "QII"


def align_up(x: int, align: int = ALIGN_BYTES) -> int:
    return (x + align - 1) & ~(align - 1)


class SafetensorsReader:
    """Zero-copy mmap safetensors reader supporting BF16, F16, F32."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r") as f:
                idx = json.load(f)
            self.weight_map = idx["weight_map"]
            shard_names = sorted(set(self.weight_map.values()))
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors or index found in {model_dir}")
            shard_names = ["model.safetensors"]
            self.weight_map = None

        self.shards = {}
        for name in shard_names:
            p = model_dir / name
            if not p.exists():
                raise FileNotFoundError(f"Missing shard: {p}")
            fp = open(p, "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            header_len = struct.unpack("<Q", mm[:8])[0]
            header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
            data_start = 8 + header_len
            self.shards[name] = (fp, mm, header, data_start)
            if self.weight_map is None:
                self.weight_map = {k: name for k in header.keys() if k != "__metadata__"}

    def close(self):
        for fp, mm, _, _ in self.shards.values():
            mm.close()
            fp.close()
        self.shards.clear()

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def get_meta(self, name: str):
        shard_name = self.weight_map[name]
        _, _, header, data_start = self.shards[shard_name]
        meta = header[name]
        return shard_name, meta["dtype"], tuple(meta["shape"]), meta["data_offsets"], data_start

    def read_tensor_f32(self, name: str, row_slice=None) -> np.ndarray:
        """Read tensor (or a slice along axis 0) as float32 numpy array."""
        shard_name, dtype, shape, offsets, data_start = self.get_meta(name)
        _, mm, _, _ = self.shards[shard_name]
        start, end = offsets
        bstart = data_start + start

        elem_size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        if row_slice is not None:
            r0, r1 = row_slice
            stride_elems = 1
            for d in shape[1:]:
                stride_elems *= d
            byte_off = bstart + r0 * stride_elems * elem_size
            byte_len = (r1 - r0) * stride_elems * elem_size
            buf = mm[byte_off : byte_off + byte_len]
            out_shape = (r1 - r0,) + shape[1:]
        else:
            buf = mm[bstart : data_start + end]
            out_shape = shape

        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(out_shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(out_shape).astype(np.float32)
        elif dtype == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(out_shape).copy()
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")


def quantize_q4_soa_chunk(w_f32: np.ndarray):
    """
    Quantize a 2D float32 array [rows, cols] (cols % 32 == 0) into Q4 SoA:
    - q_u32: uint32 [rows, cols // 8], 8 symmetric 4-bit nibbles (u = q + 8 in [0, 15])
    - scales: float16 [rows, cols // 32], Q4_0 signed scale = vmax / -8.0
    """
    rows, cols = w_f32.shape
    assert cols % Q4_GROUP_SIZE == 0, f"cols={cols} must be multiple of {Q4_GROUP_SIZE}"
    groups = cols // Q4_GROUP_SIZE

    blocks = w_f32.reshape(rows, groups, Q4_GROUP_SIZE)
    abs_blocks = np.abs(blocks)
    max_idx = np.argmax(abs_blocks, axis=2)  # [rows, groups]
    rr = np.arange(rows)[:, None]
    gg = np.arange(groups)[None, :]
    vmax = blocks[rr, gg, max_idx]  # signed max-abs value

    scales_f32 = np.where(vmax != 0.0, vmax / -8.0, 0.0)
    scales_f16 = scales_f32.astype(np.float16)
    scales_q = scales_f16.astype(np.float32)[..., None]

    inv_scales = np.where(scales_q != 0.0, 1.0 / scales_q, 0.0)
    q = np.clip(np.round(blocks * inv_scales), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint32)  # [rows, groups, 32] in 0..15

    # Pack 8 consecutive nibbles into each uint32 (LSB = index 0)
    u = u.reshape(rows, cols // 8, 8)
    packed = (
        u[:, :, 0]
        | (u[:, :, 1] << 4)
        | (u[:, :, 2] << 8)
        | (u[:, :, 3] << 12)
        | (u[:, :, 4] << 16)
        | (u[:, :, 5] << 20)
        | (u[:, :, 6] << 24)
        | (u[:, :, 7] << 28)
    ).astype(np.uint32)

    return packed, scales_f16


def dequantize_q4_soa(packed_u32: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Round-trip dequantize Q4 SoA back to float32 for verification."""
    rows, words = packed_u32.shape
    cols = words * 8
    u = np.empty((rows, words, 8), dtype=np.int32)
    for i in range(8):
        u[:, :, i] = (packed_u32 >> (4 * i)) & 0xF
    q = (u - 8).reshape(rows, cols // Q4_GROUP_SIZE, Q4_GROUP_SIZE).astype(np.float32)
    s = scales_f16.astype(np.float32)[..., None]
    return (q * s).reshape(rows, cols)


class BinWriter:
    """Writes 128-byte aligned tensors to model.bin and records offsets."""

    def __init__(self, path: Path, header_reserve_bytes: int):
        self.fp = open(path, "wb+")
        self.header_size = align_up(header_reserve_bytes, ALIGN_BYTES)
        self.fp.write(b"\x00" * self.header_size)
        self.cursor = self.header_size

    def _pad_to_align(self):
        aligned = align_up(self.cursor, ALIGN_BYTES)
        if aligned > self.cursor:
            self.fp.write(b"\x00" * (aligned - self.cursor))
            self.cursor = aligned

    def write_raw(self, arr: np.ndarray):
        self._pad_to_align()
        offset = self.cursor
        data = np.ascontiguousarray(arr).tobytes()
        self.fp.write(data)
        self.cursor += len(data)
        return (offset, arr.size, arr.dtype.itemsize)

    def write_q4_list(self, reader: SafetensorsReader, tensor_names, expected_shape_list, chunk_rows=4096):
        """
        Stream one or more vertically-concatenated 2D tensors to Q4 SoA on disk:
        writes contiguous packed uint32 weights first, then contiguous fp16 scales.
        Uses bounded host memory via row chunking.
        """
        total_rows = sum(s[0] for s in expected_shape_list)
        cols = expected_shape_list[0][1]
        for s in expected_shape_list:
            assert s[1] == cols

        # Verify actual shapes before streaming
        for name, exp_shape in zip(tensor_names, expected_shape_list):
            _, _, shape, _, _ = reader.get_meta(name)
            assert shape == exp_shape, f"Shape mismatch for {name}: got {shape}, expected {exp_shape}"

        self._pad_to_align()
        q_offset = self.cursor
        q_bytes = total_rows * (cols // 8) * 4

        # Reserve Q bytes by writing chunks directly, then append scales to temp or seek
        # Because total scale size per tensor is small (<= 40 MB even for embed_tokens),
        # we can pre-allocate scale buffer or write Q sequentially and scales sequentially!
        scales_chunks = []
        for name, (rows, _) in zip(tensor_names, expected_shape_list):
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                w = reader.read_tensor_f32(name, row_slice=(r0, r1))
                q_u32, s_f16 = quantize_q4_soa_chunk(w)
                self.fp.write(np.ascontiguousarray(q_u32).tobytes())
                self.cursor += q_u32.nbytes
                scales_chunks.append(s_f16)

        assert self.cursor - q_offset == q_bytes
        self._pad_to_align()
        s_offset = self.cursor
        for s_f16 in scales_chunks:
            self.fp.write(np.ascontiguousarray(s_f16).tobytes())
            self.cursor += s_f16.nbytes

        return (q_offset, s_offset, total_rows, cols)

    def finalize(self, header_bytes: bytes):
        self._pad_to_align()
        total_bytes = self.cursor
        assert len(header_bytes) <= self.header_size
        self.fp.seek(0)
        self.fp.write(header_bytes)
        self.fp.flush()
        self.fp.close()
        return total_bytes


def verify_packed_file(out_path: Path, reader: SafetensorsReader, sample_tensors):
    """Round-trip dequantization check on packed Q4 SoA tensors from model.bin."""
    with open(out_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        header_base = struct.unpack_from("<IIIIIIQ", mm, 0)
        magic, ver, hdim, fdim, nlay, vvocab, total_bytes = header_base
        assert magic == QWEN_MAGIC and ver == QWEN_FORMAT_VERSION
        assert hdim == HIDDEN_DIM and fdim == FFN_DIM and nlay == NUM_LAYERS and vvocab == VOCAB_SIZE
        assert total_bytes == out_path.stat().st_size

        for label, sf_name, q_off, s_off, row_start, rows, cols in sample_tensors:
            assert q_off % ALIGN_BYTES == 0, f"{label} q_off not 128B aligned"
            assert s_off % ALIGN_BYTES == 0, f"{label} s_off not 128B aligned"
            q_bytes = rows * (cols // 8) * 4
            s_bytes = rows * (cols // 32) * 2
            q_u32 = np.frombuffer(mm[q_off : q_off + q_bytes], dtype=np.uint32).reshape(rows, cols // 8)
            s_f16 = np.frombuffer(mm[s_off : s_off + s_bytes], dtype=np.float16).reshape(rows, cols // 32)
            deq = dequantize_q4_soa(q_u32, s_f16)
            ref = reader.read_tensor_f32(sf_name, row_slice=(row_start, row_start + rows))
            cos = float(np.sum(deq * ref) / (np.linalg.norm(deq) * np.linalg.norm(ref) + 1e-12))
            max_err = float(np.max(np.abs(deq - ref)))
            print(f"  [verify] {label:32s}: cos={cos:.6f}, max_abs_err={max_err:.5f}")
            assert cos > 0.985, f"Low cosine similarity on {label}: {cos}"
        mm.close()


def main():
    parser = argparse.ArgumentParser(description="Pack Qwen3.5-4B safetensors into 128B-aligned Q4 SoA model.bin")
    parser.add_argument("--model-dir", type=Path, default=Path("models/qwen3.5-4b"))
    parser.add_argument("--output", type=Path, default=Path("models/qwen3.5-4b/model.bin"))
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Opening safetensors from {args.model_dir} ...")
    reader = SafetensorsReader(args.model_dir)

    header_size = struct.calcsize(HEADER_PREFIX_FMT) + NUM_LAYERS * struct.calcsize(LAYER_DESC_FMT)
    tmp_out = args.output.with_suffix(".bin.tmp")
    writer = BinWriter(tmp_out, header_size)

    # 1. Global tensors
    print("Packing embed_tokens [248320, 2560] -> Q4 SoA (streaming chunks)...")
    embed_desc = writer.write_q4_list(
        reader,
        ["model.language_model.embed_tokens.weight"],
        [(VOCAB_SIZE, HIDDEN_DIM)],
        chunk_rows=4096,
    )

    final_norm = reader.read_tensor_f32("model.language_model.norm.weight")
    assert final_norm.shape == (HIDDEN_DIM,)
    final_norm_desc = writer.write_raw(final_norm.astype(np.float16))

    # 2. 32 Transformer Layers
    layer_descs = []
    dn_count = 0
    attn_count = 0
    verify_samples = [
        ("embed_tokens[:256]", "model.language_model.embed_tokens.weight", embed_desc[0], embed_desc[1], 0, 256, HIDDEN_DIM),
    ]

    for i in range(NUM_LAYERS):
        prefix = f"model.language_model.layers.{i}"
        is_full_attn = 1 if (i % 4 == 3) else 0
        if is_full_attn:
            attn_idx = attn_count
            attn_count += 1
        else:
            attn_idx = dn_count
            dn_count += 1

        in_norm = reader.read_tensor_f32(f"{prefix}.input_layernorm.weight")
        post_norm = reader.read_tensor_f32(f"{prefix}.post_attention_layernorm.weight")
        assert in_norm.shape == (HIDDEN_DIM,) and post_norm.shape == (HIDDEN_DIM,)
        in_norm_desc = writer.write_raw(in_norm.astype(np.float16))
        post_norm_desc = writer.write_raw(post_norm.astype(np.float16))

        # FFN: concatenate [gate_proj; up_proj] -> [18432, 2560]
        mlp_gate_up_desc = writer.write_q4_list(
            reader,
            [f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight"],
            [(FFN_DIM, HIDDEN_DIM), (FFN_DIM, HIDDEN_DIM)],
        )
        mlp_down_desc = writer.write_q4_list(
            reader,
            [f"{prefix}.mlp.down_proj.weight"],
            [(HIDDEN_DIM, FFN_DIM)],
        )

        if not is_full_attn:
            dn_qkvz_desc = writer.write_q4_list(
                reader,
                [f"{prefix}.linear_attn.in_proj_qkv.weight", f"{prefix}.linear_attn.in_proj_z.weight"],
                [(DN_QKV_DIM, HIDDEN_DIM), (DN_VAL_DIM, HIDDEN_DIM)],
            )
            dn_out_desc = writer.write_q4_list(
                reader,
                [f"{prefix}.linear_attn.out_proj.weight"],
                [(HIDDEN_DIM, DN_VAL_DIM)],
            )
            in_a = reader.read_tensor_f32(f"{prefix}.linear_attn.in_proj_a.weight")
            in_b = reader.read_tensor_f32(f"{prefix}.linear_attn.in_proj_b.weight")
            assert in_a.shape == (DN_NUM_V_HEADS, HIDDEN_DIM)
            assert in_b.shape == (DN_NUM_V_HEADS, HIDDEN_DIM)
            dn_ab_desc = writer.write_raw(np.concatenate([in_a, in_b], axis=0).astype(np.float16))

            conv1d = reader.read_tensor_f32(f"{prefix}.linear_attn.conv1d.weight")
            assert conv1d.shape == (DN_QKV_DIM, 1, DN_CONV_KERNEL)
            dn_conv_desc = writer.write_raw(conv1d.reshape(DN_QKV_DIM, DN_CONV_KERNEL).astype(np.float16))

            a_log = reader.read_tensor_f32(f"{prefix}.linear_attn.A_log")
            dt_bias = reader.read_tensor_f32(f"{prefix}.linear_attn.dt_bias")
            dn_norm = reader.read_tensor_f32(f"{prefix}.linear_attn.norm.weight")
            assert a_log.shape == (DN_NUM_V_HEADS,)
            assert dt_bias.shape == (DN_NUM_V_HEADS,)
            assert dn_norm.shape == (DN_HEAD_DIM,)
            dn_a_log_desc = writer.write_raw(a_log.astype(np.float32))
            dn_dt_desc = writer.write_raw(dt_bias.astype(np.float32))
            dn_norm_desc = writer.write_raw(dn_norm.astype(np.float16))

            attn_qkv_desc = (0, 0, 0, 0)
            attn_o_desc = (0, 0, 0, 0)
            attn_qn_desc = (0, 0, 0)
            attn_kn_desc = (0, 0, 0)

            if i == 0:
                verify_samples.append(("layer0.dn_out_proj", f"{prefix}.linear_attn.out_proj.weight", dn_out_desc[0], dn_out_desc[1], 0, HIDDEN_DIM, DN_VAL_DIM))
        else:
            attn_qkv_desc = writer.write_q4_list(
                reader,
                [
                    f"{prefix}.self_attn.q_proj.weight",
                    f"{prefix}.self_attn.k_proj.weight",
                    f"{prefix}.self_attn.v_proj.weight",
                ],
                [
                    (ATTN_QGATE_DIM, HIDDEN_DIM),
                    (ATTN_KV_DIM, HIDDEN_DIM),
                    (ATTN_KV_DIM, HIDDEN_DIM),
                ],
            )
            attn_o_desc = writer.write_q4_list(
                reader,
                [f"{prefix}.self_attn.o_proj.weight"],
                [(HIDDEN_DIM, ATTN_NUM_Q_HEADS * ATTN_HEAD_DIM)],
            )
            qn = reader.read_tensor_f32(f"{prefix}.self_attn.q_norm.weight")
            kn = reader.read_tensor_f32(f"{prefix}.self_attn.k_norm.weight")
            assert qn.shape == (ATTN_HEAD_DIM,) and kn.shape == (ATTN_HEAD_DIM,)
            attn_qn_desc = writer.write_raw(qn.astype(np.float16))
            attn_kn_desc = writer.write_raw(kn.astype(np.float16))

            dn_qkvz_desc = (0, 0, 0, 0)
            dn_out_desc = (0, 0, 0, 0)
            dn_ab_desc = (0, 0, 0)
            dn_conv_desc = (0, 0, 0)
            dn_a_log_desc = (0, 0, 0)
            dn_dt_desc = (0, 0, 0)
            dn_norm_desc = (0, 0, 0)

            if i == 3:
                verify_samples.append(("layer3.attn_o_proj", f"{prefix}.self_attn.o_proj.weight", attn_o_desc[0], attn_o_desc[1], 0, HIDDEN_DIM, 4096))

        if i == 31:
            verify_samples.append(("layer31.mlp_down", f"{prefix}.mlp.down_proj.weight", mlp_down_desc[0], mlp_down_desc[1], 0, HIDDEN_DIM, FFN_DIM))

        layer_descs.append((
            is_full_attn, attn_idx,
            *in_norm_desc, *post_norm_desc,
            *mlp_gate_up_desc, *mlp_down_desc,
            *dn_qkvz_desc, *dn_out_desc,
            *dn_ab_desc, *dn_conv_desc, *dn_a_log_desc, *dn_dt_desc, *dn_norm_desc,
            *attn_qkv_desc, *attn_o_desc,
            *attn_qn_desc, *attn_kn_desc,
        ))
        print(f"  Packed layer {i:2d}/31 ({'FullAttn' if is_full_attn else 'DeltaNet'})")

    # Pad file and write final header
    writer._pad_to_align()
    total_file_bytes = writer.cursor
    header_bytes = bytearray()
    header_bytes += struct.pack(
        HEADER_PREFIX_FMT,
        QWEN_MAGIC, QWEN_FORMAT_VERSION, HIDDEN_DIM, FFN_DIM, NUM_LAYERS, VOCAB_SIZE,
        total_file_bytes, *embed_desc, *final_norm_desc,
    )
    for ld in layer_descs:
        header_bytes += struct.pack(LAYER_DESC_FMT, *ld)

    writer.finalize(bytes(header_bytes))
    os.replace(tmp_out, args.output)
    elapsed = time.time() - t0
    size_gb = total_file_bytes / 1e9
    size_gib = total_file_bytes / (1024**3)
    print(f"Done in {elapsed:.1f}s -> {args.output} ({total_file_bytes:,} bytes | {size_gb:.3f} GB | {size_gib:.3f} GiB)")
    assert size_gb <= 2.4, f"Exceeded 2.4 GB ceiling: {size_gb:.3f} GB"

    if not args.skip_verify:
        print("Running round-trip Q4 dequantization verification...")
        verify_packed_file(args.output, reader, verify_samples)

    reader.close()


if __name__ == "__main__":
    main()
