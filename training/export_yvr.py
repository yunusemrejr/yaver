#!/usr/bin/env python3
"""YAVER Binary Model (.yvr) and Dynamic LoRA (.ylora) Exporter & Quantizer.

Strictly implements docs/YVR_FORMAT.md:
- Q4_0 (group=32, 18 B/block) for transformer linear projections
- Q8_0 (group=32, 34 B/block) for tied embed_tokens/lm_head and .ylora matrices
- F32 for RMSNorms, Looped Recurrent Core, and 3 Built-in Neural Engines
- Embedded binary byte-level BPE tokenizer from SmolLM3 tokenizer.json
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ALIGN = 64
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_0 = 2
DTYPE_Q4_0 = 3


def align64(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def pad_to_64(buf: bytearray) -> None:
    rem = len(buf) % ALIGN
    if rem:
        buf.extend(b"\x00" * (ALIGN - rem))


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array along last axis into Q8_0 blocks (group 32, 34 B/block)."""
    w = np.ascontiguousarray(arr, dtype=np.float32)
    assert w.shape[-1] % 32 == 0, f"Last dim {w.shape[-1]} must be divisible by 32"
    blocks = w.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales_f32 = max_abs / 127.0
    scales_f16 = scales_f32.astype(np.float16)
    inv_scales = np.where(scales_f16.astype(np.float32) > 0, 1.0 / scales_f16.astype(np.float32), 0.0)
    qs = np.clip(np.rint(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(arr: np.ndarray) -> bytes:
    """Quantize float32 array along last axis into Q4_0 blocks (group 32, 18 B/block).

    Layout matches ggml Q4_0 for AVX2 nibble unpack:
      lo nibble of qs[j] = element j (0..15) + 8
      hi nibble of qs[j] = element j+16 (16..31) + 8
    """
    w = np.ascontiguousarray(arr, dtype=np.float32)
    assert w.shape[-1] % 32 == 0, f"Last dim {w.shape[-1]} must be divisible by 32"
    blocks = w.reshape(-1, 32)
    max_abs = np.max(np.abs(blocks), axis=1)
    scales_f32 = max_abs / 7.0
    scales_f16 = scales_f32.astype(np.float16)
    inv_scales = np.where(scales_f16.astype(np.float32) > 0, 1.0 / scales_f16.astype(np.float32), 0.0)
    q_signed = np.clip(np.rint(blocks * inv_scales[:, None]), -8, 7).astype(np.int16)
    q_u = (q_signed + 8).astype(np.uint8)  # 0..15
    packed = (q_u[:, :16] & 0x0F) | ((q_u[:, 16:] & 0x0F) << 4)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def _gpt2_unicode_to_byte() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def pack_tokenizer_binary(tokenizer_json_path: Path, vocab_size: int) -> bytes:
    """Pack HuggingFace byte-level BPE tokenizer.json into compact YTOK binary."""
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        tok = json.load(f)

    u2b = _gpt2_unicode_to_byte()
    vocab: Dict[str, int] = tok["model"]["vocab"]
    added: List[dict] = tok.get("added_tokens", [])

    id_to_bytes: List[bytes] = [b""] * vocab_size
    for piece, tid in vocab.items():
        if 0 <= tid < vocab_size:
            raw = bytes(u2b[ch] for ch in piece if ch in u2b)
            id_to_bytes[tid] = raw

    specials: List[Tuple[int, bytes]] = []
    for item in added:
        tid = int(item["id"])
        content_bytes = item["content"].encode("utf-8")
        if 0 <= tid < vocab_size:
            id_to_bytes[tid] = content_bytes
        specials.append((tid, content_bytes))

    merges_raw = tok["model"].get("merges", [])
    merges: List[Tuple[int, int, int]] = []
    for m in merges_raw:
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a, b = parts
        else:
            a, b = m[0], m[1]
        ab = a + b
        if a in vocab and b in vocab and ab in vocab:
            merges.append((vocab[a], vocab[b], vocab[ab]))

    buf = bytearray()
    buf.extend(struct.pack("<4I", 0x59544F4B, vocab_size, len(merges), len(specials)))
    for b in id_to_bytes:
        buf.extend(struct.pack("<H", len(b)))
        buf.extend(b)
    for l_id, r_id, m_id in merges:
        buf.extend(struct.pack("<3I", l_id, r_id, m_id))
    for tid, sb in specials:
        buf.extend(struct.pack("<IH", tid, len(sb)))
        buf.extend(sb)
    return bytes(buf)


def _pack_tensor_entry(
    name: str, dtype: int, shape: Tuple[int, ...], offset: int, nbytes: int
) -> bytes:
    name_b = name.encode("utf-8")[:63]
    name_padded = name_b + b"\x00" * (64 - len(name_b))
    s = list(shape) + [0] * (4 - len(shape))
    return struct.pack(
        "<64sII4IQQ24s",
        name_padded,
        dtype,
        len(shape),
        s[0],
        s[1],
        s[2],
        s[3],
        offset,
        nbytes,
        b"\x00" * 24,
    )


def write_yvr_model(
    out_path: Path,
    cfg: dict,
    metadata: dict,
    tokenizer_bytes: bytes,
    tensors: List[Tuple[str, int, Tuple[int, ...], bytes]],
    loop_start: int = 14,
    loop_end: int = 20,
    max_loop_steps: int = 2,
    max_context: int = 4096,
    sink_tokens: int = 64,
) -> int:
    """Write a complete 64-byte-aligned .yvr file using streaming disk writes."""
    meta_bytes = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")

    header_size = 4096
    metadata_offset = header_size
    metadata_size = len(meta_bytes)

    tokenizer_offset = align64(metadata_offset + metadata_size)
    tokenizer_size = len(tokenizer_bytes)

    tensor_index_offset = align64(tokenizer_offset + tokenizer_size)
    tensor_count = len(tensors)
    tensor_index_size = tensor_count * 128

    tensor_data_offset = align64(tensor_index_offset + tensor_index_size)

    # Precompute offsets
    entries = bytearray()
    cursor = tensor_data_offset
    for name, dtype, shape, payload in tensors:
        entries.extend(_pack_tensor_entry(name, dtype, shape, cursor, len(payload)))
        cursor = align64(cursor + len(payload))
    total_file_size = cursor

    no_rope = cfg.get("no_rope_layers", [1, 1, 1, 0] * 9)
    no_rope_arr = bytes((no_rope + [1] * 64)[:64])

    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    hdr = struct.pack(
        "<8s11Iff64s3I10iI4x8Q",
        b"YVR1MOD\x00",
        1,  # version
        0x7,  # flags: loop_core | neural_engines | tokenizer
        int(cfg["vocab_size"]),
        int(cfg["hidden_size"]),
        int(cfg["intermediate_size"]),
        int(cfg["num_hidden_layers"]),
        int(cfg["num_attention_heads"]),
        int(cfg["num_key_value_heads"]),
        int(head_dim),
        int(max_context),
        int(sink_tokens),
        float(cfg.get("rms_norm_eps", 1e-6)),
        float(cfg.get("rope_theta", 5000000.0)),
        no_rope_arr,
        int(loop_start),
        int(loop_end),
        int(max_loop_steps),
        128000,  # bos
        128012,  # eos (<|im_end|>)
        128011,  # im_start
        128012,  # im_end
        128002,  # think_start
        128003,  # think_end
        128015,  # tool_call_start
        128016,  # tool_call_end
        128013,  # tool_resp_start
        128014,  # tool_resp_end
        0,       # pad0
        metadata_offset,
        metadata_size,
        tokenizer_offset,
        tokenizer_size,
        tensor_index_offset,
        tensor_count,
        tensor_data_offset,
        total_file_size,
    )
    assert len(hdr) == 248, f"Header struct size mismatch: {len(hdr)}"
    hdr_full = hdr + b"\x00" * (header_size - len(hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr_full)
        f.write(meta_bytes)
        f.write(b"\x00" * (tokenizer_offset - f.tell()))
        f.write(tokenizer_bytes)
        f.write(b"\x00" * (tensor_index_offset - f.tell()))
        f.write(entries)
        f.write(b"\x00" * (tensor_data_offset - f.tell()))
        for _, _, _, payload in tensors:
            f.write(payload)
            rem = len(payload) % ALIGN
            if rem:
                f.write(b"\x00" * (ALIGN - rem))
        assert f.tell() == total_file_size
    return total_file_size


def write_ylora_adapter(
    out_path: Path,
    name: str,
    description: str,
    rank: int,
    alpha: float,
    num_layers: int,
    tensors: List[Tuple[str, int, Tuple[int, ...], bytes]],
) -> int:
    """Write a hot-swappable .ylora Dynamic LoRA adapter file."""
    header_size = 512
    tensor_index_offset = header_size
    tensor_count = len(tensors)
    tensor_data_offset = align64(tensor_index_offset + tensor_count * 128)

    entries = bytearray()
    cursor = tensor_data_offset
    for tname, dtype, shape, payload in tensors:
        entries.extend(_pack_tensor_entry(tname, dtype, shape, cursor, len(payload)))
        cursor = align64(cursor + len(payload))

    name_b = name.encode("utf-8")[:47]
    desc_b = description.encode("utf-8")[:127]
    hdr = struct.pack(
        "<8sI48s128sIfIIQQ",
        b"YVR1LOR\x00",
        1,
        name_b + b"\x00" * (48 - len(name_b)),
        desc_b + b"\x00" * (128 - len(desc_b)),
        int(rank),
        float(alpha),
        int(num_layers),
        int(tensor_count),
        int(tensor_index_offset),
        int(tensor_data_offset),
    )
    assert len(hdr) == 220, f"LoRA header size mismatch: {len(hdr)}"
    hdr_full = hdr + b"\x00" * (header_size - len(hdr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr_full)
        f.write(entries)
        f.write(b"\x00" * (tensor_data_offset - f.tell()))
        for _, _, _, payload in tensors:
            f.write(payload)
            rem = len(payload) % ALIGN
            if rem:
                f.write(b"\x00" * (ALIGN - rem))
    return cursor
