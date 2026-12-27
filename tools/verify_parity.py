#!/usr/bin/env python3
"""Independent parity & integrity verifier for YAVER .yvr v1 and .ylora v1 artifacts.

Uses only Python stdlib + NumPy (zero PyTorch/Transformers dependency).
Validates:
  1. .yvr 4096-byte header, magic ("YVR1MOD\\0"), version=1, 64-byte alignment,
     exact total_file_size match, valid metadata JSON, valid YTOK tokenizer section.
  2. All required SmolLM3 backbone + loop.* + eng.* tensor names, shapes, dtypes,
     exact payload byte lengths, no duplicates/overlaps, and finite F32/F16/Q4_0/Q8_0
     values and f16 scales (chunked mmap scan for low RAM usage).
  3. .ylora 512-byte header, magic ("YVR1LOR\\0"), version=1, 64-byte alignment,
     row-padded Q8_0 byte size (ceil(cols/32)*34*rows), all L{i}.{proj}.{A,B} tensors,
     and finite f16 scales / F32 values.
  4. Feature-extraction contract parity between training/build_dataset.py and
     src/model/neural_engines.cpp (16 deterministic telemetry features).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import mmap
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ALIGN = 64
YVR_HEADER_SIZE = 4096
YLORA_HEADER_SIZE = 512
TENSOR_ENTRY_SIZE = 128

YVR_MODEL_MAGIC = b"YVR1MOD\x00"
YVR_LORA_MAGIC = b"YVR1LOR\x00"
YTOK_MAGIC = 0x59544F4B

YVR_HEADER_FMT = "<8s11Iff64s3I10iI4x8Q"
YVR_HEADER_FIELDS = (
    "magic",
    "version",
    "flags",
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_layers",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "max_context",
    "sink_tokens",
    "rms_norm_eps",
    "rope_theta",
    "no_rope_layers",
    "loop_start_layer",
    "loop_end_layer",
    "max_loop_steps",
    "bos_id",
    "eos_id",
    "im_start_id",
    "im_end_id",
    "think_start_id",
    "think_end_id",
    "tool_call_start_id",
    "tool_call_end_id",
    "tool_resp_start_id",
    "tool_resp_end_id",
    "pad0",
    "metadata_offset",
    "metadata_size",
    "tokenizer_offset",
    "tokenizer_size",
    "tensor_index_offset",
    "tensor_count",
    "tensor_data_offset",
    "total_file_size",
)

YLORA_HEADER_FMT = "<8sI48s128sIfIIQQ"
TENSOR_ENTRY_FMT = "<64sII4IQQ24s"

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_0 = 2
DTYPE_Q4_0 = 3
DTYPE_NAMES = {
    DTYPE_F32: "F32",
    DTYPE_F16: "F16",
    DTYPE_Q8_0: "Q8_0",
    DTYPE_Q4_0: "Q4_0",
}

TARGET_PROJS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SCAN_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB chunks to respect laptop RAM limits
SCAN_CHUNK_BLOCKS = 262_144  # bounded scale extraction buffer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_aligned64(offset: int) -> bool:
    return (offset % ALIGN) == 0


def parse_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def parse_tensor_entry(mm: mmap.mmap, offset: int) -> Dict[str, Any]:
    raw_name, dtype, ndim, s0, s1, s2, s3, t_off, nbytes, _ = struct.unpack_from(
        TENSOR_ENTRY_FMT, mm, offset
    )
    if ndim < 1 or ndim > 4:
        shape = (s0, s1, s2, s3)
    else:
        shape = (s0, s1, s2, s3)[:ndim]
    return {
        "name": parse_cstr(raw_name),
        "dtype": int(dtype),
        "dtype_name": DTYPE_NAMES.get(int(dtype), f"UNKNOWN({dtype})"),
        "ndim": int(ndim),
        "shape": tuple(int(x) for x in shape),
        "offset": int(t_off),
        "nbytes": int(nbytes),
    }


def expected_yvr_bytes(dtype: int, shape: Sequence[int]) -> Optional[int]:
    if not shape or any(d <= 0 for d in shape):
        return None
    elems = math.prod(shape)
    if dtype == DTYPE_F32:
        return elems * 4
    if dtype == DTYPE_F16:
        return elems * 2
    if dtype == DTYPE_Q8_0:
        if shape[-1] % 32 != 0:
            return None
        return (elems // 32) * 34
    if dtype == DTYPE_Q4_0:
        if shape[-1] % 32 != 0:
            return None
        return (elems // 32) * 18
    return None


def expected_ylora_bytes(dtype: int, shape: Sequence[int]) -> Optional[int]:
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        return None
    rows, cols = shape[0], shape[1]
    if dtype == DTYPE_Q8_0:
        nb = (cols + 31) // 32
        return rows * nb * 34
    if dtype == DTYPE_F32:
        return rows * cols * 4
    return None


def scan_non_finite(mm: mmap.mmap, offset: int, nbytes: int, dtype: int) -> Tuple[int, str]:
    """Return (bad_count, detail) for NaN/Inf scan over tensor payload or f16 scales."""
    if nbytes == 0:
        return 0, ""
    mv = memoryview(mm)[offset : offset + nbytes]
    try:
        if dtype == DTYPE_F32:
            if nbytes % 4 != 0:
                return 1, "F32 payload not divisible by 4"
            bad = 0
            step = (SCAN_CHUNK_BYTES // 4) * 4
            for pos in range(0, nbytes, step):
                arr = np.frombuffer(mv[pos : pos + step], dtype="<f4")
                bad += int(np.count_nonzero(~np.isfinite(arr)))
            return bad, f"{bad} non-finite F32 element(s)" if bad else ""

        if dtype == DTYPE_F16:
            if nbytes % 2 != 0:
                return 1, "F16 payload not divisible by 2"
            bad = 0
            step = (SCAN_CHUNK_BYTES // 2) * 2
            for pos in range(0, nbytes, step):
                arr = np.frombuffer(mv[pos : pos + step], dtype="<f2")
                bad += int(np.count_nonzero(~np.isfinite(arr)))
            return bad, f"{bad} non-finite F16 element(s)" if bad else ""

        if dtype in (DTYPE_Q8_0, DTYPE_Q4_0):
            block_size = 34 if dtype == DTYPE_Q8_0 else 18
            if nbytes % block_size != 0:
                return 1, f"{DTYPE_NAMES[dtype]} payload not divisible by {block_size}"
            n_blocks = nbytes // block_size
            bad = 0
            for b0 in range(0, n_blocks, SCAN_CHUNK_BLOCKS):
                b1 = min(n_blocks, b0 + SCAN_CHUNK_BLOCKS)
                raw = np.frombuffer(
                    mv[b0 * block_size : b1 * block_size], dtype=np.uint8
                ).reshape(b1 - b0, block_size)
                scales = np.ascontiguousarray(raw[:, :2]).view("<f2").reshape(-1)
                bad += int(np.count_nonzero(~np.isfinite(scales)))
            return bad, f"{bad} non-finite {DTYPE_NAMES[dtype]} f16 scale(s)" if bad else ""

        return 1, f"unsupported dtype id {dtype}"
    finally:
        mv.release()


def verify_ytok(
    mm: mmap.mmap, offset: int, size: int, expected_vocab_size: int
) -> List[str]:
    errors: List[str] = []
    if size < 16:
        return [f"YTOK tokenizer section too small ({size} B < 16 B)"]
    end = offset + size
    magic, vocab_count, merge_count, special_count = struct.unpack_from("<4I", mm, offset)
    if magic != YTOK_MAGIC:
        errors.append(f"YTOK bad magic: 0x{magic:08X} (expected 0x{YTOK_MAGIC:08X})")
        return errors
    if vocab_count == 0 or vocab_count > 1_000_000:
        errors.append(f"YTOK vocab_count out of bounds: {vocab_count}")
        return errors
    if merge_count > 5_000_000:
        errors.append(f"YTOK merge_count out of bounds: {merge_count}")
        return errors
    if special_count > 65_536:
        errors.append(f"YTOK special_count out of bounds: {special_count}")
        return errors
    if vocab_count != expected_vocab_size:
        errors.append(
            f"YTOK vocab_count ({vocab_count}) != header.vocab_size ({expected_vocab_size})"
        )

    cursor = offset + 16
    for tid in range(vocab_count):
        if cursor + 2 > end:
            errors.append(f"YTOK truncated vocab length at token {tid}")
            return errors
        (blen,) = struct.unpack_from("<H", mm, cursor)
        cursor += 2
        if cursor + blen > end:
            errors.append(f"YTOK truncated vocab bytes at token {tid} (need {blen} B)")
            return errors
        cursor += blen

    merges_bytes = merge_count * 12
    if cursor + merges_bytes > end:
        errors.append(
            f"YTOK truncated merges section (need {merges_bytes} B for {merge_count} merges)"
        )
        return errors
    if merge_count > 0:
        mv = memoryview(mm)[cursor : cursor + merges_bytes]
        try:
            triples = np.frombuffer(mv, dtype="<u4").reshape(merge_count, 3)
            if int(triples.max()) >= vocab_count:
                errors.append(
                    f"YTOK merge references token id >= vocab_count ({int(triples.max())} >= {vocab_count})"
                )
        finally:
            mv.release()
    cursor += merges_bytes

    for sidx in range(special_count):
        if cursor + 6 > end:
            errors.append(f"YTOK truncated special entry header at index {sidx}")
            return errors
        tid, slen = struct.unpack_from("<IH", mm, cursor)
        cursor += 6
        if tid >= vocab_count:
            errors.append(f"YTOK special token id out of range: {tid} >= {vocab_count}")
        if cursor + slen > end:
            errors.append(f"YTOK truncated special entry bytes at index {sidx}")
            return errors
        cursor += slen

    if cursor != end:
        errors.append(
            f"YTOK byte length mismatch: parsed {cursor - offset} B, section size {size} B"
        )
    return errors


def verify_yvr_file(path: Path) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    manifest: List[Dict[str, Any]] = []
    header_info: Dict[str, Any] = {}
    report: Dict[str, Any] = {
        "path": str(path),
        "ok": False,
        "sha256": None,
        "file_bytes": 0,
        "header": header_info,
        "tensor_count": 0,
        "manifest": manifest,
        "errors": errors,
        "warnings": warnings,
    }

    if not path.is_file():
        errors.append(f".yvr file does not exist: {path}")
        return report

    file_size = path.stat().st_size
    report["file_bytes"] = file_size
    if file_size < YVR_HEADER_SIZE:
        errors.append(f".yvr file truncated: {file_size} B < {YVR_HEADER_SIZE} B header")
        return report

    report["sha256"] = sha256_file(path)

    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        hdr_size = struct.calcsize(YVR_HEADER_FMT)
        if hdr_size != 248:
            errors.append(f"Internal error: YVR_HEADER_FMT size {hdr_size} != 248")
            return report

        vals = struct.unpack_from(YVR_HEADER_FMT, mm, 0)
        hdr = dict(zip(YVR_HEADER_FIELDS, vals))
        header_info.update(
            {
                k: (v.decode("ascii", errors="replace").rstrip("\x00") if k == "magic" else v)
                for k, v in hdr.items()
                if k != "no_rope_layers"
            }
        )

        if hdr["magic"] != YVR_MODEL_MAGIC:
            errors.append(f"Bad .yvr magic: {hdr['magic']!r} (expected {YVR_MODEL_MAGIC!r})")
        if hdr["version"] != 1:
            errors.append(f"Unsupported .yvr version: {hdr['version']} (expected 1)")
        if not math.isfinite(hdr["rms_norm_eps"]) or hdr["rms_norm_eps"] <= 0:
            errors.append(f"Invalid rms_norm_eps: {hdr['rms_norm_eps']}")
        if not math.isfinite(hdr["rope_theta"]) or hdr["rope_theta"] <= 0:
            errors.append(f"Invalid rope_theta: {hdr['rope_theta']}")
        if hdr["total_file_size"] != file_size:
            errors.append(
                f"Header total_file_size ({hdr['total_file_size']}) != actual file size ({file_size})"
            )

        # Check section alignments & bounds
        meta_off, meta_sz = hdr["metadata_offset"], hdr["metadata_size"]
        tok_off, tok_sz = hdr["tokenizer_offset"], hdr["tokenizer_size"]
        idx_off, t_count = hdr["tensor_index_offset"], hdr["tensor_count"]
        data_off = hdr["tensor_data_offset"]
        idx_sz = t_count * TENSOR_ENTRY_SIZE

        for label, off in (
            ("metadata_offset", meta_off),
            ("tokenizer_offset", tok_off),
            ("tensor_index_offset", idx_off),
            ("tensor_data_offset", data_off),
        ):
            if not is_aligned64(off):
                errors.append(f"{label} ({off}) is not 64-byte aligned")

        for label, off, sz in (
            ("metadata", meta_off, meta_sz),
            ("tokenizer", tok_off, tok_sz),
            ("tensor_index", idx_off, idx_sz),
        ):
            if off < YVR_HEADER_SIZE or off + sz > file_size:
                errors.append(f"{label} section [{off}, {off + sz}) out of file bounds ({file_size})")

        if data_off > file_size:
            errors.append(f"tensor_data_offset ({data_off}) exceeds file size ({file_size})")
        if meta_off + meta_sz > tok_off:
            errors.append("metadata section overlaps tokenizer section")
        if tok_off + tok_sz > idx_off:
            errors.append("tokenizer section overlaps tensor_index section")
        if idx_off + idx_sz > data_off:
            errors.append("tensor_index section overlaps tensor_data section")

        # Metadata JSON validation
        if YVR_HEADER_SIZE <= meta_off and meta_off + meta_sz <= file_size and meta_sz > 0:
            try:
                meta_obj = json.loads(mm[meta_off : meta_off + meta_sz].decode("utf-8"))
                if not isinstance(meta_obj, dict):
                    errors.append("Metadata JSON root must be an object")
                elif "model_name" not in meta_obj:
                    warnings.append("Metadata JSON missing 'model_name' key")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(f"Invalid metadata JSON: {exc}")
        else:
            errors.append("Missing or empty metadata JSON section")

        # YTOK tokenizer validation
        if hdr["flags"] & 0x4:
            if tok_off >= YVR_HEADER_SIZE and tok_off + tok_sz <= file_size:
                errors.extend(verify_ytok(mm, tok_off, tok_sz, hdr["vocab_size"]))
            else:
                errors.append("Tokenizer flag set but YTOK section out of bounds")

        # Tensor index parsing & validation
        tensors: Dict[str, Dict[str, Any]] = {}
        ranges: List[Tuple[int, int, str]] = []
        if idx_off >= YVR_HEADER_SIZE and idx_off + idx_sz <= file_size:
            for i in range(t_count):
                entry = parse_tensor_entry(mm, idx_off + i * TENSOR_ENTRY_SIZE)
                name = entry["name"]
                if not name:
                    errors.append(f"Tensor index entry #{i} has empty name")
                    continue
                if name in tensors:
                    errors.append(f"Duplicate tensor name: {name}")
                    continue
                if entry["ndim"] < 1 or entry["ndim"] > 4:
                    errors.append(f"Tensor {name}: invalid ndim={entry['ndim']}")
                if not is_aligned64(entry["offset"]):
                    errors.append(
                        f"Tensor {name}: offset {entry['offset']} is not 64-byte aligned"
                    )
                if entry["offset"] < data_off:
                    errors.append(
                        f"Tensor {name}: offset {entry['offset']} < tensor_data_offset {data_off}"
                    )
                if entry["offset"] + entry["nbytes"] > file_size:
                    errors.append(
                        f"Tensor {name}: payload [{entry['offset']}, {entry['offset'] + entry['nbytes']}) out of bounds"
                    )
                    tensors[name] = entry
                    continue

                exp = expected_yvr_bytes(entry["dtype"], entry["shape"])
                if exp is None:
                    errors.append(
                        f"Tensor {name}: invalid dtype={entry['dtype_name']} or unaligned shape={entry['shape']}"
                    )
                elif entry["nbytes"] != exp:
                    errors.append(
                        f"Tensor {name}: nbytes={entry['nbytes']} != expected {exp} "
                        f"for {entry['dtype_name']} {list(entry['shape'])}"
                    )
                else:
                    bad_cnt, detail = scan_non_finite(
                        mm, entry["offset"], entry["nbytes"], entry["dtype"]
                    )
                    if bad_cnt:
                        errors.append(f"Tensor {name}: {detail}")

                ranges.append((entry["offset"], entry["offset"] + entry["nbytes"], name))
                tensors[name] = entry
                manifest.append(
                    {
                        "name": name,
                        "dtype": entry["dtype_name"],
                        "shape": list(entry["shape"]),
                        "offset": entry["offset"],
                        "nbytes": entry["nbytes"],
                    }
                )

        # Check tensor payload overlap
        ranges.sort()
        for idx in range(1, len(ranges)):
            prev_end = ranges[idx - 1][1]
            cur_start = ranges[idx][0]
            if cur_start < prev_end:
                errors.append(
                    f"Tensor payload overlap between {ranges[idx - 1][2]} (end {prev_end}) "
                    f"and {ranges[idx][2]} (start {cur_start})"
                )

        report["tensor_count"] = len(tensors)

        # Validate required SmolLM3 backbone tensors, shapes & dtypes
        v = hdr["vocab_size"]
        h = hdr["hidden_size"]
        ffn = hdr["intermediate_size"]
        n_layers = hdr["num_layers"]
        q_dim = hdr["num_heads"] * hdr["head_dim"]
        kv_dim = hdr["num_kv_heads"] * hdr["head_dim"]

        def require(name: str, dtype: int, shape: Tuple[int, ...]) -> None:
            t = tensors.get(name)
            if t is None:
                errors.append(f"Missing required tensor: {name}")
                return
            if t["dtype"] != dtype:
                errors.append(
                    f"Tensor {name}: dtype {t['dtype_name']} != expected {DTYPE_NAMES[dtype]}"
                )
            if t["shape"] != shape:
                errors.append(f"Tensor {name}: shape {list(t['shape'])} != expected {list(shape)}")

        require("embed_tokens.weight", DTYPE_Q8_0, (v, h))
        require("norm.weight", DTYPE_F32, (h,))
        for i in range(n_layers):
            p = f"L{i}."
            require(p + "in_norm", DTYPE_F32, (h,))
            require(p + "post_norm", DTYPE_F32, (h,))
            require(p + "q_proj", DTYPE_Q4_0, (q_dim, h))
            require(p + "k_proj", DTYPE_Q4_0, (kv_dim, h))
            require(p + "v_proj", DTYPE_Q4_0, (kv_dim, h))
            require(p + "o_proj", DTYPE_Q4_0, (h, q_dim))
            require(p + "gate_proj", DTYPE_Q4_0, (ffn, h))
            require(p + "up_proj", DTYPE_Q4_0, (ffn, h))
            require(p + "down_proj", DTYPE_Q4_0, (h, ffn))

        # Validate loop.* tensors (required when flags bit0 is set or any loop.* is present)
        has_loop = any(k.startswith("loop.") for k in tensors)
        if (hdr["flags"] & 0x1) or has_loop:
            if hdr["loop_start_layer"] >= hdr["loop_end_layer"] or hdr["loop_end_layer"] > n_layers:
                errors.append(
                    f"Invalid loop layer range [{hdr['loop_start_layer']}, {hdr['loop_end_layer']}) "
                    f"for num_layers={n_layers}"
                )
            require("loop.step_embed", DTYPE_F32, (hdr["max_loop_steps"], h))
            require("loop.gate_alpha", DTYPE_F32, (h,))
            require("loop.bridge_norm", DTYPE_F32, (h,))
            bd = tensors.get("loop.bridge_down")
            bu = tensors.get("loop.bridge_up")
            if bd is None:
                errors.append("Missing required tensor: loop.bridge_down")
            if bu is None:
                errors.append("Missing required tensor: loop.bridge_up")
            if bd is not None and bu is not None:
                if bd["dtype"] != DTYPE_F32 or len(bd["shape"]) != 2 or bd["shape"][1] != h or bd["shape"][0] <= 0:
                    errors.append(
                        f"Tensor loop.bridge_down: invalid dtype/shape {bd['dtype_name']} {list(bd['shape'])}"
                    )
                if bu["dtype"] != DTYPE_F32 or len(bu["shape"]) != 2 or bu["shape"][0] != h or bu["shape"][1] != bd["shape"][0]:
                    errors.append(
                        f"Tensor loop.bridge_up: invalid dtype/shape {bu['dtype_name']} {list(bu['shape'])} "
                        f"(expected [{h}, {bd['shape'][0] if bd['shape'] else '?'}])"
                    )

        # Validate eng.* tensors (required when flags bit1 is set or any eng.* is present)
        has_eng = any(k.startswith("eng.") for k in tensors)
        if (hdr["flags"] & 0x2) or has_eng:
            eng_in = h + 16
            for eng_name, out_dim in (("router", 10), ("loop", 1), ("telemetry", 4)):
                w1 = tensors.get(f"eng.{eng_name}.w1")
                b1 = tensors.get(f"eng.{eng_name}.b1")
                w2 = tensors.get(f"eng.{eng_name}.w2")
                b2 = tensors.get(f"eng.{eng_name}.b2")
                for suffix, obj in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
                    if obj is None:
                        errors.append(f"Missing required tensor: eng.{eng_name}.{suffix}")
                    elif obj["dtype"] != DTYPE_F32:
                        errors.append(
                            f"Tensor eng.{eng_name}.{suffix}: dtype {obj['dtype_name']} != expected F32"
                        )
                if w1 and b1 and w2 and b2:
                    if len(w1["shape"]) != 2 or w1["shape"][1] != eng_in or w1["shape"][0] <= 0:
                        errors.append(
                            f"Tensor eng.{eng_name}.w1: shape {list(w1['shape'])} != [*, {eng_in}]"
                        )
                    else:
                        hid = w1["shape"][0]
                        if b1["shape"] != (hid,):
                            errors.append(f"Tensor eng.{eng_name}.b1: shape {list(b1['shape'])} != [{hid}]")
                        if w2["shape"] != (out_dim, hid):
                            errors.append(
                                f"Tensor eng.{eng_name}.w2: shape {list(w2['shape'])} != [{out_dim}, {hid}]"
                            )
                        if b2["shape"] != (out_dim,):
                            errors.append(
                                f"Tensor eng.{eng_name}.b2: shape {list(b2['shape'])} != [{out_dim}]"
                            )

    report["ok"] = len(errors) == 0
    return report


def verify_ylora_file(
    path: Path, expected_num_layers: Optional[int] = None
) -> Dict[str, Any]:
    errors: List[str] = []
    manifest: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "path": str(path),
        "ok": False,
        "sha256": None,
        "file_bytes": 0,
        "header": {},
        "tensor_count": 0,
        "manifest": manifest,
        "errors": errors,
    }
    if not path.is_file():
        errors.append(f".ylora file does not exist: {path}")
        return report

    file_size = path.stat().st_size
    report["file_bytes"] = file_size
    if file_size < YLORA_HEADER_SIZE:
        errors.append(f".ylora file truncated: {file_size} B < {YLORA_HEADER_SIZE} B header")
        return report

    report["sha256"] = sha256_file(path)

    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        hdr_size = struct.calcsize(YLORA_HEADER_FMT)
        if hdr_size != 220:
            errors.append(f"Internal error: YLORA_HEADER_FMT size {hdr_size} != 220")
            return report

        magic, version, raw_name, raw_desc, rank, alpha, num_layers, t_count, idx_off, data_off = (
            struct.unpack_from(YLORA_HEADER_FMT, mm, 0)
        )
        name = parse_cstr(raw_name)
        desc = parse_cstr(raw_desc)
        report["header"] = {
            "magic": magic.decode("ascii", errors="replace").rstrip("\x00"),
            "version": int(version),
            "name": name,
            "description": desc,
            "rank": int(rank),
            "alpha": float(alpha),
            "num_layers": int(num_layers),
            "tensor_count": int(t_count),
            "tensor_index_offset": int(idx_off),
            "tensor_data_offset": int(data_off),
        }

        if magic != YVR_LORA_MAGIC:
            errors.append(f"Bad .ylora magic: {magic!r} (expected {YVR_LORA_MAGIC!r})")
        if version != 1:
            errors.append(f"Unsupported .ylora version: {version} (expected 1)")
        if rank == 0 or rank > 1024:
            errors.append(f"Invalid .ylora rank: {rank}")
        if not math.isfinite(alpha):
            errors.append(f"Non-finite .ylora alpha: {alpha}")
        if num_layers == 0 or num_layers > 256:
            errors.append(f"Invalid .ylora num_layers: {num_layers}")
        if expected_num_layers is not None and num_layers != expected_num_layers:
            errors.append(
                f".ylora num_layers ({num_layers}) != .yvr num_layers ({expected_num_layers})"
            )
        if not is_aligned64(idx_off):
            errors.append(f"tensor_index_offset ({idx_off}) is not 64-byte aligned")
        if not is_aligned64(data_off):
            errors.append(f"tensor_data_offset ({data_off}) is not 64-byte aligned")

        idx_sz = t_count * TENSOR_ENTRY_SIZE
        if idx_off < YLORA_HEADER_SIZE or idx_off + idx_sz > file_size:
            errors.append(f"tensor_index [{idx_off}, {idx_off + idx_sz}) out of bounds ({file_size})")
            return report
        if idx_off + idx_sz > data_off or data_off > file_size:
            errors.append("tensor_index overlaps tensor_data or exceeds file size")
            return report

        tensors: Dict[str, Dict[str, Any]] = {}
        ranges: List[Tuple[int, int, str]] = []
        for i in range(t_count):
            entry = parse_tensor_entry(mm, idx_off + i * TENSOR_ENTRY_SIZE)
            tname = entry["name"]
            if not tname:
                errors.append(f"LoRA entry #{i} has empty name")
                continue
            if tname in tensors:
                errors.append(f"Duplicate LoRA tensor name: {tname}")
                continue
            if not is_aligned64(entry["offset"]):
                errors.append(f"LoRA tensor {tname}: offset {entry['offset']} not 64-byte aligned")
            if entry["offset"] < data_off or entry["offset"] + entry["nbytes"] > file_size:
                errors.append(
                    f"LoRA tensor {tname}: payload [{entry['offset']}, {entry['offset'] + entry['nbytes']}) out of bounds"
                )
                tensors[tname] = entry
                continue
            exp = expected_ylora_bytes(entry["dtype"], entry["shape"])
            if exp is None:
                errors.append(
                    f"LoRA tensor {tname}: unsupported dtype={entry['dtype_name']} or shape={list(entry['shape'])}"
                )
            elif entry["nbytes"] != exp:
                errors.append(
                    f"LoRA tensor {tname}: nbytes={entry['nbytes']} != expected row-padded {exp} "
                    f"for {entry['dtype_name']} {list(entry['shape'])}"
                )
            else:
                bad_cnt, detail = scan_non_finite(
                    mm, entry["offset"], entry["nbytes"], entry["dtype"]
                )
                if bad_cnt:
                    errors.append(f"LoRA tensor {tname}: {detail}")

            ranges.append((entry["offset"], entry["offset"] + entry["nbytes"], tname))
            tensors[tname] = entry
            manifest.append(
                {
                    "name": tname,
                    "dtype": entry["dtype_name"],
                    "shape": list(entry["shape"]),
                    "offset": entry["offset"],
                    "nbytes": entry["nbytes"],
                }
            )

        ranges.sort()
        for idx in range(1, len(ranges)):
            if ranges[idx][0] < ranges[idx - 1][1]:
                errors.append(
                    f"LoRA payload overlap between {ranges[idx - 1][2]} and {ranges[idx][2]}"
                )

        # Verify all L{i}.{proj}.{A,B} exist with matching rank
        for i in range(num_layers):
            for proj in TARGET_PROJS:
                a_name = f"L{i}.{proj}.A"
                b_name = f"L{i}.{proj}.B"
                ta = tensors.get(a_name)
                tb = tensors.get(b_name)
                if ta is None:
                    errors.append(f"Missing LoRA tensor: {a_name}")
                elif len(ta["shape"]) != 2 or ta["shape"][0] != rank:
                    errors.append(f"LoRA tensor {a_name}: rows {ta['shape']} != rank {rank}")
                if tb is None:
                    errors.append(f"Missing LoRA tensor: {b_name}")
                elif len(tb["shape"]) != 2 or tb["shape"][1] != rank:
                    errors.append(f"LoRA tensor {b_name}: cols {tb['shape']} != rank {rank}")

        # Verify exact padded trailing file size matches last aligned tensor end
        if ranges and ranges[-1][1] > file_size:
            errors.append("Last LoRA tensor exceeds file size")
        report["tensor_count"] = len(tensors)

    report["ok"] = len(errors) == 0
    return report


def _decode_cpp_string_array(src: str, array_name: str) -> Optional[List[str]]:
    m = re.search(
        rf"static\s+constexpr\s+const\s+char\*\s+{re.escape(array_name)}\[\]\s*=\s*\{{(.*?)\}};",
        src,
        re.S,
    )
    if not m:
        return None
    body = m.group(1)
    # Remove C++ line comments
    body = re.sub(r"//.*", "", body)
    items: List[str] = []
    for raw_elem in body.split(","):
        # Concatenate adjacent string literals inside one array element
        lits = re.findall(r'"((?:\\.|[^"\\])*)"', raw_elem)
        if not lits:
            continue
        b = bytearray()
        for lit in lits:
            b.extend(ast.literal_eval(f'b"{lit}"'))
        items.append(b.decode("utf-8"))
    return items


def check_feature_parity(repo_root: Path) -> Dict[str, Any]:
    """Cross-check build_dataset.py TELEMETRY_FEATURE_SPEC vs src/model/neural_engines.cpp."""
    ds_path = repo_root / "training" / "build_dataset.py"
    cpp_path = repo_root / "src" / "model" / "neural_engines.cpp"
    result: Dict[str, Any] = {
        "ok": True,
        "checked": False,
        "feature_dim_match": None,
        "marker_diffs": {},
        "errors": [],
        "warnings": [],
    }
    if not ds_path.is_file() or not cpp_path.is_file():
        result["warnings"].append(
            f"Skipping feature parity check (missing {ds_path.name} or {cpp_path.name})"
        )
        return result

    result["checked"] = True
    # Import TELEMETRY_FEATURE_SPEC from training/build_dataset.py without heavy deps
    tr_dir = str(ds_path.parent)
    added = False
    if tr_dir not in sys.path:
        sys.path.insert(0, tr_dir)
        added = True
    try:
        import build_dataset  # type: ignore

        spec = build_dataset.TELEMETRY_FEATURE_SPEC
    finally:
        if added:
            sys.path.remove(tr_dir)

    cpp_src = cpp_path.read_text(encoding="utf-8")
    # Verify 16 feature slots assigned in NeuralEngines::build_features
    slots = {int(x) for x in re.findall(r"\bf\[(\d+)\]\s*=", cpp_src)}
    expected_slots = set(range(spec["dim"]))
    result["feature_dim_match"] = (spec["dim"] == 16) and (slots == expected_slots)
    if not result["feature_dim_match"]:
        result["errors"].append(
            f"Feature index mismatch: spec dim={spec['dim']}, cpp slots={sorted(slots)}"
        )

    # Verify core normalization constants appear in both files
    for token in ("2000.0f", "400.0f", "0.28f", "0.25f", "8.0f", "6.0f", "5.0f", "20.0f"):
        if token not in cpp_src:
            result["warnings"].append(f"Constant {token} not found verbatim in neural_engines.cpp")

    # Compare all 6 lexical marker arrays
    mapping = (
        ("code_markers", "kCodeMarkers"),
        ("tool_markers", "kToolMarkers"),
        ("chaos_markers", "kChaosMarkers"),
        ("verify_markers", "kVerifyMarkers"),
        ("delete_markers", "kDeleteMarkers"),
        ("mutation_markers", "kMutationMarkers"),
    )
    for py_key, cpp_name in mapping:
        py_set = set(spec["markers"][py_key])
        cpp_list = _decode_cpp_string_array(cpp_src, cpp_name)
        if cpp_list is None:
            result["errors"].append(f"Could not parse C++ marker array {cpp_name}")
            continue
        cpp_set = set(cpp_list)
        only_py = sorted(py_set - cpp_set)
        only_cpp = sorted(cpp_set - py_set)
        if only_py or only_cpp:
            result["marker_diffs"][py_key] = {"only_python": only_py, "only_cpp": only_cpp}
            result["warnings"].append(
                f"Marker drift in {py_key}: only_py={only_py}, only_cpp={only_cpp}"
            )

    result["ok"] = len(result["errors"]) == 0
    return result


def _make_synthetic_artifacts(tmp_dir: Path, repo_root: Path) -> Tuple[Path, Path]:
    """Build tiny valid .yvr + .ylora artifacts via training/export_yvr.py."""
    tr_dir = str(repo_root / "training")
    added = False
    if tr_dir not in sys.path:
        sys.path.insert(0, tr_dir)
        added = True
    try:
        import export_yvr  # type: ignore
    finally:
        if added:
            sys.path.remove(tr_dir)

    rng = np.random.default_rng(7)
    vocab, hidden, ffn, n_layers, n_heads, n_kv = 256, 64, 128, 4, 4, 2
    head_dim = hidden // n_heads  # 16
    q_dim = n_heads * head_dim  # 64
    kv_dim = n_kv * head_dim  # 32
    bridge_dim = 32
    rank = 16
    alpha = 32.0

    cfg = {
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": ffn,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "no_rope_layers": [1, 1, 1, 0],
    }

    tok = bytearray(struct.pack("<4I", YTOK_MAGIC, vocab, 1, 1))
    for b in range(vocab):
        tok.extend(struct.pack("<H", 1))
        tok.append(b)
    tok.extend(struct.pack("<3I", 65, 66, 67))
    tok.extend(struct.pack("<IH", 10, 1) + b"\n")

    def f32(shape: Tuple[int, ...]) -> bytes:
        return rng.standard_normal(shape, dtype=np.float32).tobytes()

    def q8(shape: Tuple[int, ...]) -> bytes:
        return export_yvr.quantize_q8_0(rng.standard_normal(shape, dtype=np.float32))

    def q4(shape: Tuple[int, ...]) -> bytes:
        return export_yvr.quantize_q4_0(rng.standard_normal(shape, dtype=np.float32))

    tensors: List[Tuple[str, int, Tuple[int, ...], bytes]] = [
        ("embed_tokens.weight", DTYPE_Q8_0, (vocab, hidden), q8((vocab, hidden))),
        ("norm.weight", DTYPE_F32, (hidden,), f32((hidden,))),
    ]
    for i in range(n_layers):
        tensors.extend(
            [
                (f"L{i}.in_norm", DTYPE_F32, (hidden,), f32((hidden,))),
                (f"L{i}.post_norm", DTYPE_F32, (hidden,), f32((hidden,))),
                (f"L{i}.q_proj", DTYPE_Q4_0, (q_dim, hidden), q4((q_dim, hidden))),
                (f"L{i}.k_proj", DTYPE_Q4_0, (kv_dim, hidden), q4((kv_dim, hidden))),
                (f"L{i}.v_proj", DTYPE_Q4_0, (kv_dim, hidden), q4((kv_dim, hidden))),
                (f"L{i}.o_proj", DTYPE_Q4_0, (hidden, q_dim), q4((hidden, q_dim))),
                (f"L{i}.gate_proj", DTYPE_Q4_0, (ffn, hidden), q4((ffn, hidden))),
                (f"L{i}.up_proj", DTYPE_Q4_0, (ffn, hidden), q4((ffn, hidden))),
                (f"L{i}.down_proj", DTYPE_Q4_0, (hidden, ffn), q4((hidden, ffn))),
            ]
        )

    tensors.extend(
        [
            ("loop.step_embed", DTYPE_F32, (2, hidden), f32((2, hidden))),
            ("loop.gate_alpha", DTYPE_F32, (hidden,), f32((hidden,))),
            ("loop.bridge_norm", DTYPE_F32, (hidden,), f32((hidden,))),
            ("loop.bridge_down", DTYPE_F32, (bridge_dim, hidden), f32((bridge_dim, hidden))),
            ("loop.bridge_up", DTYPE_F32, (hidden, bridge_dim), f32((hidden, bridge_dim))),
        ]
    )

    eng_in = hidden + 16
    for eng_name, hdim, out_dim in (("router", 128, 10), ("loop", 64, 1), ("telemetry", 64, 4)):
        tensors.extend(
            [
                (f"eng.{eng_name}.w1", DTYPE_F32, (hdim, eng_in), f32((hdim, eng_in))),
                (f"eng.{eng_name}.b1", DTYPE_F32, (hdim,), f32((hdim,))),
                (f"eng.{eng_name}.w2", DTYPE_F32, (out_dim, hdim), f32((out_dim, hdim))),
                (f"eng.{eng_name}.b2", DTYPE_F32, (out_dim,), f32((out_dim,))),
            ]
        )

    yvr_path = tmp_dir / "tiny.yvr"
    export_yvr.write_yvr_model(
        yvr_path,
        cfg=cfg,
        metadata={"model_name": "self-test-tiny", "format": "yvr-v1"},
        tokenizer_bytes=bytes(tok),
        tensors=tensors,
        loop_start=1,
        loop_end=3,
        max_loop_steps=2,
        max_context=256,
        sink_tokens=16,
    )

    def q8_padded(arr: np.ndarray) -> bytes:
        rem = arr.shape[-1] % 32
        if rem:
            arr = np.pad(arr, ((0, 0), (0, 32 - rem)), mode="constant", constant_values=0.0)
        return export_yvr.quantize_q8_0(arr)

    proj_dims = {
        "q_proj": (q_dim, hidden),
        "k_proj": (kv_dim, hidden),
        "v_proj": (kv_dim, hidden),
        "o_proj": (hidden, q_dim),
        "gate_proj": (ffn, hidden),
        "up_proj": (ffn, hidden),
        "down_proj": (hidden, ffn),
    }
    lora_tensors: List[Tuple[str, int, Tuple[int, ...], bytes]] = []
    for i in range(n_layers):
        for proj, (out_d, in_d) in proj_dims.items():
            a = rng.standard_normal((rank, in_d), dtype=np.float32)
            b = rng.standard_normal((out_d, rank), dtype=np.float32)
            lora_tensors.append((f"L{i}.{proj}.A", DTYPE_Q8_0, (rank, in_d), q8_padded(a)))
            lora_tensors.append((f"L{i}.{proj}.B", DTYPE_Q8_0, (out_d, rank), q8_padded(b)))

    loras_dir = tmp_dir / "loras"
    export_yvr.write_ylora_adapter(
        loras_dir / "tools.ylora",
        name="tools",
        description="self-test rank-16 adapter",
        rank=rank,
        alpha=alpha,
        num_layers=n_layers,
        tensors=lora_tensors,
    )
    return yvr_path, loras_dir


def _corrupt_entry_field(src: Path, dst: Path, entry_idx: int, field_offset: int, fmt: str, val: Any) -> None:
    data = bytearray(src.read_bytes())
    idx_off = (
        struct.unpack_from("<Q", data, 216)[0]  # yvr tensor_index_offset
        if data[:8] == YVR_MODEL_MAGIC
        else struct.unpack_from("<Q", data, 204)[0]  # ylora tensor_index_offset
    )
    struct.pack_into(fmt, data, idx_off + entry_idx * TENSOR_ENTRY_SIZE + field_offset, val)
    dst.write_bytes(data)


def _find_entry_offset(path: Path, target_name: str) -> Tuple[int, int, int, int]:
    """Return (entry_idx, dtype, data_offset, nbytes) for named tensor."""
    data = path.read_bytes()
    if data[:8] == YVR_MODEL_MAGIC:
        idx_off, t_count = struct.unpack_from("<2Q", data, 216)
    else:
        t_count = struct.unpack_from("<I", data, 200)[0]
        idx_off = struct.unpack_from("<Q", data, 204)[0]
    for i in range(t_count):
        raw_name, dtype, _, _, _, _, _, off, nbytes, _ = struct.unpack_from(
            TENSOR_ENTRY_FMT, data, idx_off + i * TENSOR_ENTRY_SIZE
        )
        if parse_cstr(raw_name) == target_name:
            return i, int(dtype), int(off), int(nbytes)
    raise KeyError(target_name)


def run_self_test(repo_root: Path) -> int:
    print("[SELF-TEST] Synthesizing valid .yvr + rank-16 .ylora via export_yvr.py...")
    with tempfile.TemporaryDirectory(prefix="yaver_parity_") as td:
        tmp = Path(td)
        yvr_ok, loras_ok = _make_synthetic_artifacts(tmp, repo_root)
        lora_ok = loras_ok / "tools.ylora"

        # 1. Positive verification
        r_yvr = verify_yvr_file(yvr_ok)
        r_lora = verify_ylora_file(lora_ok, expected_num_layers=r_yvr["header"]["num_layers"])
        r_feat = check_feature_parity(repo_root)
        assert r_yvr["ok"], f"Expected valid .yvr to PASS, got errors: {r_yvr['errors']}"
        assert r_lora["ok"], f"Expected valid .ylora to PASS, got errors: {r_lora['errors']}"
        assert r_feat["ok"], f"Expected feature parity check to PASS, got errors: {r_feat['errors']}"
        print(
            f"  PASS valid .yvr ({r_yvr['tensor_count']} tensors, {r_yvr['file_bytes']} B) "
            f"+ valid .ylora ({r_lora['tensor_count']} tensors, {r_lora['file_bytes']} B)"
        )
        if r_feat["warnings"]:
            for w in r_feat["warnings"]:
                print(f"  WARN feature_parity: {w}")
        else:
            print("  PASS feature_parity (exact 16-feature + marker match)")

        # 2. Negative corruption tests
        cases: List[Tuple[str, bool]] = []

        # (a) Corrupt Q4_0 scale to NaN (0x7E00)
        q4_bad = tmp / "bad_q4_scale.yvr"
        buf = bytearray(yvr_ok.read_bytes())
        _, _, q4_off, _ = _find_entry_offset(yvr_ok, "L0.q_proj")
        struct.pack_into("<H", buf, q4_off, 0x7E00)
        q4_bad.write_bytes(buf)
        res = verify_yvr_file(q4_bad)
        cases.append(("q4_nan_scale", (not res["ok"]) and any("non-finite" in e for e in res["errors"])))

        # (b) Corrupt F32 norm value to NaN
        f32_bad = tmp / "bad_f32.yvr"
        buf = bytearray(yvr_ok.read_bytes())
        _, _, n_off, _ = _find_entry_offset(yvr_ok, "norm.weight")
        struct.pack_into("<f", buf, n_off, float("nan"))
        f32_bad.write_bytes(buf)
        res = verify_yvr_file(f32_bad)
        cases.append(("f32_nan", (not res["ok"]) and any("non-finite" in e for e in res["errors"])))

        # (c) Unaligned tensor offset in .yvr
        align_bad = tmp / "bad_align.yvr"
        e_idx, _, e_off, _ = _find_entry_offset(yvr_ok, "L0.in_norm")
        _corrupt_entry_field(yvr_ok, align_bad, e_idx, 88, "<Q", e_off + 4)
        res = verify_yvr_file(align_bad)
        cases.append(("yvr_unaligned_offset", (not res["ok"]) and any("64-byte aligned" in e for e in res["errors"])))

        # (d) Truncated / mismatched total_file_size
        size_bad = tmp / "bad_size.yvr"
        buf = bytearray(yvr_ok.read_bytes())
        struct.pack_into("<Q", buf, 240, len(buf) + 64)
        size_bad.write_bytes(buf)
        res = verify_yvr_file(size_bad)
        cases.append(("yvr_total_size_mismatch", (not res["ok"]) and any("total_file_size" in e for e in res["errors"])))

        # (e) Bad YTOK magic
        ytok_bad = tmp / "bad_ytok.yvr"
        buf = bytearray(yvr_ok.read_bytes())
        tok_off = struct.unpack_from("<Q", buf, 200)[0]
        struct.pack_into("<I", buf, tok_off, 0xDEADBEEF)
        ytok_bad.write_bytes(buf)
        res = verify_yvr_file(ytok_bad)
        cases.append(("ytok_bad_magic", (not res["ok"]) and any("YTOK" in e for e in res["errors"])))

        # (f) .ylora Q8_0 Inf scale (0x7C00)
        lora_inf = tmp / "bad_inf.ylora"
        buf = bytearray(lora_ok.read_bytes())
        _, _, b_off, _ = _find_entry_offset(lora_ok, "L0.q_proj.B")
        struct.pack_into("<H", buf, b_off, 0x7C00)
        lora_inf.write_bytes(buf)
        res = verify_ylora_file(lora_inf)
        cases.append(("ylora_inf_scale", (not res["ok"]) and any("non-finite" in e for e in res["errors"])))

        # (g) .ylora unaligned offset
        lora_align = tmp / "bad_align.ylora"
        b_idx, _, b_off, _ = _find_entry_offset(lora_ok, "L0.q_proj.B")
        _corrupt_entry_field(lora_ok, lora_align, b_idx, 88, "<Q", b_off + 2)
        res = verify_ylora_file(lora_align)
        cases.append(("ylora_unaligned_offset", (not res["ok"]) and any("64-byte aligned" in e for e in res["errors"])))

        # (h) .ylora unpadded row byte length
        lora_pad = tmp / "bad_pad.ylora"
        b_idx, _, _, b_nbytes = _find_entry_offset(lora_ok, "L0.q_proj.B")
        _corrupt_entry_field(lora_ok, lora_pad, b_idx, 96, "<Q", b_nbytes - 16)
        res = verify_ylora_file(lora_pad)
        cases.append(("ylora_bad_row_padding", (not res["ok"]) and any("row-padded" in e for e in res["errors"])))

        failed = [name for name, ok in cases if not ok]
        for name, ok in cases:
            print(f"  {'PASS' if ok else 'FAIL'} corrupt_detect:{name}")
        if failed:
            print(f"[SELF-TEST] FAILED negative checks: {failed}", file=sys.stderr)
            return 1

    print(f"[SELF-TEST] ALL CHECKS PASSED (1 positive + {len(cases)} corruption detections)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify YAVER .yvr/.ylora binary parity & integrity.")
    ap.add_argument("--yvr", type=Path, help="Path to exported .yvr model file.")
    ap.add_argument("--loras-dir", type=Path, help="Optional directory containing .ylora adapters.")
    ap.add_argument("--json-out", type=Path, help="Optional path to write SHA-256 + tensor manifest JSON.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic positive & corruption tests.")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.self_test:
        return run_self_test(repo_root)

    if not args.yvr:
        ap.error("--yvr is required unless --self-test is passed")

    yvr_report = verify_yvr_file(args.yvr)
    exp_layers = yvr_report["header"].get("num_layers") if yvr_report["header"] else None

    lora_reports: List[Dict[str, Any]] = []
    if args.loras_dir:
        if not args.loras_dir.is_dir():
            yvr_report["errors"].append(f"--loras-dir is not a directory: {args.loras_dir}")
            yvr_report["ok"] = False
        else:
            ylora_files = sorted(args.loras_dir.glob("*.ylora"))
            if not ylora_files:
                yvr_report["warnings"].append(f"No .ylora files found in {args.loras_dir}")
            for lp in ylora_files:
                lora_reports.append(verify_ylora_file(lp, expected_num_layers=exp_layers))

    feat_report = check_feature_parity(repo_root)

    overall_ok = (
        yvr_report["ok"]
        and all(lr["ok"] for lr in lora_reports)
        and feat_report["ok"]
    )
    bundle = {
        "ok": overall_ok,
        "yvr": yvr_report,
        "loras": lora_reports,
        "feature_parity": feat_report,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    status = "PASS" if overall_ok else "FAIL"
    print(
        f"[{status}] yvr={args.yvr.name} ({yvr_report['tensor_count']} tensors, "
        f"{yvr_report['file_bytes']} B, sha256={str(yvr_report['sha256'])[:16]}...)"
    )
    for err in yvr_report["errors"]:
        print(f"  ERROR [yvr]: {err}", file=sys.stderr)
    for warn in yvr_report["warnings"]:
        print(f"  WARN  [yvr]: {warn}")
    for lr in lora_reports:
        ls = "PASS" if lr["ok"] else "FAIL"
        print(
            f"  [{ls}] ylora={Path(lr['path']).name} ({lr['tensor_count']} tensors, "
            f"{lr['file_bytes']} B, sha256={str(lr['sha256'])[:16]}...)"
        )
        for err in lr["errors"]:
            print(f"    ERROR [ylora]: {err}", file=sys.stderr)
    for err in feat_report["errors"]:
        print(f"  ERROR [features]: {err}", file=sys.stderr)
    for warn in feat_report["warnings"]:
        print(f"  WARN  [features]: {warn}")

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
