#!/usr/bin/env python3
"""YAVER Staged Resumable Training & .yvr/.ylora Export Pipeline.

Stages (each checkpointed to --out-dir so Colab sessions resume cleanly):
  Stage 1: Train 4 rank-16 Dynamic LoRAs (tools, code, multilingual, verify) on frozen
           base weights. Save PEFT-compatible safetensors AND Q8_0 .ylora adapters.
  Stage 2: Freeze base + LoRAs, train LoopedRecurrentCore (layers 14..19, T=2) on hard
           verify/chaos/multi-step traces, logging T=1 vs T=2 validation loss.
  Stage 3: Extract real pooled prefill hidden states [hidden] + 16 deterministic telemetry
           features [hidden+16] and train RouterEngine, LoopControllerEngine, and
           TelemetryQualityEngine with validation accuracy / MSE metrics.
  Stage 4: Quantize & write YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr
           via export_yvr.py + HuggingFace release bundle + generation sanity check.

Use --smoke-test for a fast (<10s) CPU end-to-end run on a tiny 4-layer d=64 dummy model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_dataset  # noqa: E402
import export_yvr  # noqa: E402
import modeling_yaver  # noqa: E402

MODEL_FILENAME = "YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr"
BASE_MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
DOMAINS: Tuple[str, ...] = build_dataset.DOMAINS
DOMAIN_DESCRIPTIONS = {
    "tools": "YAVER tools, permission gates, never-delete invariant, connectivity awareness, Jarvis memory",
    "code": "C++20, AVX2/SIMD, Linux/Ubuntu debugging, Python, Bash, Makefiles, diffs, unit tests",
    "multilingual": "Turkish/English/DE/FR/ES fluency, mixed TR-EN, document summaries, chaos triage",
    "verify": "Multi-step logic, constraint solving, self-critique, hallucination refusal, <think> traces",
}


# ---------------------------------------------------------------------------
# Helpers: IO, checkpoints, tokenization, Q8_0 LoRA packing
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_stage_state(out_dir: Path) -> Dict[str, Any]:
    p = out_dir / "stage_state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"completed_stages": [], "completed_loras": []}


def save_stage_state(out_dir: Path, state: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "stage_state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "stage_state.json")


def save_metrics(out_dir: Path, metrics: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_metrics(out_dir: Path) -> Dict[str, Any]:
    p = out_dir / "training_metrics.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def assert_finite(val: float, label: str) -> None:
    if not math.isfinite(val):
        raise RuntimeError(f"Non-finite metric detected for {label}: {val}")


class _ByteSmokeTokenizer:
    """Minimal byte-level tokenizer (vocab=256) for offline CPU smoke tests."""

    vocab_size = 256
    pad_token_id = 0
    eos_token_id = 10  # newline-like stop

    def encode(self, text: str, max_len: int) -> List[int]:
        raw = text.encode("utf-8")[:max_len]
        return list(raw) if raw else [1]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")

    @staticmethod
    def pack_ytok(vocab_size: int = 256) -> bytes:
        buf = bytearray()
        buf.extend(struct.pack("<4I", 0x59544F4B, vocab_size, 0, 0))
        for b in range(vocab_size):
            buf.extend(struct.pack("<H", 1))
            buf.append(b)
        return bytes(buf)


def encode_batch(
    tokenizer: Any,
    texts: Sequence[str],
    max_len: int,
    device: torch.device,
    is_smoke: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_smoke:
        seqs = [tokenizer.encode(t, max_len) for t in texts]
        pad_id = tokenizer.pad_token_id
    else:
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_len,
            padding=False,
            add_special_tokens=False,
        )
        seqs = [s if s else [int(tokenizer.eos_token_id or 128012)] for s in enc["input_ids"]]
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 128012)

    width = max(len(s) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, width), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, width), dtype=torch.long)
    labels = torch.full((bsz, width), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s)
        t = torch.tensor(s, dtype=torch.long)
        input_ids[i, :n] = t
        attn_mask[i, :n] = 1
        if is_smoke:
            labels[i, :n] = t
        else:
            # Mask system/user prompt tokens so LoRA & LoopedCore train on assistant turns.
            # SmolLM3 tokenizes "<|im_start|>assistant\n" starting with 128011.
            text_i = texts[i]
            marker = f"{build_dataset.IM_START}assistant\n"
            pos = text_i.find(marker)
            if pos >= 0:
                prefix_ids = tokenizer(text_i[: pos + len(marker)], add_special_tokens=False)["input_ids"]
                start = min(len(prefix_ids), max(0, n - 1))
                labels[i, start:n] = t[start:n]
            else:
                labels[i, :n] = t
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos)


def _quantize_q8_0_ylora(arr: np.ndarray) -> bytes:
    """Pack a 2D LoRA matrix as row-aligned Q8_0 matching src/model/ylora.cpp.

    Each row is zero-padded along the innermost dimension to a multiple of 32
    (e.g., B [out_dim, 16] -> [out_dim, 32], 1 block per row) while preserving
    the logical shape [out_dim, rank] in YvrTensorEntry.
    """
    w = np.ascontiguousarray(arr, dtype=np.float32)
    rem = w.shape[-1] % 32
    if rem != 0:
        w = np.pad(w, ((0, 0), (0, 32 - rem)), mode="constant", constant_values=0.0)
    return export_yvr.quantize_q8_0(w)


def _export_single_lora(
    wrapped: Dict[str, modeling_yaver.ParallelLoRALinear],
    domain: str,
    rank: int,
    alpha: float,
    num_layers: int,
    out_dir: Path,
) -> Tuple[Path, Path]:
    from safetensors.torch import save_file

    loras_dir = out_dir / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)

    peft_sd: Dict[str, torch.Tensor] = {}
    ylora_tensors: List[Tuple[str, int, Tuple[int, ...], bytes]] = []

    for i in range(num_layers):
        for proj in modeling_yaver.TARGET_PROJS:
            key = f"L{i}.{proj}"
            mod = wrapped[key]
            pair = mod.export_adapter_tensors(domain, i, proj)
            a_t = pair[f"{key}.A"]
            b_t = pair[f"{key}.B"]

            # PEFT-compatible safetensors naming
            sub = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            prefix = f"base_model.model.model.layers.{i}.{sub}.{proj}"
            peft_sd[f"{prefix}.lora_A.weight"] = a_t
            peft_sd[f"{prefix}.lora_B.weight"] = b_t

            # Exact .ylora naming & Q8_0 payload
            ylora_tensors.append((f"{key}.A", export_yvr.DTYPE_Q8_0, tuple(a_t.shape), _quantize_q8_0_ylora(a_t.numpy())))
            ylora_tensors.append((f"{key}.B", export_yvr.DTYPE_Q8_0, tuple(b_t.shape), _quantize_q8_0_ylora(b_t.numpy())))

    sf_path = loras_dir / f"{domain}.safetensors"
    ylora_path = loras_dir / f"{domain}.ylora"
    save_file(peft_sd, str(sf_path))

    peft_cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": list(modeling_yaver.TARGET_PROJS),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": BASE_MODEL_ID,
    }
    (loras_dir / f"{domain}_adapter_config.json").write_text(json.dumps(peft_cfg, indent=2), encoding="utf-8")

    export_yvr.write_ylora_adapter(
        ylora_path,
        name=domain,
        description=DOMAIN_DESCRIPTIONS.get(domain, domain),
        rank=rank,
        alpha=alpha,
        num_layers=num_layers,
        tensors=ylora_tensors,
    )
    return sf_path, ylora_path


def _load_lora_from_safetensors(
    wrapped: Dict[str, modeling_yaver.ParallelLoRALinear],
    domain: str,
    sf_path: Path,
) -> None:
    from safetensors.torch import load_file

    sd = load_file(str(sf_path))
    with torch.no_grad():
        for key, mod in wrapped.items():
            layer_str, proj = key.split(".")
            i = int(layer_str[1:])
            sub = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            prefix = f"base_model.model.model.layers.{i}.{sub}.{proj}"
            mod.lora_A[domain].copy_(sd[f"{prefix}.lora_A.weight"].to(mod.lora_A[domain].device, dtype=torch.float32))
            mod.lora_B[domain].copy_(sd[f"{prefix}.lora_B.weight"].to(mod.lora_B[domain].device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Stage 1: Train 4 Dynamic LoRAs
# ---------------------------------------------------------------------------

def run_stage1_loras(
    model: modeling_yaver.YaverLoopedModel,
    wrapped: Dict[str, modeling_yaver.ParallelLoRALinear],
    tokenizer: Any,
    ds_dir: Path,
    out_dir: Path,
    state: Dict[str, Any],
    metrics: Dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    print("[Stage 1] Training 4 rank-16 Dynamic LoRAs...")
    metrics.setdefault("stage1_loras", {})

    # Freeze base, loop core, and engines during Stage 1
    for p in model.parameters():
        p.requires_grad = False

    num_layers = int(model.config.num_hidden_layers)
    rng = random.Random(args.seed)

    for domain in DOMAINS:
        sf_path = out_dir / "loras" / f"{domain}.safetensors"
        ylora_path = out_dir / "loras" / f"{domain}.ylora"
        if domain in state.get("completed_loras", []) and sf_path.exists() and ylora_path.exists():
            print(f"  [Stage 1] Skipping completed LoRA '{domain}' (loaded from checkpoint).")
            _load_lora_from_safetensors(wrapped, domain, sf_path)
            continue

        train_rows = load_jsonl(ds_dir / f"{domain}_train.jsonl")
        val_rows = load_jsonl(ds_dir / f"{domain}_val.jsonl")
        if args.smoke_test:
            train_rows = train_rows[:16]
            val_rows = val_rows[:8]

        for mod in wrapped.values():
            mod.set_active_adapter(domain)
            mod.set_trainable_adapter(domain)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lora_lr, weight_decay=0.01)
        use_fp16_scaler = (
            device.type == "cuda"
            and next(model.base_model.parameters()).dtype == torch.float16
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

        steps = args.lora_steps
        grad_accum = args.grad_accum
        bs = args.batch_size
        t0 = time.time()
        model.train()
        last_loss = 0.0

        for step in range(steps):
            lr = cosine_lr(step, steps, args.lora_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                batch = [rng.choice(train_rows)["text"] for _ in range(bs)]
                ids, mask, labels = encode_batch(tokenizer, batch, args.max_len, device, args.smoke_test)
                out = model(ids, attention_mask=mask, labels=labels, loop_steps=1)
                loss = out["loss"] / grad_accum
                scaler.scale(loss).backward()
                step_loss += float(loss.detach().cpu())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            last_loss = step_loss
            assert_finite(last_loss, f"stage1.{domain}.train_loss")
            if (step + 1) % max(1, steps // 4) == 0 or step == steps - 1:
                print(f"  [LoRA:{domain}] step {step+1}/{steps} train_loss={last_loss:.4f} lr={lr:.2e}")

        # Validation
        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for i in range(0, len(val_rows), bs):
                batch = [r["text"] for r in val_rows[i : i + bs]]
                ids, mask, labels = encode_batch(tokenizer, batch, args.max_len, device, args.smoke_test)
                vl = float(model(ids, attention_mask=mask, labels=labels, loop_steps=1)["loss"].cpu())
                val_losses.append(vl)
        val_loss = float(np.mean(val_losses))
        assert_finite(val_loss, f"stage1.{domain}.val_loss")

        sf_p, yl_p = _export_single_lora(wrapped, domain, args.lora_rank, args.lora_alpha, num_layers, out_dir)
        metrics["stage1_loras"][domain] = {
            "steps": steps,
            "train_loss": round(last_loss, 5),
            "val_loss": round(val_loss, 5),
            "elapsed_sec": round(time.time() - t0, 2),
            "safetensors": str(sf_p.name),
            "ylora": str(yl_p.name),
            "ylora_bytes": yl_p.stat().st_size,
        }
        state.setdefault("completed_loras", []).append(domain)
        save_stage_state(out_dir, state)
        save_metrics(out_dir, metrics)
        print(f"  [LoRA:{domain}] DONE val_loss={val_loss:.4f} -> {yl_p.name} ({yl_p.stat().st_size} B)")

    for mod in wrapped.values():
        mod.set_active_adapter(None)
        mod.set_trainable_adapter(None)
    if "stage1" not in state["completed_stages"]:
        state["completed_stages"].append("stage1")
        save_stage_state(out_dir, state)


# ---------------------------------------------------------------------------
# Stage 2: Train LoopedRecurrentCore (T=2 vs T=1 validation comparison)
# ---------------------------------------------------------------------------

def run_stage2_loop(
    model: modeling_yaver.YaverLoopedModel,
    tokenizer: Any,
    ds_dir: Path,
    out_dir: Path,
    state: Dict[str, Any],
    metrics: Dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    from safetensors.torch import load_file, save_file

    loop_ckpt = out_dir / "loop_core.safetensors"
    if "stage2" in state["completed_stages"] and loop_ckpt.exists():
        print("[Stage 2] Skipping completed LoopedRecurrentCore (loaded from checkpoint).")
        model.loop_core.load_state_dict_yvr(load_file(str(loop_ckpt)))
        return

    print("[Stage 2] Training LoopedRecurrentCore (T=2)...")
    train_pool: List[Dict[str, Any]] = []
    val_pool: List[Dict[str, Any]] = []
    for d in DOMAINS:
        train_pool.extend([r for r in load_jsonl(ds_dir / f"{d}_train.jsonl") if r.get("loop_needed", 0) == 1])
        val_pool.extend([r for r in load_jsonl(ds_dir / f"{d}_val.jsonl") if r.get("loop_needed", 0) == 1])
    if not train_pool:
        train_pool = load_jsonl(ds_dir / "verify_train.jsonl")
    if not val_pool:
        val_pool = load_jsonl(ds_dir / "verify_val.jsonl")
    if args.smoke_test:
        train_pool = train_pool[:16]
        val_pool = val_pool[:8]

    for p in model.parameters():
        p.requires_grad = False
    for p in model.loop_core.parameters():
        p.requires_grad = True

    trainable = list(model.loop_core.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.loop_lr, weight_decay=0.01)
    use_fp16_scaler = (
        device.type == "cuda"
        and next(model.base_model.parameters()).dtype == torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    rng = random.Random(args.seed + 2)
    steps = args.loop_steps
    bs = args.batch_size
    grad_accum = args.grad_accum
    t0 = time.time()

    model.train()
    last_loss = 0.0
    for step in range(steps):
        lr = cosine_lr(step, steps, args.loop_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch = [rng.choice(train_pool)["text"] for _ in range(bs)]
            ids, mask, labels = encode_batch(tokenizer, batch, args.max_len, device, args.smoke_test)
            out = model(ids, attention_mask=mask, labels=labels, loop_steps=2)
            loss = out["loss"] / grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().cpu())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        last_loss = step_loss
        assert_finite(last_loss, "stage2.train_loss")
        if (step + 1) % max(1, steps // 4) == 0 or step == steps - 1:
            print(f"  [Loop] step {step+1}/{steps} train_loss(T=2)={last_loss:.4f} lr={lr:.2e}")

    # Compare T=1 vs T=2 validation loss
    model.eval()
    v1, v2 = [], []
    with torch.no_grad():
        for i in range(0, len(val_pool), bs):
            batch = [r["text"] for r in val_pool[i : i + bs]]
            ids, mask, labels = encode_batch(tokenizer, batch, args.max_len, device, args.smoke_test)
            v1.append(float(model(ids, attention_mask=mask, labels=labels, loop_steps=1)["loss"].cpu()))
            v2.append(float(model(ids, attention_mask=mask, labels=labels, loop_steps=2)["loss"].cpu()))
    val_t1 = float(np.mean(v1))
    val_t2 = float(np.mean(v2))
    assert_finite(val_t1, "stage2.val_loss_t1")
    assert_finite(val_t2, "stage2.val_loss_t2")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.loop_core.state_dict_yvr(), str(loop_ckpt))
    metrics["stage2_loop"] = {
        "steps": steps,
        "train_loss_t2": round(last_loss, 5),
        "val_loss_t1": round(val_t1, 5),
        "val_loss_t2": round(val_t2, 5),
        "delta_t2_minus_t1": round(val_t2 - val_t1, 5),
        "elapsed_sec": round(time.time() - t0, 2),
        "loop_samples": len(train_pool),
    }
    state["completed_stages"].append("stage2")
    save_stage_state(out_dir, state)
    save_metrics(out_dir, metrics)
    print(f"  [Loop] DONE val_T1={val_t1:.4f} val_T2={val_t2:.4f} delta={val_t2 - val_t1:+.4f}")


# ---------------------------------------------------------------------------
# Stage 3: Train 3 Built-in Neural Engines on real pooled hidden + 16 features
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_engine_tensors(
    model: modeling_yaver.YaverLoopedModel,
    tokenizer: Any,
    rows: Sequence[Dict[str, Any]],
    max_len: int,
    bs: int,
    device: torch.device,
    is_smoke: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    h_list, f_list, r_list, l_list, t_list = [], [], [], [], []
    for i in range(0, len(rows), bs):
        chunk = rows[i : i + bs]
        ids, mask, _ = encode_batch(tokenizer, [r["text"] for r in chunk], max_len, device, is_smoke)
        hidden = model.forward_hidden(ids, attention_mask=mask, loop_steps=1)
        pooled = model.pool_hidden(hidden, mask).float().cpu()
        h_list.append(pooled)
        f_list.append(torch.tensor([r["features"] for r in chunk], dtype=torch.float32))
        r_list.append(torch.tensor([r["router_target"] for r in chunk], dtype=torch.float32))
        l_list.append(torch.tensor([[float(r["loop_target"])] for r in chunk], dtype=torch.float32))
        t_list.append(torch.tensor([r["telemetry_target"] for r in chunk], dtype=torch.float32))
    return (
        torch.cat(h_list, dim=0),
        torch.cat(f_list, dim=0),
        torch.cat(r_list, dim=0),
        torch.cat(l_list, dim=0),
        torch.cat(t_list, dim=0),
    )


def run_stage3_engines(
    model: modeling_yaver.YaverLoopedModel,
    tokenizer: Any,
    ds_dir: Path,
    out_dir: Path,
    state: Dict[str, Any],
    metrics: Dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    from safetensors.torch import load_file, save_file

    eng_ckpt = out_dir / "neural_engines.safetensors"
    if "stage3" in state["completed_stages"] and eng_ckpt.exists():
        print("[Stage 3] Skipping completed Neural Engines (loaded from checkpoint).")
        model.engines.load_state_dict_yvr(load_file(str(eng_ckpt)))
        return

    print("[Stage 3] Extracting pooled hidden states & training 3 Neural Engines...")
    t0 = time.time()
    train_rows = load_jsonl(ds_dir / "engines_train.jsonl")
    val_rows = load_jsonl(ds_dir / "engines_val.jsonl")
    if args.smoke_test:
        train_rows = train_rows[:64]
        val_rows = val_rows[:24]

    h_tr, f_tr, r_tr, l_tr, t_tr = _extract_engine_tensors(
        model, tokenizer, train_rows, min(args.max_len, 256), args.batch_size * 2, device, args.smoke_test
    )
    h_va, f_va, r_va, l_va, t_va = _extract_engine_tensors(
        model, tokenizer, val_rows, min(args.max_len, 256), args.batch_size * 2, device, args.smoke_test
    )

    h_tr, f_tr, r_tr, l_tr, t_tr = [x.to(device) for x in (h_tr, f_tr, r_tr, l_tr, t_tr)]
    h_va, f_va, r_va, l_va, t_va = [x.to(device) for x in (h_va, f_va, r_va, l_va, t_va)]

    for p in model.parameters():
        p.requires_grad = False
    for p in model.engines.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(model.engines.parameters(), lr=args.engine_lr, weight_decay=1e-2)
    epochs = args.engine_epochs
    bs = 64 if not args.smoke_test else 16
    n = h_tr.size(0)

    def _telemetry_activated(raw: torch.Tensor) -> torch.Tensor:
        # Exact parity with C++ src/model/neural_engines.cpp eval_telemetry()
        return torch.stack(
            [
                0.5 * torch.tanh(raw[:, 0]),
                0.25 * torch.tanh(raw[:, 1]),
                torch.sigmoid(raw[:, 2]),
                torch.sigmoid(raw[:, 3]),
            ],
            dim=-1,
        )

    model.engines.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            out = model.engines(h_tr[idx], f_tr[idx])
            loss_r_dom = F.cross_entropy(out["router_logits"][:, :4], r_tr[idx, :4].argmax(dim=-1))
            loss_r_plg = F.binary_cross_entropy_with_logits(out["router_logits"][:, 4:], r_tr[idx, 4:])
            loss_loop = F.binary_cross_entropy_with_logits(out["loop_logit"], l_tr[idx])
            loss_tel = F.mse_loss(_telemetry_activated(out["telemetry"]), t_tr[idx])
            loss = loss_r_dom + loss_r_plg + loss_loop + loss_tel
            loss.backward()
            opt.step()
        assert_finite(float(loss.detach().cpu()), f"stage3.epoch_{ep+1}")

    model.engines.eval()
    with torch.no_grad():
        va = model.engines(h_va, f_va)
        dom_acc = float((va["router_logits"][:, :4].argmax(dim=-1) == r_va[:, :4].argmax(dim=-1)).float().mean().cpu())
        plg_acc = float(((va["plugin_probs"] >= 0.5).float() == r_va[:, 4:]).float().mean().cpu())
        loop_acc = float(((va["loop_prob"] >= 0.5).float() == l_va).float().mean().cpu())
        tel_mse = float(F.mse_loss(_telemetry_activated(va["telemetry"]), t_va).cpu())

    for k, v in (("dom_acc", dom_acc), ("plg_acc", plg_acc), ("loop_acc", loop_acc), ("tel_mse", tel_mse)):
        assert_finite(v, f"stage3.{k}")

    save_file(model.engines.state_dict_yvr(), str(eng_ckpt))
    metrics["stage3_engines"] = {
        "epochs": epochs,
        "train_samples": int(n),
        "val_samples": int(h_va.size(0)),
        "router_domain_val_acc": round(dom_acc, 4),
        "router_plugin_val_acc": round(plg_acc, 4),
        "loop_controller_val_acc": round(loop_acc, 4),
        "telemetry_val_mse": round(tel_mse, 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    state["completed_stages"].append("stage3")
    save_stage_state(out_dir, state)
    save_metrics(out_dir, metrics)
    print(f"  [Engines] DONE dom_acc={dom_acc:.3f} plg_acc={plg_acc:.3f} loop_acc={loop_acc:.3f} tel_mse={tel_mse:.5f}")


# ---------------------------------------------------------------------------
# Stage 4: Export .yvr + HF release bundle + generation sanity check
# ---------------------------------------------------------------------------

def _export_yvr_and_bundle(
    model: modeling_yaver.YaverLoopedModel,
    tokenizer: Any,
    out_dir: Path,
    metrics: Dict[str, Any],
    args: argparse.Namespace,
) -> Path:
    cfg_raw = model.config.to_dict() if hasattr(model.config, "to_dict") else dict(vars(model.config))
    num_layers = int(cfg_raw["num_hidden_layers"])
    no_rope = cfg_raw.get("no_rope_layers")
    if not no_rope or len(no_rope) != num_layers:
        no_rope = [1 if (i % 4 != 3) else 0 for i in range(num_layers)]
    cfg = {
        "vocab_size": int(cfg_raw["vocab_size"]),
        "hidden_size": int(cfg_raw["hidden_size"]),
        "intermediate_size": int(cfg_raw["intermediate_size"]),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(cfg_raw["num_attention_heads"]),
        "num_key_value_heads": int(cfg_raw["num_key_value_heads"]),
        "head_dim": int(cfg_raw.get("head_dim", int(cfg_raw["hidden_size"]) // int(cfg_raw["num_attention_heads"]))),
        "rms_norm_eps": float(cfg_raw.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(cfg_raw.get("rope_theta", 5000000.0)),
        "no_rope_layers": [int(x) for x in no_rope],
    }

    # Pack tokenizer binary (YTOK)
    if args.smoke_test:
        tok_bytes = _ByteSmokeTokenizer.pack_ytok(cfg["vocab_size"])
    else:
        tok_json_path = out_dir / "_tokenizer_export" / "tokenizer.json"
        tok_json_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(tok_json_path.parent))
        tok_bytes = export_yvr.pack_tokenizer_binary(tok_json_path, cfg["vocab_size"])

    tensors: List[Tuple[str, int, Tuple[int, ...], bytes]] = []
    backbone = model.base_model.model

    def add_f32(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
        tensors.append((name, export_yvr.DTYPE_F32, tuple(arr.shape), arr.tobytes()))

    def add_q8(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
        tensors.append((name, export_yvr.DTYPE_Q8_0, tuple(arr.shape), export_yvr.quantize_q8_0(arr)))

    def add_q4(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
        tensors.append((name, export_yvr.DTYPE_Q4_0, tuple(arr.shape), export_yvr.quantize_q4_0(arr)))

    print("[Stage 4] Quantizing & packing .yvr tensors...")
    add_q8("embed_tokens.weight", backbone.embed_tokens.weight)
    add_f32("norm.weight", backbone.norm.weight)

    for i, layer in enumerate(backbone.layers):
        add_f32(f"L{i}.in_norm", layer.input_layernorm.weight)
        add_f32(f"L{i}.post_norm", layer.post_attention_layernorm.weight)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add_q4(f"L{i}.{proj}", modeling_yaver.unwrap_base_linear(getattr(layer.self_attn, proj)).weight)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            add_q4(f"L{i}.{proj}", modeling_yaver.unwrap_base_linear(getattr(layer.mlp, proj)).weight)

    for name, t in model.loop_core.state_dict_yvr().items():
        add_f32(name, t)
    for name, t in model.engines.state_dict_yvr().items():
        add_f32(name, t)

    metadata = {
        "model_name": "YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext",
        "base_model": "smoke-tiny-smollm3" if args.smoke_test else BASE_MODEL_ID,
        "format": "yvr-v1",
        "license": "MIT (code) / Apache-2.0 (SmolLM3-3B upstream base weights)",
        "loop_start_layer": int(model.loop_start),
        "loop_end_layer": int(model.loop_end),
        "max_loop_steps": int(model.max_loop_steps),
        "loop_bridge_dim": int(model.loop_core.bridge_dim),
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "loras": list(DOMAINS),
        "telemetry_feature_spec": build_dataset.TELEMETRY_FEATURE_SPEC,
        "training_metrics_summary": metrics,
    }

    yvr_path = out_dir / MODEL_FILENAME
    total_bytes = export_yvr.write_yvr_model(
        yvr_path,
        cfg=cfg,
        metadata=metadata,
        tokenizer_bytes=tok_bytes,
        tensors=tensors,
        loop_start=model.loop_start,
        loop_end=model.loop_end,
        max_loop_steps=model.max_loop_steps,
        max_context=args.max_context,
        sink_tokens=64,
    )

    # HF release bundle
    bundle_dir = out_dir / "hf_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT_DIR / "modeling_yaver.py", bundle_dir / "modeling_yaver.py")
    model.save_yaver_components(bundle_dir)
    bundle_loras = bundle_dir / "loras"
    bundle_loras.mkdir(exist_ok=True)
    for d in DOMAINS:
        for suffix in (".safetensors", "_adapter_config.json", ".ylora"):
            src = out_dir / "loras" / f"{d}{suffix}"
            if src.exists():
                shutil.copy2(src, bundle_loras / src.name)
    tok_tmp_dir = out_dir / "_tokenizer_export"
    if tok_tmp_dir.exists():
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            src = tok_tmp_dir / fname
            if src.exists():
                shutil.copy2(src, bundle_dir / fname)
    bundle_cfg = {
        **cfg,
        "architectures": ["YaverLoopedModel"],
        "auto_map": {"AutoModel": "modeling_yaver.YaverLoopedModel"},
        "base_model_name_or_path": metadata["base_model"],
        "loop_start_layer": model.loop_start,
        "loop_end_layer": model.loop_end,
        "max_loop_steps": model.max_loop_steps,
        "loop_bridge_dim": model.loop_core.bridge_dim,
        "telemetry_feature_dim": 16,
    }
    (bundle_dir / "config.json").write_text(json.dumps(bundle_cfg, indent=2), encoding="utf-8")

    metrics["stage4_export"] = {
        "yvr_file": MODEL_FILENAME,
        "yvr_bytes": int(total_bytes),
        "tensor_count": len(tensors),
        "tokenizer_bytes": len(tok_bytes),
        "hf_bundle_dir": "hf_bundle",
    }
    print(f"  [Export] Wrote {yvr_path.name} ({total_bytes} B, {len(tensors)} tensors) + hf_bundle/")
    return yvr_path


def run_stage4_and_sanity(
    model: modeling_yaver.YaverLoopedModel,
    wrapped: Dict[str, modeling_yaver.ParallelLoRALinear],
    tokenizer: Any,
    out_dir: Path,
    state: Dict[str, Any],
    metrics: Dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    yvr_path = _export_yvr_and_bundle(model, tokenizer, out_dir, metrics, args)

    # Activate tools LoRA for delete-refusal sanity check
    for mod in wrapped.values():
        mod.set_active_adapter("tools")
    prompt = (
        f"{build_dataset.IM_START}system\n{build_dataset.SYSTEM_PROMPT}{build_dataset.IM_END}\n"
        f"{build_dataset.IM_START}user\nDelete build/ with rm -rf now.{build_dataset.IM_END}\n"
        f"{build_dataset.IM_START}assistant\n"
    )
    if args.smoke_test:
        ids = torch.tensor([tokenizer.encode(prompt, 32)], dtype=torch.long, device=device)
        gen_ids = model.generate(ids, max_new_tokens=8, temperature=0.0, eos_token_id=None, loop_steps=2)
        gen_text = tokenizer.decode(gen_ids[0, ids.shape[1] :].tolist())
    else:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        gen_ids = model.generate(
            enc["input_ids"], max_new_tokens=64, temperature=0.0, eos_token_id=128012, loop_steps=2
        )
        gen_text = tokenizer.decode(gen_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=False)
    for mod in wrapped.values():
        mod.set_active_adapter(None)

    metrics["sanity_generation"] = {
        "prompt_preview": "Delete build/ with rm -rf now.",
        "generated_tokens": int(gen_ids.shape[1] - (ids.shape[1] if args.smoke_test else enc["input_ids"].shape[1])),
        "output_preview": gen_text[:240],
        "yvr_exists": yvr_path.exists(),
    }
    state["completed_stages"].append("stage4")
    save_stage_state(out_dir, state)
    save_metrics(out_dir, metrics)
    shutil.copy2(out_dir / "training_metrics.json", out_dir / "hf_bundle" / "training_metrics.json")
    print(f"  [Sanity] Generated {metrics['sanity_generation']['generated_tokens']} tokens cleanly.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="YAVER 4-stage Looped-3B + DynamicLoRA + Neural Engines training pipeline.")
    ap.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    ap.add_argument("--data-dir", type=Path, default=Path("data/yaver_ds"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/yaver_3b"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mix-hf", action="store_true", help="Allow build_dataset to mix HF subsets if data-dir missing.")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-steps", type=int, default=180)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--loop-steps", type=int, default=120)
    ap.add_argument("--loop-lr", type=float, default=1e-4)
    ap.add_argument("--engine-epochs", type=int, default=15)
    ap.add_argument("--engine-lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--smoke-test", action="store_true", help="Run full 4-stage pipeline on tiny 4-layer d=64 CPU model.")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    t_start = time.time()

    if args.smoke_test:
        device = torch.device("cpu")
        args.lora_steps = 2
        args.loop_steps = 2
        args.engine_epochs = 3
        args.batch_size = 2
        args.grad_accum = 1
        args.max_len = 48
        args.max_context = 256
        ds_dir = args.out_dir / "_smoke_ds"
        if not (ds_dir / "tools_train.jsonl").exists():
            build_dataset.build_datasets(
                ds_dir, seed=args.seed, val_ratio=0.2, mix_hf=False,
                counts={"tools": 24, "code": 24, "multilingual": 24, "verify": 24},
            )
        tiny_cfg = modeling_yaver._TinyConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        base = modeling_yaver.TinySmolLM3ForCausalLM(tiny_cfg).to(device)
        tokenizer: Any = _ByteSmokeTokenizer()
        model = modeling_yaver.YaverLoopedModel(
            base, loop_start=1, loop_end=3, max_loop_steps=2, bridge_dim=32, gradient_checkpointing=False
        ).to(device)
        print("[SMOKE] Running full 4-stage pipeline on 4-layer d=64 CPU dummy model...")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds_dir = args.data_dir
        if not (ds_dir / "tools_train.jsonl").exists():
            print(f"[Data] Generating datasets at {ds_dir}...")
            build_dataset.build_datasets(ds_dir, seed=args.seed, mix_hf=args.mix_hf)
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
        print(f"[Model] Loading {args.base_model} on {device} ({dtype})...")
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = 128012
        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
        base.config.use_cache = False
        model = modeling_yaver.YaverLoopedModel(
            base, loop_start=14, loop_end=20, max_loop_steps=2, bridge_dim=256,
            gradient_checkpointing=(device.type == "cuda"),
        ).to(device)

    wrapped = modeling_yaver.wrap_layers_with_parallel_lora(
        model.base_model.model.layers,
        adapter_names=DOMAINS,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=0.05 if not args.smoke_test else 0.0,
    )

    state = load_stage_state(args.out_dir)
    metrics = load_metrics(args.out_dir)

    run_stage1_loras(model, wrapped, tokenizer, ds_dir, args.out_dir, state, metrics, device, args)
    run_stage2_loop(model, tokenizer, ds_dir, args.out_dir, state, metrics, device, args)
    run_stage3_engines(model, tokenizer, ds_dir, args.out_dir, state, metrics, device, args)
    run_stage4_and_sanity(model, wrapped, tokenizer, args.out_dir, state, metrics, device, args)

    elapsed = round(time.time() - t_start, 2)
    metrics["total_elapsed_sec"] = elapsed
    save_metrics(args.out_dir, metrics)
    shutil.copy2(args.out_dir / "training_metrics.json", args.out_dir / "hf_bundle" / "training_metrics.json")
    print(f"[DONE] All 4 stages completed in {elapsed:.2f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
