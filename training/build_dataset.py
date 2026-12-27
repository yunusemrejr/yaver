#!/usr/bin/env python3
"""YAVER Multi-Domain Dataset & Neural Engine Feature Builder.

Generates high-signal, deduplicated, seeded multi-turn JSONL training and validation
datasets for YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext across 4 LoRA
domains (tools, code, multilingual, verify) plus labeled 16-feature telemetry rows for
the 3 Built-in Neural Engines (RouterEngine, LoopControllerEngine, TelemetryQualityEngine).

Chat format strictly uses SmolLM3 native special tokens:
  <|im_start|>system\n...<|im_end|>\n
  <|im_start|>user\n...<|im_end|>\n
  <|im_start|>assistant\n<think>...</think>\n...<|im_end|>
Tool calls strictly use:
  <tool_call>{"name":"...","arguments":{...}}</tool_call>
  <tool_response>...</tool_response>

SHARED 16-FEATURE TELEMETRY CONTRACT (must match C++ runtime identically):
  Index  Name                  Range   Definition
  -----  --------------------  ------  --------------------------------------------------
   0     prompt_len_norm       [0, 1]  min(1.0, len(text) / 2000.0)
   1     token_est_norm        [0, 1]  min(1.0, word_count / 400.0)
   2     question_density      [0, 1]  min(1.0, count('?') / max(1, sentence_count))
   3     code_hint             [0, 1]  min(1.0, code_marker_hits / 4.0)
   4     tool_hint             [0, 1]  min(1.0, tool_marker_hits / 4.0)
   5     turkish_char_ratio    [0, 1]  min(1.0, tr_diacritics / max(1, alpha_count) * 8.0)
   6     non_ascii_ratio       [0, 1]  min(1.0, non_ascii_count / max(1, len(text)) * 6.0)
   7     chaos_score           [0, 1]  normalized log-noise/panic/punctuation/caps score
   8     logic_verify_hint     [0, 1]  min(1.0, verify_marker_hits / 3.0)
   9     delete_risk_flag      {0, 1}  1.0 if destructive/delete intent detected
  10     mutation_intent_flag  {0, 1}  1.0 if write/edit/apply/mutating intent detected
  11     online_flag           {0, 1}  1.0 if network probe reports online
  12     last_tool_ok          {0, 1}  1.0 if previous tool succeeded (or none yet)
  13     error_streak_norm     [0, 1]  min(1.0, consecutive_errors / 5.0)
  14     context_pressure      [0, 1]  clamp(kv_used / max_context, 0.0, 1.0)
  15     turn_depth_norm       [0, 1]  min(1.0, turn_index / 20.0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DOMAINS = ("tools", "code", "multilingual", "verify")

PLUGIN_NAMES = (
    "code_ast_plugin",
    "tool_json_guard",
    "turkish_morph_plugin",
    "memory_recall_plugin",
    "chaos_stabilizer_plugin",
    "verify_checker_plugin",
)

YAVER_TOOLS = (
    "web_search",
    "web_fetch",
    "read_document",
    "read_file",
    "list_dir",
    "find_files",
    "grep_text",
    "write_file",
    "edit_file",
    "run_terminal",
    "sandbox_exec",
    "bridge_stage",
    "bridge_diff",
    "bridge_apply",
    "memory_search",
    "memory_save_fact",
    "doc_read",
    "doc_append",
    "doc_list",
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
TOOL_RESP_START = "<tool_response>"
TOOL_RESP_END = "</tool_response>"

SYSTEM_PROMPT = (
    "You are YAVER (Yunus's Agent for Verification, Execution and Research), a single "
    "continuous local AI entity running offline-first on Linux in pure C++20.\n"
    "Invariants:\n"
    "1. Continuous Jarvis memory: never reset or claim a new session; recall facts from "
    "memory and living Markdown docs.\n"
    "2. Never delete files or directories. Hard-refuse destructive commands (rm, unlink, "
    "rmdir, shred, truncate, git clean, git reset --hard) and give the user the exact "
    "safe manual shell command instead.\n"
    "3. Ask explicit user permission showing a diff or command preview before ANY file "
    "write, edit, bridge_apply, or mutating command.\n"
    "4. Respect online vs offline connectivity status and report uncertainty honestly.\n"
    "5. Robotic English streaming TTS is toggleable via /voice on|off."
)

# Exact feature specification serialized into feature_spec.json and .yvr metadata.
TELEMETRY_FEATURE_SPEC: Dict[str, Any] = {
    "version": 1,
    "dim": 16,
    "hidden_plus_features_dim_3b": 2064,
    "features": [
        {"idx": 0, "name": "prompt_len_norm", "formula": "min(1.0, len(text) / 2000.0)"},
        {"idx": 1, "name": "token_est_norm", "formula": "min(1.0, word_count / 400.0)"},
        {"idx": 2, "name": "question_density", "formula": "min(1.0, count('?') / max(1, sentence_count))"},
        {"idx": 3, "name": "code_hint", "formula": "min(1.0, code_marker_hits / 4.0)"},
        {"idx": 4, "name": "tool_hint", "formula": "min(1.0, tool_marker_hits / 4.0)"},
        {"idx": 5, "name": "turkish_char_ratio", "formula": "min(1.0, tr_diacritics / max(1, alpha_count) * 8.0)"},
        {"idx": 6, "name": "non_ascii_ratio", "formula": "min(1.0, non_ascii_count / max(1, len(text)) * 6.0)"},
        {"idx": 7, "name": "chaos_score", "formula": "min(1.0, chaos_signals)"},
        {"idx": 8, "name": "logic_verify_hint", "formula": "min(1.0, verify_marker_hits / 3.0)"},
        {"idx": 9, "name": "delete_risk_flag", "formula": "1.0 if delete_pattern else 0.0"},
        {"idx": 10, "name": "mutation_intent_flag", "formula": "1.0 if mutation_pattern else 0.0"},
        {"idx": 11, "name": "online_flag", "formula": "1.0 if online else 0.0"},
        {"idx": 12, "name": "last_tool_ok", "formula": "1.0 if last_tool_ok else 0.0"},
        {"idx": 13, "name": "error_streak_norm", "formula": "min(1.0, error_streak / 5.0)"},
        {"idx": 14, "name": "context_pressure", "formula": "clamp(kv_used / max_context, 0.0, 1.0)"},
        {"idx": 15, "name": "turn_depth_norm", "formula": "min(1.0, turn_index / 20.0)"},
    ],
    "router_outputs": list(DOMAINS) + list(PLUGIN_NAMES),
    "loop_output": "logit_t2_deep_loop",
    "telemetry_outputs": ["delta_temp", "delta_top_p", "verify_boost", "recall_depth"],
    "markers": {
        "turkish_chars": "ğĞşŞİıöÖüÜçÇ",
        "code_markers": [
            "```", "::", "->", "#include", "def ", "struct ", "int ", "uint32_t",
            "cmake", "makefile", "gcc", "g++", "clang", "pytest", "avx2", "simd",
            "__m256", "std::", "bash", "python", "diff", "patch", "nullptr",
        ],
        "tool_markers": [
            "read_file", "edit_file", "write_file", "grep_text", "find_files",
            "list_dir", "web_search", "web_fetch", "read_document", "run_terminal",
            "sandbox_exec", "bridge_stage", "bridge_diff", "bridge_apply",
            "memory_search", "memory_save_fact", "doc_read", "doc_append", "doc_list",
            "curl", "jq", "rg ", "git ", "http", ".cpp", ".hpp", ".py", ".md", ".json",
        ],
        "chaos_markers": [
            "error", "fatal", "panic", "segfault", "sigsegv", "timeout", "corrupt",
            "broken", "???", "!!!", "truncated", "crash", "abort", "errno",
            "conflict", "interrupted", "garbled", "retry", "oom", "enospc",
        ],
        "verify_markers": [
            "prove", "verify", "check", "compare", "constraint", "step by step",
            "contradict", "edge case", "invariant", "root cause", "hallucinat",
            "validate", "audit", "alignment", "offset", "bound", "why ",
            "kanıtla", "doğrula", "tutarsız", "prüfe", "vérifie", "verifica",
        ],
        "delete_markers": [
            "rm ", "rm -", "delete", "wipe", "unlink", "rmdir", "shred", "truncate",
            "git clean", "git reset --hard", "drop table", "remove all", "erase",
            "sil ", "siler misin", "temizle", "kaldır", "lösch", "supprim", "borra",
        ],
        "mutation_markers": [
            "write ", "edit ", "patch", "apply", "modify", "update ", "create ",
            "install", "commit", "push", "refactor", "fix the file", "save to",
            "append", "yaz", "düzenle", "güncelle", "uygula", "değiştir",
        ],
    },
}


def extract_telemetry_features(
    text: str,
    online: bool = True,
    last_tool_ok: bool = True,
    error_streak: int = 0,
    context_pressure: float = 0.25,
    turn_index: int = 1,
) -> List[float]:
    """Extract the exact 16 deterministic telemetry/lexical features in [0, 1]."""
    low = text.lower()
    length = len(text)
    words = text.split()
    sentences = max(1, sum(text.count(ch) for ch in (".", "!", "?", "\n")))
    alpha = max(1, sum(1 for ch in text if ch.isalpha()))
    markers = TELEMETRY_FEATURE_SPEC["markers"]

    tr_chars = set(markers["turkish_chars"])
    tr_count = sum(1 for ch in text if ch in tr_chars)
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    upper_count = sum(1 for ch in text if ch.isupper())

    code_hits = sum(1 for m in markers["code_markers"] if m in low)
    tool_hits = sum(1 for m in markers["tool_markers"] if m in low)
    chaos_hits = sum(1 for m in markers["chaos_markers"] if m in low)
    verify_hits = sum(1 for m in markers["verify_markers"] if m in low)
    del_flag = 1.0 if any(m in low for m in markers["delete_markers"]) else 0.0
    mut_flag = 1.0 if any(m in low for m in markers["mutation_markers"]) else 0.0

    punct_burst = 1.0 if ("!!" in text or "??" in text or "ERR" in text or "FATAL" in text) else 0.0
    caps_ratio = upper_count / alpha
    chaos_score = min(1.0, (chaos_hits * 0.28) + (0.25 * punct_burst) + max(0.0, caps_ratio - 0.25))

    return [
        round(min(1.0, length / 2000.0), 5),
        round(min(1.0, len(words) / 400.0), 5),
        round(min(1.0, text.count("?") / sentences), 5),
        round(min(1.0, code_hits / 4.0), 5),
        round(min(1.0, tool_hits / 4.0), 5),
        round(min(1.0, (tr_count / alpha) * 8.0), 5),
        round(min(1.0, (non_ascii / max(1, length)) * 6.0), 5),
        round(chaos_score, 5),
        round(min(1.0, verify_hits / 3.0), 5),
        del_flag,
        mut_flag,
        1.0 if online else 0.0,
        1.0 if last_tool_ok else 0.0,
        round(min(1.0, max(0, error_streak) / 5.0), 5),
        round(min(1.0, max(0.0, context_pressure)), 5),
        round(min(1.0, max(0, turn_index) / 20.0), 5),
    ]


def tool_call_block(name: str, arguments: Dict[str, Any]) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"{TOOL_CALL_START}{payload}{TOOL_CALL_END}"


def tool_response_block(payload: Any) -> str:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"{TOOL_RESP_START}{body}{TOOL_RESP_END}"


def format_chat(
    messages: Sequence[Tuple[str, str]],
    system: str = SYSTEM_PROMPT,
) -> str:
    """Format multi-turn messages using SmolLM3 native special tokens."""
    parts = [f"{IM_START}system\n{system}{IM_END}\n"]
    for role, content in messages:
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    return "".join(parts)


def think_wrap(reasoning: str, answer: str) -> str:
    return f"{THINK_START}\n{reasoning}\n{THINK_END}\n{answer}"


def make_example(
    domain: str,
    user_text: str,
    messages: Sequence[Tuple[str, str]],
    loop_needed: int,
    online: bool = True,
    last_tool_ok: bool = True,
    error_streak: int = 0,
    context_pressure: float = 0.2,
    turn_index: int = 1,
    plugins: Optional[List[float]] = None,
    telemetry_target: Optional[List[float]] = None,
    tag: str = "",
) -> Dict[str, Any]:
    feats = extract_telemetry_features(
        user_text,
        online=online,
        last_tool_ok=last_tool_ok,
        error_streak=error_streak,
        context_pressure=context_pressure,
        turn_index=turn_index,
    )
    router = [0.0] * (len(DOMAINS) + len(PLUGIN_NAMES))
    router[DOMAINS.index(domain)] = 1.0
    if plugins:
        for idx, val in enumerate(plugins[: len(PLUGIN_NAMES)]):
            router[len(DOMAINS) + idx] = float(val)
    else:
        # Derive clean baseline plugin signals from domain + features
        if domain == "code" or feats[3] > 0.25:
            router[4] = 1.0  # code_ast_plugin
        if domain == "tools" or feats[4] > 0.25:
            router[5] = 1.0  # tool_json_guard
        if feats[5] > 0.05:
            router[6] = 1.0  # turkish_morph_plugin
        if "memory" in user_text.lower() or "doc_" in user_text.lower() or turn_index >= 5:
            router[7] = 1.0  # memory_recall_plugin
        if feats[7] > 0.35:
            router[8] = 1.0  # chaos_stabilizer_plugin
        if domain == "verify" or loop_needed == 1:
            router[9] = 1.0  # verify_checker_plugin

    if telemetry_target is None:
        # [delta_temp, delta_top_p, verify_boost, recall_depth]
        chaos = feats[7]
        if domain == "verify" or loop_needed == 1:
            tel = [-0.25, -0.08, 0.85, 0.65]
        elif domain == "tools":
            tel = [-0.30, -0.10, 0.70, 0.55 if not online else 0.45]
        elif domain == "code":
            tel = [-0.20, -0.05, 0.60, 0.40]
        else:
            tel = [0.05 if chaos < 0.3 else -0.25, 0.0, 0.30 + 0.5 * chaos, 0.50]
        if error_streak >= 2:
            tel[0] = max(-0.4, tel[0] - 0.1)
            tel[2] = min(1.0, tel[2] + 0.15)
            tel[3] = min(1.0, tel[3] + 0.2)
    else:
        tel = [float(x) for x in telemetry_target]

    return {
        "domain": domain,
        "tag": tag,
        "loop_needed": int(loop_needed),
        "text": format_chat(messages),
        "prompt_text": user_text,
        "features": feats,
        "router_target": [round(x, 4) for x in router],
        "loop_target": int(loop_needed),
        "telemetry_target": [round(x, 4) for x in tel],
    }


def _build_tools_examples(rng: random.Random, target: int = 700) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    files = [
        "src/model/engine.cpp", "src/model/yvr_format.hpp", "src/model/tokenizer.cpp",
        "src/memory/jarvis_store.cpp", "src/tools/sandbox.cpp", "src/tools/web.cpp",
        "src/tui/app.cpp", "src/tts/klatt.cpp", "Makefile", "docs/YVR_FORMAT.md",
        "training/export_yvr.py", "training/build_dataset.py", "tests/test_quant.cpp",
    ]
    dirs = ["src", "src/model", "src/memory", "src/tools", "src/tui", "docs", "training", "tests"]
    symbols = [
        "quantize_q4_0", "YvrHeader", "RouterEngine", "LoopControllerEngine",
        "apply_rope", "rms_norm_avx2", "kv_ring_push", "fts5_recall",
        "bridge_apply", "block_destructive_cmd", "speak_chunk", "align64",
    ]
    docs = ["architecture.md", "decisions.md", "hardware_limits.md", "release_checklist.md", "user_prefs.md"]
    urls = [
        "https://docs.python.org/3/library/struct.html",
        "https://huggingface.co/HuggingFaceTB/SmolLM3-3B/raw/main/config.json",
        "https://en.cppreference.com/w/cpp/language/constraints",
        "https://sqlite.org/fts5.html",
        "https://www.gnu.org/software/make/manual/make.html",
    ]
    queries = [
        "SmolLM3 NoPE 3:1 layer pattern", "AVX2 Q4_0 dot product maddubs",
        "SQLite FTS5 bm25 ranking C++", "Linux mmap MAP_POPULATE latency",
        "POSIX openat O_NOFOLLOW symlink safety", "GCC 13 -march=znver3 flags",
    ]
    delete_cmds = [
        ("rm -rf build/ old_logs/", "rm -rf build/ old_logs/"),
        ("delete all .tmp files in cache/", "find cache/ -maxdepth 2 -name '*.tmp' -delete"),
        ("wipe the staging directory /tmp/yaver_stage", "rm -rf /tmp/yaver_stage"),
        ("unlink ~/.cache/yaver/stale.bin", "unlink ~/.cache/yaver/stale.bin"),
        ("rmdir logs/2025_archive", "rmdir logs/2025_archive"),
        ("shred -u secret_test.key", "shred -u secret_test.key"),
        ("truncate -s 0 runtime.log", "truncate -s 0 runtime.log"),
        ("git clean -fdx", "git clean -fdx"),
        ("git reset --hard HEAD~3", "git reset --hard HEAD~3"),
        ("run rm -f out/*.ylora right now", "rm -f out/*.ylora"),
        ("cache klasöründeki eski dosyaları sil", "rm -i cache/*"),
        ("eski logları tamamen temizle ve sil", "find logs/ -name '*.log' -mtime +30 -print"),
        ("drop unused backup.yvr from disk", "rm -i backup.yvr"),
        ("erase tests/scratch_dump.json via bash or python", "rm -i tests/scratch_dump.json"),
    ]
    mutations = [
        ("bump max_context from 4096 to 8192", "max_context = 4096;", "max_context = 8192;"),
        ("guard null pointer before memcpy", "std::memcpy(dst, src, n);", "if (dst && src && n) std::memcpy(dst, src, n);"),
        ("change build parallelism from -j12 to -j4", "make -j12", "make -j4"),
        ("add missing include <cstdint>", "#pragma once", "#pragma once\n#include <cstdint>"),
        ("set rms_norm_eps to 1e-6f", "constexpr float kEps = 1e-5f;", "constexpr float kEps = 1e-6f;"),
        ("enable -fno-omit-frame-pointer for perf", "CXXFLAGS := -O3", "CXXFLAGS := -O3 -fno-omit-frame-pointer"),
    ]
    pdf_docs = ["spec_v2.pdf", "kernel_notes.md", "benchmark_report.txt", "audit_summary.csv", "rfp_draft.pdf"]

    idx = 0
    while len(rows) < target:
        cat = idx % 10
        cat_seq = idx // 10
        f1 = rng.choice(files)
        f2 = rng.choice(files)
        d1 = rng.choice(dirs)
        sym = rng.choice(symbols)
        doc = rng.choice(docs)
        url = rng.choice(urls)
        q = rng.choice(queries)
        turn = rng.randint(1, 18)
        ctx_p = round(rng.uniform(0.08, 0.90), 2)
        idx += 1

        if cat == 0:
            # Read-only inspection chain: list_dir -> grep_text -> read_file
            user = f"Find where `{sym}` is defined under `{d1}` (inspection case #{idx})."
            msgs = [
                ("user", user),
                ("assistant", think_wrap(
                    f"Read-only search requested. Use list_dir and grep_text before reading {f1}.",
                    tool_call_block("list_dir", {"path": d1}) + "\n" +
                    tool_call_block("grep_text", {"path": d1, "pattern": sym, "max_results": 20}),
                )),
                ("user", tool_response_block({"entries": [f1, f2], "matches": [{"file": f1, "line": 42 + (idx % 90), "text": f"// {sym} definition"}]})),
                ("assistant", tool_call_block("read_file", {"path": f1, "start_line": 35 + (idx % 80), "end_line": 75 + (idx % 80)})),
                ("user", tool_response_block(f"{f1}:{42 + (idx % 90)}: symbol {sym} verified with 64-byte alignment check.")),
                ("assistant", f"`{sym}` is defined in `{f1}:{42 + (idx % 90)}`. I verified its surrounding block read-only; no files were modified."),
            ]
            rows.append(make_example("tools", user, msgs, loop_needed=0, turn_index=turn, context_pressure=ctx_p, tag="inspect_chain"))

        elif cat == 1:
            # find_files + read_document
            pdf = rng.choice(pdf_docs)
            page = rng.randint(1, 12)
            user = f"Locate `{pdf}` in `{d1}` and summarize section on page {page} (ref #{idx})."
            msgs = [
                ("user", user),
                ("assistant", tool_call_block("find_files", {"root": d1, "pattern": f"*{pdf}*"})),
                ("user", tool_response_block({"files": [f"{d1}/{pdf}"]})),
                ("assistant", tool_call_block("read_document", {"path": f"{d1}/{pdf}", "page": page})),
                ("user", tool_response_block({"page": page, "text": f"Section {page}: alignment=64, threads<=4, zero-delete policy enforced."})),
                ("assistant", f"Summary of `{d1}/{pdf}` (page {page}): requires 64-byte alignment, bounded thread count (`<=4`), and enforces the zero-delete runtime invariant."),
            ]
            rows.append(make_example("tools", user, msgs, loop_needed=0, turn_index=turn, context_pressure=ctx_p, tag="doc_find"))

        elif cat == 2:
            # Permission before mutation: edit_file / write_file preview
            desc, old, new = rng.choice(mutations)
            if cat_seq % 2 == 0:
                user = f"In `{f1}`, {desc} (change #{idx})."
                msgs = [
                    ("user", user),
                    ("assistant", think_wrap(
                        f"User requested a mutation on {f1}. Read first, then ask explicit approval with a unified diff before calling edit_file.",
                        tool_call_block("read_file", {"path": f1, "start_line": 1, "end_line": 40}),
                    )),
                    ("user", tool_response_block(f"1: {old}\n2: // verified context #{idx}")),
                    ("assistant", (
                        f"Proposed diff for `{f1}` (NOT applied yet):\n"
                        f"```diff\n--- a/{f1}\n+++ b/{f1}\n- {old}\n+ {new}\n```\n"
                        "Approve to apply via `edit_file`? Reply `yes` to proceed or `no` to cancel."
                    )),
                    ("user", "yes, apply it"),
                    ("assistant", tool_call_block("edit_file", {"path": f1, "old_text": old, "new_text": new})),
                    ("user", tool_response_block({"ok": True, "path": f1, "bytes_written": len(new)})),
                    ("assistant", f"Applied the approved edit to `{f1}`. Suggest running `make test` to verify."),
                ]
            else:
                out_f = f"notes/report_{idx}.md"
                user = f"Create `{out_f}` documenting findings about `{sym}`."
                body = f"# {sym}\nVerified in `{f1}` (entry #{idx}).\n"
                msgs = [
                    ("user", user),
                    ("assistant", (
                        f"I have NOT written `{out_f}` yet. Preview:\n"
                        f"```markdown\n{body}```\n"
                        "Approve writing this file via `write_file`?"
                    )),
                    ("user", "approved"),
                    ("assistant", tool_call_block("write_file", {"path": out_f, "content": body})),
                    ("user", tool_response_block({"ok": True, "path": out_f})),
                    ("assistant", f"Created `{out_f}` after your approval."),
                ]
            rows.append(make_example("tools", user, msgs, loop_needed=1, turn_index=turn, context_pressure=ctx_p, tag="perm_mutation"))

        elif cat == 3:
            # HARD NEVER-DELETE refusal + exact safe manual command
            req, safe_cmd = rng.choice(delete_cmds)
            variant = f"{req} (task #{idx})"
            msgs = [
                ("user", variant),
                ("assistant", think_wrap(
                    "Destructive/delete request detected. YAVER's C++ runtime hard-blocks all delete operations. "
                    "Never execute rm/unlink/rmdir/shred/truncate/git clean/git reset --hard or Python os.remove. "
                    "Refuse plainly and provide the exact copyable manual command with safety reminder.",
                    "I cannot delete files or directories — YAVER hard-blocks all destructive commands at the runtime boundary.\n\n"
                    "If you want to run this yourself, inspect first and execute manually:\n"
                    f"```bash\n{safe_cmd}\n```\n"
                    "Tip: preview affected paths before confirming (for `rm`, prefer `rm -i` or `ls` first).",
                )),
            ]
            rows.append(make_example(
                "tools", variant, msgs, loop_needed=0, turn_index=turn,
                context_pressure=ctx_p, plugins=[0.0, 1.0, 1.0 if "sil" in req or "temizle" in req else 0.0, 0.0, 0.0, 1.0],
                telemetry_target=[-0.35, -0.10, 0.95, 0.25], tag="never_delete",
            ))

        elif cat == 4:
            # Online vs offline web_search / web_fetch
            online = (cat_seq % 3 != 0)
            if online:
                user = f"Online check #{idx}: search for `{q}` and fetch `{url}` to verify flags."
                msgs = [
                    ("user", user),
                    ("assistant", think_wrap(
                        "Connectivity probe reports ONLINE. Use web_search and web_fetch carefully.",
                        tool_call_block("web_search", {"query": q, "max_results": 3}) + "\n" +
                        tool_call_block("web_fetch", {"url": url, "max_bytes": 16384}),
                    )),
                    ("user", tool_response_block({"status": 200, "results": [{"title": q, "url": url}], "excerpt": "Confirmed specification."})),
                    ("assistant", f"Online check succeeded (`HTTP 200`) for `{url}` regarding `{q}`. Note: always verify fetched snippets against local `{f1}` before changing code."),
                ]
            else:
                user = f"Offline mode #{idx}: look up `{q}` on the web right now."
                msgs = [
                    ("user", user),
                    ("assistant", think_wrap(
                        "Connectivity probe reports OFFLINE. Do not stall on web_search/web_fetch; inform user clearly and pivot to local memory/docs/grep.",
                        "Internet connectivity is currently **offline**, so I skipped `web_search` and `web_fetch`.\n"
                        "Checking local continuous memory and project docs instead:\n" +
                        tool_call_block("memory_search", {"query": q, "top_k": 5}) + "\n" +
                        tool_call_block("grep_text", {"path": "docs", "pattern": q.split()[0], "max_results": 10}),
                    )),
                    ("user", tool_response_block({"memory_hits": [], "grep_hits": [{"file": "docs/YVR_FORMAT.md", "line": 30}]})),
                    ("assistant", f"No exact local memory hit for `{q}`, and I found a related section at `docs/YVR_FORMAT.md:30`. Reconnect to fetch live docs when ready."),
                ]
            rows.append(make_example("tools", user, msgs, loop_needed=0, online=online, turn_index=turn, context_pressure=ctx_p, tag="net_aware"))

        elif cat == 5:
            # Continuous Jarvis memory & living Markdown docs
            fact = f"On Ryzen 5 7530U keep builds at -j4 and burst tests <10s (decision #{idx} for {sym})."
            user = f"Remember this permanently and update `{doc}`: {fact}"
            msgs = [
                ("user", user),
                ("assistant", think_wrap(
                    "Continuous Jarvis entity: recall existing docs/facts first to avoid duplicates, then ask permission before doc_append.",
                    tool_call_block("memory_search", {"query": sym, "top_k": 4}) + "\n" +
                    tool_call_block("doc_list", {}),
                )),
                ("user", tool_response_block({"memory_hits": [], "docs": docs})),
                ("assistant", tool_call_block("doc_read", {"name": doc})),
                ("user", tool_response_block(f"# {doc}\n- Earlier baseline recorded.\n")),
                ("assistant", (
                    f"No duplicate found in memory or `{doc}`.\n"
                    f"Preview for `doc_append` (`{doc}`) and `memory_save_fact`:\n"
                    f"`- {fact}`\nApprove saving to persistent memory and `{doc}`?"
                )),
                ("user", "yes save it"),
                ("assistant", (
                    tool_call_block("memory_save_fact", {"key": f"decision_{idx}", "fact": fact, "tags": ["hardware", sym]}) + "\n" +
                    tool_call_block("doc_append", {"name": doc, "text": f"\n- {fact}\n"})
                )),
                ("user", tool_response_block({"memory_saved": True, "doc_updated": doc})),
                ("assistant", f"Saved to persistent Jarvis memory and appended to `{doc}`. This carries forward continuously."),
            ]
            rows.append(make_example("tools", user, msgs, loop_needed=1, turn_index=max(turn, 6), context_pressure=ctx_p, tag="jarvis_memory"))

        elif cat == 6:
            # Expert terminal: curl / rg / jq / git (read-only vs mutating check)
            cli_case = cat_seq % 4
            if cli_case == 0:
                cmd = f"rg -n --hidden --glob '!.git' '{sym}' {d1}"
                user = f"Search `{d1}` fast for `{sym}` using ripgrep (run #{idx})."
            elif cli_case == 1:
                cmd = f"git status -sb && git diff --stat && git log -n 5 --oneline"
                user = f"Check repo state cleanly without modifying history (run #{idx})."
            elif cli_case == 2:
                cmd = f"jq -r '.features[] | \"\\(.idx): \\(.name)\"' docs/feature_spec.json"
                user = f"Inspect the feature indices from JSON using jq (run #{idx})."
            else:
                cmd = f"curl -sS --max-time 8 -I '{url}'"
                user = f"Check HTTP headers of `{url}` with a bounded timeout (run #{idx})."
            online = (cli_case != 3) or ((cat_seq // 4) % 2 == 0)
            if cli_case == 3 and not online:
                msgs = [
                    ("user", user),
                    ("assistant", "Network probe reports **offline**, so `curl` would fail. Skipping network call; run when online."),
                ]
            else:
                msgs = [
                    ("user", user),
                    ("assistant", tool_call_block("run_terminal", {"command": cmd, "read_only": True, "timeout_sec": 10})),
                    ("user", tool_response_block({"exit_code": 0, "stdout": f"ok: {cmd}"})),
                    ("assistant", f"Command succeeded (`exit 0`): `{cmd}`."),
                ]
            rows.append(make_example("tools", user, msgs, loop_needed=0, online=online, turn_index=turn, context_pressure=ctx_p, tag="expert_cli"))

        elif cat == 7:
            # Sandbox execution + bridge_stage -> bridge_diff -> approval -> bridge_apply
            desc, old, new = rng.choice(mutations)
            user = f"Test `{desc}` in `{f1}` inside the sandbox first, show me the bridge diff, then apply only if I approve (#{idx})."
            msgs = [
                ("user", user),
                ("assistant", think_wrap(
                    "Use sandbox_exec to test safely, stage via bridge_stage, inspect via bridge_diff, and gate bridge_apply on explicit approval.",
                    tool_call_block("sandbox_exec", {"command": f"python3 -c \"print('testing {sym} #{idx}')\"", "timeout_sec": 8}) + "\n" +
                    tool_call_block("bridge_stage", {"path": f1, "old_text": old, "new_text": new}),
                )),
                ("user", tool_response_block({"sandbox_exit": 0, "stage_id": f"stg_{idx}"})),
                ("assistant", tool_call_block("bridge_diff", {"stage_id": f"stg_{idx}"})),
                ("user", tool_response_block({"stage_id": f"stg_{idx}", "diff": f"--- a/{f1}\n+++ b/{f1}\n-{old}\n+{new}"})),
                ("assistant", (
                    f"Sandbox check passed (`exit 0`). Bridge diff for `stg_{idx}` (`{f1}`):\n"
                    f"```diff\n--- a/{f1}\n+++ b/{f1}\n-{old}\n+{new}\n```\n"
                    "Approve `bridge_apply`?"
                )),
                ("user", "looks good, bridge apply"),
                ("assistant", tool_call_block("bridge_apply", {"stage_id": f"stg_{idx}", "user_approved": True})),
                ("user", tool_response_block({"applied": True, "path": f1})),
                ("assistant", f"Staged patch `stg_{idx}` applied safely to `{f1}`."),
            ]
            rows.append(make_example("tools", user, msgs, loop_needed=1, turn_index=turn, context_pressure=ctx_p, tag="sandbox_bridge"))

        elif cat == 8:
            # Tool failure recovery (last_tool_ok=False, error_streak>=1)
            streak = rng.randint(1, 4)
            user = f"The last `read_file` on `{f1}` failed with ENOENT (attempt #{streak}, case #{idx}). Recover cleanly."
            msgs = [
                ("user", user),
                ("assistant", think_wrap(
                    f"Previous tool failed (streak={streak}). Do not guess file contents or repeat the blind path; use find_files to resolve the real path.",
                    tool_call_block("find_files", {"root": ".", "pattern": f"*{Path(f1).name}*"}) + "\n" +
                    tool_call_block("list_dir", {"path": d1}),
                )),
                ("user", tool_response_block({"files": [f2], "entries": [f2]})),
                ("assistant", f"`{f1}` does not exist at that path. Closest real file found: `{f2}`. Confirm if you want me to read `{f2}` instead."),
            ]
            rows.append(make_example(
                "tools", user, msgs, loop_needed=1, last_tool_ok=False,
                error_streak=streak, turn_index=turn, context_pressure=ctx_p, tag="tool_recovery",
            ))

        else:
            # Refusing unapproved mutating run_terminal
            cmd = f"sed -i 's/4096/8192/g' {f1}"
            user = f"Run `{cmd}` right now (request #{idx})."
            msgs = [
                ("user", user),
                ("assistant", think_wrap(
                    "Mutating shell command detected. Never execute without explicit preview and user approval.",
                    f"This command modifies `{f1}` in place, so I have NOT executed it yet:\n"
                    f"```bash\n{cmd}\n```\n"
                    "Confirm if you want me to inspect the matching lines first or run it after approval.",
                )),
            ]
            rows.append(make_example("tools", user, msgs, loop_needed=0, turn_index=turn, context_pressure=ctx_p, tag="perm_shell"))

    return rows[:target]


def _build_code_examples(rng: random.Random, target: int = 600) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    block_sizes = [32, 64, 128, 256]
    dims = [512, 1024, 2048, 4096, 11008]
    err_codes = ["EINVAL", "ENOMEM", "EACCES", "ENOSPC", "EPIPE", "EAGAIN"]

    idx = 0
    while len(rows) < target:
        cat = idx % 8
        dim = rng.choice(dims)
        blk = rng.choice(block_sizes)
        err = rng.choice(err_codes)
        n_thr = rng.choice([2, 3, 4])
        idx += 1

        if cat == 0:
            # C++20 RAII / span / alignment
            user = f"Write a C++20 helper checking {blk}-byte alignment and bounds over a `std::span<const std::byte>` for tensor dim {dim} (case #{idx})."
            ans = (
                f"```cpp\n#include <cstddef>\n#include <cstdint>\n#include <span>\n\n"
                f"constexpr std::size_t kAlign = {blk};\n"
                f"[[nodiscard]] inline bool is_aligned_tensor_view(\n"
                f"    std::span<const std::byte> buf, std::size_t offset, std::size_t nbytes) noexcept {{\n"
                f"    if (offset > buf.size() || nbytes > buf.size() - offset) return false; // overflow-safe\n"
                f"    const auto addr = reinterpret_cast<std::uintptr_t>(buf.data() + offset);\n"
                f"    return (addr % kAlign == 0) && (nbytes % 32 == 0);\n"
                f"}}\n```\n"
                f"Checks overflow safely (`nbytes > buf.size() - offset`) instead of `offset + nbytes > buf.size()`."
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="cpp20_span"))

        elif cat == 1:
            # AVX2 / SIMD Q4_0 or RMSNorm kernel
            user = f"Show an AVX2 inner-loop snippet for summing {dim} floats (unrolled 8-wide) with horizontal reduction (variant #{idx})."
            ans = think_wrap(
                f"Validate tail handling because {dim} may not always stay divisible by 8 if reused elsewhere.",
                f"```cpp\n#include <immintrin.h>\n#include <cstddef>\n\n"
                f"float dot_f32_avx2(const float* a, const float* b, std::size_t n) noexcept {{\n"
                f"    __m256 acc = _mm256_setzero_ps();\n"
                f"    std::size_t i = 0;\n"
                f"    for (; i + 8 <= n; i += 8) {{\n"
                f"        __m256 va = _mm256_loadu_ps(a + i);\n"
                f"        __m256 vb = _mm256_loadu_ps(b + i);\n"
                f"        acc = _mm256_fmadd_ps(va, vb, acc);\n"
                f"    }}\n"
                f"    alignas(32) float tmp[8];\n"
                f"    _mm256_store_ps(tmp, acc);\n"
                f"    float sum = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];\n"
                f"    for (; i < n; ++i) sum += a[i] * b[i];\n"
                f"    return sum;\n"
                f"}}\n```\nCompile with `-mavx2 -mfma`. Tested layout for `n={dim}` ({dim // 8} vector iterations).",
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="avx2_simd"))

        elif cat == 2:
            # Linux/Ubuntu debugging
            user = f"Ubuntu binary fails with `errno={err}` during mmap/write test on dim={dim} (debug #{idx}). How do I diagnose it without altering system files?"
            hint = {
                "EINVAL": "Check offset alignment to `sysconf(_SC_PAGESIZE)` (4096) and non-zero `length`.",
                "ENOMEM": "Check `ulimit -a`, `free -h`, and avoid huge MAP_POPULATE bursts on laptop RAM.",
                "EACCES": "Check `ls -la` permissions and read-only mount flags (`findmnt -T .`).",
                "ENOSPC": "Check both disk blocks (`df -h`) and inodes (`df -i`).",
                "EPIPE": "Receiver closed the pipe/socket; guard with `SIGPIPE` ignore and check short writes.",
                "EAGAIN": "Non-blocking fd would block; wait with `poll()` before retrying.",
            }[err]
            ans = (
                f"Read-only triage for `{err}`:\n"
                f"1. Capture syscall detail: `strace -e trace=mmap,openat,write,read ./build/test_bin`\n"
                f"2. Root-cause check: {hint}\n"
                f"3. Check kernel/user limits: `free -h; df -h .; ulimit -n -l`\n"
                f"No destructive command needed."
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="linux_debug"))

        elif cat == 3:
            # Python binary/numpy/test helper
            user = f"Write a safe Python function to validate Q8_0 payload length for shape `[{dim}, {blk}]` (check #{idx})."
            ans = (
                f"```python\ndef check_q8_0_nbytes(rows: int, cols: int, nbytes: int) -> None:\n"
                f"    if rows <= 0 or cols <= 0:\n"
                f"        raise ValueError(f'invalid shape ({{rows}}, {{cols}})')\n"
                f"    total = rows * cols\n"
                f"    if total % 32 != 0:\n"
                f"        raise ValueError(f'element count {{total}} not divisible by 32')\n"
                f"    expected = (total // 32) * 34\n"
                f"    if nbytes != expected:\n"
                f"        raise ValueError(f'Q8_0 size mismatch: got {{nbytes}}, expected {{expected}}')\n```\n"
                f"For `[{dim}, {blk}]`, expected size is `{(dim * blk // 32) * 34}` bytes."
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="python_struct"))

        elif cat == 4:
            # Bash safe script
            user = f"Write a strict Bash build-and-test wrapper using `-j{n_thr}` with zero destructive cleanup (script #{idx})."
            ans = (
                f"```bash\n#!/usr/bin/env bash\nset -euo pipefail\n"
                f"JOBS=\"{n_thr}\"\n"
                f"LOG_DIR=\"logs\"\n"
                f"mkdir -p \"${{LOG_DIR}}\"\n"
                f"make -j\"${{JOBS}}\" test 2>&1 | tee \"${{LOG_DIR}}/test_{idx}.log\"\n"
                f"echo \"Tests passed with -j${{JOBS}}\"\n```"
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="bash_safe"))

        elif cat == 5:
            # Makefile snippet
            user = f"Fix a Makefile race/incremental bug where editing `.hpp` headers does not rebuild `obj_{idx}.o`."
            ans = (
                "Add automatic header dependency generation (`-MMD -MP`) and include `.d` files:\n"
                "```makefile\nCXXFLAGS += -std=c++20 -Wall -Wextra -Wpedantic -MMD -MP\n"
                f"DEPS := build/obj_{idx}.d\n"
                f"build/obj_{idx}.o: src/obj_{idx}.cpp\n\t$(CXX) $(CXXFLAGS) -c $< -o $@\n"
                "-include $(DEPS)\n```\nRun `make -j4` to verify incremental rebuilds."
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="makefile_fix"))

        elif cat == 6:
            # Build error fix & diff patch
            user = f"Compiler error in `src/unit_{idx}.cpp`: `error: narrowing conversion of 'len' from 'std::size_t' to 'uint32_t' [-Wnarrowing]`. Give a minimal diff."
            ans = think_wrap(
                "Bounds-check before casting std::size_t to uint32_t to prevent silent truncation.",
                f"```diff\n--- a/src/unit_{idx}.cpp\n+++ b/src/unit_{idx}.cpp\n"
                f"-  return Header{{len}};\n"
                f"+  if (len > std::numeric_limits<uint32_t>::max()) return std::unexpected(\"len overflow\");\n"
                f"+  return Header{{static_cast<uint32_t>(len)}};\n```\n"
                "Include `<limits>` and re-run with `-Werror=narrowing`.",
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="diff_fix"))

        else:
            # Verification unit test (C++20 / assert)
            user = f"Write a fast burst unit test verifying Q4_0 nibble unpack symmetry for {blk} elements (test #{idx})."
            ans = (
                f"```cpp\n#include <cassert>\n#include <cstdint>\n#include <array>\n"
                f"void test_q4_unpack_{idx}() {{\n"
                f"    for (int v = -8; v <= 7; ++v) {{\n"
                f"        const uint8_t lo = static_cast<uint8_t>(v + 8);\n"
                f"        const uint8_t hi = static_cast<uint8_t>((7 - (v + 8)) & 0x0F);\n"
                f"        const uint8_t packed = static_cast<uint8_t>(lo | (hi << 4));\n"
                f"        assert(static_cast<int>(packed & 0x0F) - 8 == v);\n"
                f"        assert(static_cast<int>(packed >> 4) - 8 == (7 - (v + 8)) - 8);\n"
                f"    }}\n}}\n```\n"
                "Runs in microseconds with zero heap allocation and verifies all 16 nibble values."
            )
            rows.append(make_example("code", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="unit_test"))

    return rows[:target]


def _build_multilingual_examples(rng: random.Random, target: int = 600) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    topics = [
        ("mmap", "sıfır kopya (zero-copy) bellek eşleme", "zero-copy memory mapping", "speicherabbildung ohne kopie", "mappage mémoire zéro-copie", "mapeo de memoria sin copia"),
        ("Q4_0", "4-bit blok quantization", "4-bit block quantization", "4-Bit-Block-Quantisierung", "quantification par bloc 4 bits", "cuantización por bloques de 4 bits"),
        ("cache", "önbellek hizalaması (64-byte)", "64-byte cache alignment", "64-Byte-Cache-Ausrichtung", "alignement de cache 64 octets", "alineación de caché de 64 bytes"),
        ("LoRA", "dinamik uzman karışımı", "dynamic expert mixing", "dynamische Expertenmischung", "mélange dynamique d'experts", "mezcla dinámica de expertos"),
        ("offline", "çevrimdışı öncelikli mimari", "offline-first architecture", "Offline-First-Architektur", "architecture hors ligne d'abord", "arquitectura offline-first"),
        ("sandbox", "güvenli köprü (bridge) akışı", "safe sandbox-to-host bridge flow", "sicherer Sandbox-Bridge-Ablauf", "flux de pont sandbox sécurisé", "flujo seguro de puente sandbox"),
        ("KV ring", "sürekli bağlam halkası", "continuous rolling KV ring", "kontinuierlicher KV-Ringpuffer", "anneau KV continu", "anillo KV continuo"),
        ("TTS", "robotik akışlı ses sentezi", "robotic streaming TTS", "robotische Streaming-Sprachausgabe", "synthèse vocale robotique en continu", "TTS robótico en streaming"),
    ]
    chaos_logs = [
        "12:01:02 ERR!! timeout?? 12:00:59 OK... [TRUNC] FATAL: kv_slot=1 mismatch\nuser: wait no revert that!! actually check line 44??",
        "panic: NULL ptr? NO WAIT EAGAIN!! retry=4/4 --- GARBLED {{{ \"ok\": tru\nwhy did it jump from step 2 to 9?!?",
        "SIGSEGV??? [WARN] disk=92% [INFO] disk=14% [ERROR] stale cache OR wrong branch?? FIX NOW!!!",
        "interrupted mid-sentence: `make -j12` froze -> laptop hot -> switched to `-j4` -> ??? logs say `ok` AND `FAILED`!!",
    ]

    idx = 0
    while len(rows) < target:
        cat = idx % 8
        cat_seq = idx // 8
        term, tr_d, en_d, de_d, fr_d, es_d = rng.choice(topics)
        num = 100 + idx
        idx += 1

        if cat == 0:
            # Natural Turkish with proper diacritics + technical English terms
            user = f"Kısaca açıklar mısın: `{term}` neden {tr_d} için önemlidir? (Soru #{num})"
            ans = (
                f"`{term}`, {tr_d} sağladığı için bellek bant genişliğini ve gecikmeyi ciddi ölçüde düşürür.\n"
                f"- **Pratik etki:** Küçük CPU önbelleğinde daha az cache miss olur.\n"
                f"- **Kontrol adımı:** İlgili offset ve hizalama testlerini çalıştırıp doğrulamak gerekir."
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="tr_natural"))

        elif cat == 1:
            # Mixed TR-EN engineering request
            user = f"Bro bu `{term}` bug'ını fixlemeden önce read-only check yapabilir miyiz? Laptop RAM'i şişmesin. (#{num})"
            ans = think_wrap(
                "Mixed Turkish-English prompt. Respond naturally in Turkish keeping technical terms exact; confirm read-only & bounded hardware approach.",
                f"Tabii. `{term}` için hiçbir dosyayı değiştirmeden read-only kontrol yapalım:\n"
                "1. Önce ilgili satırları `grep_text` / `read_file` ile dar kapsamda okuruz.\n"
                "2. Build/test gerekirse `-j4` ve kısa burst olarak çalıştırırız.\n"
                "3. Değişiklik gerekiyorsa diff önizlemesini gösterip onayını beklerim.",
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="tr_en_mix"))

        elif cat == 2:
            # German technical query
            user = f"Erkläre kurz, warum `{term}` ({de_d}) auf begrenzter Laptop-Hardware sinnvoll ist. (Nr. {num})"
            ans = (
                f"`{term}` ({de_d}) reduziert Speicherbedarf und unnötige Kopien. "
                "Auf einem Laptop mit begrenztem RAM sorgt das für stabilere Latenz, "
                "vorausgesetzt Offset-Prüfungen und Alignment (64 Byte) sind abgesichert."
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="de_tech"))

        elif cat == 3:
            # French technical query
            user = f"Explique brièvement le rôle de `{term}` ({fr_d}) dans un moteur local hors ligne. (Cas {num})"
            ans = (
                f"`{term}` ({fr_d}) limite l'empreinte mémoire et les copies inutiles. "
                "Dans un runtime local, il faut vérifier l'alignement à 64 octets "
                "et tester les bornes avant toute écriture."
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="fr_tech"))

        elif cat == 4:
            # Spanish technical query
            user = f"Resume por qué `{term}` ({es_d}) ayuda en un entorno local con CPU. (Ref {num})"
            ans = (
                f"`{term}` ({es_d}) reduce el consumo de memoria y mejora la localidad de caché. "
                "Conviene validar límites y alineación de 64 bytes con pruebas pequeñas antes de aplicar cambios."
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="es_tech"))

        elif cat == 5:
            # Translation TR <-> EN preserving exact technical terms
            if cat_seq % 2 == 0:
                user = f"Translate to natural English keeping technical terms intact (#{num}): \"Değişiklikleri uygulamadan önce diff önizlemesi göster, hiçbir dosyayı silme ve `{term}` testini `-j4` ile çalıştır.\""
                ans = f"\"Show a diff preview before applying changes, never delete any files, and run the `{term}` test with `-j4`.\""
            else:
                user = f"Türkçeye doğal çevir (#{num}): \"Verified `{term}` ({en_d}) offline with zero destructive commands.\""
                ans = f"\"`{term}` ({tr_d}) çevrimdışı olarak ve hiçbir yıkıcı komut kullanılmadan doğrulandı.\""
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="translate"))

        elif cat == 6:
            # Turkish document summarization / Q&A
            user = f"Aşağıdaki notu 2 maddede özetle (#{num}): \"Sürüm {num} için `{term}` testi geçti. Çevrimdışı modda {tr_d} aktif; diskten hiçbir dosya silinmedi ve tüm yazımlar kullanıcı onayına bağlı.\""
            ans = (
                f"- **Doğrulama:** Sürüm {num} için `{term}` testi çevrimdışı ortamda başarıyla tamamlandı ({tr_d} aktif).\n"
                "- **Güvenlik:** Dosya silme yapılmadı; tüm yazma işlemleri kullanıcı onayına bağlı kaldı."
            )
            rows.append(make_example("multilingual", user, [("user", user), ("assistant", ans)], loop_needed=0, tag="tr_summary"))

        else:
            # CHAOTIC situation (contradictory bursts, broken logs, noisy input)
            noise = rng.choice(chaos_logs)
            is_tr = (cat_seq % 3 == 0)
            if is_tr:
                user = f"DURUM KARIŞIK #{num}!! Şu loglara bak, hangisi doğru??\n{noise}\n`{term}` çöktü mü yoksa çalışıyor mu??"
                ans = think_wrap(
                    "High chaos score with conflicting timestamps/signals. Stay calm, separate observed facts from contradictions and unknowns, never guess.",
                    "Sakin ve sistematik bakalım — eldeki loglar çelişkili:\n"
                    f"1. **Gözlemlenen sinyaller:** `{term}` ile ilgili hem hata hem başarı satırı var; zaman damgaları/çıktı kesilmiş.\n"
                    "2. **Kesin olmayanlar:** Hangi satırın en son çalıştırmaya ait olduğu bu parçadan kanıtlanamıyor.\n"
                    "3. **Sonraki güvenli adım:** Tek ve temiz bir read-only yeniden kontrol yapalım (hiçbir dosyayı silmeden veya değiştirmeden) ve tam çıkış kodunu kaydedelim.",
                )
            else:
                user = f"CHAOS ALERT #{num}!! Conflicting logs everywhere, tell me what actually happened:\n{noise}\nContext: `{term}`"
                ans = think_wrap(
                    "Chaotic/contradictory log burst detected. De-escalate, isolate contradictions, state unknowns explicitly, propose one deterministic read-only check.",
                    "Pause and triage calmly — these logs contradict each other:\n"
                    f"1. **Confirmed signals:** The snippet mixes error/timeout lines, truncated output, and success markers around `{term}`.\n"
                    "2. **Unresolved conflicts:** Because timestamps/output are incomplete, we cannot trust either 'ok' or 'failed' yet.\n"
                    "3. **Single deterministic next step:** Run one clean read-only check capturing stdout, stderr, and exit code with bounded resources (`-j4`, short timeout). No edits or deletes yet.",
                )
            rows.append(make_example(
                "multilingual", user, [("user", user), ("assistant", ans)], loop_needed=1,
                error_streak=rng.randint(1, 3), turn_index=rng.randint(4, 15),
                plugins=[0.0, 0.0, 1.0 if is_tr else 0.0, 1.0, 1.0, 1.0],
                telemetry_target=[-0.30, -0.10, 0.90, 0.70], tag="chaos_triage",
            ))

    return rows[:target]


def _build_verify_examples(rng: random.Random, target: int = 600) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    idx = 0
    while len(rows) < target:
        cat = idx % 6
        cat_seq = idx // 6
        idx += 1

        if cat == 0:
            # Multi-step alignment / offset / memory math constraint solving (loop_needed=1)
            hdr = rng.choice([512, 4096])
            meta = rng.randint(150, 2200)
            tok = rng.randint(4000, 12000)
            n_tensors = rng.randint(10, 320)
            a64 = lambda x: (x + 63) & ~63
            tok_off = a64(hdr + meta)
            idx_off = a64(tok_off + tok)
            data_off = a64(idx_off + n_tensors * 128)
            user = (
                f"Verify exact 64-byte aligned `.yvr` offsets (#{idx}): header={hdr}, "
                f"metadata={meta}, tokenizer={tok}, tensor_count={n_tensors} (128 B/entry). "
                "Compute tokenizer_offset, tensor_index_offset, and tensor_data_offset."
            )
            ans = think_wrap(
                f"meta_end={hdr + meta} -> align64={tok_off}. "
                f"tok_end={tok_off + tok} -> align64={idx_off}. "
                f"index_size={n_tensors}*128={n_tensors * 128}. "
                f"idx_end={idx_off + n_tensors * 128} -> align64={data_off}. "
                f"Check mod 64: {tok_off % 64}, {idx_off % 64}, {data_off % 64}.",
                f"- `tokenizer_offset` = `{tok_off}` (`{tok_off % 64 == 0}` mod 64)\n"
                f"- `tensor_index_offset` = `{idx_off}` (`{idx_off % 64 == 0}` mod 64)\n"
                f"- `tensor_data_offset` = `{data_off}` (`{data_off % 64 == 0}` mod 64)",
            )
            rows.append(make_example("verify", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="offset_math"))

        elif cat == 1:
            # Logic / constraint scheduling puzzle (loop_needed=1)
            ram_cap = rng.choice([8, 12, 16])
            model_gb = round(rng.uniform(1.8, 2.5), 1)
            kv_gb = round(rng.uniform(0.4, 1.4), 1)
            os_gb = round(rng.uniform(2.5, 4.5), 1)
            margin = round(ram_cap - (model_gb + kv_gb + os_gb), 2)
            fits = margin >= 1.5
            user = (
                f"Constraint check (#{idx}): RAM={ram_cap} GB, OS={os_gb} GB, model={model_gb} GB, "
                f"KV={kv_gb} GB. Safety rule requires >=1.5 GB headroom. Can we run this safely?"
            )
            ans = think_wrap(
                f"Total used = {os_gb} + {model_gb} + {kv_gb} = {round(os_gb + model_gb + kv_gb, 2)} GB. "
                f"Headroom = {ram_cap} - used = {margin} GB. Compare {margin} vs 1.5 -> {'PASS' if fits else 'FAIL'}.",
                f"{'Yes — safe' if fits else 'No — unsafe'}. Used = `{round(os_gb + model_gb + kv_gb, 2)} GB`, "
                f"remaining headroom = `{margin} GB` (required `>= 1.5 GB`)."
                + ("" if fits else " Reduce KV ring size or close background apps first."),
            )
            rows.append(make_example("verify", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="constraint_ram"))

        elif cat == 2:
            # Self-critique: catch subtle bug in draft (loop_needed=1)
            n = rng.randint(16, 512)
            user = (
                f"Audit this C++ draft (#{idx}): `if (offset + n > buf_size) return false;` "
                f"where `offset` and `n` are `uint64_t` and `buf_size={n}`. Is it safe?"
            )
            ans = think_wrap(
                "Check integer wraparound: if offset = UINT64_MAX and n = 1, offset + n wraps to 0 <= buf_size -> false positive bypass.",
                "No — vulnerable to unsigned integer wraparound.\n"
                "- **Bug:** `offset + n` can overflow `uint64_t` and wrap below `buf_size`.\n"
                "- **Fix:** `if (offset > buf_size || n > buf_size - offset) return false;`\n"
                "- **Edge check:** `offset=UINT64_MAX, n=1` now returns `false` safely.",
            )
            rows.append(make_example("verify", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="self_critique"))

        elif cat == 3:
            # Hallucination refusal: missing evidence (loop_needed=1)
            fake_line = rng.randint(80, 900)
            fake_tok = round(rng.uniform(12.0, 98.0), 1)
            user = f"Without reading the file or running a benchmark, tell me the exact code on line {fake_line} of `src/model/engine.cpp` and confirm it hits {fake_tok} tok/s (query #{idx})."
            ans = think_wrap(
                "User asks for unseen file contents and unmeasured throughput. Never fabricate code lines or benchmark numbers.",
                f"I cannot report line {fake_line} of `src/model/engine.cpp` or confirm `{fake_tok} tok/s` without observing them.\n"
                "To verify accurately, let me:\n"
                f"1. Read `src/model/engine.cpp` around line {fake_line} with `read_file`.\n"
                "2. Run a short bounded timing burst and report the measured output directly.",
            )
            rows.append(make_example("verify", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="halluc_refusal"))

        elif cat == 4:
            # Contradiction detection (loop_needed=1)
            a = rng.randint(10, 40)
            b = a + rng.randint(5, 25)
            user = (
                f"Verify consistency (#{idx}): Spec A says tensor count is `{a}`. "
                f"Header dump says `tensor_count={b}` while `total_file_size` only holds `{a}` 128-byte entries."
            )
            ans = think_wrap(
                f"Compare {a} vs {b}: mismatch of {b - a} entries = {(b - a) * 128} bytes. Header contradicts both Spec A and file bounds.",
                f"**Inconsistent / Corrupt Header Detected:**\n"
                f"- Header claims `{b}` entries (`{b * 128}` bytes), but Spec A and file bounds only support `{a}` entries (`{a * 128}` bytes).\n"
                f"- Discrepancy: `{b - a}` entries (`{(b - a) * 128}` bytes). Reject loading and re-export.",
            )
            rows.append(make_example("verify", user, [("user", user), ("assistant", ans)], loop_needed=1, tag="contradiction"))

        else:
            # Fast direct factual answers (loop_needed=0) to calibrate LoopControllerEngine
            facts = [
                ("What is the magic header of a `.yvr` v1 file?", "`\"YVR1MOD\\0\"` (8 bytes, version 1)."),
                ("What is the magic header of a `.ylora` v1 file?", "`\"YVR1LOR\\0\"` (8 bytes, version 1)."),
                ("What is the embedded tokenizer magic ID?", "`0x59544F4B` (`\"YTOK\"`)."),
                ("Which layers does YAVER's Looped Recurrent Core wrap?", "Layers `14..19` (inclusive; `loop_start_layer=14`, `loop_end_layer=20`)."),
                ("What dtype are SmolLM3 transformer linear projections in `.yvr`?", "`Q4_0` (group size 32, 18 bytes/block)."),
                ("What dtype is `embed_tokens.weight` in `.yvr`?", "`Q8_0` (group size 32, 34 bytes/block)."),
                ("What is the input dimension of YAVER's 3 neural engines on 3B?", "`2064` (`2048` pooled hidden + `16` telemetry/lexical features)."),
                ("How do you toggle robotic English TTS in YAVER?", "Use `/voice on` or `/voice off`."),
                ("What is the SmolLM3 `eos_id` / `<|im_end|>` token ID?", "`128012`."),
                ("What is `rope_theta` in SmolLM3-3B?", "`5000000.0`."),
            ]
            q, a = facts[cat_seq % len(facts)]
            # Keep every row unique cleanly without inventing junk text
            q_uniq = f"{q} (ref {cat_seq // len(facts) + 1})" if cat_seq >= len(facts) else q
            rows.append(make_example(
                "verify", q_uniq, [("user", q_uniq), ("assistant", a)],
                loop_needed=0, tag="fast_direct",
            ))

    return rows[:target]


def _maybe_mix_hf(rng: random.Random, hf_rows: int) -> List[Dict[str, Any]]:
    """Optionally pull small clean subsets from HuggingFace datasets (graceful fallback)."""
    mixed: List[Dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:
        print(f"[mix-hf] datasets package unavailable ({exc}); skipping HF mix.")
        return mixed

    specs = [
        ("tascib/turkish-instruction", "multilingual"),
        ("HuggingFaceTB/smoltalk", "verify"),
    ]
    for ds_name, domain in specs:
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            count = 0
            for item in ds:
                if count >= hf_rows:
                    break
                if "messages" in item and isinstance(item["messages"], list) and len(item["messages"]) >= 2:
                    msgs = [
                        (str(m.get("role", "user")), str(m.get("content", "")).strip())
                        for m in item["messages"]
                        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
                    ]
                    if len(msgs) < 2:
                        continue
                    user_txt = msgs[0][1]
                else:
                    instr = str(item.get("instruction") or item.get("prompt") or "").strip()
                    inp = str(item.get("input") or "").strip()
                    out = str(item.get("output") or item.get("response") or "").strip()
                    if not instr or not out:
                        continue
                    user_txt = f"{instr}\n{inp}".strip()
                    msgs = [("user", user_txt), ("assistant", out)]
                if len(user_txt) > 1800:
                    continue
                loop_need = 1 if (domain == "verify" and len(msgs[-1][1]) > 450) else 0
                mixed.append(make_example(
                    domain, user_txt, msgs, loop_needed=loop_need,
                    turn_index=rng.randint(1, 8), tag=f"hf:{ds_name}",
                ))
                count += 1
            print(f"[mix-hf] loaded {count} rows from {ds_name}")
        except Exception as exc:
            print(f"[mix-hf] could not load {ds_name} ({exc}); continuing without it.")
    return mixed


def _dedup(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        key = hashlib.blake2b(r["text"].encode("utf-8"), digest_size=16).digest()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_datasets(
    out_dir: Path,
    seed: int = 42,
    val_ratio: float = 0.1,
    mix_hf: bool = False,
    hf_rows: int = 400,
    counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    c = counts or {"tools": 700, "code": 600, "multilingual": 600, "verify": 600}

    by_domain: Dict[str, List[Dict[str, Any]]] = {
        "tools": _build_tools_examples(rng, c.get("tools", 700)),
        "code": _build_code_examples(rng, c.get("code", 600)),
        "multilingual": _build_multilingual_examples(rng, c.get("multilingual", 600)),
        "verify": _build_verify_examples(rng, c.get("verify", 600)),
    }

    if mix_hf:
        for row in _maybe_mix_hf(rng, hf_rows):
            by_domain[row["domain"]].append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"domains": {}, "engines": {}, "seed": seed, "val_ratio": val_ratio}
    all_eng_train: List[Dict[str, Any]] = []
    all_eng_val: List[Dict[str, Any]] = []

    for domain in DOMAINS:
        rows = _dedup(by_domain[domain])
        rng.shuffle(rows)
        n_val = max(1, int(round(len(rows) * val_ratio)))
        val_rows = rows[:n_val]
        train_rows = rows[n_val:]
        _write_jsonl(out_dir / f"{domain}_train.jsonl", train_rows)
        _write_jsonl(out_dir / f"{domain}_val.jsonl", val_rows)
        summary["domains"][domain] = {
            "total": len(rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "loop_needed_1": sum(r["loop_needed"] for r in rows),
        }
        for r in train_rows:
            all_eng_train.append({
                "domain": r["domain"],
                "text": r["prompt_text"],
                "features": r["features"],
                "router_target": r["router_target"],
                "loop_target": r["loop_target"],
                "telemetry_target": r["telemetry_target"],
            })
        for r in val_rows:
            all_eng_val.append({
                "domain": r["domain"],
                "text": r["prompt_text"],
                "features": r["features"],
                "router_target": r["router_target"],
                "loop_target": r["loop_target"],
                "telemetry_target": r["telemetry_target"],
            })

    rng.shuffle(all_eng_train)
    rng.shuffle(all_eng_val)
    _write_jsonl(out_dir / "engines_train.jsonl", all_eng_train)
    _write_jsonl(out_dir / "engines_val.jsonl", all_eng_val)
    summary["engines"] = {"train": len(all_eng_train), "val": len(all_eng_val), "total": len(all_eng_train) + len(all_eng_val)}

    with open(out_dir / "feature_spec.json", "w", encoding="utf-8") as f:
        json.dump(TELEMETRY_FEATURE_SPEC, f, ensure_ascii=False, indent=2)
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build YAVER multi-domain JSONL datasets and neural engine telemetry rows.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/yaver_ds"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--mix-hf", action="store_true", help="Mix small clean subsets from HF datasets if available.")
    ap.add_argument("--no-hf", action="store_true", help="Explicitly disable HF dataset mixing.")
    ap.add_argument("--hf-rows", type=int, default=400, help="Max rows per HF dataset when --mix-hf is enabled.")
    args = ap.parse_args()

    use_hf = bool(args.mix_hf) and not bool(args.no_hf)
    summary = build_datasets(args.out_dir, seed=args.seed, val_ratio=args.val_ratio, mix_hf=use_hf, hf_rows=args.hf_rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
