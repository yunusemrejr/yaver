#!/usr/bin/env python3
"""Publish YAVER's trained model bundle to Hugging Face and ModelScope.

Dry run (default, zero network calls):
  python3 tools/release_yaver.py --artifacts-dir <dir>

Generate checksums, manifest, and GitHub release notes only:
  python3 tools/release_yaver.py --artifacts-dir <dir> --target checksums --out-dir <dir>

Publish (requires explicit --publish):
  python3 tools/release_yaver.py --artifacts-dir <dir> --target hf --publish
  uv run --no-project --with modelscope python3 tools/release_yaver.py --artifacts-dir <dir> --target modelscope --publish

Self-test (synthetic temp bundle, zero network calls):
  python3 tools/release_yaver.py --self-test
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext"
MODEL_NAME = "YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext"
YVR_FILENAME = f"{MODEL_NAME}.yvr"
MODELSCOPE_ENDPOINT = "https://www.modelscope.ai"
MODELSCOPE_LOGIN = "uv run --with modelscope modelscope login"
MODELSCOPE_DESCRIPTION = (
    "YAVER: Looped 3B Transformer (SmolLM3-3B base, Apache-2.0) with 4 parallel Dynamic LoRA "
    "adapters, 3 built-in neural metacognitive engines, and O(1)-RAM Continuous KV Ring "
    "(mixed Q4_0/Q8_0 .yvr runtime for AVX2 CPUs)."
)

MAX_YVR_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB sanity ceiling
MAX_AUX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB per auxiliary artifact
DEFAULT_RETRIES = 3
RETRY_BASE_DELAY_SEC = 2.0

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PENDING_SECTION_RE = re.compile(
    r"> \*\*Status: (?:Pending live Colab T4-HM run\.|Verified [^\n]+)\*\*.*?(?=\n---|\n## |\Z)",
    re.DOTALL,
)
HTML_METRICS_MARKER = "<!-- YAVER_METRICS_PENDING -->"
IGNORED_PARTS = frozenset({"__pycache__", ".git", ".DS_Store"})
IGNORED_SUFFIXES = frozenset({".pyc", ".pyo"})


class ReleaseError(RuntimeError):
    """Raised when validation, staging, parity verification, or publishing fails."""


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest using hashlib.file_digest."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink src to dst to avoid copying multi-GB weights; fall back to copy2."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def validate_repo_id(repo_id: str) -> str:
    if not REPO_ID_RE.fullmatch(repo_id) or ".." in repo_id:
        raise ReleaseError(f"Invalid repository id: {repo_id!r} (expected 'owner/name').")
    return repo_id


def validate_repo_path(repo_path: str) -> str:
    if not repo_path or repo_path.startswith("/") or "\\" in repo_path:
        raise ReleaseError(f"Unsafe repository path: {repo_path!r}")
    parts = Path(repo_path).parts
    if any(p in ("", ".", "..") for p in parts):
        raise ReleaseError(f"Unsafe repository path component in: {repo_path!r}")
    return "/".join(parts)


def ensure_within_dir(path: Path, base_dir: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_base):
        raise ReleaseError(f"Path escapes artifacts directory: {path} -> {resolved_path}")
    return resolved_path


def _read_json_strict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"Failed to parse JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReleaseError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _md_cell(value: Any, max_len: int = 120) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text.replace("`", "'")


def _fmt_num(val: Any) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return f"{val:.5g}"
    if isinstance(val, int):
        return f"{val:,}"
    return _md_cell(val)


def ensure_modelscope_frontmatter(text: str) -> str:
    """Ensure YAML frontmatter includes tasks: [text-generation] and frameworks: [other]."""
    if not text.startswith("---\n"):
        return "---\ntasks:\n- text-generation\nframeworks:\n- other\n---\n\n" + text
    rest = text[4:]
    split = rest.split("\n---", 1)
    if len(split) < 2:
        return text
    fm_body = split[0]
    additions: list[str] = []
    if not re.search(r"^tasks\s*:", fm_body, re.MULTILINE):
        additions.append("tasks:\n- text-generation")
    if not re.search(r"^frameworks\s*:", fm_body, re.MULTILINE):
        additions.append("frameworks:\n- other")
    if not additions:
        return text
    return "---\n" + "\n".join(additions) + "\n" + rest


def format_metrics_table(metrics: dict[str, Any]) -> str:
    """Render verified training metrics from training_metrics.json without inventing values."""
    rows: list[tuple[str, str, str]] = []

    loras = metrics.get("stage1_loras")
    if isinstance(loras, dict):
        for domain in ("tools", "code", "multilingual", "verify"):
            info = loras.get(domain)
            if isinstance(info, dict):
                val = (
                    f"train={_fmt_num(info.get('train_loss', 'Pending'))} / "
                    f"val={_fmt_num(info.get('val_loss', 'Pending'))} / "
                    f"{_fmt_num(info.get('ylora_bytes', 'Pending'))} B"
                )
            else:
                val = "Pending"
            rows.append((f"`training_metrics.json` (`stage1_loras.{domain}`)", "`train_loss` / `val_loss` / `ylora_bytes`", val))

    loop = metrics.get("stage2_loop")
    if isinstance(loop, dict):
        loop_val = (
            f"T1={_fmt_num(loop.get('val_loss_t1', 'Pending'))} / "
            f"T2={_fmt_num(loop.get('val_loss_t2', 'Pending'))} / "
            f"delta={_fmt_num(loop.get('delta_t2_minus_t1', 'Pending'))}"
        )
        rows.append(("`training_metrics.json` (`stage2_loop`)", "`val_loss_t1` / `val_loss_t2` / `delta_t2_minus_t1`", loop_val))

    eng = metrics.get("stage3_engines")
    if isinstance(eng, dict):
        eng_val = (
            f"router_dom={_fmt_num(eng.get('router_domain_val_acc', 'Pending'))}, "
            f"router_plg={_fmt_num(eng.get('router_plugin_val_acc', 'Pending'))}, "
            f"loop_acc={_fmt_num(eng.get('loop_controller_val_acc', 'Pending'))}, "
            f"tel_mse={_fmt_num(eng.get('telemetry_val_mse', 'Pending'))}"
        )
        rows.append(("`training_metrics.json` (`stage3_engines`)", "Router / Loop / Telemetry validation metrics", eng_val))

    exp = metrics.get("stage4_export")
    if isinstance(exp, dict):
        exp_val = (
            f"{_fmt_num(exp.get('yvr_bytes', 'Pending'))} B / "
            f"{_fmt_num(exp.get('tensor_count', 'Pending'))} tensors / "
            f"{_fmt_num(exp.get('tokenizer_bytes', 'Pending'))} B tok"
        )
        rows.append(("`training_metrics.json` (`stage4_export`)", "`yvr_bytes` / `tensor_count` / `tokenizer_bytes`", exp_val))

    sanity = metrics.get("sanity_generation")
    if isinstance(sanity, dict):
        sanity_val = (
            f"tokens={_fmt_num(sanity.get('generated_tokens', 'Pending'))}, "
            f"yvr_exists={_fmt_num(sanity.get('yvr_exists', 'Pending'))}, "
            f"preview=`{_md_cell(sanity.get('output_preview', ''), max_len=80)}`"
        )
        rows.append(("`training_metrics.json` (`sanity_generation`)", "Delete-refusal sanity check result", sanity_val))

    hw = metrics.get("hardware_benchmark")
    if isinstance(hw, dict):
        hw_val = ", ".join(f"{k}={_md_cell(v, max_len=40)}" for k, v in hw.items())
        if hw_val:
            rows.append(("AMD Ryzen 5 7530U (`-j4` build, `<=6` threads)", "Measured CPU inference & RSS", hw_val))

    if not rows:
        return ""

    lines = [
        "> **Status: Verified metrics injected from `training_metrics.json`.**",
        "",
        "| Metric Source | Field / Measurement | Value |",
        "|---|---|---|",
    ]
    for src, field, val in rows:
        lines.append(f"| {src} | {field} | {val} |")
    lines.append("")
    return "\n".join(lines)


def render_model_card(card_text: str, metrics: dict[str, Any] | None) -> tuple[str, bool]:
    """Inject verified training metrics (if available) and ensure ModelScope YAML frontmatter."""
    injected = False
    rendered = card_text
    if metrics is not None:
        table = format_metrics_table(metrics)
        if table:
            if HTML_METRICS_MARKER in rendered:
                rendered = rendered.replace(HTML_METRICS_MARKER, table.rstrip(), 1)
                injected = True
            else:
                m = PENDING_SECTION_RE.search(rendered)
                if m:
                    # Preserve non-training_metrics.json rows (e.g. measured hardware benchmarks)
                    preserved = [
                        ln for ln in m.group(0).splitlines()
                        if ln.startswith("| ")
                        and not ln.startswith("| Metric Source")
                        and not ln.startswith("|---")
                        and "`training_metrics.json`" not in ln
                    ]
                    if preserved and "hardware_benchmark" not in metrics:
                        table = table.rstrip() + "\n" + "\n".join(preserved) + "\n"
                    rendered = rendered[:m.start()] + table + "\n" + rendered[m.end():]
                    injected = True
    rendered = ensure_modelscope_frontmatter(rendered)
    return rendered, injected


def collect_artifacts(artifacts_dir: Path) -> tuple[list[tuple[str, Path]], dict[str, Any] | None, list[str]]:
    """Discover and validate release artifacts inside artifacts_dir."""
    if not artifacts_dir.is_dir():
        raise ReleaseError(f"Artifacts directory not found: {artifacts_dir}")

    warnings: list[str] = []
    plan: list[tuple[str, Path]] = []
    seen: set[str] = set()

    def add_item(repo_path: str, local_path: Path, max_bytes: int, is_primary: bool = False) -> None:
        rp = validate_repo_path(repo_path)
        if rp in seen:
            return
        resolved = ensure_within_dir(local_path, artifacts_dir)
        if not resolved.is_file():
            raise ReleaseError(f"Expected regular file: {local_path}")
        size = resolved.stat().st_size
        if size > max_bytes:
            raise ReleaseError(
                f"Artifact {rp} exceeds sanity ceiling ({size:,} B > {max_bytes:,} B)."
            )
        if size == 0:
            msg = f"Zero-byte artifact detected: {rp}"
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)
            if is_primary:
                warnings.append(f"Primary model file {rp} is empty; --publish will be refused.")
        plan.append((rp, resolved))
        seen.add(rp)

    # 1. Primary .yvr model file
    yvr_path = artifacts_dir / YVR_FILENAME
    if not yvr_path.exists():
        raise ReleaseError(f"Missing primary model artifact: {yvr_path}")
    add_item(YVR_FILENAME, yvr_path, MAX_YVR_BYTES, is_primary=True)

    # 2. Dynamic LoRA adapters (direct children of loras/)
    loras_dir = artifacts_dir / "loras"
    if loras_dir.is_dir():
        lora_files = sorted(
            p for p in loras_dir.iterdir()
            if (p.is_file() or p.is_symlink())
            and (
                p.suffix in (".ylora", ".safetensors")
                or p.name.endswith("_adapter_config.json")
            )
        )
        for p in lora_files:
            if p.name.endswith("_adapter_config.json"):
                _read_json_strict(ensure_within_dir(p, artifacts_dir))
            add_item(f"loras/{p.name}", p, MAX_AUX_BYTES)
        if not any(p.suffix == ".ylora" for p in lora_files):
            msg = f"No .ylora adapters found in {loras_dir}"
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)
    else:
        msg = f"Optional loras/ directory not found in {artifacts_dir}"
        warnings.append(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    # 3. training_metrics.json (optional but validated strictly when present)
    metrics_data: dict[str, Any] | None = None
    metrics_path = artifacts_dir / "training_metrics.json"
    if metrics_path.exists():
        resolved_metrics = ensure_within_dir(metrics_path, artifacts_dir)
        metrics_data = _read_json_strict(resolved_metrics)
        add_item("training_metrics.json", resolved_metrics, MAX_AUX_BYTES)

    # 4. hf_bundle/ directory (optional)
    hf_bundle = artifacts_dir / "hf_bundle"
    if hf_bundle.is_dir():
        for p in sorted(hf_bundle.rglob("*")):
            if p.is_dir() and not p.is_symlink():
                continue
            rel = p.relative_to(hf_bundle)
            if any(part.startswith(".") or part in IGNORED_PARTS for part in rel.parts):
                continue
            if p.suffix in IGNORED_SUFFIXES:
                continue
            resolved = ensure_within_dir(p, artifacts_dir)
            if not resolved.is_file():
                continue
            if p.suffix == ".json":
                _read_json_strict(resolved)
            add_item(f"hf_bundle/{rel.as_posix()}", resolved, MAX_AUX_BYTES)

    # 5. Compressed offline knowledge library (library04Kn0wledge.ykb, optional)
    kb_candidates = [
        artifacts_dir / "data" / "library04Kn0wledge.ykb",
        artifacts_dir / "library04Kn0wledge.ykb",
        ROOT / "data" / "library04Kn0wledge.ykb",
    ]
    for kb_path in kb_candidates:
        if kb_path.is_file():
            resolved_kb = kb_path.resolve()
            size = resolved_kb.stat().st_size
            if 0 < size <= MAX_AUX_BYTES and "data/library04Kn0wledge.ykb" not in seen:
                plan.append(("data/library04Kn0wledge.ykb", resolved_kb))
                seen.add("data/library04Kn0wledge.ykb")
            break

    plan.sort(key=lambda item: item[0])
    return plan, metrics_data, warnings


def run_parity_check(
    artifacts_dir: Path,
    parity_script: Path | None = None,
) -> dict[str, Any]:
    """Run tools/verify_parity.py (if present) on the .yvr and loras/ before any upload."""
    script = parity_script if parity_script is not None else (ROOT / "tools" / "verify_parity.py")
    if not script.is_file():
        return {"ran": False, "ok": True, "reason": f"not present: {script}"}

    yvr_path = artifacts_dir / YVR_FILENAME
    loras_dir = artifacts_dir / "loras"
    with tempfile.TemporaryDirectory(prefix="yaver-parity-") as tmp:
        json_out = Path(tmp) / "parity.json"
        cmd = [sys.executable, str(script), "--yvr", str(yvr_path), "--json-out", str(json_out)]
        if loras_dir.is_dir():
            cmd.extend(["--loras-dir", str(loras_dir)])
        print(f"[parity] Running: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout.rstrip(), flush=True)
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr, flush=True)
        if proc.returncode != 0:
            raise ReleaseError(
                f"Parity check failed (exit {proc.returncode}): {script}"
            )
        summary: dict[str, Any] = {"ran": True, "ok": True, "script": str(script)}
        if json_out.is_file():
            try:
                parsed = json.loads(json_out.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    summary["report_ok"] = bool(parsed.get("ok", True))
                    if not summary["report_ok"]:
                        raise ReleaseError("Parity report JSON reported ok=false.")
            except ValueError as exc:
                raise ReleaseError(f"Parity script produced invalid JSON: {exc}") from exc
        return summary


def build_release_notes(manifest: dict[str, Any]) -> str:
    """Build concise GitHub release notes from manifest metadata."""
    repo = manifest["repo_id"]
    lines = [
        f"# {MODEL_NAME}",
        "",
        f"- **Repository:** `{repo}`",
        f"- **Hugging Face:** https://huggingface.co/{repo}",
        f"- **ModelScope:** {MODELSCOPE_ENDPOINT}/models/{repo}",
        f"- **Generated (UTC):** {manifest['timestamp_utc']}",
        f"- **Total payload:** {manifest['total_bytes']:,} bytes across {len(manifest['files'])} files",
        f"- **Parity check:** {'PASS' if manifest['parity_check'].get('ran') else 'SKIPPED'}",
        "",
        "## License & Attribution",
        "",
        "- YAVER runtime, format, engines, and Dynamic LoRA adapters: **MIT** (`LICENSE`).",
        "- Base weights derived from `HuggingFaceTB/SmolLM3-3B`: **Apache-2.0** (`NOTICE`).",
        "",
        "## Artifact Checksums (SHA-256)",
        "",
        "| File | Size (bytes) | SHA-256 |",
        "|---|---:|---|",
    ]
    for entry in manifest["files"]:
        lines.append(
            f"| `{entry['repo_path']}` | {entry['size_bytes']:,} | `{entry['sha256']}` |"
        )
    if manifest.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        for w in manifest["warnings"]:
            lines.append(f"- {w}")
    lines.append("")
    return "\n".join(lines)


def stage_release(
    stage_dir: Path,
    repo_id: str,
    plan: list[tuple[str, Path]],
    model_card_path: Path,
    license_path: Path,
    notice_path: Path,
    metrics_data: dict[str, Any] | None,
    warnings: list[str],
    parity_result: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any], str]:
    """Populate stage_dir with hardlinked artifacts, README.md, LICENSE, NOTICE, manifest, and SHA256SUMS.txt."""
    for label, path in (("model card", model_card_path), ("LICENSE", license_path), ("NOTICE", notice_path)):
        if not path.is_file():
            raise ReleaseError(f"Missing required {label} file: {path}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    file_records: list[dict[str, Any]] = []

    # 1. Stage rendered README.md (ModelScope frontmatter + verified metrics when present)
    card_raw = model_card_path.read_text(encoding="utf-8")
    readme_text, metrics_injected = render_model_card(card_raw, metrics_data)
    readme_bytes = readme_text.encode("utf-8")
    (stage_dir / "README.md").write_bytes(readme_bytes)
    digests["README.md"] = sha256_bytes(readme_bytes)
    file_records.append({"repo_path": "README.md", "size_bytes": len(readme_bytes), "sha256": digests["README.md"]})

    # 2. Stage LICENSE and NOTICE
    for name, src in (("LICENSE", license_path), ("NOTICE", notice_path)):
        digest = sha256_file(src)
        size = src.stat().st_size
        link_or_copy(src, stage_dir / name)
        digests[name] = digest
        file_records.append({"repo_path": name, "size_bytes": size, "sha256": digest})

    # 3. Stage artifacts (digest taken once from source before staging/upload)
    for repo_path, src in plan:
        digest = sha256_file(src)
        size = src.stat().st_size
        link_or_copy(src, stage_dir / repo_path)
        digests[repo_path] = digest
        file_records.append({"repo_path": repo_path, "size_bytes": size, "sha256": digest})

    file_records.sort(key=lambda rec: rec["repo_path"])
    total_bytes = sum(rec["size_bytes"] for rec in file_records)

    # 4. Write release_manifest.json (covers every file except itself and SHA256SUMS.txt)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "model": MODEL_NAME,
        "repo_id": repo_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_bytes": total_bytes,
        "metrics_injected": metrics_injected,
        "parity_check": parity_result,
        "warnings": list(warnings),
        "urls": {
            "huggingface": f"https://huggingface.co/{repo_id}",
            "modelscope": f"{MODELSCOPE_ENDPOINT}/models/{repo_id}",
        },
        "files": file_records,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (stage_dir / "release_manifest.json").write_bytes(manifest_bytes)
    manifest_digest = sha256_bytes(manifest_bytes)
    digests["release_manifest.json"] = manifest_digest

    # 5. Write SHA256SUMS.txt (covers every staged file except itself, including release_manifest.json)
    sums_lines = [f"{digests[name]}  {name}" for name in sorted(digests)]
    sums_bytes = ("\n".join(sums_lines) + "\n").encode("utf-8")
    (stage_dir / "SHA256SUMS.txt").write_bytes(sums_bytes)
    digests["SHA256SUMS.txt"] = sha256_bytes(sums_bytes)

    release_notes = build_release_notes(manifest)
    return digests, manifest, release_notes


def retry_with_backoff(
    label: str,
    fn: Callable[[], Any],
    attempts: int = DEFAULT_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SEC,
) -> Any:
    """Retry transient failures with exponential backoff."""
    last_exc: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"[{label}] attempt {attempt}/{attempts} failed ({type(exc).__name__}: {exc}); "
                f"retrying in {delay:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _verify_control_downloads(
    label: str,
    digests: dict[str, str],
    verify_full: bool,
    fetch: Callable[[str], Path],
) -> None:
    targets = ["SHA256SUMS.txt", "README.md"]
    if "training_metrics.json" in digests:
        targets.append("training_metrics.json")
    if verify_full and YVR_FILENAME in digests:
        targets.append(YVR_FILENAME)
    for repo_path in targets:
        local_copy = Path(fetch(repo_path))
        got = sha256_file(local_copy)
        expected = digests[repo_path]
        if not SHA256_RE.fullmatch(got) or got != expected:
            raise ReleaseError(
                f"{label} readback SHA-256 mismatch for {repo_path}: got {got}, expected {expected}"
            )
        print(f"[{label}] OK: {repo_path} sha256={got}", flush=True)


def publish_huggingface(
    repo_id: str,
    stage_dir: Path,
    digests: dict[str, str],
    commit_message: str,
    verify_full_download: bool,
    raw_argv: list[str] | None = None,
) -> str:
    """Upload staged folder to Hugging Face and verify remote tree + control digests."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        forwarded = " ".join(shlex.quote(a) for a in (raw_argv or []))
        raise ReleaseError(
            "huggingface_hub is not installed. Re-run with:\n"
            f"  uv run --no-project --with huggingface_hub python3 tools/release_yaver.py {forwarded}".rstrip()
        ) from exc

    api = HfApi()
    try:
        who = api.whoami()
    except Exception as exc:
        raise ReleaseError(
            f"Hugging Face login missing or invalid ({type(exc).__name__}). "
            "Run `hf auth login` or set HF_TOKEN."
        ) from exc
    print(f"[HF] Authenticated as {who.get('name', 'unknown')}", flush=True)

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    commit_info = retry_with_backoff(
        "HF upload",
        lambda: api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(stage_dir),
            commit_message=commit_message,
        ),
    )
    revision = getattr(commit_info, "oid", None)
    if not isinstance(revision, str) or not revision:
        revision = "main"
    print(f"[HF] Uploaded commit {revision} -> https://huggingface.co/{repo_id}", flush=True)

    # Verify remote tree file list & sizes
    remote_sizes: dict[str, int] = {}
    for entry in api.list_repo_tree(repo_id=repo_id, repo_type="model", recursive=True, revision=revision):
        size = getattr(entry, "size", None)
        path = getattr(entry, "path", None)
        if isinstance(path, str) and isinstance(size, int):
            remote_sizes[path] = size
    for repo_path in sorted(digests):
        expected_size = (stage_dir / repo_path).stat().st_size
        remote_size = remote_sizes.get(repo_path)
        if remote_size != expected_size:
            raise ReleaseError(
                f"HF remote size mismatch for {repo_path}: remote={remote_size}, local={expected_size}"
            )
    print(f"[HF] Remote tree verified: {len(digests)} files match byte sizes.", flush=True)

    with tempfile.TemporaryDirectory(prefix="yaver-hf-verify-") as vtmp:
        _verify_control_downloads(
            "HF",
            digests,
            verify_full_download,
            lambda p: Path(hf_hub_download(repo_id, p, revision=revision, cache_dir=vtmp)),
        )
    return revision


def _modelscope_remote_sizes(api: Any, repo_id: str) -> dict[str, int] | None:
    """Best-effort remote file size listing across modelscope_hub versions."""
    for method_name in ("list_repo_tree", "get_model_files"):
        method = getattr(api, method_name, None)
        if not callable(method):
            continue
        try:
            items = method(repo_id, "model", recursive=True) if method_name == "list_repo_tree" else method(repo_id)
        except TypeError:
            try:
                items = method(repo_id)
            except Exception:
                continue
        except Exception:
            continue
        sizes: dict[str, int] = {}
        for item in items or []:
            if isinstance(item, dict):
                p = item.get("Path") or item.get("path") or item.get("Name")
                s = item.get("Size") if "Size" in item else item.get("size")
            else:
                p = getattr(item, "path", None) or getattr(item, "Path", None)
                s = getattr(item, "size", None)
            if isinstance(p, str) and isinstance(s, int):
                sizes[p] = s
        if sizes:
            return sizes
    return None


def publish_modelscope(
    repo_id: str,
    stage_dir: Path,
    digests: dict[str, str],
    commit_message: str,
    verify_full_download: bool,
    raw_argv: list[str] | None = None,
) -> str:
    """Upload staged folder to ModelScope and verify remote files + control digests."""
    try:
        from modelscope_hub.api import HubApi
    except ImportError as exc:
        forwarded = " ".join(shlex.quote(a) for a in (raw_argv or []))
        raise ReleaseError(
            "The modelscope package is missing in this Python environment. Re-run with:\n"
            f"  uv run --no-project --with modelscope python3 tools/release_yaver.py {forwarded}".rstrip()
        ) from exc

    api = HubApi(endpoint=MODELSCOPE_ENDPOINT)
    if hasattr(api, "whoami"):
        try:
            api.whoami()
        except Exception as exc:
            raise ReleaseError(
                f"ModelScope login missing or invalid ({type(exc).__name__}). Run: {MODELSCOPE_LOGIN}"
            ) from exc

    if not api.repo_exists(repo_id, "model"):
        api.create_repo(
            repo_id,
            "model",
            visibility="public",
            license="mit",
            description=MODELSCOPE_DESCRIPTION,
        )
    result = retry_with_backoff(
        "ModelScope upload",
        lambda: api.upload_folder(
            repo_id,
            "model",
            str(stage_dir),
            commit_message=commit_message,
        ),
    )
    print(f"[ModelScope] Uploaded -> {MODELSCOPE_ENDPOINT}/models/{repo_id}", flush=True)

    remote_sizes = _modelscope_remote_sizes(api, repo_id)
    if remote_sizes is not None:
        for repo_path in sorted(digests):
            expected_size = (stage_dir / repo_path).stat().st_size
            remote_size = remote_sizes.get(repo_path)
            if remote_size is None:
                raise ReleaseError(f"ModelScope remote file missing: {repo_path}")
            if remote_size != expected_size:
                raise ReleaseError(
                    f"ModelScope remote size mismatch for {repo_path}: "
                    f"remote={remote_size}, local={expected_size}"
                )
        print(f"[ModelScope] Remote listing verified: {len(digests)} files match byte sizes.", flush=True)
    else:
        print("[ModelScope] Note: remote size listing unavailable on this HubApi version; verifying by download.", flush=True)

    with tempfile.TemporaryDirectory(prefix="yaver-ms-verify-") as vtmp:
        back = Path(vtmp)
        _verify_control_downloads(
            "ModelScope",
            digests,
            verify_full_download,
            lambda p: Path(api.download_file(repo_id, "model", p, local_dir=str(back), force=True)),
        )
    return str(result)


def write_checksum_outputs(out_dir: Path, stage_dir: Path, release_notes: str) -> None:
    """Persist SHA256SUMS.txt, release_manifest.json, and RELEASE_NOTES.md to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("SHA256SUMS.txt", "release_manifest.json"):
        shutil.copy2(stage_dir / fname, out_dir / fname)
    (out_dir / "RELEASE_NOTES.md").write_text(release_notes, encoding="utf-8")
    print(f"[checksums] Wrote SHA256SUMS.txt, release_manifest.json, RELEASE_NOTES.md -> {out_dir}")


def run_self_test() -> int:
    """Verify staging, checksums, metrics injection, ModelScope YAML, zero network calls, and safety checks."""
    # Guard all outbound socket connections during self-test
    orig_create_conn = socket.create_connection
    orig_connect = socket.socket.connect

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network call attempted during --dry-run / --self-test!")

    socket.create_connection = _forbid_network  # type: ignore[assignment]
    socket.socket.connect = _forbid_network  # type: ignore[assignment]
    try:
        # 1. ModelScope frontmatter helper checks
        fm_hf = "---\nlicense: mit\nbase_model: HuggingFaceTB/SmolLM3-3B\n---\n# Card\n"
        fm_out = ensure_modelscope_frontmatter(fm_hf)
        assert "tasks:\n- text-generation" in fm_out, fm_out
        assert "frameworks:\n- other" in fm_out, fm_out
        assert ensure_modelscope_frontmatter(fm_out) == fm_out, "frontmatter must be idempotent"

        fm_none = "# Plain Card\n"
        fm_none_out = ensure_modelscope_frontmatter(fm_none)
        assert fm_none_out.startswith("---\ntasks:\n- text-generation\nframeworks:\n- other\n---\n\n"), fm_none_out

        # 2. Synthetic release staging + dry-run CLI check
        with tempfile.TemporaryDirectory(prefix="yaver-release-selftest-") as tmp:
            root = Path(tmp)
            art = root / "artifacts"
            loras = art / "loras"
            hf_b = art / "hf_bundle"
            (hf_b / "loras").mkdir(parents=True)
            loras.mkdir(parents=True)
            out_dir = root / "out"

            (art / YVR_FILENAME).write_bytes(b"YVR1MOD\x00" + b"\x01" * 120)
            for domain in ("tools", "code", "multilingual", "verify"):
                (loras / f"{domain}.ylora").write_bytes(b"YVR1LOR\x00" + domain.encode() * 8)
                (loras / f"{domain}.safetensors").write_bytes(b"ST" + domain.encode() * 6)
                (loras / f"{domain}_adapter_config.json").write_text(
                    json.dumps({"r": 16, "lora_alpha": 32, "domain": domain}),
                    encoding="utf-8",
                )
            (hf_b / "config.json").write_text(json.dumps({"architectures": ["YaverLoopedModel"]}), encoding="utf-8")
            (hf_b / "modeling_yaver.py").write_text("# stub\n", encoding="utf-8")
            (hf_b / "loras" / "tools.ylora").write_bytes(b"YVR1LOR\x00tools")
            (hf_b / "__pycache__").mkdir()
            (hf_b / "__pycache__" / "junk.pyc").write_bytes(b"ignore-me")

            metrics = {
                "stage1_loras": {
                    "tools": {"train_loss": 0.42, "val_loss": 0.51, "ylora_bytes": 1024},
                    "code": {"train_loss": 0.38, "val_loss": 0.44, "ylora_bytes": 1024},
                    "multilingual": {"train_loss": 0.55, "val_loss": 0.61, "ylora_bytes": 1024},
                    "verify": {"train_loss": 0.47, "val_loss": 0.53, "ylora_bytes": 1024},
                },
                "stage2_loop": {"val_loss_t1": 0.80, "val_loss_t2": 0.72, "delta_t2_minus_t1": -0.08},
                "stage3_engines": {
                    "router_domain_val_acc": 0.94,
                    "router_plugin_val_acc": 0.91,
                    "loop_controller_val_acc": 0.89,
                    "telemetry_val_mse": 0.012,
                },
                "stage4_export": {"yvr_bytes": 128, "tensor_count": 321, "tokenizer_bytes": 4096},
                "sanity_generation": {"generated_tokens": 12, "yvr_exists": True, "output_preview": "Refused | rm"},
            }
            (art / "training_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

            card_path = ROOT / "docs" / "MODEL_CARD.md"
            if not card_path.is_file():
                card_path = root / "MODEL_CARD.md"
                card_path.write_text(
                    "---\nlicense: mit\n---\n# Test\n\n> **Status: Pending live Colab T4-HM run.**\n\n---\n",
                    encoding="utf-8",
                )
            lic_path = ROOT / "LICENSE"
            not_path = ROOT / "NOTICE"

            # Direct staging verification
            stage_dir = root / "stage"
            plan, loaded_metrics, warns = collect_artifacts(art)
            assert not warns, f"Unexpected warnings: {warns}"
            digests, manifest, notes = stage_release(
                stage_dir=stage_dir,
                repo_id=DEFAULT_REPO,
                plan=plan,
                model_card_path=card_path,
                license_path=lic_path,
                notice_path=not_path,
                metrics_data=loaded_metrics,
                warnings=warns,
                parity_result={"ran": False, "ok": True, "reason": "self-test"},
            )

            required = {
                "README.md",
                "LICENSE",
                "NOTICE",
                YVR_FILENAME,
                "loras/tools.ylora",
                "loras/code.ylora",
                "loras/multilingual.ylora",
                "loras/verify.ylora",
                "loras/tools.safetensors",
                "loras/tools_adapter_config.json",
                "hf_bundle/config.json",
                "training_metrics.json",
                "SHA256SUMS.txt",
                "release_manifest.json",
            }
            present = {p.relative_to(stage_dir).as_posix() for p in stage_dir.rglob("*") if p.is_file()}
            missing = required - present
            assert not missing, f"Missing staged files: {sorted(missing)}"
            assert "hf_bundle/__pycache__/junk.pyc" not in present, "junk .pyc leaked into stage!"

            readme = (stage_dir / "README.md").read_text(encoding="utf-8")
            assert "tasks:\n- text-generation" in readme, "Missing ModelScope tasks frontmatter"
            assert "frameworks:\n- other" in readme, "Missing ModelScope frameworks frontmatter"
            assert "Verified metrics injected from `training_metrics.json`" in readme, "Metrics not injected"
            assert "Refused \\| rm" in readme, "Markdown pipe not escaped"
            assert manifest["metrics_injected"] is True
            assert "Artifact Checksums" in notes

            # Verify every SHA256SUMS.txt line matches staged bytes
            sums_lines = [ln for ln in (stage_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln]
            for line in sums_lines:
                expected_hex, rel_path = line.split("  ", 1)
                assert sha256_file(stage_dir / rel_path) == expected_hex, f"Checksum mismatch: {rel_path}"

            # Exercise CLI --dry-run (skipping live parity script for synthetic bytes)
            rc = main(
                [
                    "--dry-run",
                    "--target",
                    "all",
                    "--artifacts-dir",
                    str(art),
                    "--model-card",
                    str(card_path),
                    "--license",
                    str(lic_path),
                    "--notice",
                    str(not_path),
                    "--out-dir",
                    str(out_dir),
                ],
                _skip_parity_for_selftest=True,
            )
            assert rc == 0, f"dry-run exited {rc}"
            for fname in ("SHA256SUMS.txt", "release_manifest.json", "RELEASE_NOTES.md"):
                assert (out_dir / fname).is_file(), f"Missing out_dir/{fname}"

            # Safety checks: invalid repo id & symlink escape
            try:
                validate_repo_id("../evil/repo")
                raise AssertionError("Expected invalid repo id rejection")
            except ReleaseError:
                pass

            secret = root / "outside.secret"
            secret.write_text("do-not-leak", encoding="utf-8")
            evil_link = loras / "evil.ylora"
            evil_link.symlink_to(secret)
            try:
                collect_artifacts(art)
                raise AssertionError("Expected symlink escape rejection")
            except ReleaseError:
                pass
            evil_link.unlink()

            # Zero-byte warning check
            (art / YVR_FILENAME).write_bytes(b"")
            _, _, zwarns = collect_artifacts(art)
            assert any("Zero-byte" in w for w in zwarns), "Expected zero-byte warning"

        print("SELF-TEST PASS: staging, SHA256SUMS, manifest, ModelScope YAML, metrics injection, safety guards, zero network calls.")
        return 0
    finally:
        socket.create_connection = orig_create_conn  # type: ignore[assignment]
        socket.socket.connect = orig_connect  # type: ignore[assignment]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage, verify, and publish YAVER model artifacts to Hugging Face and ModelScope.",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate, stage, checksum, and print plan (default)")
    mode.add_argument("--publish", action="store_true", help="upload staged bundle and verify remote checksums")
    mode.add_argument("--self-test", action="store_true", help="run synthetic self-test with zero network calls")

    p.add_argument("--repo", default=DEFAULT_REPO, help=f"target repo id (default: {DEFAULT_REPO})")
    p.add_argument(
        "--target",
        choices=("all", "hf", "modelscope", "checksums"),
        default="all",
        help="publish/check target (default: all)",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        help="directory containing .yvr, loras/, hf_bundle/, and training_metrics.json",
    )
    p.add_argument("--model-card", type=Path, default=ROOT / "docs/MODEL_CARD.md", help="path to MODEL_CARD.md")
    p.add_argument("--license", type=Path, default=ROOT / "LICENSE", help="path to LICENSE")
    p.add_argument("--notice", type=Path, default=ROOT / "NOTICE", help="path to NOTICE")
    p.add_argument(
        "--out-dir",
        type=Path,
        help="optional directory to persist SHA256SUMS.txt, release_manifest.json, and RELEASE_NOTES.md",
    )
    p.add_argument(
        "--verify-full-download",
        action="store_true",
        help="re-download the full .yvr after upload to verify its SHA-256 (skips 2 GB download by default)",
    )
    return p


def main(argv: list[str] | None = None, *, _skip_parity_for_selftest: bool = False) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)

    if args.self_test:
        return run_self_test()

    if not args.artifacts_dir:
        print("Error: --artifacts-dir is required (or pass --self-test).", file=sys.stderr)
        return 2

    if args.publish and args.target == "checksums":
        print("Error: --target checksums is local-only and cannot be combined with --publish.", file=sys.stderr)
        return 2

    try:
        repo_id = validate_repo_id(args.repo)
        artifacts_dir = args.artifacts_dir.resolve()
        plan, metrics_data, warnings = collect_artifacts(artifacts_dir)

        if args.publish and (artifacts_dir / YVR_FILENAME).stat().st_size == 0:
            raise ReleaseError(f"Refusing to publish zero-byte primary model: {YVR_FILENAME}")

        if _skip_parity_for_selftest:
            parity_result: dict[str, Any] = {"ran": False, "ok": True, "reason": "self-test"}
        else:
            parity_result = run_parity_check(artifacts_dir)

        targets: tuple[str, ...]
        if args.target == "all":
            targets = ("hf", "modelscope")
        elif args.target == "checksums":
            targets = ()
        else:
            targets = (args.target,)

        commit_message = f"Publish {MODEL_NAME}"
        with tempfile.TemporaryDirectory(prefix="yaver-release-stage-") as tmp:
            stage_dir = Path(tmp)
            digests, manifest, release_notes = stage_release(
                stage_dir=stage_dir,
                repo_id=repo_id,
                plan=plan,
                model_card_path=args.model_card,
                license_path=args.license,
                notice_path=args.notice,
                metrics_data=metrics_data,
                warnings=warnings,
                parity_result=parity_result,
            )

            if args.out_dir is not None:
                write_checksum_outputs(args.out_dir, stage_dir, release_notes)

            print(
                f"Staged {len(digests)} files ({manifest['total_bytes']:,} payload bytes) "
                f"for {repo_id} [metrics_injected={manifest['metrics_injected']}]"
            )

            if args.target == "checksums":
                if args.out_dir is None:
                    print(release_notes)
                return 0

            if not args.publish:
                for target in targets:
                    for repo_path in sorted(digests):
                        size = (stage_dir / repo_path).stat().st_size
                        print(f"DRY RUN: [{target}] {repo_path} ({size:,} B) sha256={digests[repo_path][:16]}...")
                print("DRY RUN: no network calls made. Pass --publish to upload.")
                return 0

            if "hf" in targets:
                publish_huggingface(
                    repo_id=repo_id,
                    stage_dir=stage_dir,
                    digests=digests,
                    commit_message=commit_message,
                    verify_full_download=args.verify_full_download,
                    raw_argv=raw_argv,
                )
            if "modelscope" in targets:
                publish_modelscope(
                    repo_id=repo_id,
                    stage_dir=stage_dir,
                    digests=digests,
                    commit_message=commit_message,
                    verify_full_download=args.verify_full_download,
                    raw_argv=raw_argv,
                )
        return 0
    except ReleaseError as exc:
        print(f"Release failed: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
