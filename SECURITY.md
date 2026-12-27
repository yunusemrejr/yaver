# YAVER Security Architecture & Policy

This document describes the enforced security model, exact tool boundaries, known hardening gaps, regression vectors, and vulnerability reporting process for **YAVER** (Yunus's Agent for Verification, Execution and Research). All claims are grounded in the current C++20 implementation.

## Core Security Invariants

1. **Never-Delete Shield (`DeleteShield`)** — `src/tools/tool_runtime.hpp:31-35`, `src/tools/tool_runtime.cpp:305-453, 600-628, 1068-1079`
   - Intercepts every `ToolRuntime::execute()` call before dispatch, plus defense-in-depth re-checks inside `tool_run_terminal` (`:1637`) and `tool_sandbox_exec` (`:1693`).
   - Blocks destructive tool names (`delete_file`, `remove_file`, `rm`, `unlink`, `rmdir`, `shred`, `truncate_file`) and destructive binaries/patterns (`rm`, `unlink`, `rmdir`, `shred`, `wipe`, `srm`, `truncate`, `wipefs`, `fdisk`/`sfdisk`/`parted`/`gdisk`/`blkdiscard`, `mkfs*`, `xargs` targets, `find -delete`/`-exec rm`, `git clean`/`rm`/`reset --hard`/`branch -D`, `dd of=`, `cp /dev/null`, `: >`, `cat /dev/null >`, wrapper-prefixed commands, nested `sh`/`bash`/`dash`/`zsh`/`ash -c`, `eval`, `$(...)`, backticks, and scripted deletes in Python/Perl/Ruby/Node/PHP/Lua).
   - Never executes the blocked action; returns `blocked_delete: true` with a copyable `manual_command` for the user to inspect and run manually.
   - `ActionRiskClassifier` (`src/ml/dynamic_ml.cpp:400-515`) provides a parallel ML telemetry signal (`SAFE_READ`, `MUTATE_PERMISSION`, `DELETE_FORBIDDEN`), but `DeleteShield` is the authoritative runtime boundary.

2. **Permission-Before-Mutation (Fail-Closed)** — `src/tools/tool_runtime.cpp:704-712`
   - `ToolRuntime::request_permission()` returns `false` whenever `permission_cb_` is unset (`!cb`). Non-interactive modes (e.g., `--prompt`) stay fail-closed.
   - Mutating host actions (`write_file`, `edit_file`, `bridge_apply`, `doc_append`, and non-read-only `run_terminal`) send a `PermissionRequest` containing `action_type`, `target`, `preview_diff_or_cmd` (unified diff or exact command), and `risk_reason` before touching disk or spawning a shell.
   - Existing host files modified via `write_file`, `edit_file`, or `bridge_apply` are backed up to `<path>.yaver.bak` and written via `util::atomic_write_file()` (`O_CREAT | O_EXCL | O_CLOEXEC`, `fsync` file, atomic `rename`, `fsync` parent dir; `src/tools/proc_util.hpp:33-90`).

3. **Bubblewrap (`bwrap`) Sandbox & Host Bridge** — `src/tools/tool_runtime.cpp`
   - `sandbox_dir_` (`<data_dir>/sandbox`, mode `0700`) and `staged_root_` (`<data_dir>/sandbox/staged`, mode `0700`) isolate scratch execution, while the bridge manifest (`<data_dir>/bridge/manifest.json`, inside mode `0700` `<data_dir>/bridge/`) is stored **outside** `sandbox_dir_` so sandboxed code cannot tamper with `host_path` or `original_sha256`.
   - When `/usr/bin/bwrap` passes the startup probe, `sandbox_exec` mounts `/usr`, `/bin`, `/lib`, `/lib64`, `/etc` read-only, creates fresh `/proc`, `/dev`, and `--tmpfs /tmp`, binds only `sandbox_dir_` read-write, applies `--unshare-net --unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session`, clears the environment to `sandbox_env()`, and enforces `RLIMIT_CPU=15s`, `RLIMIT_AS=1 GiB`, `RLIMIT_FSIZE=64 MiB`, and max `20s` wall timeout (process-group `SIGTERM` -> `SIGKILL`). When `bwrap` is unavailable, `rlimit_fallback` is fail-closed behind `request_permission()`.
   - Host promotion follows the three-step bridge: `bridge_stage` (copies file + SHA-256 snapshot into `staged/<stage_id>/` and records `<data_dir>/bridge/manifest.json` mode `0600`) -> `bridge_diff` (re-hashes host file, flags `host_modified_since_stage`, computes unified diff) -> `bridge_apply` (requires `permission_cb`, warns on drift, creates `.yaver.bak`, atomically writes host file).

4. **Continuous Jarvis Memory Integrity** — `src/memory/jarvis_memory.hpp:44-160`, `src/memory/jarvis_memory.cpp:176-399, 1054-1116`
   - Single continuous entity backed by `<data_dir>/mind.db` (`0600`, `SQLITE_OPEN_FULLMUTEX`, `busy_timeout=5000`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = FULL`, `PRAGMA foreign_keys = ON`) plus append-safe Markdown living docs in `<data_dir>/docs/` (`0700`).
   - Exposes **no** session reset, new-session, switch-session, or delete APIs; flushes `SQLITE_CHECKPOINT_FULL` on writes, shutdown, and destructors.
   - All SQL queries are parameterized; `build_safe_fts_query()` strips non-alphanumeric/non-UTF-8 punctuation, removes bare FTS5 operator keywords (`and`, `or`, `not`, `near`), double-quotes every token, caps at 16 terms, and appends prefix `*` only for tokens >= 3 chars.
   - `is_valid_doc_name()` restricts living doc operations to `[a-zA-Z0-9_.-]` basenames ending in `.md` (4–96 chars, no leading `.`, no `..`).
   - `LinUCBControllerBandit` state (`bandit_state.json`) uses magic header `YLUCB001`, version check, FNV-1a 64-bit checksum validation, finite-value check, and atomic write-rename (`src/ml/dynamic_ml.cpp:619-706`).

5. **Offline-First Connectivity Isolation** — `src/tools/tool_runtime.cpp:714-716, 1118-1255`
   - Local inference, memory, docs, file tools, and `bwrap` sandbox (`--unshare-net`) operate cleanly offline.
   - `web_search` and `web_fetch` check `connectivity_->is_online()` before invoking `curl` and immediately return `offline: true` when disconnected.
   - Both web tools enforce `is_safe_url()` (`http://` or `https://` only, 8–2048 chars, no control chars/whitespace) and run `curl` without a shell using `--proto =http,https --max-time 10 --max-filesize 524288 --`.

6. **TUI & TTS Boundary Hygiene** — `src/tui/tui.cpp:358-409`, `src/app/yaver_app.cpp:27-35, 318-333, 547-563`, `src/tts/robotic_tts.cpp:1214-1595`
   - `YaverApp::sanitize_for_display()` (`src/app/yaver_app.cpp:109-118`) strips raw `ESC` (`0x1B`) and non-printable control bytes from untrusted output before rendering.
   - `YaverTui` disables `ISIG` in raw mode so Ctrl+C is intercepted safely as `0x03`; `YaverApp` traps `SIGINT`, `SIGTERM`, and `SIGHUP` via `sig_atomic_t g_stop_signal` and restores `termios`, mouse modes, cursor, and alt-screen inside `shutdown()` and `~YaverTui()`.
   - `RoboticTTS` filters `<think>`, `<tool_call>`, `<tool_response>`, and fenced code blocks before synthesis, gates output through `is_likely_english()`, runs `pw-cat`/`aplay` via direct `execvp` (no shell), and masks `SIGPIPE` on its worker thread.

## Complete 19-Tool Security & Permission Matrix

Defined in `ToolRuntime::tool_names()` (`src/tools/tool_runtime.cpp:645-669`, `kToolCount = 19`).

| # | Tool | Class | Requires `permission_cb`? | Offline Behavior | `DeleteShield` Coverage | Sandbox / Path Boundary |
|---|---|---|---|---|---|---|
| 1 | `web_search` | Read (net) | No | Skips (`offline: true`) | N/A | `curl` via `execvp`, `--proto =http,https`, `--max-time 10`, `--max-filesize 524288`, `is_safe_url()` on unwrapped DDG hits |
| 2 | `web_fetch` | Read (net) | No | Skips (`offline: true`) | N/A | `is_safe_url()` + `curl` via `execvp`, `--proto =http,https`, 256–262,144 B output cap |
| 3 | `read_document` | Read (fs) | No | Local | N/A | `resolve_path()` (not workspace-jailed); `safe_cli_path()` for `pdftotext`/`unzip`/`tar`/`gzip`; SQLite opened `READONLY \| URI`; 256–524,288 B cap |
| 4 | `read_file` | Read (fs) | No | Local | N/A | `resolve_path()` (not workspace-jailed); 2 MiB read cap, 64 KiB output cap |
| 5 | `list_dir` | Read (fs) | No | Local | N/A | `resolve_path()` (not workspace-jailed); 1–1,000 entries cap |
| 6 | `find_files` | Read (fs) | No | Local | N/A | `resolve_path()` (not workspace-jailed); skips `.git`; 1–1,000 results cap |
| 7 | `grep_text` | Read (fs) | No | Local | N/A | `resolve_path()` (not workspace-jailed); skips `.git`, NUL binary probe, <=2 MiB/file, max 4,000 files, 1–500 hits |
| 8 | `write_file` | Write (host) | **Yes** (fail-closed) | Local | Tool-name list N/A (writes only) | `resolve_path()` (not workspace-jailed); NUL check; `.yaver.bak` backup + atomic write |
| 9 | `edit_file` | Write (host) | **Yes** (fail-closed) | Local | Tool-name list N/A (edits only) | `resolve_path()` (not workspace-jailed); 4 MiB read cap; `.yaver.bak` backup + atomic write |
| 10 | `run_terminal` | Exec (host) | **Conditional** — No if `is_read_only_command()`, **Yes** otherwise | Local (host net available) | **Yes** (`execute()` + in-tool check) | `/bin/sh -c` in `cwd` (default `workspace_root_`); 1–60 s timeout; 64 KiB stdout / 16 KiB stderr |
| 11 | `sandbox_exec` | Exec (sandbox) | **No** in `bwrap` / **Yes** (fail-closed) in `rlimit_fallback` | `--unshare-net` in `bwrap` (host net gated in fallback) | **Yes** (`execute()` + in-tool check) | `bwrap` RW bind of `sandbox_dir_` only (`bridge/manifest.json` outside sandbox) + RLIMITs (15 s CPU, 1 GiB AS, 64 MiB FSIZE, max 20 s) |
| 12 | `bridge_stage` | Write (sandbox) | No | Local | N/A | Reads host via `resolve_path()` (<=16 MiB); writes only `staged/<stage_id>/` (`0600`, `[a-zA-Z0-9_-]{1,64}`) + `manifest.json` (`0600`) |
| 13 | `bridge_diff` | Read (host+sandbox) | No | Local | N/A | Reads `manifest.json` under `bridge_mu_`; SHA-256 drift check against `original_sha256` |
| 14 | `bridge_apply` | Write (host) | **Yes** (fail-closed; warns on drift) | Local | N/A | Copies `staged_path` to `manifest.host_path`; `.yaver.bak` backup + atomic write |
| 15 | `memory_search` | Read (DB) | No | Local | N/A | Parameterized SQLite + `build_safe_fts_query()` escaping; `top_k` clamped 1–50 |
| 16 | `memory_save_fact` | Write (DB) | No | Local | N/A (upsert only) | Parameterized upsert into `<data_dir>/mind.db` (`0600`) + `SQLITE_CHECKPOINT_FULL` |
| 17 | `doc_read` | Read (docs) | No | Local | N/A | `is_valid_doc_name()` confined strictly to `<data_dir>/docs/` |
| 18 | `doc_append` | Write (docs) | **Yes** (fail-closed) | Local | N/A (append-only) | `is_valid_doc_name()` confined strictly to `<data_dir>/docs/`; atomic write |
| 19 | `doc_list` | Read (docs) | No | Local | N/A | Lists `kLivingDocs` + regular files matching `is_valid_doc_name()` in `<data_dir>/docs/` |

## Adversarial Verification Checklist

Use these exact attack vectors for regression tests and ongoing hardening audits across `tests/test_memory_tools.cpp`, `tests/test_inference_ml.cpp`, `tests/test_tts_tui.cpp`, and `tests/test_app_e2e.cpp`:

- [ ] **Double-quoted command substitutions:** Test `echo "$(rm -rf /tmp/x)"`, `echo "$(touch /tmp/x)"`, ``echo "`rm -rf /tmp/x`"``, escaped quotes `echo "\"$(rm x)\""`, and nested parens `echo "$(printf '%s' "$(rm x)")"`. Both `DeleteShield` and `has_unsafe_redirection()` must inspect inside double quotes (`in_d`), skipping only single-quoted literals (`in_s`).
- [ ] **Single `&` background chaining:** Test `ls & rm target` (must be hard-blocked by `DeleteShield` and `ActionRiskClassifier`) and `ls & true` (must NOT pass `is_read_only_command()`).
- [ ] **`DeleteShield` recursion depth > 4:** Test 5–6 nested `bash -c "bash -c '... rm target'"` and nested `$(...)` wrappers. Exceeding max depth must fail **closed** (block).
- [ ] **`bwrap` manifest isolation & symlink check:** Verify `<data_dir>/bridge/manifest.json` sits outside RW `sandbox_dir_` so `sandbox_exec` cannot tamper with `host_path`/`original_sha256`. Also verify `bridge_diff`/`bridge_apply` reject symlinks planted inside `sandbox/staged/<stage_id>/`.
- [ ] **`rlimit_fallback` permission gating:** When `/usr/bin/bwrap` is unavailable, `sandbox_exec` must require explicit user permission (fail-closed) warning that filesystem/network namespaces are unavailable.
- [ ] **`curl -so` / `--output=` and `rg --pre=` read-only bypasses:** Test bundled short flags (`curl -so /tmp/out https://...`, `curl -sO`, `curl -fLo`), equals forms (`curl --output=/tmp/out`, `--dump-header=`, `--cookie-jar=`, `--config=`), `rg --pre=/bin/sh`, `sort -oFILE`/`--compress-program=`, `git -c`/`--output=`, and `2>/dev/nullfoo` boundary checks. None may pass `is_read_only_command()`.
- [ ] **`tar --force-local` & CLI terminator:** Test archives named `127.0.0.1:/tmp/a.tar`, `--checkpoint-action=...`, and `-flag.zip` against `doc_reader`. Ensure `tar` uses `--force-local` + `--` and `unzip` uses `--`.
- [ ] **FTS5 operator injection:** Test `search_memory()` with `"NOT"`, `"NEAR"`, `"AND OR"`, `"foo*bar"`, `"-secret"`, `"a\"b"`, `"content:foo"`, empty/punctuation-only queries, and Turkish UTF-8 strings (`ğ ş İ ı ö ü ç`). Verify zero SQLite syntax errors and no unquoted operator leakage.
- [ ] **TTS code-fence inside `<think>` & audio player teardown:** Test streaming `<think>\n```\nodd fence\n</think> Hello world.` — must still speak `"Hello world."`. Test `stop_speaking()` under concurrent playback to ensure no FD-reuse race and bounded `SIGKILL` teardown.
- [ ] **TUI signal `termios` restore & modal interrupt:** Send `SIGINT`, `SIGTERM`, and `SIGHUP` while idle, mid-generation, and with a permission modal open. Verify alternate screen exits, cursor restores, mouse reporting disables, `tcsetattr` matches pre-launch `termios`, and `mind.db` WAL checkpoint completes. (`SIGKILL` is uncatchable by POSIX design.)
- [ ] **Path canonicalization note:** `resolve_path()` uses `lexically_normal()` and does not jail reads/writes to `workspace_root_` or resolve symlinks. Permission previews must always display the resolved target path clearly.

## Supply-Chain Integrity & Licensing

- **Code License:** MIT (`LICENSE`).
- **Base Weights Attribution:** `YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext` derives from `HuggingFaceTB/SmolLM3-3B` (Apache License 2.0). Full modification summary and upstream attribution are recorded in `NOTICE`.
- **Release Checksums & Structural Verification:** Every model/adapter release ships with `SHA256SUMS.txt`. Before loading or redistributing `.yvr` / `.ylora` artifacts, verify both cryptographic hashes and binary format integrity:

```bash
sha256sum -c SHA256SUMS.txt
python3 tools/verify_parity.py \
  --yvr models/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr \
  --loras-dir models/loras
```

`tools/verify_parity.py` (stdlib + NumPy only, zero PyTorch/Transformers dependency) checks header magic/version/alignment, exact `total_file_size`, `YTOK` tokenizer section, required tensor names/shapes/dtypes, chunked finite-value scans across `F32`/`F16`/`Q8_0`/`Q4_0`, and 16-feature telemetry parity between `training/build_dataset.py` and `src/model/neural_engines.cpp`.

## Reporting Vulnerabilities

Do **not** open public GitHub issues for exploitable vulnerabilities (such as `DeleteShield` bypasses, `bwrap` escapes, permission-gate bypasses, or parser/memory-safety bugs).

1. Report privately via GitHub Security Advisories on `https://github.com/yunusemrejr/yaver/security/advisories/new` (if enabled) or contact the maintainer through `https://www.yunusemrevurgun.com/contact`.
2. Include: affected commit/version, minimal reproduction command or `<tool_call>` JSON, expected vs. actual behavior, and whether `bwrap` or `rlimit_fallback` was active.
3. Fixes are prioritized for `DeleteShield` bypasses, fail-closed permission regressions, and sandbox/bridge escapes. Once verified, a patch and regression test are pushed to `origin main`.
