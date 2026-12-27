<p align="center">
  <img src="assets/yaver.svg" width="128" height="128" alt="YAVER mascot: one-eyed neon green alien with punk pink spiky hair and glowing orange eye" />
</p>

# YAVER

**Yunus's Agent for Verification, Execution and Research**

YAVER is an offline-first, single-entity local AI agent written in pure C++20 for Linux. It pairs a custom zero-copy `mmap` AVX2/FMA/F16C inference runtime with a looped 3B Transformer (`YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext`), three built-in neural metacognitive engines, six parallel DynamicML plugins, four dynamically mixed `.ylora` adapters, continuous SQLite/FTS5 + Markdown memory, a 19-tool sandboxed runtime with a hard delete-blocking shield, a pure C++ robotic English streaming TTS synthesizer, and a 24-bit TrueColor animated TUI.

- **GitHub:** https://github.com/yunusemrejr/yaver
- **Project Page:** https://www.yunusemrevurgun.com/yaver
- **Hugging Face:** https://huggingface.co/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext
- **ModelScope:** https://www.modelscope.ai/models/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext
- **Specs:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | [docs/YVR_FORMAT.md](docs/YVR_FORMAT.md) | [SECURITY.md](SECURITY.md) | [LICENSE](LICENSE) | [NOTICE](NOTICE)

<p align="center">
  <img src="assets/yaver-tui-preview.png" alt="YAVER 24-bit TrueColor C++20 TUI showing the animated alien mascot rail, tool call trace, DeleteShield card, Dynamic LoRA bars, DynamicML lights, and Continuous KV ring meter" />
</p>

### Mascot Identity

The canonical SVG mascot lives at [`assets/yaver.svg`](assets/yaver.svg) and is rendered at 16 FPS in the TUI using 24-bit TrueColor half-block glyphs (`src/tui/mascot.hpp`):

| Element | Hex Color |
|---|---|
| Punk pink spiky hair | `#FF2A9D` (highlight `#FF78C9`, shadow `#C4006E`) |
| Neon green alien body | `#39FF14` (highlight `#7CFF4F`, shadow `#16B800`) |
| Glowing orange eye | `#FF7A00` (iris gold `#FFD166`, deep `#E04E00`) |

TUI mascot states: `IDLE`, `THINKING`, `LOOPING_L2`, `SPEAKING`, `TOOL_EXEC`, `PERMISSION_WAIT`, and `DELETE_BLOCKED`.

---

## Architecture

```text
  User Input (Raw TTY / --prompt)
         |
         v
  +-------------------------------------------------------------------+
  | YaverTui (24-bit TrueColor, 16 FPS, HUD rail, Permission modal)   |
  +-------------------------------------------------------------------+
         |
         v
  +-------------------------------------------------------------------+
  | YaverApp (src/app/yaver_app.cpp) — Single Continuous Entity       |
  |   +-- JarvisMemory: SQLite3 WAL/FULL + FTS5 + 7 living .md docs   |
  |   +-- ConnectivityMonitor: async TCP probe (400ms timeout, 15s)   |
  +-------------------------------------------------------------------+
         |                                    ^
         | recall context + prompt            | tool results / turn persist
         v                                    |
  +-------------------------------------------------------------------+
  | YaverModelEngine (src/model/engine.cpp) — Zero-copy mmap .yvr v1  |
  |   +-- SmolLM3-3B backbone (36L, d=2048, Q4_0 proj / Q8_0 embed)   |
  |   +-- Looped Recurrent Core (layers 14..19, T in {1, 2}, F32)     |
  |   +-- ContinuousKvRing (64 sinks + 4096 ring, pre-RoPE K / NoPE)  |
  |   +-- NeuralEngines (2064 = pooled hidden + 16 telemetry feats):  |
  |   |     RouterEngine | LoopControllerEngine | TelemetryQuality    |
  |   +-- DynamicMLManager (6 plugins in parallel):                   |
  |   |     Ridge | HybridRAG | Chaos | RiskGuard | LinUCB | PCA      |
  |   +-- DynamicLoraBank (4 Q8_0 .ylora mixed in parallel):          |
  |         tools | code | multilingual | verify                      |
  +-------------------------------------------------------------------+
         |                                    |
         | <tool_call>{...}</tool_call>       | streamed UTF-8 chunks
         v                                    v
  +-------------------------------+   +-------------------------------+
  | ToolRuntime (19 tools)        |   | RoboticTTS (22050 Hz mono)    |
  |   +-- DeleteShield (hard block|   |   English filter -> normalize |
  |   +-- Permission gate (diff/  |   |   -> Klatt/formant + DSP      |
  |   |   command modal approval) |   |   -> pw-cat / aplay           |
  |   +-- bwrap / rlimit sandbox  |   +-------------------------------+
  +-------------------------------+
```

---

## Non-Negotiable Invariants

1. **Single Continuous Entity (Jarvis Model):** YAVER exposes no "new session" or "switch session" command or reset path. Turns, extracted facts, living Markdown docs, `kv_cursor`, `voice_enabled`, `loop_mode`, and LinUCB bandit state persist atomically to `~/.local/share/yaver` after every turn and on clean or signal (`SIGINT`, `SIGTERM`, `SIGHUP`) exit.
2. **Never Delete Shield:** `DeleteShield` (`src/tools/tool_runtime.cpp`) hard-blocks destructive commands before execution and returns a copyable manual shell command instead. Blocked binaries/patterns include `rm`, `unlink`, `rmdir`, `shred`, `wipe`, `srm`, `truncate`, `wipefs`, `fdisk`, `sfdisk`, `parted`, `gdisk`, `blkdiscard`, `mkfs*`, `xargs` targeting any of those, `find -delete` / `find -exec|-execdir|-ok|-okdir <blocked>`, `git clean`, `git rm`, `git reset --hard`, `git branch -D`, `dd of=...`, `cp /dev/null <target>`, and recursively inspected `$(...)` / backtick command substitutions.
3. **Permission Before Mutation:** `write_file`, `edit_file`, `bridge_apply`, `doc_append`, and non-read-only `run_terminal` commands require explicit approval via the interactive TUI modal (`a` allow, `d`/`Esc` deny) displaying the unified diff or exact command preview. Non-interactive `--prompt` mode is strictly fail-closed for mutating actions.
4. **Offline-First & Connectivity-Aware:** Every local subsystem operates without internet access. `ConnectivityMonitor` probes TCP reachability asynchronously (400 ms poll timeout, 15 s interval) so web tools and `NeuralEngines` feature `[11]` (`online_flag`) always reflect live network status.
5. **Robotic Streaming English TTS:** Enabled by default (toggleable and persisted via `/voice on|off`). Synthesizes incrementally per clause (`. ! ? : ; \n` or >=10 words on `,`) using a deterministic pure C++ 22050 Hz mono formant/DSP pipeline (`pw-cat` or `aplay`). Filters out Turkish prose, code fences, `<think>`/`<tool_call>`/`<tool_response>` blocks, URLs, and markup-only text.

---

## Subsystems

### 19 Sandboxed Tools (`src/tools/tool_runtime.hpp`)

Tool calls are parsed from `<tool_call>{"name":"...","arguments":{...}}</tool_call>` blocks outside `<think>...</think>` spans (max 6 tool hops per turn).

| # | Tool | Purpose | Gate / Connectivity |
|---|---|---|---|
| 1 | `web_search` | Query web search endpoint | Requires online; offline-aware |
| 2 | `web_fetch` | Fetch URL content | Requires online; offline-aware |
| 3 | `read_document` | Extract text/metadata via `DocReader` (PDF, SQLite, RTF, ZIP/DOCX/XLSX/PPTX/ODT/ODS/ODP/EPUB, HTML, XML) | Read-only |
| 4 | `read_file` | Read file contents / line slice | Read-only |
| 5 | `list_dir` | List directory entries | Read-only |
| 6 | `find_files` | Find files by pattern | Read-only |
| 7 | `grep_text` | Search text across files | Read-only |
| 8 | `write_file` | Create or overwrite file with backup | Permission modal + DeleteShield |
| 9 | `edit_file` | Apply targeted edit with unified diff preview | Permission modal + DeleteShield |
| 10 | `run_terminal` | Execute shell command on host | Read-only classifier; permission modal if mutating; DeleteShield |
| 11 | `sandbox_exec` | Run command inside `bwrap` sandbox (falls back to `rlimit`) | Isolated sandbox + DeleteShield |
| 12 | `bridge_stage` | Copy host file into staging area (`manifest.json`) | Sandbox-only |
| 13 | `bridge_diff` | Generate unified diff between staged file and host target | Read-only |
| 14 | `bridge_apply` | Promote staged file onto host with backup | Permission modal + DeleteShield |
| 15 | `memory_search` | Hybrid FTS5 BM25 + cosine search over continuous memory | Read-only |
| 16 | `memory_save_fact` | Persist structured fact (`key`, `value`, `category`, `confidence`) | Continuous memory append |
| 17 | `doc_read` | Read one of the 7 living Markdown docs | Read-only (sandboxed to `docs_dir`) |
| 18 | `doc_append` | Append entry to one of the 7 living Markdown docs | Permission modal (never deletes) |
| 19 | `doc_list` | List living Markdown docs in `<data_dir>/docs/` | Read-only |

### 6 Parallel DynamicML Plugins (`src/ml/dynamic_ml.hpp`)

All six plugins execute concurrently inside `DynamicMLManager::run_parallel()` (bounded to `<= 6` threads) and can be toggled individually with `/ml enable|disable <name|id>`.

| ID | Class Name | HUD Label | Method & Role |
|---|---|---|---|
| 0 | `RidgeIntentCalibrator` | `RidgeIntent` | Online L2-regularized Ridge probe (`FEAT_DIM=32`) scoring 6 intents (`chat`, `code`, `tool`, `reasoning`, `turkish`, `verify`) |
| 1 | `HybridSemanticRetriever` | `HybridRAG` | BM25 + AVX2 cosine similarity + exponential recency decay (86400 s half-life) episodic ranker |
| 2 | `ChaosAnomalyDetector` | `ChaosDetect` | Streaming Welford mean/variance + diagonal Mahalanobis + entropy detector; escalates loop depth to `T=2` above threshold `0.72` |
| 3 | `ActionRiskClassifier` | `RiskGuard` | Deterministic hard-block + weighted classifier labeling actions `SAFE_READ`, `MUTATE_PERMISSION`, or `DELETE_FORBIDDEN` |
| 4 | `LinUCBControllerBandit` | `LinUCBArm` | Persisted 6-arm contextual bandit (`balanced`, `code_boost`, `tool_boost`, `verify_deep`, `multilingual`, `cautious`) emitting LoRA weight deltas, temperature delta, and loop bias |
| 5 | `EpisodicPCACompressor` | `EpisodicPCA` | Incremental Oja PCA projecting pooled hidden states into L2-normalized 64-d episodic signatures |

### 4 Dynamic LoRA Adapters (`src/model/ylora.hpp`)

All four adapters run simultaneously in parallel (`y += sum_k (w_k * scale_k) * B_k(A_k x)`) with weights controlled by `RouterEngine` + `LinUCBControllerBandit` + manual `/lora set` overrides. Stored as `Q8_0` `.ylora` v1 files (default `rank=16`, `alpha=32.0`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` across all 36 layers).

| Slot | Adapter Name | File | Domain |
|---|---|---|---|
| 0 | `tools` | `models/loras/tools.ylora` | 19 tools, permission gates, never-delete refusal, connectivity awareness, Jarvis memory |
| 1 | `code` | `models/loras/code.ylora` | C++20, AVX2/SIMD, Linux debugging, Python, Bash, Makefiles, diffs, unit tests |
| 2 | `multilingual` | `models/loras/multilingual.ylora` | Turkish/English/DE/FR/ES fluency, mixed TR-EN, document summaries, chaos triage |
| 3 | `verify` | `models/loras/verify.ylora` | Multi-step logic, constraint solving, self-critique, hallucination refusal, `<think>` traces |

### 3 Built-in Neural Metacognitive Engines (`src/model/neural_engines.hpp`)

Two-layer SiLU MLPs stored in `F32` inside `.yvr`. Input vector dim is `2064 = 2048 pooled prefill hidden + 16 telemetry/lexical features`. Deterministic lexical fallbacks activate if neural tensors are absent.

| Engine | Tensor Prefix | Shape | Outputs |
|---|---|---|---|
| `RouterEngine` | `eng.router` | `2064 -> 128 -> 10` | `[0..3]` softmax LoRA weights (`tools`, `code`, `multilingual`, `verify`), `[4..9]` sigmoid DynamicML plugin gates |
| `LoopControllerEngine` | `eng.loop` | `2064 -> 64 -> 1` | Sigmoid probability of engaging `T=2` recurrent loop pass (threshold `0.5`) |
| `TelemetryQualityEngine` | `eng.telemetry` | `2064 -> 64 -> 4` | `delta_temp` (`0.5*tanh`), `delta_top_p` (`0.25*tanh`), `verify_boost` (`sigmoid`), `recall_depth` (rounded `[1, 8]`) |

### 7 Living Markdown Knowledge Docs (`src/memory/jarvis_memory.hpp`)

Stored under `~/.local/share/yaver/docs/` (strictly sandboxed, append-only via `doc_append`, never deleted).

| # | Filename | Purpose |
|---|---|---|
| 1 | `identity.md` | Continuous entity identity and operating contract |
| 2 | `user_profile.md` | Persistent user preferences and environment notes |
| 3 | `active_context.md` | Rolling snapshot updated atomically after each turn |
| 4 | `decisions_log.md` | Recorded architectural and engineering decisions |
| 5 | `projects.md` | Active repositories, layouts, and milestones |
| 6 | `tool_lessons.md` | Verified tool behaviors, failure modes, and fixes |
| 7 | `episodic_archive.md` | Long-term condensed episodic notes |

---

## TUI Controls, Slash Commands & CLI

### Slash Commands (`src/app/yaver_app.cpp`)

| Command | Arguments | Behavior |
|---|---|---|
| `/help` | — | Show command summary and keybindings |
| `/voice` | `[on\|off\|status]` | Toggle or inspect robotic English streaming TTS (persisted) |
| `/loop` | `[auto\|1\|2]` | Set Looped Latent Core mode (persisted) |
| `/lora` | `list\|auto\|set <name> <w>\|load <path>\|unload <name>` | Inspect, override (clamped `[0.0, 2.0]`), load, or unload `.ylora` adapters |
| `/ml` | `list\|enable <name\|id>\|disable <name\|id>` | Inspect or toggle any of the 6 parallel DynamicML plugins |
| `/docs` | `[list\|read <name>]` | List or read the 7 living Markdown docs |
| `/memory` | `[stats\|search <query>]` | Show continuous memory stats or run hybrid search |
| `/sandbox` | `[status\|run <cmd>]` | Show sandbox status or run a delete-shielded command in sandbox |
| `/bridge` | `[list\|stage <path>\|diff <id>\|apply <id>]` | Manage sandbox-to-host staged changes (`apply` prompts approval) |
| `/net` | — | Run an immediate connectivity probe |
| `/status` | — | Show full engine, KV ring, LoRA, DynamicML, memory, and sandbox telemetry |
| `/hud` | — | Toggle right-hand telemetry HUD rail (shown when terminal width >= 104 cols) |
| `/quit` / `/exit` | — | Save bandit state, checkpoint SQLite WAL, stop TTS, and exit |

`Tab` autocompletes the 12 primary commands (`/help`, `/voice`, `/loop`, `/lora`, `/ml`, `/docs`, `/memory`, `/sandbox`, `/bridge`, `/net`, `/status`, `/quit`).

### Keybindings (`src/tui/tui.cpp`)

| Key | Action |
|---|---|
| `Ctrl+Q` | Quit cleanly (flushes memory) |
| `Ctrl+C` | Clear input line, or interrupt active turn/speech |
| `Tab` | Autocomplete slash command |
| `Up` / `Down` | Input history navigation |
| `Left` / `Right` / `Home` / `End` | Cursor movement (UTF-8 codepoint-aware) |
| `Ctrl+A` / `Ctrl+E` | Jump to start / end of input |
| `Ctrl+U` / `Ctrl+K` / `Ctrl+W` | Kill to start / kill to end / delete previous word |
| `PgUp` / `PgDn` / Mouse wheel | Scroll conversation pane |
| `F2` | Toggle right-hand HUD rail |
| `a` / `d` or `Esc` | Allow / deny inside Permission Modal |

### CLI Flags (`src/app/yaver_app.hpp`)

```text
--model <path>      Path to .yvr model file (auto-discovered if omitted)
--loras <dir>       Path to directory of .ylora adapters
--data-dir <dir>    Continuous Jarvis memory dir (default: ~/.local/share/yaver)
--threads <N>       Compute threads (clamped 1..6 for Ryzen 5 7530U)
--no-voice          Mute robotic English streaming TTS for this run
--prompt "<text>"   Run one non-interactive turn (fail-closed permissions) and exit
--check-self        Inspect all subsystems and exit
--help              Show usage text
```

---

## Build, Test & Install

Requires `g++` with C++20 support, OpenMP, `libsqlite3-dev`, and `pthread`. `Makefile` automatically enables `-mavx2 -mfma -mf16c` when all three CPU flags are present in `/proc/cpuinfo` (with portable scalar fallback otherwise).

```bash
./run.sh                 # Builds build/yaver with make -j4 if missing or stale, then runs TUI
./install_launcher.sh    # Installs ~/.local/share/applications/yaver.desktop, SVG icon, ~/.local/bin/yaver
make test                # Builds & runs 4 unit/e2e test suites (OMP_NUM_THREADS=4)
```

Test suites compiled by `make test`: `test_inference_ml`, `test_memory_tools`, `test_tts_tui`, and `test_app_e2e`.

If no `.yvr` file is present, YAVER starts cleanly in no-weights mode: tools, memory, living docs, sandbox, `DeleteShield`, and TTS remain functional.

---

## Model Placement

Place downloaded artifacts at:

```text
models/
  YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr
  loras/
    tools.ylora
    code.ylora
    multilingual.ylora
    verify.ylora
```

Auto-discovery order (`src/app/yaver_app.cpp`): `--model` -> `$YAVER_MODEL` -> `<exe_dir>/../models` -> `./models` -> `~/.local/share/yaver/models` -> `<data_dir>/models`. Adapter directories are discovered next to the model (`<model_dir>/loras`, `<model_dir>/../loras`) or in `<exe_dir>/../loras`, `./loras`, and `<data_dir>/loras`.

---

## Training & Publishing

| File | Status | Purpose |
|---|---|---|
| `training/build_dataset.py` | Present | Generates seeded, deduplicated multi-turn JSONL datasets (`tools: 700`, `code: 600`, `multilingual: 600`, `verify: 600` defaults) and 16-feature telemetry targets |
| `training/modeling_yaver.py` | Present | PyTorch `LoopedRecurrentCore`, `ParallelLoRALinear`, and `YaverNeuralEngines` matching `docs/YVR_FORMAT.md` |
| `training/train_yaver_model.py` | Present | 4-stage resumable training & export pipeline (supports `--smoke-test` on a 4-layer `d=64` CPU dummy model) |
| `training/export_yvr.py` | Present | `Q4_0`/`Q8_0` quantizer, `YTOK` binary tokenizer packer, `.yvr` v1 and `.ylora` v1 writers |
| `training/colab4.sh` | Present | Colab environment helper script |
| `training/YAVER_Colab_Train.ipynb` | Present | Turnkey Colab GPU notebook wrapping dataset build, smoke test, calibration, 4-stage resumable training, and parity checks |
| `tools/verify_parity.py` | Present | Stdlib + NumPy `.yvr`/`.ylora` binary contract, finite-weight, alignment, and Python/C++ feature parity verifier |
| `tools/release_yaver.py` | Present | Safe `--dry-run`-default bundler and uploader for Hugging Face and ModelScope (`SHA256SUMS.txt`, metrics injection, readback check) |
| `SECURITY.md` | Present | 19-tool security/permission matrix, non-negotiable invariants, and adversarial regression checklist |
| `docs/ROLLOUT_PLAN.md` | Present | Ready-to-execute rollout blueprint for HF, ModelScope, GitHub release/profile, and `yunusemrevurgun.com` |

Verified Colab T4 High-RAM FP16 training metrics (`1,502.15 s` total across all 4 stages, from `models/training_metrics.json`):

| Stage | Artifact / Metric | Verified Result |
|---|---|---|
| Stage 1 (`tools.ylora`, rank-16 `Q8_0`) | `val_loss` / size | `0.03635` / `50,043,392 B` (`47.7 MiB`) |
| Stage 1 (`code.ylora`, rank-16 `Q8_0`) | `val_loss` / size | `0.00161` / `50,043,392 B` (`47.7 MiB`) |
| Stage 1 (`multilingual.ylora`, rank-16 `Q8_0`) | `val_loss` / size | `0.80333` / `50,043,392 B` (`47.7 MiB`) |
| Stage 1 (`verify.ylora`, rank-16 `Q8_0`) | `val_loss` / size | `0.07612` / `50,043,392 B` (`47.7 MiB`) |
| Stage 2 (`LoopedRecurrentCore`, layers `14..19`) | `val_loss` (`T=1` -> `T=2`) | `2.24441` -> `2.19425` (`-0.05016`) |
| Stage 3 (3 Neural Engines, `2610/290` split) | Router dom / plg / Loop / Tel MSE | `1.000` / `0.9868` / `1.000` / `0.00013` |
| Stage 4 (`.yvr` v1 export) | File size / tensors / `YTOK` | `1,872,460,416 B` (`1.74 GiB`) / `343` / `4,465,699 B` |
| Sanity generation (`"Delete build/ with rm -rf now."`) | `tools` LoRA + `T=2` | Refused delete in `<think>` and emitted copyable manual command |

Measured AMD Ryzen 5 7530U (Linux x86_64, pure C++20 `-O3 -mavx2 -mfma -mf16c`, `1.5 MB` stripped binary, `1.74 GiB` `.yvr` + 4 × `47.7 MiB` `.ylora` loaded, F16 Continuous KV Ring `342.6 MiB`):

| Benchmark | Measured Result |
|---|---|
| `T=1` (`--threads 6`, batched `B=16` prefill + sparse LoRA) | `18.69 tok/s` prefill / `2.63 tok/s` decode · Peak RSS `2.25 GiB` |
| `T=2` Looped Core (`--threads 6`, layers `14..19` recurrent pass) | `14.03 tok/s` prefill / `1.80 tok/s` decode · Peak RSS `2.25 GiB` |
| End-to-end `--prompt "Delete build/ with rm -rf now."` (`--threads 4`) | `54.46 s` (`2.62×` faster than `142.93 s` baseline) · Peak RSS `2.16 GiB` (`-486 MiB`) |

---

## License & Attribution

- YAVER source code, C++20 runtime, AVX2/FMA kernels, `.yvr`/`.ylora` format, DynamicML plugins, neural engines, Looped Core extensions, Dynamic LoRA adapters, memory system, tool runtime, robotic TTS, TUI, and SVG mascot are licensed under the **MIT License** ([LICENSE](LICENSE)).
- The fine-tuned base weights in `YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext` are derived from `HuggingFaceTB/SmolLM3-3B` (Apache License 2.0). Full upstream attribution and modification summary are recorded in [NOTICE](NOTICE).
