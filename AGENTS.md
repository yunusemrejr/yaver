# AGENTS.md — YAVER Development & Maintenance Contract

## Identity & Purpose
- **Name:** YAVER ("Yunus's Agent for Verification, Execution and Research")
- **Language:** Pure C++20 application, custom inference runtime/kernel, DynamicML engine, DynamicLoRA mixer, Continuous Jarvis Memory, Sandboxed Tool Runtime, Robotic English Streaming TTS, and 24-bit TrueColor Animated TUI.
- **License:** MIT (`LICENSE`), with explicit Apache-2.0 upstream attribution (`NOTICE`) for the `HuggingFaceTB/SmolLM3-3B` base weights used in `YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext`.
- **Repository:** `https://github.com/yunusemrejr/yaver` (public).

## Mandatory Operating Rules for Agents Working on YAVER
1. **Keep the GitHub repository continuously updated:** Commit and push every coherent milestone directly to `origin main` as changes are verified. Never leave unpushed verified work behind.
2. **Respect laptop hardware limits:** Test in small, targeted bursts. Never run heavy parallel stress benchmarks or bulk builds that exhaust RAM or overheat the AMD Ryzen 5 7530U (use bounded thread counts `-j4` for builds, small burst tests).
3. **Preserve Non-Negotiable Behavioral Invariants:**
   - **Single Continuous Entity (Jarvis Model):** YAVER has NO "new session" or "switch session" mode. It is always ONE continuous entity that atomically persists conversation turns, living Markdown knowledge docs, SQLite/FTS5/vector episodic memory, and online bandit/controller state after every turn and on clean/signal exit.
   - **Never Delete:** YAVER MUST NEVER delete files or directories. Any destructive command (`rm`, `unlink`, `rmdir`, `shred`, `truncate`, `git clean`, `git reset --hard`, etc.) is hard-blocked at the C++ runtime boundary and converted into a safe, copyable manual shell command for the user.
   - **Permission Before Mutation:** Any file write, edit, sandbox-to-host bridge apply, or mutating shell command MUST prompt the user for explicit approval in the TUI (showing diff/command preview) before execution.
   - **Offline-First & Connectivity-Aware:** Always operate cleanly offline; probe connectivity asynchronously so YAVER and its tools know immediately whether internet access is available.
   - **Robotic Streaming English TTS:** Enabled by default, toggleable via `/voice on|off`, speaks incrementally as English text is generated using the custom pure C++ Klatt/formant + robotic DSP engine.
   - **Mascot:** Animated one-eyed alien with punk pink spiky hair (`#FF2A9D`), neon green body (`#39FF14`), and glowing orange eye (`#FF7A00`).
4. **Shared Binary Contract:** Never change `.yvr` or `.ylora` headers, quantization block layouts, or tensor naming without updating `docs/YVR_FORMAT.md`, `training/export_yvr.py`, and `src/model/yvr_format.hpp` together.

## Build & Run
```bash
./run.sh            # Compiles if binary is missing or sources changed, then runs YAVER TUI
./install_launcher.sh  # Installs native Ubuntu .desktop launcher + SVG mascot icon
make test           # Runs small-burst C++ unit tests
```
