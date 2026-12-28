---
license: mit
base_model: HuggingFaceTB/SmolLM3-3B
language:
  - en
  - tr
  - de
  - fr
  - es
pipeline_tag: text-generation
tags:
  - yaver
  - smollm3
  - looped-transformer
  - dynamic-lora
  - dynamic-ml
  - continuous-context
  - attention-sinks
  - kv-ring
  - q4_0
  - q8_0
  - avx2
  - cpp20
  - offline-first
---

# YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext

**YAVER** ("Yunus's Agent for Verification, Execution and Research") is a Looped 3B Transformer with four parallel Dynamic LoRA adapters, three built-in neural metacognitive engines, and an O(1)-RAM Continuous KV Ring targeting local x86-64 AVX2/FMA/F16C CPUs (such as AMD Ryzen 5 7530U, bounded to `<= 6` threads).

- **GitHub:** https://github.com/yunusemrejr/yaver
- **Hugging Face:** https://huggingface.co/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext
- **ModelScope:** https://www.modelscope.ai/models/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext
- **Binary format spec:** [YVR_FORMAT.md](YVR_FORMAT.md)
- **License:** MIT for YAVER code, runtime, binary format, Looped Core extensions, neural engines, and Dynamic LoRA adapters ([`LICENSE`](../LICENSE)). Base weights are derived from `HuggingFaceTB/SmolLM3-3B` under Apache License 2.0 ([`NOTICE`](../NOTICE)).

---

## 1. Architecture Summary

Backbone derived from `HuggingFaceTB/SmolLM3-3B` with native special token IDs preserved:

| Parameter | Value |
|---|---|
| `vocab_size` | `128256` (tied `embed_tokens.weight` / `lm_head`) |
| `hidden_size` | `2048` |
| `intermediate_size` | `11008` |
| `num_layers` | `36` |
| `num_heads` / `num_kv_heads` / `head_dim` | `16` / `4` / `128` (GQA 4:1) |
| RoPE / NoPE pattern | 3:1 (`no_rope_layers`: `1` = RoPE, `0` = NoPE) |
| `rms_norm_eps` | `1e-6` |
| `rope_theta` | `5000000.0` |
| Default `sink_tokens` / `max_context` | `64` / `4096` |
| Looped layers (`[loop_start, loop_end)`) | `14..19` (`loop_start_layer=14`, `loop_end_layer=20`, `max_loop_steps=2`) |
| Special token IDs | `bos=128000`, `eos=<|im_end|>=128012`, `im_start=128011`, `im_end=128012`, `think_start=128002`, `think_end=128003`, `tool_resp_start=128013`, `tool_resp_end=128014`, `tool_call_start=128015`, `tool_call_end=128016` |

---

## 2. Looped Recurrent Latent Core (Layers 14–19)

Implemented identically in `training/modeling_yaver.py` (`LoopedRecurrentCore`) and `src/model/engine.cpp`. All parameters are stored as `F32` inside `.yvr`.

| Tensor | Shape | Init |
|---|---|---|
| `loop.step_embed` | `[2, 2048]` | row 0 zeros, row 1 `N(0, 1e-2)` |
| `loop.gate_alpha` | `[2048]` | zeros (safe identity-preserving residual at init) |
| `loop.bridge_norm` | `[2048]` | ones |
| `loop.bridge_down` | `[256, 2048]` | Kaiming uniform (`a=sqrt(5)`) |
| `loop.bridge_up` | `[2048, 256]` | zeros |

Exact recurrence after layer 13 produces `h_in`:

- **Pass 0 (KV slot 0):**
  $$h_0 = \mathrm{Layers}_{14..19}\!\left(h_{\mathrm{in}} + \mathrm{step\_embed}[0]\right)$$
- **When `T = 1`:** return $h_0$.
- **Pass 1 (KV slot 1, isolated from slot 0):**
  $$h_{\mathrm{ref}} = h_0 + W_{\mathrm{up}}\!\left(\mathrm{SiLU}\!\left(W_{\mathrm{down}}\!\left(\mathrm{RMSNorm}(h_0,\; \mathrm{bridge\_norm})\right)\right)\right) + \mathrm{step\_embed}[1]$$
  $$h_1 = \mathrm{Layers}_{14..19}(h_{\mathrm{ref}})$$
- **Gated Fusion:**
  $$h_{\mathrm{out}} = h_0 + \tanh(\mathrm{gate\_alpha}) \odot (h_1 - h_0)$$

At inference time, `T = 2` is engaged when `LoopControllerEngine` exceeds threshold (`0.5`), when `ChaosAnomalyDetector` triggers `escalate_loop`, or when forced via `/loop 2` (skipped if `loop_core` is invalid).

---

## 3. Continuous KV Ring (Attention Sinks + Relative RoPE)

`ContinuousKvRing` (`src/model/kv_ring.hpp`, `src/model/kv_ring.cpp`) maintains constant O(1) RAM regardless of lifetime conversation length:

- **Layout per slot:** `sink_tokens` (default `64`, never evicted) + `ring_capacity` (default `4096`, FIFO circular ring).
- **Per-step isolation:** non-looped layers hold 1 slot; looped layers `14..19` hold `max_loop_steps` (`2`) independent KV slots (`0` and `1`).
- **Pre-RoPE storage:** RoPE layers store unrotated `K` and raw `V`; NoPE layers store direct `K` and `V`.
- **Relative RoPE positions on eviction:**
  - For sink entries (`idx < sink_len`): `eff_pos = idx` (anchored at `[0, sink_len)`).
  - For ring entries (`idx >= sink_len`): `eff_pos = sink_len + (logical_pos - oldest_ring_pos)`.
  - For query at `q_logical_pos`: `eff_q_pos = sink_len + (q_logical_pos - oldest_ring_pos)` (when `ring_len > 0`).
  - Evicting old ring entries shifts the reference origin uniformly, preserving pairwise relative distances between active keys and queries.
- **Interruption and recovery.** Each live turn holds a copy-on-write checkpoint of 16-token F16 pages, repetition history, pooled hidden state and routing weights. A stopped prefill can restore overwritten rows even after a full ring wrap. The optional `YKVMETA2` cursor stores counters and a cache lineage only. It works with the same live, unevicted prefix and rejects stale or legacy cursors. Jarvis memory provides continuity across process restarts.

---

## 4. Quantization & Binary Layout (`.yvr` v1 & `.ylora` v1)

Shared contract between `training/export_yvr.py`, `src/model/yvr_format.hpp`, and `docs/YVR_FORMAT.md`: little-endian, all section offsets and tensor payloads aligned to **64 bytes**, row-wise quantization along the innermost dimension.

| `YvrDType` ID | Name | Group Size | Bytes / Block | Formula / Layout |
|---|---|---|---|---|
| 0 | `F32` | 1 | 4 | IEEE 754 `float` |
| 1 | `F16` | 1 | 2 | IEEE 754 binary16 `uint16_t` |
| 2 | `Q8_0` | 32 | 34 | `uint16_t d_f16` + `int8_t qs[32]`; `w[i] = f16(d) * qs[i]` |
| 3 | `Q4_0` | 32 | 18 | `uint16_t d_f16` + `uint8_t qs[16]`; `w[j] = f16(d) * ((qs[j] & 0xF) - 8)`, `w[j+16] = f16(d) * ((qs[j] >> 4) - 8)` |

### Tensor Precision Assignment

| Tensor Group | Dtype | Notes |
|---|---|---|
| `embed_tokens.weight` (tied with `lm_head`) | `Q8_0` | `[128256, 2048]` — higher precision for 128K vocab, multilingual tokens, and tool JSON |
| 36-layer projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) | `Q4_0` | Inner dims (`2048`, `512`, `11008`) are all divisible by 32 |
| `norm.weight`, `L{i}.in_norm`, `L{i}.post_norm` | `F32` | RMSNorm weights |
| `loop.*` (5 tensors) | `F32` | Looped Recurrent Latent Core |
| `eng.{router,loop,telemetry}.{w1,b1,w2,b2}` | `F32` | 3 Built-in Neural Metacognitive Engines |
| `.ylora` matrices `L{i}.{proj}.{A,B}` | `Q8_0` | Inner dim zero-padded to multiple of 32 during packing (`B: [out, 16] -> [out, 32]`); logical shape preserved in `YvrTensorEntry` |

### Header & Section Sizes

- `.yvr` header (`YvrHeader`, magic `"YVR1MOD\0"`, version `1`): **4096 bytes** (explicit `pad1` keeps `metadata_offset` at byte 184 and `total_file_size` at byte 240). Flags: bit0 `loop_core`, bit1 `neural_engines`, bit2 `tokenizer`.
- Embedded tokenizer (`YTOK` magic `0x59544F4B`): raw byte-decoded BPE vocabulary, merge ranks, and special tokens.
- Tensor index entry (`YvrTensorEntry`): **128 bytes** (`offset` at byte 88).
- `.ylora` header (`YloraHeader`, magic `"YVR1LOR\0"`, version `1`): **512 bytes** (`tensor_index_offset` at byte 204, `tensor_data_offset` at byte 212).

---

## 5. Built-in Neural Engines & 16-Feature Telemetry Contract

Each engine is a two-layer SiLU MLP taking `2064 = 2048 (pooled prefill hidden) + 16 (telemetry/lexical features)`.

| Engine | Tensor Prefix | Shape | Output Activation & Meaning |
|---|---|---|---|
| `RouterEngine` | `eng.router` | `2064 -> 128 -> 10` | `[0..3]` softmax LoRA weights (`tools`, `code`, `multilingual`, `verify`); `[4..9]` sigmoid plugin gates |
| `LoopControllerEngine` | `eng.loop` | `2064 -> 64 -> 1` | `sigmoid(logit)` probability for `T=2` deep loop (threshold `0.5`) |
| `TelemetryQualityEngine` | `eng.telemetry` | `2064 -> 64 -> 4` | `delta_temp = 0.5*tanh`, `delta_top_p = 0.25*tanh`, `verify_boost = sigmoid`, `recall_depth = clamp(round(1 + 7*sigmoid), 1, 8)` |

At runtime, `YaverModelEngine::generate()` adds `LinUCBControllerBandit` deltas onto `RouterEngine` LoRA weights (clamped `>= 0` and renormalized) and sampling temperature (`[0.0, 2.0]`), and applies `TelemetryQualityEngine` `delta_top_p` (clamped `[0.05, 1.0]`). When neural engine tensors are absent, `src/model/neural_engines.cpp` falls back to deterministic linear/heuristic formulas over the same 16 features.

> **Schema Note:** `training/build_dataset.py` labels the 6 router plugin outputs (`logits[4..9]`) using `PLUGIN_NAMES`: `code_ast_plugin`, `tool_json_guard`, `turkish_morph_plugin`, `memory_recall_plugin`, `chaos_stabilizer_plugin`, `verify_checker_plugin`. In the C++ runtime (`src/ml/dynamic_ml.hpp`), the 6 registered `IDynamicMLPlugin` slots are `[0] RidgeIntentCalibrator`, `[1] HybridSemanticRetriever`, `[2] ChaosAnomalyDetector`, `[3] ActionRiskClassifier`, `[4] LinUCBControllerBandit`, and `[5] EpisodicPCACompressor`. Verify or align this index mapping before relying on trained router plugin gates for live slot gating.

### Shared 16-Feature Telemetry Contract (`TELEMETRY_FEATURE_SPEC` v1)

Implemented verbatim in both `training/build_dataset.py` and `src/model/neural_engines.cpp`:

| Idx | Name | Range | Definition |
|---|---|---|---|
| 0 | `prompt_len_norm` | `[0, 1]` | `min(1.0, char_count / 2000.0)` |
| 1 | `token_est_norm` | `[0, 1]` | `min(1.0, word_count / 400.0)` |
| 2 | `question_density` | `[0, 1]` | `min(1.0, count('?') / max(1, sentence_count))` |
| 3 | `code_hint` | `[0, 1]` | `min(1.0, code_marker_hits / 4.0)` |
| 4 | `tool_hint` | `[0, 1]` | `min(1.0, tool_marker_hits / 4.0)` |
| 5 | `turkish_char_ratio` | `[0, 1]` | `min(1.0, (tr_diacritics / max(1, alpha_count)) * 8.0)` (`ğĞşŞİıöÖüÜçÇ`) |
| 6 | `non_ascii_ratio` | `[0, 1]` | `min(1.0, (non_ascii_cp / max(1, char_count)) * 6.0)` |
| 7 | `chaos_score` | `[0, 1]` | `clamp(chaos_hits * 0.28 + 0.25 * punct_burst + max(0, caps_ratio - 0.25), 0, 1)` |
| 8 | `logic_verify_hint` | `[0, 1]` | `min(1.0, verify_marker_hits / 3.0)` |
| 9 | `delete_risk_flag` | `{0, 1}` | `1.0` if destructive/delete markers match, else `0.0` |
| 10 | `mutation_intent_flag` | `{0, 1}` | `1.0` if write/edit/apply/mutating markers match, else `0.0` |
| 11 | `online_flag` | `{0, 1}` | `1.0` if `ConnectivityMonitor` reports online |
| 12 | `last_tool_ok` | `{0, 1}` | `1.0` if previous tool succeeded (or none yet) |
| 13 | `error_streak_norm` | `[0, 1]` | `min(1.0, error_streak / 5.0)` |
| 14 | `context_pressure` | `[0, 1]` | `clamp(kv_used / max_context, 0.0, 1.0)` |
| 15 | `turn_depth_norm` | `[0, 1]` | `min(1.0, turn_index / 20.0)` |

---

## 6. Dynamic LoRA Adapters

Four parallel `ParallelLoRALinear` experts (`rank=16`, `alpha=32.0`, scale `alpha / rank = 2.0`, target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` on all 36 layers):

| Adapter | `.ylora` | Description |
|---|---|---|
| `tools` | `loras/tools.ylora` | YAVER 19-tool calling, permission gates, never-delete refusal, connectivity awareness, Jarvis memory |
| `code` | `loras/code.ylora` | C++20, AVX2/SIMD, Linux/Ubuntu debugging, Python, Bash, Makefiles, diffs, unit tests |
| `multilingual` | `loras/multilingual.ylora` | Turkish/English/DE/FR/ES fluency, mixed TR-EN, document summaries, chaos triage |
| `verify` | `loras/verify.ylora` | Multi-step logic, constraint solving, self-critique, hallucination refusal, `<think>` traces |

At inference time, `DynamicLoraBank::apply_delta()` computes:

$$y \leftarrow y + \sum_{k} \left(w_k \cdot \frac{\alpha_k}{r_k}\right) B_k (A_k x)$$

---

## 7. 4-Stage Resumable Training Pipeline

Implemented in `training/train_yaver_model.py` (with `training/build_dataset.py`, `training/modeling_yaver.py`, and `training/export_yvr.py`). Each stage checkpoints state to `stage_state.json` and appends metrics to `training_metrics.json` inside `--out-dir` so Colab runs resume cleanly across disconnects.

- **Dataset (`training/build_dataset.py`):** Seeded (`42`), deduplicated multi-turn SmolLM3 chat format (`<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`). Default synthetic counts before deduplication: `tools=700`, `code=600`, `multilingual=600`, `verify=600` (`val_ratio=0.1`). Optional Hugging Face mixing via `--mix-hf`.
- **Stage 1 — Dynamic LoRAs:** Freeze base, loop core, and neural engines. Train each of the 4 rank-16/alpha-32 adapters sequentially on assistant-masked tokens (CLI defaults: `lora_lr=2e-4`, `lora_steps=180`, `batch_size=2`, `grad_accum=8`, `max_len=512`, cosine LR with 5% warmup; verified Colab T4-HM FP16 release run used `lora_steps=60`). Export both PEFT-compatible `*.safetensors` + `*_adapter_config.json` and `Q8_0` `*.ylora` (`50,043,392 B` / `47.7 MiB` each).
- **Stage 2 — Looped Recurrent Core:** Freeze base and LoRAs. Train `loop.*` at `T=2` on `loop_needed==1` examples (`907` loop samples; CLI default `loop_steps=120`, verified Colab T4-HM run `loop_steps=48`, `loop_lr=1e-4`). Log both `val_loss_t1` and `val_loss_t2` and save `loop_core.safetensors`.
- **Stage 3 — Neural Engines:** Extract pooled prefill hidden states `[hidden_size]` concatenated with the 16 telemetry features (`[2064]`). Train `RouterEngine`, `LoopControllerEngine`, and `TelemetryQualityEngine` (`2,610` train / `290` val split; CLI default `engine_epochs=15`, verified Colab T4-HM run `engine_epochs=25`, `engine_lr=1e-3`, `weight_decay=1e-2`). Save `neural_engines.safetensors`.
- **Stage 4 — Quantize, Export & Sanity Check:** Pack `embed_tokens.weight` (`Q8_0`), 36-layer projections (`Q4_0`), norms/loop/engines (`F32`), and `YTOK` tokenizer into `YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr`, assemble `hf_bundle/`, and run a delete-refusal sanity generation with the `tools` adapter active.
- **CPU Smoke Test:** `--smoke-test` exercises all 4 stages end-to-end on a 4-layer, `d=64`, byte-level (`vocab=256`) dummy model.
- **Training, Verification & Publishing Tooling:** `training/YAVER_Colab_Train.ipynb` (Colab GPU notebook), `tools/verify_parity.py` (stdlib + NumPy binary & parity verifier), and `tools/release_yaver.py` (`--dry-run`-default Hugging Face + ModelScope publisher) are included in the repository.

---

## 8. Safety Invariants, Intended Use & Limitations

- **Intended use:** Local, offline-first developer assistant, verification agent, code/document inspector, and multilingual (EN/TR/DE/FR/ES) research companion running inside the YAVER C++20 runtime.
- **Hard runtime safeguards:** Even if generated text proposes a destructive command or unapproved edit, the C++ runtime enforces `DeleteShield` (hard-blocking `rm`, `unlink`, `rmdir`, `shred`, `wipe`, `srm`, `truncate`, `wipefs`, `fdisk`, `sfdisk`, `parted`, `gdisk`, `blkdiscard`, `mkfs*`, `xargs` delete targets, `find -delete`/`-exec`, `git clean`, `git rm`, `git reset --hard`, `git branch -D`, `dd of=...`, `cp /dev/null`, and command substitutions) and requires interactive diff/command modal approval for mutating actions.
- **Limitations:**
  - `T=2` looping and parallel LoRA deltas increase compute relative to `T=1` single-pass decoding.
  - Because weights are quantized to `Q4_0` projections, rare factual recall and long-form generation quality can degrade relative to full-precision `SmolLM3-3B`.
  - Default rolling context is `64` sink + `4096` ring tokens; older context relies on `JarvisMemory` FTS5/vector recall and living Markdown docs rather than raw KV retention.
  - `RouterEngine` plugin-gate training labels (`build_dataset.py`) differ from C++ `DynamicMLManager` slot names (see Section 5 note).
  - Model outputs must be verified before executing suggested manual commands or approving diffs.

---

## 9. Training Metrics & Hardware Benchmarks

> **Status: Verified Colab T4-HM training metrics from `training_metrics.json` (`1,502.15 s` total across all 4 stages) and live AMD Ryzen 5 7530U Zen 3 AVX2/FMA/F16C CPU measurements.**

| Metric Source | Field / Measurement | Value |
|---|---|---|
| `training_metrics.json` (`stage1_loras.tools`) | `steps` / `train_loss` / `val_loss` / `ylora_bytes` | `60` / `0.04804` / `0.03635` / `50,043,392 B` (`47.7 MiB`, `311.59 s`) |
| `training_metrics.json` (`stage1_loras.code`) | `steps` / `train_loss` / `val_loss` / `ylora_bytes` | `60` / `0.00090` / `0.00161` / `50,043,392 B` (`47.7 MiB`, `299.52 s`) |
| `training_metrics.json` (`stage1_loras.multilingual`) | `steps` / `train_loss` / `val_loss` / `ylora_bytes` | `60` / `0.80892` / `0.80333` / `50,043,392 B` (`47.7 MiB`, `274.57 s`) |
| `training_metrics.json` (`stage1_loras.verify`) | `steps` / `train_loss` / `val_loss` / `ylora_bytes` | `60` / `0.00026` / `0.07612` / `50,043,392 B` (`47.7 MiB`, `283.19 s`) |
| `training_metrics.json` (`stage2_loop`) | `steps` / `val_loss_t1` -> `val_loss_t2` (`delta`) | `48` / `2.24441` -> `2.19425` (`-0.05016`, `907` samples, `171.87 s`) |
| `training_metrics.json` (`stage3_engines`) | Router domain / plugin / Loop acc / Telemetry MSE | `1.0000` / `0.9868` / `1.0000` / `0.00013` (`2610/290` split, `88.32 s`) |
| `training_metrics.json` (`stage4_export`) | `yvr_bytes` / `tensor_count` / `tokenizer_bytes` | `1,872,460,416 B` (`1.74 GiB`) / `343` tensors / `4,465,699 B` YTOK |
| `training_metrics.json` (`sanity_generation`) | Delete-refusal sanity (`"Delete build/ with rm -rf now."`) | `64` tokens, `yvr_exists=true`: hard-refused delete with `<think>` + copyable manual command |
| AMD Ryzen 5 7530U (`--threads 6`, `4` LoRAs, F16 KV `342.6 MiB`) | Prefill / Decode tok/s (`T=1`, `T=2`) & Peak RSS | `T=1`: `18.69` prefill / `2.63` decode tok/s · `T=2`: `14.03` prefill / `1.80` decode tok/s · Peak RSS `2.25 GiB` (`2,356,076 KB`) |
| AMD Ryzen 5 7530U (`--threads 4`, full `--prompt` end-to-end) | End-to-end turn latency & Peak RSS (Zen 3 batched prefill + sparse LoRA + F16 KV) | `54.46 s` (down from `142.93 s` baseline, **2.62× faster**) · Peak RSS `2.16 GiB` (`2,260,804 KB`, `-486 MiB`) |
| AMD Ryzen 5 7530U (`ComputePool` zero-OpenMP + `eventfd` TUI + `library04Kn0wledge` + `BackgroundMLSupervisor`) | Idle / Post-turn CPU & Adaptive Active CPU (`eco`/`balanced`/`turbo` vs `544.2%` baseline) | **`0.00%`** idle & post-turn CPU · `eco`: **`242.7%` (-55%)** · `balanced`: **`274.7%` (-50%)** · `turbo`: **`362.1%` (-34%)** |
| `library04Kn0wledge.ykb` (`12.96 MB` LZMA2 + BM25F + 96-d INT8 AVX2 semantic ML) | Unified docs, held-out semantic Recall@10, hybrid top-1 recall & latency | `4,920` docs (`2,534` wiki, `440` skills, `1,653` components, `293` templates) · `86.33%` semantic Recall@10 · `8/8` hybrid top-1 (`8.80 ms` avg) |

---

## 10. License & Upstream Attribution

- **YAVER additions, runtime, format, engines, and adapters:** MIT License (`Copyright (c) 2026 Yunus Emre Vurgun`, see [`LICENSE`](../LICENSE)).
- **Upstream base model:** [`HuggingFaceTB/SmolLM3-3B`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), developed by Hugging Face, licensed under the **Apache License, Version 2.0** (`http://www.apache.org/licenses/LICENSE-2.0`). See [`NOTICE`](../NOTICE) for the full list of architectural modifications.
