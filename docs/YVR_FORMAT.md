# YAVER Binary Model & Adapter Specification (`.yvr` v1 & `.ylora` v1)

This specification defines the exact zero-copy `mmap` binary contract shared between the Python/PyTorch Colab exporter (`training/export_yvr.py`) and the pure C++20 AVX2/FMA inference runtime (`src/model/yvr_format.hpp` & `src/model/engine.cpp`).

## 1. Endianness & Alignment
- All integers and floats are little-endian (`x86-64`).
- All section offsets and tensor data payloads are aligned to **64 bytes** (cache-line & SIMD friendly).

## 2. Quantization Block Formats (`YvrDType`)
| ID | Name | Group Size | Bytes / Block | Layout |
|---|---|---|---|---|
| 0 | `F32` | 1 | 4 | IEEE 754 `float` |
| 1 | `F16` | 1 | 2 | IEEE 754 binary16 `uint16_t` |
| 2 | `Q8_0` | 32 | 34 | `uint16_t d_f16` + `int8_t qs[32]`, value `w[i] = f16(d) * qs[i]` |
| 3 | `Q4_0` | 32 | 18 | `uint16_t d_f16` + `uint8_t qs[16]`; for `j in 0..15`: `w[j] = f16(d) * ((qs[j] & 0xF) - 8)`, `w[j+16] = f16(d) * ((qs[j] >> 4) - 8)` |

- Quantization is performed row-wise along the innermost (`in_features`) dimension. Every quantized matrix dimension in `SmolLM3-3B` (`2048`, `512`, `11008`) is divisible by 32.
- Default `.yvr` precision:
  - `embed_tokens.weight` (tied with `lm_head`): `Q8_0` (262.6M weights -> ~279 MB; high precision for 128K vocab + Turkish/multilingual + tool JSON)
  - All 36 transformer layer projections (`q, k, v, o, gate, up, down`): `Q4_0` (2.81B weights -> ~1.58 GB)
  - All RMSNorms, Looped Core tensors, and 3 Built-in Neural Engines: `F32` (< 6 MB total)
  - All `.ylora` Dynamic LoRA matrices (`A`, `B`): `Q8_0` (`47.7 MiB` / `50,043,392 B` per rank-16 expert across all 36 layers × 7 projections with 32-element row padding)

## 3. `.yvr` File Header (4096 bytes)
```cpp
struct YvrHeader {
    char     magic[8];              // "YVR1MOD\0"
    uint32_t version;               // 1
    uint32_t flags;                 // bit0=loop_core, bit1=neural_engines, bit2=tokenizer
    uint32_t vocab_size;            // 128256
    uint32_t hidden_size;           // 2048
    uint32_t intermediate_size;     // 11008
    uint32_t num_layers;            // 36
    uint32_t num_heads;             // 16
    uint32_t num_kv_heads;          // 4
    uint32_t head_dim;              // 128
    uint32_t max_context;           // 4096 (default rolling KV ring size)
    uint32_t sink_tokens;           // 64
    float    rms_norm_eps;          // 1e-6f
    float    rope_theta;            // 5000000.0f
    uint8_t  no_rope_layers[64];    // 1 = RoPE, 0 = NoPE (SmolLM3 3:1 pattern)
    uint32_t loop_start_layer;      // 14
    uint32_t loop_end_layer;        // 20 (exclusive -> 6 looped layers: 14..19)
    uint32_t max_loop_steps;        // 2 (T in {1, 2})
    int32_t  bos_id;                // 128000
    int32_t  eos_id;                // 128012 (<|im_end|>)
    int32_t  im_start_id;           // 128011
    int32_t  im_end_id;             // 128012
    int32_t  think_start_id;        // 128002
    int32_t  think_end_id;          // 128003
    int32_t  tool_call_start_id;    // 128015
    int32_t  tool_call_end_id;      // 128016
    int32_t  tool_resp_start_id;    // 128013
    int32_t  tool_resp_end_id;      // 128014
    uint32_t pad0;
    uint64_t metadata_offset;
    uint64_t metadata_size;
    uint64_t tokenizer_offset;
    uint64_t tokenizer_size;
    uint64_t tensor_index_offset;
    uint64_t tensor_count;
    uint64_t tensor_data_offset;
    uint64_t total_file_size;
    uint8_t  reserved[4096 - 248];
};
```

## 4. Tensor Index Entry (128 bytes)
```cpp
struct YvrTensorEntry {
    char     name[64];
    uint32_t dtype;        // YvrDType
    uint32_t ndim;         // 1..4
    uint32_t shape[4];     // [out_dim, in_dim, ...]
    uint64_t offset;       // absolute byte offset in file (64-byte aligned)
    uint64_t nbytes;       // payload size in bytes
    uint8_t  reserved[24];
};
```

## 5. Embedded Tokenizer Section (`tokenizer_offset`)
Binary byte-level BPE payload:
- `uint32_t magic = 0x59544F4B` (`"YTOK"`)
- `uint32_t vocab_count` (128256)
- `uint32_t merge_count` (280147)
- `uint32_t special_count` (256)
- For each token `id` in `0..vocab_count-1`: `uint16_t byte_len` + `byte_len` raw UTF-8/byte-level bytes (with GPT-2 byte-to-unicode decoded directly into raw bytes for fast C++ encoding/decoding!).
- For each merge `m` in `0..merge_count-1`: `uint32_t left_id`, `uint32_t right_id`, `uint32_t merged_id` (rank = `m`).
- For each special token `s` in `0..special_count-1`: `uint32_t token_id`, `uint16_t str_len`, `str_len` UTF-8 bytes.

## 6. Tensor Naming Inside `.yvr`
- Core SmolLM3 backbone:
  - `embed_tokens.weight` (`Q8_0`, `[128256, 2048]`)
  - `norm.weight` (`F32`, `[2048]`)
  - For `i in 0..35`:
    - `L{i}.in_norm` (`F32`, `[2048]`)
    - `L{i}.post_norm` (`F32`, `[2048]`)
    - `L{i}.q_proj` (`Q4_0`, `[2048, 2048]`)
    - `L{i}.k_proj` (`Q4_0`, `[512, 2048]`)
    - `L{i}.v_proj` (`Q4_0`, `[512, 2048]`)
    - `L{i}.o_proj` (`Q4_0`, `[2048, 2048]`)
    - `L{i}.gate_proj` (`Q4_0`, `[11008, 2048]`)
    - `L{i}.up_proj` (`Q4_0`, `[11008, 2048]`)
    - `L{i}.down_proj` (`Q4_0`, `[2048, 11008]`)
- Looped Recurrent Latent Core (applied over layers `14..19`):
  - `loop.step_embed` (`F32`, `[2, 2048]`)
  - `loop.gate_alpha` (`F32`, `[2048]`)
  - `loop.bridge_norm` (`F32`, `[2048]`)
  - `loop.bridge_down` (`F32`, `[256, 2048]`)
  - `loop.bridge_up` (`F32`, `[2048, 256]`)
  - Formula when `T == 2`:
    - After layer 13: save `h_in = h`. Pass 0 runs layers `14..19` using KV slot 0 with `h += step_embed[0]`, yielding `h_0`.
    - Pass 1 takes `h_ref = h_0 + bridge_up(silu(bridge_down(rmsnorm(h_0, bridge_norm)))) + step_embed[1]`, runs layers `14..19` using per-step KV slot 1 yielding `h_1`, then fuses: `h_out = h_0 + tanh(gate_alpha) * (h_1 - h_0)`.
- Three Built-in Neural Metacognitive Engines (input dim `2064 = 2048 pooled prefill hidden + 16 telemetry/lexical features`):
  - `eng.router.w1` `[128, 2064]`, `eng.router.b1` `[128]`, `eng.router.w2` `[10, 128]`, `eng.router.b2` `[10]`
    - Outputs: `[0..3]` LoRA mix logits (`tools`, `code`, `multilingual`, `verify`), `[4..9]` DynamicML plugin activation logits.
  - `eng.loop.w1` `[64, 2064]`, `eng.loop.b1` `[64]`, `eng.loop.w2` `[1, 64]`, `eng.loop.b2` `[1]`
    - Output: sigmoid probability of engaging `T=2` deep loop pass.
  - `eng.telemetry.w1` `[64, 2064]`, `eng.telemetry.b1` `[64]`, `eng.telemetry.w2` `[4, 64]`, `eng.telemetry.b2` `[4]`
    - Outputs: `[delta_temp, delta_top_p, verify_boost, recall_depth]`.

## 7. `.ylora` Dynamic LoRA File Format
- Header (512 bytes):
  - `char magic[8] = "YVR1LOR\0"`
  - `uint32_t version = 1`
  - `char name[48]`
  - `char description[128]`
  - `uint32_t rank` (16)
  - `float alpha` (32.0f)
  - `uint32_t num_layers` (36)
  - `uint32_t tensor_count`
  - `uint64_t tensor_index_offset`
  - `uint64_t tensor_data_offset`
  - `uint8_t reserved[512 - 220]`
- Tensor entries use `YvrTensorEntry`:
  - `L{i}.{proj}.A` (`Q8_0`, `[rank, in_dim]`)
  - `L{i}.{proj}.B` (`Q8_0`, `[out_dim, rank]`)
  - where `proj` is one of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Multiple `.ylora` files run simultaneously in parallel with dynamic weights `w_k` controlled by `RouterEngine` + `LinUCBControllerBandit` + user `/lora` overrides.
