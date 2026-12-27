# YAVER External Rollout Plan

> **Gate before executing any external publish:** Do **not** modify external repositories or upload release bundles until (1) live Colab 3B training finishes with verified eval metrics, (2) `tools/verify_parity.py` passes on the exported `.yvr` + `.ylora` files, and (3) real TUI screenshots are captured from the live build.

All paths, line numbers, routes, CSS tokens, and repo conventions below were verified directly against `/home/yemre/Desktop/Penguinapps/yaver`, `/home/yemre/Desktop/not-asp/remote-sites-personal/yunusemrevurgun.com`, and `https://raw.githubusercontent.com/yunusemrejr/yunusemrejr/main/README.md`.

---

## 1. Hugging Face & ModelScope Model Release

**Target repositories** (per `README.md:12-13`, `docs/MODEL_CARD.md:32-33`):
- Hugging Face: `https://huggingface.co/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext`
- ModelScope: `https://www.modelscope.ai/models/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext`

> **Tooling status:** Both `tools/verify_parity.py` (`--self-test` verified) and `tools/release_yaver.py` (`--dry-run` default, `--self-test` verified) are checked in and ready.

### Pre-flight, parity check, dry-run, and publish

```bash
MODEL_ID="yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext"
BUNDLE_DIR="work/hf_bundle"
YVR_FILE="${BUNDLE_DIR}/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext.yvr"
LORAS_DIR="${BUNDLE_DIR}/loras"

# 1. Verify binary contract, tensor shapes/dtypes, finite weights, and feature parity
python3 tools/verify_parity.py --yvr "${YVR_FILE}" --loras-dir "${LORAS_DIR}"

# 2. Generate and verify SHA256SUMS.txt inside the bundle
(cd "${BUNDLE_DIR}" && sha256sum *.yvr loras/*.ylora > SHA256SUMS.txt && sha256sum -c SHA256SUMS.txt)

# 3. Verify LICENSE (MIT) + NOTICE (Apache-2.0 SmolLM3-3B attribution) + MODEL_CARD.md -> README.md
test -f "${BUNDLE_DIR}/README.md" && test -f "${BUNDLE_DIR}/LICENSE" && test -f "${BUNDLE_DIR}/NOTICE"

# 4. Dry-run Hugging Face staging/upload (inspect file list, sizes, and card metadata)
python3 tools/release_yaver.py --bundle "${BUNDLE_DIR}" --repo "${MODEL_ID}" --target hf --dry-run

# 5. Publish to Hugging Face (after dry-run review)
python3 tools/release_yaver.py --bundle "${BUNDLE_DIR}" --repo "${MODEL_ID}" --target hf

# 6. Mirror the exact verified bundle + SHA256SUMS.txt to ModelScope
uv run --no-project --with modelscope python -c "
from modelscope.hub.api import HubApi
api = HubApi()
api.login()  # uses MODELSCOPE_API_TOKEN env var
api.upload_folder(
    repo_id='${MODEL_ID}',
    folder_path='${BUNDLE_DIR}',
    commit_message='Release YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext',
)
"
```

---

## 2. GitHub Repo & Release (`yunusemrejr/yaver`)

- **Repository description:** `Offline-first pure C++20 local AI agent with a looped 3B AVX2/FMA runtime, DynamicML, DynamicLoRA, continuous Jarvis memory, bwrap sandbox, robotic English TTS, and TrueColor TUI.`
- **Topics:** `cpp20`, `local-llm`, `ai-agent`, `avx2`, `quantization`, `lora`, `sqlite-fts5`, `bubblewrap`, `tts`, `tui`, `linux`, `offline-first`
- **Release tag:** `v1.0.0` (first release accompanied by trained 3B weights)

### Release notes & attachment checklist

- [ ] Confirm `make test` passes (bounded `-j4` build) and `./yaver --check-self` succeeds.
- [ ] Attach `yaver-linux-x86_64.tar.gz` (binary, `assets/yaver.svg`, `LICENSE`, `NOTICE`, `README.md`, `SECURITY.md`, `install_launcher.sh`, `run.sh`).
- [ ] Attach `SHA256SUMS.txt` covering both the release tarball and links/hashes matching the HF & ModelScope `.yvr`/`.ylora` files.
- [ ] Paste real Colab 3B metrics (eval loss, tool-call JSON validity, delete-refusal rate, Ryzen 5 7530U tok/s & RSS) into the release body and `docs/MODEL_CARD.md` (zero placeholder numbers).
- [ ] Link both model mirrors (`Hugging Face` + `ModelScope`) and explicitly note Apache-2.0 upstream attribution (`HuggingFaceTB/SmolLM3-3B` in `NOTICE`).
- [ ] Attach real TUI screenshots (chat + mascot rail, permission diff modal, DeleteShield block card).
- [ ] Confirm `SECURITY.md` known gaps are either closed or listed in release caveats.

---

## 3. GitHub Profile Landing Page (`yunusemrejr/yunusemrejr/README.md`)

Matches the owner's concise first-person style observed in the live profile README (`https://github.com/yunusemrejr/yunusemrejr`):

### A. Inside `## Selected work`

Add alongside the existing five cards (create a matching `assets/alien.svg` card or reuse `assets/yaver.svg` resized to `418` width):

```html
  <a href="https://github.com/yunusemrejr/yaver"><img src="assets/yaver.svg" width="418" alt="YAVER — Offline-first C++20 local AI agent with a looped 3B model, continuous memory and robotic English voice."></a>
```

### B. Inside `## Other projects` → `**Local models**`

Replace the existing single line:

```markdown
**Local models** · [YAVER](https://github.com/yunusemrejr/yaver) runs a looped 3B model ([HF](https://huggingface.co/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext), [ModelScope](https://www.modelscope.ai/models/yunusemrejr/YAVER-Looped-3B-Q4-DynamicML-DynamicLoRA-ContinuousContext)) in pure C++20 with continuous memory and robotic English speech. [Franok](https://github.com/yunusemrejr/Franok) runs English and Turkish models in the browser and on Ubuntu. [GemmaClaim-270M](https://huggingface.co/yunusemrejr/GemmaClaim-270M) focuses on claims in text.
```

> Note: Keep `<!-- RECENT_UPDATED_START -->` and `<!-- RECENT_CREATED_START -->` blocks untouched; they are auto-generated.

---

## 4. `yunusemrevurgun.com` Showcase & Site-Wide Promotion

Local repo: `/home/yemre/Desktop/not-asp/remote-sites-personal/yunusemrevurgun.com/`
Remotes: `github` (`git@github.com:yunusemrejr/yunusemrevurgun-com.git`), `namecheap` (`namecheap-git:/home/eartctvi/repositories/yunusemrevurgun.com.git`).

### Design compliance (`dev/SKETCHBOOK.md`)

- **Greyscale UI:** Use `--sk-*` tokens only (`--sk-paper`, `--sk-sheet`, `--sk-graphite`, `--sk-pencil`, `--sk-lead`, `--sk-rule`, `--sk-smudge`). No hues on links, borders, badges, or focus rings.
- **Typography:** `--sk-hand` (**Shantell Sans**) for headings/UI labels/captions; `--sk-text` (**Atkinson Hyperlegible Next**) for body copy, specs, and tables. No monospace outside real code snippets.
- **One watercolour splash:** Put `data-splash` on the page `<h1>` so `assets/js/sketch.js` blooms exactly one `.sk-splash` dab using `--pigment`.
- **Mascot SVG untouched:** Copy `yaver/assets/yaver.svg` → `assets/images/yaver.svg` (or `assets/yaver.svg`). Per `dev/SKETCHBOOK.md:10-15`, `img` artwork keeps its native colors (`#FF2A9D` pink hair, `#39FF14` neon green body, `#FF7A00` orange eye) with **no** `filter`, `mix-blend-mode`, or greyscale override.

### Exact file edits (verified line references)

| File | Exact change |
|---|---|
| `views/yaver/index.php` *(new)* | Dedicated `/yaver` showcase page using `ui_render_head(..., ['yaver' => true, 'og_image' => ...])`, `ui_render_navbar('yaver')`, `ui_render_footer()`. Shows mascot `<img>`, live TUI screenshot(s), architecture summary (looped 3B `.yvr`, 6 DynamicML plugins, 4 Dynamic LoRA adapters, Jarvis SQLite/FTS5 memory, `DeleteShield`, `bwrap` sandbox, robotic English TTS), real verified metrics, and links to GitHub, HF, and ModelScope. |
| `assets/css/yaver.css` *(new)* | Page-scoped stylesheet using `--sk-*` tokens only (same pattern as `yunobot.css`/`gemmaclaim.css`, loaded conditionally in `views/includes/ui.php`). |
| `assets/css/variables.css:255-280` | Add `html[data-sheet="yaver"] { --pigment: #B0307E; }` (quinacridone magenta from Sketchbook's 11-pigment set, harmonizing with the mascot's pink hair while honoring `SKETCHBOOK.md`'s palette). |
| `assets/images/downloads/yaver.webp` *(new)* | Real in-app TUI screenshot cover for `/downloads` (matches existing `kiwibro.webp`, `pocketharness.webp`, `yunuspi.webp` convention). |
| `router/Router.php:31` | Add `'yaver' => 'views/yaver/index.php',` to `$routes` (next to `'jelloshop'`). |
| `router/Router.php:373` | Add `'yaver'` to `$selfLayoutPages`. |
| `index.php:38` | Add `yaver` to the `$yevStateless` regex alternation (so cookie-less GET/HEAD gets public caching + weak `ETag` 304 revalidation). |
| `views/includes/ui.php:20-26, 247, 414` | Add `'yaver'` to `ui_release_promos()` exclusion list (`:24`) if you want `/yaver` free of the music pop-up; add conditional `yaver.css` loader (`:247` block); add `'yaver'` to `$morePaths` (`:414`) so **More** highlights on `/yaver`. |
| `views/home.php:223-249` | Add a YAVER card in `"Projects you can run"` (`:223`) OR a compact feature block directly under it following the `rl_active()` / `rl_card()` pattern (`:247`). |
| `content/release-spotlight.json` + `views/includes/release_spot.php` | **Do not overwrite** `flicker-in-the-dark` before `promote_until: "2027-02-15"`. Follow commits `d331540` (card + slim top banner + daily pop-up) and `94cbcb6` (compact card below main content, slimmer banner) using either a separate `views/includes/yaver_spot.php` + `content/yaver-spotlight.json` or scheduling the spotlight swap after `2027-02-15`. |
| `includes/portfolio_seed.php:11-99` | Append `'yaver-20261227'` seed (`title`, `description`, `image_source`, `project_url` → `https://yunusemrevurgun.com/yaver`, `github_url` → `https://github.com/yunusemrejr/yaver`, `technologies`: `'C++20, AVX2/FMA, SQLite FTS5, Bubblewrap, Klatt DSP'`, `category`: `'AI/ML'`, `completion_date`, `featured`: `1`). Note: `Portfolio::applySeeds()` inserts once on first web request. |
| `includes/downloads_catalog.php:10-131` | Append `yaver` entry (`slug: 'yaver'`, `kind: 'Terminal app · local AI agent'`, `repo: 'yunusemrejr/yaver'`, `cover: 'yaver.webp'`, `language: 'C++20'`, `license: 'MIT'`, `platforms: ['Linux x86_64']`, `run: './run.sh'`, `release: ['tag' => 'v1.0.0', ...]`). `api/llms.php:87` and `models/Sitemap.php:177, 195` automatically pick up this catalog. |
| `api/llms.php:66-72` | Add a `YAVER` entry (`{$base}/yaver`) under `## Programs that run in your browser` or a new `## Local AI agents & models` section right beneath it. |
| `models/Sitemap.php:185, 377` | Add `'yaver'` to `$staticPages` (`:185`) and a `'yaver'` match arm in `pageImages()` (`:377`) referencing the mascot/OG image. |

### Build, deploy, and live verification checklist

```bash
cd /home/yemre/Desktop/not-asp/remote-sites-personal/yunusemrevurgun.com

# 1. Rebuild core CSS bundle (only if any file in CORE_FILES changed, e.g. variables.css)
node dev/scripts/build-core-css.mjs

# 2. Syntax-check every modified/added PHP file
for f in index.php router/Router.php views/includes/ui.php views/home.php \
         views/yaver/index.php includes/portfolio_seed.php \
         includes/downloads_catalog.php api/llms.php models/Sitemap.php; do
  php -l "$f"
done

# 3. Smoke-test locally with PHP built-in server (check /yaver, /downloads, /portfolio, /llms.txt, /sitemap-pages.xml)
# Verify HTTP 200, Sketchbook greyscale chrome, single .sk-splash dab, untouched mascot SVG colors, mobile layout, night mode.

# 4. Commit and push to both remotes (GitHub backup + Namecheap live)
git push github main
git push namecheap main

# 5. Live post-deploy checks
for url in \
  https://yunusemrevurgun.com/yaver \
  https://yunusemrevurgun.com/downloads \
  https://yunusemrevurgun.com/portfolio \
  https://yunusemrevurgun.com/llms.txt \
  https://yunusemrevurgun.com/sitemap-pages.xml; do
  echo -n "$url -> "
  curl -sS -o /dev/null -w "%{http_code}\n" "$url"
done
```
