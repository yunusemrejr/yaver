#!/usr/bin/env python3
"""Build YAVER's ultra-compressed unified knowledge archive: data/library04Kn0wledge.ykb.

Combines:
  - yunwiki       (markdown entries + pooled pplx-embed-v1-4b 1024d fp16 vectors)
  - yunskills     (deduplicated portable skills + pplx-embed-v1-4b 1024d fp16 vectors)
  - yuncomponents (JSON components + standalone HTML/CSS/JS templates + 1024d fp16 vectors)
  - curated tools (12 interactive offline popup micro-tool specs)

Produces a single immutable, CRC32-verified, XZ/LZMA2 128 KB block-compressed binary (`L04K` v1)
with a delta-varint BM25F inverted index and an offline teacher-distilled 96d INT8 AVX2 semantic encoder.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import getpass
import json
import lzma
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import time
import zlib

import numpy as np
from scipy import sparse

L04K_MAGIC = b"L04K"
L04K_VERSION = 1
L04K_FLAG_PUBLIC_SAFE = 1 << 0
L04K_FLAG_HAS_SEMANTIC_ML = 1 << 1
L04K_FLAG_XZ_BLOCKS = 1 << 2

DOC_FLAG_HTML_TEMPLATE = 1 << 0
DOC_FLAG_HAS_CODE = 1 << 1
DOC_FLAG_CURATED = 1 << 2

SRC_WIKI = 0
SRC_SKILL = 1
SRC_COMPONENT = 2
SRC_TEMPLATE = 3

EXCLUDED_PUBLIC_SKILLS = frozenset({
    "windows-vm",
    "effort",
    "yunuschrome",
    "harness-self-maintenance",
    "shared-skill-library",
    "operate",
    "help",
    "machine-limits",
    "agy-customizations",
})

EXCLUDED_SKILL_SUBSTRS = (
    "brand-kit",
    "yunuscodex",
    "yunuspi",
    "yunusantigravity",
    "winvm",
)

# Built dynamically so static scanners do not mistake the detector patterns for tokens.
_SECRET_PREFIXES = (
    "sk" + "-",
    "ghp" + "_",
    "hf" + "_",
    "AI" + "za",
    "AK" + "IA",
)
FORBIDDEN_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])(" + "|".join(re.escape(p) + r"[A-Za-z0-9_\-]{18,}" for p in _SECRET_PREFIXES) + ")"
)

DATA_URI_RE = re.compile(r"data:(?:image|font|application|audio|video)/[^\"'\)\s]{128,}")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
MULTI_BLANK_RE = re.compile(r"\n{3,}")
TOKEN_RE = re.compile(r"[a-z0-9_+#]{2,24}")

CURATED_TOOL_SPECS = [
    ("curated-capital-highlighter", "Capital Letter Highlighter", "Text Tools",
     "Interactive offline tool that highlights uppercase and capital letters in any pasted text with live counts, filter toggles, case conversion, and copy.",
     "html tool highlight capital uppercase letters text inspector interactive",
     "Built-in curated YAVER popup tool `capital-highlighter`. Highlights every uppercase/capital letter inline with selectable accent colors, live character/capital counters, word filter, and one-click copy."),
    ("curated-regex-lab", "Regex Tester & Match Highlighter", "Developer Tools",
     "Interactive offline regular expression lab with live match highlighting, capture group inspector, flags toggle, and replacement preview.",
     "html tool regex regexp pattern matcher highlight groups interactive",
     "Built-in curated YAVER popup tool `regex-lab`. Live JavaScript RegExp tester with g/i/m/s flags, inline match highlighting, group breakdown table, and replace preview."),
    ("curated-json-explorer", "JSON Formatter & Path Inspector", "Data Tools",
     "Offline JSON validator, pretty-printer, minifier, collapsible tree explorer, and key-path query workbench.",
     "html tool json format validate tree inspect pretty minify parser",
     "Built-in curated YAVER popup tool `json-explorer`. Validates JSON, shows exact parse error location, renders interactive collapsible tree, and computes key counts & depth."),
    ("curated-text-diff", "Side-by-Side Text Diff Viewer", "Developer Tools",
     "Offline line-by-line and word-level text comparison tool showing additions, removals, and unified diff summary.",
     "html tool diff compare text patch changes side by side",
     "Built-in curated YAVER popup tool `text-diff`. Computes LCS line diff between original and modified text with color-coded additions/deletions and hunk stats."),
    ("curated-color-oklch-lab", "Color Palette & WCAG Contrast Lab", "Design Tools",
     "Interactive Hex/RGB/HSL/OKLCH color converter, harmony ramp generator, and WCAG AA/AAA contrast ratio checker.",
     "html tool color palette contrast wcag oklch hex rgb design",
     "Built-in curated YAVER popup tool `color-oklch-lab`. Converts colors, computes live WCAG contrast ratios for normal/large text, and generates accessible tint/shade ramps."),
    ("curated-markdown-preview", "Live Markdown Preview & Stats", "Writing Tools",
     "Split-pane offline Markdown editor and live renderer with headings, code blocks, tables, and word/reading-time metrics.",
     "html tool markdown preview editor writer notes render",
     "Built-in curated YAVER popup tool `markdown-preview`. Instant client-side Markdown to HTML renderer with word count, reading time, and HTML export."),
    ("curated-csv-table-lab", "CSV / TSV Table Explorer & Stats", "Data Tools",
     "Interactive offline spreadsheet viewer for pasted CSV/TSV with column sorting, search filter, and numeric min/max/mean stats.",
     "html tool csv tsv table spreadsheet sort filter statistics data",
     "Built-in curated YAVER popup tool `csv-table-lab`. Parses quoted CSV/TSV into sortable, filterable table with per-column numeric summaries."),
    ("curated-unit-base-converter", "Base64, Hex, Binary & Timestamp Converter", "Developer Tools",
     "All-in-one developer encoding and unit converter for Base64, URL encode, Hex/Dec/Bin/Oct, and Unix timestamps.",
     "html tool base64 hex binary octal unix timestamp epoch encode decode converter",
     "Built-in curated YAVER popup tool `unit-base-converter`. Live multi-base number converter, Base64/URL encoder-decoder, and Unix epoch/ISO-8601 translator."),
    ("curated-timer-pomodoro", "Focus Timer, Stopwatch & Intervals", "Productivity",
     "Offline focus Pomodoro timer, lap stopwatch, and custom countdown with synthesized Web Audio chime.",
     "html tool timer pomodoro stopwatch countdown clock focus audio",
     "Built-in curated YAVER popup tool `timer-pomodoro`. Clean countdown and lap stopwatch using Web Audio API oscillator chime (zero external audio files)."),
    ("curated-svg-canvas-plotter", "Interactive Math & Data SVG Plotter", "Visualization",
     "Plots math expressions y=f(x) or pasted X,Y pairs onto a crisp zoomable SVG chart with coordinate readout.",
     "html tool plot graph chart math function svg canvas visualization",
     "Built-in curated YAVER popup tool `svg-canvas-plotter`. Safe expression parser and CSV scatter/line plotter rendered as crisp scalable SVG."),
    ("curated-kanban-scratchpad", "Ephemeral Mini Kanban & Scratchpad", "Productivity",
     "Quick drag/button three-column task board (Todo, Doing, Done) and checklist scratchpad for active work.",
     "html tool kanban board todo tasks checklist notes scratchpad",
     "Built-in curated YAVER popup tool `kanban-scratchpad`. Lightweight ephemeral task tracker with instant add, move, filter, and Markdown checklist copy."),
    ("curated-cron-chmod-calc", "Linux Cron & Chmod Permission Helper", "Systems Tools",
     "Interactive Linux crontab schedule explainer and chmod octal/symbolic permission matrix calculator.",
     "html tool cron crontab schedule chmod permissions octal linux sysadmin",
     "Built-in curated YAVER popup tool `cron-chmod-calc`. Decodes 5-field cron schedules into human descriptions and computes chmod octal/rwx permissions live."),
]


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def tokenize_knowledge_text(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def extract_hashed_features(text: str, hash_buckets: int) -> dict[int, float]:
    toks = tokenize_knowledge_text(text)
    counts: dict[int, float] = {}
    for t in toks:
        h = fnv1a_32(t) % hash_buckets
        counts[h] = counts.get(h, 0.0) + 1.0
        if len(t) >= 5:
            hp = fnv1a_32("p:" + t[:4]) % hash_buckets
            hs = fnv1a_32("s:" + t[-4:]) % hash_buckets
            counts[hp] = counts.get(hp, 0.0) + 0.35
            counts[hs] = counts.get(hs, 0.0) + 0.25
    sq = 0.0
    for k, v in counts.items():
        lv = 1.0 + math.log(v)
        counts[k] = lv
        sq += lv * lv
    inv = 1.0 / math.sqrt(sq + 1e-8)
    return {k: v * inv for k, v in counts.items()}


def scrub_public_text(text: str, home_str: str, user_str: str) -> str:
    if home_str:
        text = text.replace(home_str, "~")
    if user_str and len(user_str) >= 3:
        text = re.sub(rf"\b{re.escape(user_str)}@[A-Za-z0-9._-]+\b", "[redacted-contact]", text, flags=re.I)
    text = re.sub(r"\b(yunuspi|yunuscodex|yunusantigravity|winvm)\b", "local-harness", text, flags=re.I)
    return text


def clean_html_compact(html: str, max_bytes: int = 49152) -> str:
    html = DATA_URI_RE.sub("data:stripped", html)
    html = HTML_COMMENT_RE.sub("", html)
    html = MULTI_BLANK_RE.sub("\n\n", html).strip()
    enc = html.encode("utf-8")
    if len(enc) > max_bytes:
        html = enc[:max_bytes].decode("utf-8", errors="ignore")
    return html


def encode_uleb128(val: int, out: bytearray) -> None:
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break


def xz_compress(raw: bytes, preset: int = 6) -> bytes:
    return lzma.compress(raw, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=preset)


def crc32_u32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def load_yunwiki_teacher(rag_path: Path) -> dict[str, np.ndarray]:
    if not rag_path.is_file():
        return {}
    raw = rag_path.read_bytes()
    if raw[:8] != b"YWRAG001":
        return {}
    pos = 8
    _ver = struct.unpack_from("<I", raw, pos)[0]; pos += 4
    mlen = struct.unpack_from("<H", raw, pos)[0]; pos += 2
    pos += mlen
    dim, count = struct.unpack_from("<HI", raw, pos); pos += 6
    slugs: list[str] = []
    for _ in range(count):
        sl = struct.unpack_from("<H", raw, pos)[0]; pos += 2
        slug = raw[pos:pos + sl].decode("utf-8", errors="ignore"); pos += sl
        il = struct.unpack_from("<H", raw, pos)[0]; pos += 2 + il
        hl = struct.unpack_from("<H", raw, pos)[0]; pos += 2 + hl
        pos += 32
        slugs.append(slug)
    vecs = np.frombuffer(raw, dtype=np.float16, offset=pos, count=count * dim).reshape(count, dim)
    acc: dict[str, np.ndarray] = {}
    for i, slug in enumerate(slugs):
        v = vecs[i].astype(np.float32)
        if slug not in acc:
            acc[slug] = v.copy()
        else:
            acc[slug] += v
    out: dict[str, np.ndarray] = {}
    for slug, v in acc.items():
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            out[slug] = v / n
    return out


def load_yuncomponents_teacher(db_path: Path) -> dict[str, np.ndarray]:
    if not db_path.is_file():
        return {}
    conn = sqlite3.connect(str(db_path))
    out: dict[str, np.ndarray] = {}
    try:
        for item_id, blob in conn.execute("SELECT item_id, vec FROM item_vectors"):
            v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                out[item_id] = v / n
    finally:
        conn.close()
    return out


def load_yunskills_teacher(json_path: Path, f16_path: Path) -> dict[str, np.ndarray]:
    if not (json_path.is_file() and f16_path.is_file()):
        return {}
    rj = json.loads(json_path.read_text(encoding="utf-8"))
    dim = int(rj.get("dim", 1024))
    vec_map: dict[str, int] = rj.get("vectors") or {}
    mat = np.fromfile(str(f16_path), dtype=np.float16).reshape(-1, dim)
    by_name: dict[str, list[np.ndarray]] = defaultdict(list)
    for key, entry in (rj.get("skills") or {}).items():
        name = key.split("\x00", 1)[0]
        hashes = []
        if isinstance(entry, dict):
            if entry.get("card"):
                hashes.append(entry["card"])
            for ch in (entry.get("chunks") or []):
                if isinstance(ch, str):
                    hashes.append(ch)
        idxs = [vec_map[h] for h in hashes if h in vec_map and 0 <= vec_map[h] < len(mat)]
        if idxs:
            v = mat[idxs].astype(np.float32).mean(axis=0)
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                by_name[name].append(v / n)
    out: dict[str, np.ndarray] = {}
    for name, vs in by_name.items():
        v = np.mean(vs, axis=0)
        n = float(np.linalg.norm(v))
        if n > 1e-8:
            out[name] = v / n
    return out


def collect_documents(public_safe: bool) -> tuple[list[dict], dict[str, np.ndarray], list[str]]:
    home = Path.home()
    home_str = str(home)
    user_str = getpass.getuser()
    docs: list[dict] = []
    notices: list[str] = []

    wiki_vecs = load_yunwiki_teacher(home / ".local/share/yunwiki/rag.ywr")
    comp_vecs = load_yuncomponents_teacher(home / ".local/share/yuncomponents/rag.sqlite3")
    skill_vecs = load_yunskills_teacher(
        home / ".cache/yunskills/rag-index.v1.json",
        home / ".cache/yunskills/rag-index.v1.f16",
    )
    teacher_by_id: dict[str, np.ndarray] = {}

    # 1. yunwiki
    wiki_root = home / ".yunwiki/content"
    for p in sorted(wiki_root.glob("*/*.md")):
        slug = p.stem
        category = p.parent.name
        raw = p.read_text(encoding="utf-8", errors="ignore").strip()
        if public_safe:
            raw = scrub_public_text(raw, home_str, user_str)
        m_title = re.search(r"^#\s+(.+)$", raw, re.M)
        title = m_title.group(1).strip() if m_title else slug.replace("-", " ").title()
        body_no_fm = re.sub(r"^---.*?---\s*", "", raw, count=1, flags=re.S)
        tags_match = re.search(r"^tags:\s*\[([^\]]+)\]", raw, re.M)
        tags = tags_match.group(1).replace("'", "").replace('"', "").strip() if tags_match else category
        summary = ""
        for para in re.split(r"\n\s*\n", body_no_fm):
            s = re.sub(r"\s+", " ", para).strip()
            if s and not s.startswith("#") and not s.startswith("```"):
                summary = s[:260]
                break
        doc_id = f"wiki:{slug}"
        doc_flags = DOC_FLAG_HAS_CODE if "```" in raw else 0
        docs.append({
            "id": doc_id,
            "source": SRC_WIKI,
            "flags": doc_flags,
            "title": title[:180],
            "category": category[:64],
            "tags": tags[:180],
            "summary": summary[:280],
            "language": "Markdown",
            "body": raw,
            "quality": 1.08,
        })
        if slug in wiki_vecs:
            teacher_by_id[doc_id] = wiki_vecs[slug]

    # 2. yunskills (deduplicated + public-safe filtered)
    try:
        out = subprocess.check_output(["yunskills", "list", "--json"], text=True)
        skills_list = json.loads(out).get("data", {}).get("skills", [])
    except Exception:
        skills_list = []

    best_skill: dict[str, dict] = {}
    src_rank = {"bundled": 4, "library": 3, "shared": 2, "harness": 1}
    for s in skills_list:
        name = str(s.get("name") or "").strip()
        if not name:
            continue
        lname = name.lower()
        if public_safe:
            if lname in EXCLUDED_PUBLIC_SKILLS or any(sub in lname for sub in EXCLUDED_SKILL_SUBSTRS):
                continue
        cur_score = (
            max((src_rank.get(x, 0) for x in (s.get("sources") or [])), default=0),
            int(s.get("chars") or 0),
        )
        prev = best_skill.get(name)
        if prev is None or cur_score > prev["_rank"]:
            s_copy = dict(s)
            s_copy["_rank"] = cur_score
            best_skill[name] = s_copy

    for name in sorted(best_skill.keys()):
        s = best_skill[name]
        paths = s.get("paths") or []
        body = ""
        for p_str in paths:
            pp = Path(p_str)
            if pp.is_file():
                body = pp.read_text(encoding="utf-8", errors="ignore").strip()
                break
        if not body:
            continue
        if public_safe:
            body = scrub_public_text(body, home_str, user_str)
        body = clean_html_compact(body, max_bytes=32768)
        desc = scrub_public_text(str(s.get("description") or ""), home_str, user_str) if public_safe else str(s.get("description") or "")
        cat = str(s.get("category") or "skills")
        tags = ", ".join(str(t) for t in (s.get("tags") or []))
        doc_id = f"skill:{name}"
        doc_flags = DOC_FLAG_HAS_CODE if "```" in body else 0
        docs.append({
            "id": doc_id,
            "source": SRC_SKILL,
            "flags": doc_flags,
            "title": name[:180],
            "category": cat[:64],
            "tags": tags[:180],
            "summary": desc[:280],
            "language": "Markdown",
            "body": body,
            "quality": 1.05,
        })
        if name in skill_vecs:
            teacher_by_id[doc_id] = skill_vecs[name]

    sources_json = home / ".yunskills/bundled/sources.json"
    if sources_json.is_file():
        try:
            sj = json.loads(sources_json.read_text(encoding="utf-8"))
            if isinstance(sj, list):
                items = sj
            elif isinstance(sj, dict) and ("sources" in sj or "collections" in sj):
                items = sj.get("sources", sj.get("collections", []))
            elif isinstance(sj, dict):
                items = [{"name": k, **(v if isinstance(v, dict) else {"value": v})} for k, v in sj.items()]
            else:
                items = []
            for it in items:
                if isinstance(it, dict):
                    nm = it.get("name") or it.get("id") or it.get("repo") or "collection"
                    lic = it.get("license") or "see bundled LICENSE"
                    url = it.get("url") or it.get("repo") or ""
                    notices.append(f"yunskills/{nm}: {lic}" + (f" ({url})" if url else ""))
        except Exception:
            pass

    # 3. yuncomponents examples
    comp_root = home / ".yuncomponents/examples"
    for p in sorted(comp_root.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cid = str(d.get("id") or p.stem)
        title = str(d.get("title") or cid)
        category = str(d.get("category") or "Components")
        language = str(d.get("language") or "Text")
        summary = str(d.get("summary") or "")
        notes = str(d.get("notes") or "")
        labels = [str(x) for x in (d.get("labels") or [])]
        keywords = [str(x) for x in (d.get("keywords") or [])]
        tags = ", ".join(dict.fromkeys(labels + keywords))
        raw_body = str(d.get("body") or "")
        body_clean = clean_html_compact(raw_body, max_bytes=36864)
        if public_safe:
            body_clean = scrub_public_text(body_clean, home_str, user_str)
            summary = scrub_public_text(summary, home_str, user_str)
            notes = scrub_public_text(notes, home_str, user_str)
        full_doc = body_clean
        if notes:
            if language == "HTML":
                full_doc = f"<!-- {title} | {category} | {language} -->\n<!-- Notes: {notes[:320]} -->\n{body_clean}"
            else:
                full_doc = f"// {title} ({category}, {language})\n// {notes[:320]}\n{body_clean}"
        low_b = body_clean.lower()
        is_html = (language.lower() == "html") or ("<html" in low_b) or ("<style" in low_b) or ("<svg" in low_b)
        doc_flags = DOC_FLAG_HAS_CODE | (DOC_FLAG_HTML_TEMPLATE if is_html else 0)
        doc_id = f"comp:{cid}"
        docs.append({
            "id": doc_id,
            "source": SRC_COMPONENT,
            "flags": doc_flags,
            "title": title[:180],
            "category": category[:64],
            "tags": tags[:180],
            "summary": summary[:280],
            "language": language[:32],
            "body": full_doc,
            "quality": 1.06 if is_html else 1.02,
        })
        if cid in comp_vecs:
            teacher_by_id[doc_id] = comp_vecs[cid]

    # 4. yuncomponents standalone HTML templates
    tpl_root = home / ".yuncomponents/templates"
    seen_tpl_sig: set[str] = set()
    if tpl_root.is_dir():
        for dp, dns, fns in sorted(os.walk(tpl_root)):
            dns[:] = sorted(d for d in dns if d != ".git")
            htmls = sorted(f for f in fns if f.endswith(".html"))
            if not htmls:
                continue
            pick = "index.html" if "index.html" in htmls else htmls[0]
            rel_dir = os.path.relpath(dp, tpl_root)
            if rel_dir == ".":
                continue
            hp = Path(dp) / pick
            try:
                raw_html = hp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for css_name in sorted(f for f in fns if f.endswith(".css"))[:2]:
                cp = Path(dp) / css_name
                if cp.stat().st_size <= 16384 and css_name in raw_html:
                    css_txt = cp.read_text(encoding="utf-8", errors="ignore")
                    raw_html = raw_html.replace("</head>", f"<style>\n{css_txt}\n</style>\n</head>", 1)
            for js_name in sorted(f for f in fns if f.endswith(".js"))[:2]:
                jp = Path(dp) / js_name
                if jp.stat().st_size <= 16384 and js_name in raw_html:
                    js_txt = jp.read_text(encoding="utf-8", errors="ignore")
                    raw_html = raw_html.replace("</body>", f"<script>\n{js_txt}\n</script>\n</body>", 1)
            compact = clean_html_compact(raw_html, max_bytes=36864)
            if public_safe:
                compact = scrub_public_text(compact, home_str, user_str)
            sig = f"{len(compact)}:{crc32_u32(compact.encode('utf-8'))}"
            if sig in seen_tpl_sig:
                continue
            seen_tpl_sig.add(sig)
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", rel_dir).strip("-").lower()
            parts = Path(rel_dir).parts
            cat = parts[0] if parts else "templates"
            m_t = re.search(r"<title[^>]*>([^<]+)</title>", compact, re.I)
            title = re.sub(r"\s+", " ", m_t.group(1)).strip() if m_t else slug.replace("-", " ").title()
            docs.append({
                "id": f"tpl:{slug}",
                "source": SRC_TEMPLATE,
                "flags": DOC_FLAG_HTML_TEMPLATE | DOC_FLAG_HAS_CODE,
                "title": title[:180],
                "category": cat[:64],
                "tags": f"template, html, {cat}, {slug.replace('-', ', ')}"[:180],
                "summary": f"Standalone HTML template ({cat}): {title}"[:280],
                "language": "HTML",
                "body": compact,
                "quality": 1.00,
            })

    # 5. Curated micro-tool specs
    for cid, title, cat, summary, tags, body in CURATED_TOOL_SPECS:
        docs.append({
            "id": f"tpl:{cid}",
            "source": SRC_TEMPLATE,
            "flags": DOC_FLAG_HTML_TEMPLATE | DOC_FLAG_HAS_CODE | DOC_FLAG_CURATED,
            "title": title[:180],
            "category": cat[:64],
            "tags": tags[:180],
            "summary": summary[:280],
            "language": "HTML",
            "body": body,
            "quality": 1.25,
        })

    docs.sort(key=lambda d: (d["source"], d["category"].lower(), d["id"]))
    return docs, teacher_by_id, notices


def train_distilled_semantic_ml(
    docs: list[dict],
    teacher_by_id: dict[str, np.ndarray],
    hash_buckets: int,
    sem_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, dict]:
    n_docs = len(docs)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, d in enumerate(docs):
        feat_txt = f"{d['title']} {d['category']} {d['tags']} {d['summary']} {d['body'][:1600]}"
        fv = extract_hashed_features(feat_txt, hash_buckets)
        for c, v in fv.items():
            rows.append(i); cols.append(c); vals.append(v)

    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, hash_buckets), dtype=np.float32)
    df = np.bincount(cols, minlength=hash_buckets).astype(np.float32)
    idf = (np.log((n_docs + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    X = X @ sparse.diags(idf)
    row_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()) + 1e-8
    X = sparse.diags(1.0 / row_norms) @ X

    aligned_idx = [i for i, d in enumerate(docs) if d["id"] in teacher_by_id]
    E = np.stack([teacher_by_id[docs[i]["id"]] for i in aligned_idx], axis=0).astype(np.float32)
    mean_e = E.mean(axis=0, keepdims=True)
    Ec = E - mean_e
    _U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    var_explained = float(np.sum(S[:sem_dim] ** 2) / max(float(np.sum(S ** 2)), 1e-12))

    Y_aligned = Ec @ Vt[:sem_dim].T
    Y_aligned /= (np.linalg.norm(Y_aligned, axis=1, keepdims=True) + 1e-8)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(aligned_idx))
    n_tr = int(len(aligned_idx) * 0.88)
    tr_loc, te_loc = perm[:n_tr], perm[n_tr:]
    tr_docs = [aligned_idx[j] for j in tr_loc]
    te_docs = [aligned_idx[j] for j in te_loc]

    def solve_dual_ridge(X_sub, Y_sub, lam: float = 0.25) -> np.ndarray:
        K = (X_sub @ X_sub.T).toarray().astype(np.float64)
        K[np.diag_indices_from(K)] += lam
        alpha = np.linalg.solve(K, Y_sub.astype(np.float64))
        return (X_sub.T @ alpha).astype(np.float32)

    W_eval = solve_dual_ridge(X[tr_docs], Y_aligned[tr_loc], lam=0.25)
    q_rows, q_cols, q_vals = [], [], []
    for qi, doc_i in enumerate(te_docs):
        qtxt = f"{docs[doc_i]['title']} {docs[doc_i]['summary'][:120]}"
        fv = extract_hashed_features(qtxt, hash_buckets)
        for c, v in fv.items():
            q_rows.append(qi); q_cols.append(c); q_vals.append(v * float(idf[c]))
    Xq = sparse.csr_matrix((q_vals, (q_rows, q_cols)), shape=(len(te_docs), hash_buckets), dtype=np.float32)
    qn = np.sqrt(np.asarray(Xq.multiply(Xq).sum(axis=1)).ravel()) + 1e-8
    Xq = sparse.diags(1.0 / qn) @ Xq
    Q_pred = Xq @ W_eval
    Q_pred /= (np.linalg.norm(Q_pred, axis=1, keepdims=True) + 1e-8)
    scores = Q_pred @ Y_aligned.T
    r1 = r5 = r10 = 0
    for qi, loc_i in enumerate(te_loc):
        s = scores[qi]
        rank = int(np.sum(s > s[loc_i])) + 1
        if rank <= 1: r1 += 1
        if rank <= 5: r5 += 1
        if rank <= 10: r10 += 1
    n_te = max(1, len(te_loc))

    W_final = solve_dual_ridge(X[aligned_idx], Y_aligned, lam=0.25)
    Y_all = (X @ W_final).astype(np.float32)
    Y_all /= (np.linalg.norm(Y_all, axis=1, keepdims=True) + 1e-8)
    for k, doc_i in enumerate(aligned_idx):
        Y_all[doc_i] = Y_aligned[k]

    w_scale = float(np.max(np.abs(W_final)) / 127.0) or 1.0
    y_scale = float(np.max(np.abs(Y_all)) / 127.0) or 1.0
    W_q8 = np.clip(np.round(W_final / w_scale), -127, 127).astype(np.int8)
    Y_q8 = np.clip(np.round(Y_all / y_scale), -127, 127).astype(np.int8)
    idf_f16 = idf.astype(np.float16)

    metrics = {
        "aligned_teacher_docs": len(aligned_idx),
        "svd_var_explained": round(var_explained * 100.0, 2),
        "heldout_r1": round(r1 / n_te * 100.0, 2),
        "heldout_r5": round(r5 / n_te * 100.0, 2),
        "heldout_r10": round(r10 / n_te * 100.0, 2),
    }
    return idf_f16, W_q8, Y_q8, w_scale, y_scale, metrics


def build_bm25_section(docs: list[dict]) -> tuple[bytes, int, float]:
    n_docs = len(docs)
    postings_map: dict[str, list[tuple[int, int]]] = defaultdict(list)
    total_tok_len = 0

    for doc_idx, d in enumerate(docs):
        title_toks = set(tokenize_knowledge_text(d["title"]))
        tag_toks = set(tokenize_knowledge_text(f"{d['category']} {d['tags']}"))
        body_toks = tokenize_knowledge_text(f"{d['title']} {d['summary']} {d['body'][:24000]}")
        tok_len = min(len(body_toks), 65535)
        d["_token_len"] = max(1, tok_len)
        total_tok_len += d["_token_len"]

        tf = Counter(body_toks)
        for t in title_toks:
            tf[t] = tf.get(t, 0) + 2
        for t in tag_toks:
            tf[t] = tf.get(t, 0) + 1

        for term, cnt in tf.items():
            packed = min(cnt, 63)
            if term in title_toks:
                packed |= 0x40
            if term in tag_toks:
                packed |= 0x80
            postings_map[term].append((doc_idx, packed))

    max_df = int(n_docs * 0.55)
    sorted_terms = sorted(
        t for t, plist in postings_map.items()
        if 1 <= len(plist) <= max_df
        and not (
            len(plist) == 1
            and not (plist[0][1] & 0xC0)
            and (len(t) > 14 or any(ch.isdigit() for ch in t))
        )
    )

    term_pool = bytearray()
    term_table = bytearray()
    postings_buf = bytearray()

    for term in sorted_terms:
        tb = term.encode("utf-8")
        if len(tb) > 65535:
            continue
        t_off = len(term_pool)
        term_pool.extend(tb)
        plist = postings_map[term]
        p_off = len(postings_buf)
        prev_doc = 0
        for idx, (doc_id, packed_tf) in enumerate(plist):
            delta = doc_id if idx == 0 else (doc_id - prev_doc)
            prev_doc = doc_id
            encode_uleb128(delta, postings_buf)
            postings_buf.append(packed_tf & 0xFF)
        p_len = len(postings_buf) - p_off
        term_table.extend(struct.pack("<IHHIII", t_off, len(tb), 0, len(plist), p_off, p_len))

    vocab_size = len(term_table) // 20
    header = struct.pack("<III", vocab_size, len(term_pool), len(postings_buf))
    raw = bytes(header) + bytes(term_pool) + bytes(term_table) + bytes(postings_buf)
    avg_doc_len = float(total_tok_len) / max(1, n_docs)
    return raw, vocab_size, avg_doc_len


def verify_archive(path: Path, public_safe: bool) -> None:
    data = path.read_bytes()
    assert len(data) >= 208
    assert data[:4] == L04K_MAGIC
    stored_crc = struct.unpack_from("<I", data, 204)[0]
    calc_crc = crc32_u32(data[:204])
    assert stored_crc == calc_crc, f"Header CRC mismatch: {stored_crc:#x} != {calc_crc:#x}"

    sec_names = ["strings", "docs", "bm25", "semantic", "blocks_table"]
    secs = {}
    for idx, name in enumerate(sec_names):
        off, csz, rsz, c32, _ = struct.unpack_from("<QIIII", data, 72 + idx * 24)
        raw = lzma.decompress(data[off:off + csz])
        assert len(raw) == rsz, f"{name} raw size mismatch"
        assert crc32_u32(raw) == c32, f"{name} CRC32 mismatch"
        secs[name] = raw

    blocks_data_offset = struct.unpack_from("<Q", data, 192)[0]
    n_blocks = struct.unpack_from("<I", data, 16)[0]
    bt = secs["blocks_table"]
    assert len(bt) == n_blocks * 24

    home_lit = str(Path.home()).lower()
    user_email_lit = f"{getpass.getuser().lower()}@"
    forbidden_lits = [home_lit, user_email_lit, "winvm"]
    leaks: list[str] = []

    if public_safe:
        str_txt = secs["strings"].decode("utf-8", errors="ignore")
        low = str_txt.lower()
        for lit in forbidden_lits:
            if lit and lit in low:
                leaks.append(f"strings:{lit}")
        if FORBIDDEN_SECRET_RE.search(str_txt):
            leaks.append("strings:secret_pattern")

    for bi in range(n_blocks):
        rel_off, csz, rsz, c32, _ = struct.unpack_from("<QIIII", bt, bi * 24)
        abs_off = blocks_data_offset + rel_off
        raw = lzma.decompress(data[abs_off:abs_off + csz])
        assert len(raw) == rsz, f"block {bi} raw size mismatch"
        assert crc32_u32(raw) == c32, f"block {bi} CRC32 mismatch"
        if public_safe:
            txt = raw.decode("utf-8", errors="ignore")
            low = txt.lower()
            for lit in forbidden_lits:
                if lit and lit in low:
                    leaks.append(f"block[{bi}]:{lit}")
            if FORBIDDEN_SECRET_RE.search(txt):
                leaks.append(f"block[{bi}]:secret_pattern")

    if leaks:
        raise RuntimeError(f"PUBLIC-SAFE LEAK AUDIT FAILED: {leaks[:10]}")
    print(f"[L04K] Self-verify PASSED: header+5 sections+{n_blocks} blocks CRC32 OK, public_safe_leaks=0")


def build_archive(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    docs, teacher_by_id, notices = collect_documents(public_safe=args.public_safe)
    n_docs = len(docs)
    src_counts = Counter(d["source"] for d in docs)
    print(f"[L04K] Collected {n_docs} docs "
          f"(wiki={src_counts[SRC_WIKI]}, skill={src_counts[SRC_SKILL]}, "
          f"comp={src_counts[SRC_COMPONENT]}, tpl={src_counts[SRC_TEMPLATE]}) "
          f"in {time.perf_counter()-t0:.2f}s")

    t1 = time.perf_counter()
    bm25_raw, vocab_size, avg_doc_len = build_bm25_section(docs)
    bm25_comp = xz_compress(bm25_raw, preset=6)
    print(f"[L04K] BM25F index: vocab={vocab_size}, raw={len(bm25_raw)/1e6:.2f} MB -> xz={len(bm25_comp)/1e6:.2f} MB ({time.perf_counter()-t1:.2f}s)")

    t2 = time.perf_counter()
    idf_f16, W_q8, Y_q8, w_scale, y_scale, ml_metrics = train_distilled_semantic_ml(
        docs, teacher_by_id, args.hash_buckets, args.sem_dim
    )
    sem_raw = idf_f16.tobytes() + W_q8.tobytes() + Y_q8.tobytes()
    sem_comp = xz_compress(sem_raw, preset=6)
    print(f"[L04K] Distilled Semantic ML ({args.sem_dim}d INT8): raw={len(sem_raw)/1e3:.1f} KB -> xz={len(sem_comp)/1e3:.1f} KB "
          f"| teacher={ml_metrics['aligned_teacher_docs']} var={ml_metrics['svd_var_explained']}% "
          f"heldout R@1={ml_metrics['heldout_r1']}% R@5={ml_metrics['heldout_r5']}% R@10={ml_metrics['heldout_r10']}% "
          f"({time.perf_counter()-t2:.2f}s)")

    t3 = time.perf_counter()
    block_target = args.block_kb * 1024
    string_pool = bytearray()
    str_intern: dict[str, tuple[int, int]] = {}

    def add_str(s: str) -> tuple[int, int]:
        if s in str_intern:
            return str_intern[s]
        b = s.encode("utf-8")
        off = len(string_pool)
        string_pool.extend(b)
        pair = (off, len(b))
        str_intern[s] = pair
        return pair

    blocks_meta: list[tuple[int, int, int, int]] = []
    blocks_data = bytearray()
    cur_block = bytearray()
    cur_group = None
    doc_records = bytearray()
    raw_total_bytes = 0

    def flush_block() -> None:
        if not cur_block:
            return
        raw_b = bytes(cur_block)
        comp_b = xz_compress(raw_b, preset=6)
        rel_off = len(blocks_data)
        blocks_data.extend(comp_b)
        blocks_meta.append((rel_off, len(comp_b), len(raw_b), crc32_u32(raw_b)))
        cur_block.clear()

    for d in docs:
        body_b = d["body"].encode("utf-8")
        raw_total_bytes += len(body_b)
        grp = (d["source"], d["category"].lower())
        if cur_block and (len(cur_block) + len(body_b) > block_target or (grp != cur_group and len(cur_block) > block_target // 2)):
            flush_block()
        cur_group = grp
        block_id = len(blocks_meta)
        off_in_block = len(cur_block)
        cur_block.extend(body_b)
        if len(cur_block) >= block_target:
            flush_block()

        id_off, id_len = add_str(d["id"])
        title_off, title_len = add_str(d["title"])
        cat_off, cat_len = add_str(d["category"])
        tags_off, tags_len = add_str(d["tags"])
        sum_off, sum_len = add_str(d["summary"])
        lang_off, lang_len = add_str(d["language"])

        rec = struct.pack(
            "<BBHIIIIHHIIHHIIHHIf",
            d["source"],
            d["flags"],
            min(d["_token_len"], 65535),
            block_id,
            off_in_block,
            len(body_b),
            id_off,
            min(id_len, 65535),
            min(title_len, 65535),
            title_off,
            cat_off,
            min(cat_len, 65535),
            min(tags_len, 65535),
            tags_off,
            sum_off,
            min(sum_len, 65535),
            min(lang_len, 65535),
            lang_off,
            float(d["quality"]),
        )
        assert len(rec) == 56
        doc_records.extend(rec)

    flush_block()

    strings_raw = bytes(string_pool)
    strings_comp = xz_compress(strings_raw, preset=6)
    docs_raw = bytes(doc_records)
    docs_comp = xz_compress(docs_raw, preset=6)

    blocks_table_raw = bytearray()
    for rel_off, c_sz, r_sz, c32 in blocks_meta:
        blocks_table_raw.extend(struct.pack("<QIIII", rel_off, c_sz, r_sz, c32, 0))
    blocks_table_raw_b = bytes(blocks_table_raw)
    blocks_table_comp = xz_compress(blocks_table_raw_b, preset=6)

    print(f"[L04K] Blocks: {len(blocks_meta)} x ~{args.block_kb}KB | content raw={raw_total_bytes/1e6:.2f} MB -> xz={len(blocks_data)/1e6:.2f} MB ({time.perf_counter()-t3:.2f}s)")

    HEADER_SIZE = 208
    cursor = HEADER_SIZE

    def place(comp: bytes, raw: bytes) -> tuple[int, int, int, int]:
        nonlocal cursor
        off = cursor
        cursor += len(comp)
        return off, len(comp), len(raw), crc32_u32(raw)

    s_str = place(strings_comp, strings_raw)
    s_doc = place(docs_comp, docs_raw)
    s_bm25 = place(bm25_comp, bm25_raw)
    s_sem = place(sem_comp, sem_raw)
    s_blk = place(blocks_table_comp, blocks_table_raw_b)
    blocks_data_offset = cursor

    flags = L04K_FLAG_HAS_SEMANTIC_ML | L04K_FLAG_XZ_BLOCKS
    if args.public_safe:
        flags |= L04K_FLAG_PUBLIC_SAFE

    def pack_sec(s: tuple[int, int, int, int]) -> bytes:
        return struct.pack("<QIIII", s[0], s[1], s[2], s[3], 0)

    hdr_prefix = (
        struct.pack(
            "<4sIIIIIIIfffIIIIIQ",
            L04K_MAGIC,
            L04K_VERSION,
            flags,
            n_docs,
            len(blocks_meta),
            vocab_size,
            args.hash_buckets,
            args.sem_dim,
            avg_doc_len,
            w_scale,
            y_scale,
            src_counts[SRC_WIKI],
            src_counts[SRC_SKILL],
            src_counts[SRC_COMPONENT],
            src_counts[SRC_TEMPLATE],
            0,
            raw_total_bytes,
        )
        + pack_sec(s_str)
        + pack_sec(s_doc)
        + pack_sec(s_bm25)
        + pack_sec(s_sem)
        + pack_sec(s_blk)
        + struct.pack("<QI", blocks_data_offset, 0)
    )
    assert len(hdr_prefix) == 204
    header_bytes = hdr_prefix + struct.pack("<I", crc32_u32(hdr_prefix))
    assert len(header_bytes) == HEADER_SIZE

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(strings_comp)
        fh.write(docs_comp)
        fh.write(bm25_comp)
        fh.write(sem_comp)
        fh.write(blocks_table_comp)
        fh.write(blocks_data)
    os.replace(tmp_path, out_path)

    file_size = out_path.stat().st_size
    ratio = raw_total_bytes / max(1, file_size)
    print(f"[L04K] Wrote {out_path} ({file_size/1e6:.2f} MB | raw={raw_total_bytes/1e6:.2f} MB | overall ratio={ratio:.2f}x)")

    verify_archive(out_path, public_safe=args.public_safe)

    if args.notice_summary and notices:
        print("\n=== THIRD-PARTY ATTRIBUTION SUMMARY FOR NOTICE ===")
        for line in sorted(set(notices)):
            print("  -", line)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build data/library04Kn0wledge.ykb")
    ap.add_argument("--out", default="data/library04Kn0wledge.ykb")
    ap.add_argument("--block-kb", type=int, default=192)
    ap.add_argument("--sem-dim", type=int, default=96)
    ap.add_argument("--hash-buckets", type=int, default=8192)
    ap.add_argument("--no-public-safe", dest="public_safe", action="store_false", default=True)
    ap.add_argument("--notice-summary", action="store_true", default=True)
    args = ap.parse_args()
    build_archive(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
