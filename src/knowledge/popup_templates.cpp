#include "knowledge/popup_templates.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace yaver::knowledge {

namespace {

constexpr std::string_view kStrictOfflineCspMeta =
    "<meta http-equiv=\"Content-Security-Policy\" "
    "content=\"default-src 'none'; script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; img-src data: blob:; font-src data:;\">";

constexpr size_t kMaxSampleBytes = 8192;
constexpr size_t kMaxLibDocBytes = 262144;

inline char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(ascii_lower(c));
    }
    return out;
}

std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

bool istarts_with(std::string_view hay, std::string_view needle) noexcept {
    if (hay.size() < needle.size()) return false;
    for (size_t i = 0; i < needle.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(hay[i])) !=
            ascii_lower(static_cast<unsigned char>(needle[i]))) {
            return false;
        }
    }
    return true;
}

bool is_tag_boundary(char c) noexcept {
    return c == '>' || c == '/' || std::isspace(static_cast<unsigned char>(c));
}

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) !=
            ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string escape_html(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

// Safe JS double-quoted string literal escape (guards against </script> and line separators).
std::string escape_js_string(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\'': out += "\\'"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '<':  out += "\\u003c"; break;
            case '>':  out += "\\u003e"; break;
            case '/':  out += "\\/"; break;
            case 0xE2:
                // Escape U+2028 (E2 80 A8) and U+2029 (E2 80 A9)
                if (i + 2 < s.size() &&
                    static_cast<unsigned char>(s[i + 1]) == 0x80 &&
                    (static_cast<unsigned char>(s[i + 2]) == 0xA8 ||
                     static_cast<unsigned char>(s[i + 2]) == 0xA9)) {
                    out += (static_cast<unsigned char>(s[i + 2]) == 0xA8) ? "\\u2028" : "\\u2029";
                    i += 2;
                    break;
                }
                out.push_back(static_cast<char>(c));
                break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::vector<std::string> split_prompt_tokens(std::string_view lower_prompt) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : lower_prompt) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            cur.push_back(static_cast<char>(c));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

bool contains_token(const std::vector<std::string>& toks, std::string_view needle) noexcept {
    for (const auto& t : toks) {
        if (t == needle) return true;
    }
    return false;
}

// ---------- HTML Hardening helpers ----------

size_t find_tag_end(std::string_view html, size_t start) noexcept {
    bool in_single = false;
    bool in_double = false;
    for (size_t i = start + 1; i < html.size(); ++i) {
        const char c = html[i];
        if (in_single) {
            if (c == '\'') in_single = false;
        } else if (in_double) {
            if (c == '"') in_double = false;
        } else {
            if (c == '\'') in_single = true;
            else if (c == '"') in_double = true;
            else if (c == '>') return i + 1;
        }
    }
    return std::string_view::npos;
}

size_t find_close_raw_text(std::string_view html, size_t from, std::string_view close_prefix) noexcept {
    for (size_t i = from; i + close_prefix.size() <= html.size(); ++i) {
        if (html[i] == '<' && istarts_with(html.substr(i), close_prefix)) {
            const size_t after = i + close_prefix.size();
            if (after < html.size() && (html[after] == '>' || std::isspace(static_cast<unsigned char>(html[after])))) {
                const size_t end = find_tag_end(html, i);
                return (end == std::string_view::npos) ? html.size() : end;
            }
        }
    }
    return html.size();
}

std::string get_attr_value(std::string_view tag, std::string_view attr_name) {
    size_t i = 1;
    while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '>' && tag[i] != '/') {
        ++i;
    }
    while (i < tag.size()) {
        while (i < tag.size() && (std::isspace(static_cast<unsigned char>(tag[i])) || tag[i] == '/')) ++i;
        if (i >= tag.size() || tag[i] == '>') break;
        const size_t nstart = i;
        while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) &&
               tag[i] != '=' && tag[i] != '>' && tag[i] != '/') {
            ++i;
        }
        const std::string_view name = tag.substr(nstart, i - nstart);
        while (i < tag.size() && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
        std::string_view val;
        if (i < tag.size() && tag[i] == '=') {
            ++i;
            while (i < tag.size() && std::isspace(static_cast<unsigned char>(tag[i]))) ++i;
            if (i < tag.size() && (tag[i] == '"' || tag[i] == '\'')) {
                const char q = tag[i++];
                const size_t vstart = i;
                while (i < tag.size() && tag[i] != q) ++i;
                val = tag.substr(vstart, i - vstart);
                if (i < tag.size()) ++i;
            } else {
                const size_t vstart = i;
                while (i < tag.size() && !std::isspace(static_cast<unsigned char>(tag[i])) && tag[i] != '>') ++i;
                val = tag.substr(vstart, i - vstart);
            }
        }
        if (iequals(name, attr_name)) {
            return std::string(trim_ws(val));
        }
    }
    return {};
}

bool is_forbidden_external_uri(std::string_view raw_uri) noexcept {
    const std::string_view u = trim_ws(raw_uri);
    if (u.empty()) return false;
    return istarts_with(u, "http://") ||
           istarts_with(u, "https://") ||
           istarts_with(u, "//") ||
           istarts_with(u, "file://") ||
           istarts_with(u, "ftp://") ||
           istarts_with(u, "ws://") ||
           istarts_with(u, "wss://");
}

std::string strip_unsafe_tags(std::string_view html) {
    std::string out;
    out.reserve(html.size());

    for (size_t i = 0; i < html.size();) {
        if (html[i] != '<') {
            out.push_back(html[i++]);
            continue;
        }
        const std::string_view rem = html.substr(i);

        // Preserve HTML comments untouched.
        if (rem.starts_with("<!--")) {
            const size_t close = rem.find("-->", 4);
            if (close == std::string_view::npos) {
                out.append(rem);
                break;
            }
            out.append(rem.substr(0, close + 3));
            i += close + 3;
            continue;
        }

        // Strip <base ...>
        if (istarts_with(rem, "<base") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            i = (end == std::string_view::npos) ? html.size() : end;
            continue;
        }

        // Strip existing CSP meta tags so our authoritative offline CSP wins.
        if (istarts_with(rem, "<meta") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string equiv = get_attr_value(tag, "http-equiv");
            if (iequals(equiv, "content-security-policy")) {
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        // Strip external <script src="http.../file://..."> completely; preserve inline <script>.
        if (istarts_with(rem, "<script") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string src = get_attr_value(tag, "src");
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            const size_t elem_end = self_close ? end : find_close_raw_text(html, end, "</script");
            if (!src.empty() && is_forbidden_external_uri(src)) {
                i = elem_end;
                continue;
            }
            out.append(html.substr(i, elem_end - i));
            i = elem_end;
            continue;
        }

        // Preserve <style> body untouched (don't accidentally strip tag-like CSS).
        if (istarts_with(rem, "<style") && rem.size() > 6 && is_tag_boundary(rem[6])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            const size_t elem_end = self_close ? end : find_close_raw_text(html, end, "</style");
            out.append(html.substr(i, elem_end - i));
            i = elem_end;
            continue;
        }

        // Strip external <link href="http.../file://...">
        if (istarts_with(rem, "<link") && rem.size() > 5 && is_tag_boundary(rem[5])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string href = get_attr_value(tag, "href");
            if (!href.empty() && is_forbidden_external_uri(href)) {
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        // Strip external <img src="http.../file://...">, <iframe>, <object>, <embed>
        if (istarts_with(rem, "<img") && rem.size() > 4 && is_tag_boundary(rem[4])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const std::string src = get_attr_value(tag, "src");
            if (!src.empty() && is_forbidden_external_uri(src)) {
                i = end;
                continue;
            }
            out.append(tag);
            i = end;
            continue;
        }

        if (istarts_with(rem, "<iframe") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            i = self_close ? end : find_close_raw_text(html, end, "</iframe");
            continue;
        }

        if (istarts_with(rem, "<object") && rem.size() > 7 && is_tag_boundary(rem[7])) {
            const size_t end = find_tag_end(html, i);
            if (end == std::string_view::npos) break;
            const std::string_view tag = html.substr(i, end - i);
            const bool self_close = (tag.size() >= 2 && tag[tag.size() - 2] == '/');
            i = self_close ? end : find_close_raw_text(html, end, "</object");
            continue;
        }

        if (istarts_with(rem, "<embed") && rem.size() > 6 && is_tag_boundary(rem[6])) {
            const size_t end = find_tag_end(html, i);
            i = (end == std::string_view::npos) ? html.size() : end;
            continue;
        }

        out.push_back(html[i++]);
    }
    return out;
}

// ---------- Shared utilitarian-modern shell for all 12 curated micro-tools ----------

std::string build_tool_shell(std::string_view id,
                             std::string_view title,
                             std::string_view body_html,
                             std::string_view extra_css,
                             std::string_view tool_js) {
    const std::string esc_title = escape_html(title);
    const std::string esc_id = escape_html(id);

    std::string html;
    html.reserve(body_html.size() + extra_css.size() + tool_js.size() + 6144);
    html += "<!doctype html><html lang=\"en\" data-theme=\"dark\"><head><meta charset=\"utf-8\">";
    html += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
    html += kStrictOfflineCspMeta;
    html += "<title>" + esc_title + "</title><style>";
    html += R"CSS(
:root{
  --bg:#0f1115;--surface:#161920;--surface2:#1d212b;--border:#292f3d;
  --text:#e6e9ef;--muted:#939cad;--accent:#FF2A9D;--accent-soft:rgba(255,42,157,.18);
  --ok:#059669;--warn:#d97706;--info:#0891b2;--bad:#e11d48;
  --base-size:13px;--mono:ui-monospace,"JetBrains Mono","Fira Code",Menlo,Consolas,monospace;
  --sans:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --radius:6px;
}
html[data-theme="light"]{
  --bg:#f4f5f7;--surface:#ffffff;--surface2:#eef0f4;--border:#d4d8e2;
  --text:#161920;--muted:#5a6272;--accent:#d91f82;--accent-soft:rgba(217,31,130,.12);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:var(--base-size);line-height:1.45;height:100%}
body{display:flex;flex-direction:column;min-height:100vh}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 14px;background:var(--surface);border-bottom:1px solid var(--border);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:8px;min-width:0}
.brand h1{margin:0;font-size:14px;font-weight:600;letter-spacing:-.01em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.badge{font-family:var(--mono);font-size:10px;padding:2px 6px;border:1px solid var(--border);border-radius:4px;color:var(--muted);background:var(--surface2)}
.controls{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
button,.btn{font-family:var(--sans);font-size:12px;font-weight:500;color:var(--text);background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:4px 9px;cursor:pointer;line-height:1.2}
button:hover{border-color:var(--accent)}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button.active{border-color:var(--accent);background:var(--accent-soft);color:var(--text)}
button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
input,textarea,select{font-family:var(--mono);font-size:1em;color:var(--text);background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:6px 8px}
textarea{resize:vertical;width:100%;line-height:1.5}
.main{flex:1;padding:12px 14px;display:flex;flex-direction:column;gap:10px;overflow:auto}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px;flex:1;min-height:200px}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:10px;display:flex;flex-direction:column;gap:8px;min-width:0}
.label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.stats{display:flex;gap:10px;flex-wrap:wrap;font-family:var(--mono);font-size:12px;font-variant-numeric:tabular-nums}
.stat{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:5px 9px}
.stat b{color:var(--accent);font-weight:600}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
.toast{position:fixed;right:14px;bottom:14px;background:var(--surface2);border:1px solid var(--accent);color:var(--text);padding:6px 12px;border-radius:var(--radius);font-size:12px;opacity:0;pointer-events:none;transition:opacity .15s}
.toast.show{opacity:1}
.err{color:var(--bad);font-family:var(--mono);font-size:12px}
.ok{color:var(--ok);font-family:var(--mono);font-size:12px}
.muted{color:var(--muted)}
.swatches{display:flex;gap:5px;align-items:center}
.swatch{width:18px;height:18px;padding:0;border-radius:4px;border:2px solid transparent}
.swatch.active{border-color:var(--text)}
@media (max-width:720px){.grid2{grid-template-columns:1fr}}
)CSS";
    html += extra_css;
    html += "</style></head><body>";
    html += "<header class=\"topbar\"><div class=\"brand\"><h1 id=\"tool-title\">" + esc_title +
            "</h1><span class=\"badge\">" + esc_id + "</span></div>"
            "<div class=\"controls\">"
            "<button id=\"btn-font-dec\" title=\"Smaller text\">A-</button>"
            "<button id=\"btn-font-inc\" title=\"Larger text\">A+</button>"
            "<button id=\"btn-theme\" title=\"Toggle theme (Alt+T)\">Light</button>"
            "<button id=\"btn-reset\" title=\"Reset tool\">Reset</button>"
            "</div></header>";
    html += "<main class=\"main\">";
    html += body_html;
    html += "</main><div id=\"toast\" class=\"toast\"></div><script>";
    html += R"JS(
(function(){
  const root=document.documentElement;
  let baseSize=13;
  const toastEl=document.getElementById('toast');
  let toastT=0;
  window.__yaverToast=function(msg){
    if(!toastEl)return;
    toastEl.textContent=msg;
    toastEl.classList.add('show');
    clearTimeout(toastT);
    toastT=setTimeout(()=>toastEl.classList.remove('show'),1400);
  };
  window.__yaverCopy=function(text,label){
    const done=()=>window.__yaverToast((label||'Copied')+' ('+text.length+' chars)');
    if(navigator.clipboard&&navigator.clipboard.writeText){
      navigator.clipboard.writeText(text).then(done).catch(()=>fallback());
    }else fallback();
    function fallback(){
      try{
        const ta=document.createElement('textarea');
        ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
        document.body.appendChild(ta);ta.select();
        document.execCommand('copy');ta.remove();done();
      }catch(e){window.__yaverToast('Copy blocked');}
    }
  };
  window.__yaverSetTheme=function(mode){
    const next=mode==='toggle'?(root.dataset.theme==='dark'?'light':'dark'):mode;
    root.dataset.theme=next==='light'?'light':'dark';
    const b=document.getElementById('btn-theme');
    if(b)b.textContent=root.dataset.theme==='dark'?'Light':'Dark';
  };
  window.__yaverSetFont=function(delta,exact){
    baseSize=exact?exact:Math.max(10,Math.min(24,baseSize+delta));
    root.style.setProperty('--base-size',baseSize+'px');
  };
  window.__yaverSetAccent=function(hex){
    root.style.setProperty('--accent',hex);
    if(/^#[0-9a-fA-F]{6}$/.test(hex)){
      const r=parseInt(hex.slice(1,3),16),g=parseInt(hex.slice(3,5),16),b=parseInt(hex.slice(5,7),16);
      root.style.setProperty('--accent-soft','rgba('+r+','+g+','+b+',0.22)');
    }
  };
  const bDec=document.getElementById('btn-font-dec');
  const bInc=document.getElementById('btn-font-inc');
  const bTheme=document.getElementById('btn-theme');
  const bReset=document.getElementById('btn-reset');
  if(bDec)bDec.addEventListener('click',()=>window.__yaverSetFont(-1));
  if(bInc)bInc.addEventListener('click',()=>window.__yaverSetFont(1));
  if(bTheme)bTheme.addEventListener('click',()=>window.__yaverSetTheme('toggle'));
  if(bReset)bReset.addEventListener('click',()=>{if(typeof window.__yaverReset==='function')window.__yaverReset();});
  document.addEventListener('keydown',function(e){
    if(e.altKey&&e.key.toLowerCase()==='t'){e.preventDefault();window.__yaverSetTheme('toggle');}
  });
})();
)JS";
    html += tool_js;
    html += "</script></body></html>";
    return html;
}

// ---------- 12 Curated Micro-Tool Renderers ----------

std::string render_capital_highlighter(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "YAVER Inspects Capital Letters in REAL Time — Try Editing This Text or Switching Palettes!"
        : std::string(sample);
    const std::string esc_init = escape_html(init_text);
    const std::string js_init = escape_js_string(init_text);

    const std::string css = R"CSS(
.preview{font-family:var(--mono);font-size:1.08em;line-height:1.7;white-space:pre-wrap;word-break:break-word;overflow:auto;min-height:140px;padding:10px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius)}
.cap{background:var(--accent-soft);color:var(--accent);font-weight:700;border-bottom:2px solid var(--accent);border-radius:2px;padding:0 1px}
.dim{opacity:.28}
)CSS";

    std::string body =
        "<div class=\"stats\" id=\"cap-stats\">"
        "<div class=\"stat\">Total: <b id=\"st-total\">0</b></div>"
        "<div class=\"stat\">Uppercase: <b id=\"st-upper\">0</b></div>"
        "<div class=\"stat\">Words: <b id=\"st-words\">0</b></div>"
        "<div class=\"stat\">Cap Words: <b id=\"st-capwords\">0</b></div>"
        "<div class=\"stat\">Ratio: <b id=\"st-pct\">0%</b></div>"
        "</div>"
        "<div class=\"row\">"
        "<span class=\"label\">Highlight</span>"
        "<div class=\"swatches\">"
        "<button class=\"swatch active\" data-color=\"#FF2A9D\" style=\"background:#FF2A9D\" title=\"Neon Pink\"></button>"
        "<button class=\"swatch\" data-color=\"#D97706\" style=\"background:#D97706\" title=\"Amber\"></button>"
        "<button class=\"swatch\" data-color=\"#059669\" style=\"background:#059669\" title=\"Emerald\"></button>"
        "<button class=\"swatch\" data-color=\"#0891B2\" style=\"background:#0891B2\" title=\"Cyan\"></button>"
        "</div>"
        "<label class=\"row\" style=\"gap:5px;cursor:pointer\"><input type=\"checkbox\" id=\"chk-cap-only\"><span>Only words with capitals</span></label>"
        "<button id=\"btn-upper\">UPPER</button>"
        "<button id=\"btn-lower\">lower</button>"
        "<button id=\"btn-title\">Title</button>"
        "<button id=\"btn-copy\" class=\"primary\">Copy</button>"
        "</div>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><span class=\"label\">Input Text</span>"
        "<textarea id=\"sample-input\" rows=\"10\" spellcheck=\"false\">" + esc_init + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Highlighted Inspector</span>"
        "<div id=\"cap-preview\" class=\"preview\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + js_init + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
const prev=document.getElementById('cap-preview');
const chkOnly=document.getElementById('chk-cap-only');
let upperRe;
try{upperRe=new RegExp('\\p{Lu}','u');}catch(e){upperRe=/[A-Z]/;}
function isUpper(ch){return upperRe.test(ch);}
function render(){
  const txt=inp.value;
  let upperCount=0,words=0,capWords=0;
  const frag=document.createDocumentFragment();
  const parts=txt.split(/(\s+)/);
  for(const part of parts){
    if(!part)continue;
    if(/^\s+$/.test(part)){
      if(!chkOnly.checked)frag.appendChild(document.createTextNode(part));
      continue;
    }
    words++;
    let hasCap=false;
    for(const ch of part){if(isUpper(ch)){hasCap=true;upperCount++;}}
    if(hasCap)capWords++;
    if(chkOnly.checked&&!hasCap)continue;
    const wSpan=document.createElement('span');
    for(const ch of part){
      if(isUpper(ch)){
        const m=document.createElement('mark');
        m.className='cap';m.textContent=ch;
        wSpan.appendChild(m);
      }else{
        wSpan.appendChild(document.createTextNode(ch));
      }
    }
    frag.appendChild(wSpan);
    if(chkOnly.checked)frag.appendChild(document.createTextNode(' '));
  }
  prev.textContent='';prev.appendChild(frag);
  const total=Array.from(txt).length;
  document.getElementById('st-total').textContent=total;
  document.getElementById('st-upper').textContent=upperCount;
  document.getElementById('st-words').textContent=words;
  document.getElementById('st-capwords').textContent=capWords;
  document.getElementById('st-pct').textContent=(total?((upperCount*100)/total).toFixed(1):'0.0')+'%';
}
inp.addEventListener('input',render);
chkOnly.addEventListener('change',render);
document.querySelectorAll('.swatch').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.swatch').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    window.__yaverSetAccent(btn.dataset.color);
  });
});
document.getElementById('btn-upper').addEventListener('click',()=>{inp.value=inp.value.toUpperCase();render();});
document.getElementById('btn-lower').addEventListener('click',()=>{inp.value=inp.value.toLowerCase();render();});
document.getElementById('btn-title').addEventListener('click',()=>{
  inp.value=inp.value.toLowerCase().replace(/(^|\s)(\S)/g,(_,sp,c)=>sp+c.toUpperCase());render();
});
document.getElementById('btn-copy').addEventListener('click',()=>{
  const out=chkOnly.checked?Array.from(inp.value.split(/\s+/)).filter(w=>Array.from(w).some(isUpper)).join(' '):inp.value;
  window.__yaverCopy(out,'Copied text');
});
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;chkOnly.checked=false;window.__yaverSetAccent('#FF2A9D');render();};
render();
)JS";

    return build_tool_shell("capital-highlighter", "Capital Letter Highlighter", body, css, js);
}

std::string render_regex_lab(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "Order #A-1042 shipped 2026-12-28 (qty: 3)\nOrder #B-2099 pending 2026-12-29 (qty: 12)"
        : std::string(sample);

    const std::string css = R"CSS(
.hl{background:var(--accent-soft);color:var(--accent);border-bottom:2px solid var(--accent);border-radius:2px;font-weight:600}
.preview{font-family:var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;min-height:110px;overflow:auto}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px}
th,td{border-bottom:1px solid var(--border);padding:4px 6px;text-align:left}
th{color:var(--muted);font-weight:600}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<input id=\"re-pat\" style=\"flex:2;min-width:180px\" value=\"#([A-Z])-(\\d+)\" placeholder=\"Regex pattern\">"
        "<div class=\"row\" style=\"gap:6px\">"
        "<label><input type=\"checkbox\" id=\"fl-g\" checked> g</label>"
        "<label><input type=\"checkbox\" id=\"fl-i\"> i</label>"
        "<label><input type=\"checkbox\" id=\"fl-m\"> m</label>"
        "<label><input type=\"checkbox\" id=\"fl-s\"> s</label>"
        "</div>"
        "<input id=\"re-rep\" style=\"flex:1;min-width:120px\" value=\"[$1:$2]\" placeholder=\"Replace with\">"
        "<span class=\"stat\">Matches: <b id=\"re-cnt\">0</b></span>"
        "</div>"
        "<div id=\"re-err\" class=\"err\"></div>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><span class=\"label\">Test Text</span><textarea id=\"sample-input\" rows=\"7\" spellcheck=\"false\">" +
        escape_html(init_text) + "</textarea>"
        "<span class=\"label\">Highlighted Matches</span><div id=\"re-prev\" class=\"preview\"></div></div>"
        "<div class=\"panel\"><span class=\"label\">Replace Preview</span><div id=\"re-out\" class=\"preview\"></div>"
        "<span class=\"label\">Capture Groups</span><div style=\"overflow:auto;max-height:180px\">"
        "<table><thead><tr><th>#</th><th>Index</th><th>Match</th><th>Groups</th></tr></thead><tbody id=\"re-tbl\"></tbody></table></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const patEl=document.getElementById('re-pat');
const repEl=document.getElementById('re-rep');
const txtEl=document.getElementById('sample-input');
const prevEl=document.getElementById('re-prev');
const outEl=document.getElementById('re-out');
const tblEl=document.getElementById('re-tbl');
const errEl=document.getElementById('re-err');
const cntEl=document.getElementById('re-cnt');
function run(){
  const flags=['g','i','m','s'].filter(f=>document.getElementById('fl-'+f).checked).join('');
  errEl.textContent='';
  let re;
  try{re=new RegExp(patEl.value,flags);}catch(e){errEl.textContent=e.message;cntEl.textContent='0';return;}
  const text=txtEl.value;
  const frag=document.createDocumentFragment();
  tblEl.textContent='';
  let last=0,count=0;
  const matches=[];
  if(re.global){
    let m;
    while((m=re.exec(text))!==null && count<500){
      matches.push(m);count++;
      if(m[0].length===0){re.lastIndex++;if(re.lastIndex>text.length)break;}
    }
  }else{
    const m=re.exec(text);if(m){matches.push(m);count=1;}
  }
  for(const m of matches){
    if(m.index>last)frag.appendChild(document.createTextNode(text.slice(last,m.index)));
    const mk=document.createElement('mark');mk.className='hl';mk.textContent=m[0];
    frag.appendChild(mk);
    last=m.index+m[0].length;
    const tr=document.createElement('tr');
    const g=m.slice(1).map((x,i)=>'$'+(i+1)+'='+(x===undefined?'∅':x)).join(', ');
    [String(matches.indexOf(m)+1),String(m.index),m[0],g].forEach(val=>{
      const td=document.createElement('td');td.textContent=val;tr.appendChild(td);
    });
    tblEl.appendChild(tr);
  }
  if(last<text.length)frag.appendChild(document.createTextNode(text.slice(last)));
  prevEl.textContent='';prevEl.appendChild(frag);
  cntEl.textContent=String(count);
  try{outEl.textContent=text.replace(new RegExp(patEl.value,flags),repEl.value);}catch(e){outEl.textContent='';}
}
[patEl,repEl,txtEl].forEach(el=>el.addEventListener('input',run));
['g','i','m','s'].forEach(f=>document.getElementById('fl-'+f).addEventListener('change',run));
window.__yaverReset=()=>{patEl.value='#([A-Z])-(\\d+)';repEl.value='[$1:$2]';txtEl.value=DEFAULT_TEXT;run();};
run();
)JS";

    return build_tool_shell("regex-lab", "RegExp Lab", body, css, js);
}

std::string render_json_explorer(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "{\"name\":\"YAVER\",\"offline\":true,\"engine\":{\"quant\":\"Q4\",\"threads\":4},\"tags\":[\"cpp20\",\"avx2\",\"local\"]}"
        : std::string(sample);

    const std::string css = R"CSS(
.tree{font-family:var(--mono);font-size:12px;overflow:auto;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px;min-height:200px}
.tree details{margin-left:14px}
.tree summary{cursor:pointer;color:var(--text)}
.k{color:var(--info)}.s{color:var(--ok)}.n{color:var(--warn)}.b{color:var(--accent)}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<button id=\"j-fmt\" class=\"primary\">Format</button>"
        "<button id=\"j-min\">Minify</button>"
        "<button id=\"j-copy\">Copy</button>"
        "<div class=\"stats\">"
        "<div class=\"stat\">Keys: <b id=\"j-keys\">0</b></div>"
        "<div class=\"stat\">Depth: <b id=\"j-depth\">0</b></div>"
        "<div class=\"stat\">Bytes: <b id=\"j-bytes\">0</b></div>"
        "</div></div>"
        "<div id=\"j-status\" class=\"ok\"></div>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><span class=\"label\">JSON Input</span>"
        "<textarea id=\"sample-input\" rows=\"14\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Collapsible Tree</span><div id=\"j-tree\" class=\"tree\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
const tree=document.getElementById('j-tree');
const st=document.getElementById('j-status');
function measure(v,d){
  if(v===null||typeof v!=='object')return{keys:0,depth:d};
  let keys=0,mx=d;
  const entries=Array.isArray(v)?v:Object.values(v);
  if(!Array.isArray(v))keys+=Object.keys(v).length;
  for(const c of entries){const r=measure(c,d+1);keys+=r.keys;if(r.depth>mx)mx=r.depth;}
  return{keys,depth:mx};
}
function buildNode(key,val,depth){
  if(val!==null&&typeof val==='object'){
    const isArr=Array.isArray(val);
    const det=document.createElement('details');
    if(depth<2)det.open=true;
    const sum=document.createElement('summary');
    if(key!==null){const ks=document.createElement('span');ks.className='k';ks.textContent=key+': ';sum.appendChild(ks);}
    const info=document.createElement('span');info.className='muted';
    info.textContent=isArr?('['+val.length+']'):('{'+Object.keys(val).length+'}');
    sum.appendChild(info);det.appendChild(sum);
    if(isArr){val.forEach((item,i)=>det.appendChild(buildNode(String(i),item,depth+1)));}
    else{Object.keys(val).forEach(k=>det.appendChild(buildNode(k,val[k],depth+1)));}
    return det;
  }
  const div=document.createElement('div');div.style.marginLeft='14px';
  if(key!==null){const ks=document.createElement('span');ks.className='k';ks.textContent=key+': ';div.appendChild(ks);}
  const vs=document.createElement('span');
  if(typeof val==='string'){vs.className='s';vs.textContent='"'+val+'"';}
  else if(typeof val==='number'){vs.className='n';vs.textContent=String(val);}
  else{vs.className='b';vs.textContent=String(val);}
  div.appendChild(vs);return div;
}
function posToLineCol(str,pos){
  let line=1,col=1;
  for(let i=0;i<Math.min(pos,str.length);i++){if(str[i]==='\n'){line++;col=1;}else col++;}
  return line+':'+col;
}
function parse(){
  const raw=inp.value;
  document.getElementById('j-bytes').textContent=String(raw.length);
  tree.textContent='';
  try{
    const obj=JSON.parse(raw);
    const m=measure(obj,0);
    document.getElementById('j-keys').textContent=String(m.keys);
    document.getElementById('j-depth').textContent=String(m.depth);
    st.className='ok';st.textContent='Valid JSON';
    tree.appendChild(buildNode(null,obj,0));
    return obj;
  }catch(e){
    const match=/position\s+(\d+)/i.exec(e.message);
    const loc=match?(' (line:col '+posToLineCol(raw,Number(match[1]))+')'):'';
    st.className='err';st.textContent=e.message+loc;
    document.getElementById('j-keys').textContent='0';
    document.getElementById('j-depth').textContent='0';
    return undefined;
  }
}
document.getElementById('j-fmt').addEventListener('click',()=>{const o=parse();if(o!==undefined){inp.value=JSON.stringify(o,null,2);parse();}});
document.getElementById('j-min').addEventListener('click',()=>{const o=parse();if(o!==undefined){inp.value=JSON.stringify(o);parse();}});
document.getElementById('j-copy').addEventListener('click',()=>window.__yaverCopy(inp.value,'Copied JSON'));
inp.addEventListener('input',parse);
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;parse();};
parse();
)JS";

    return build_tool_shell("json-explorer", "JSON Explorer", body, css, js);
}

std::string render_text_diff(std::string_view sample) {
    const std::string left_init = sample.empty()
        ? "alpha\nbeta\ngamma\ndelta\nepsilon"
        : std::string(sample);
    const std::string right_init = sample.empty()
        ? "alpha\nBETA\ngamma\nzeta\nepsilon\ntheta"
        : std::string(sample);

    const std::string css = R"CSS(
.diff-box{font-family:var(--mono);font-size:12px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);overflow:auto;min-height:180px}
.dline{display:flex;gap:8px;padding:1px 8px;white-space:pre}
.dln{color:var(--muted);min-width:28px;text-align:right;user-select:none}
.dadd{background:rgba(5,150,105,.18);color:var(--ok)}
.ddel{background:rgba(225,29,72,.18);color:var(--bad)}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<button id=\"df-swap\">Swap A/B</button>"
        "<button id=\"df-copy\" class=\"primary\">Copy Patch</button>"
        "<div class=\"stats\">"
        "<div class=\"stat\">Added: <b id=\"df-add\">0</b></div>"
        "<div class=\"stat\">Removed: <b id=\"df-del\">0</b></div>"
        "<div class=\"stat\">Hunks: <b id=\"df-hunk\">0</b></div>"
        "<div class=\"stat\">Same: <b id=\"df-same\">0</b></div>"
        "</div></div>"
        "<div class=\"grid2\" style=\"flex:0\">"
        "<div class=\"panel\"><span class=\"label\">Original (A)</span><textarea id=\"sample-input\" rows=\"6\" spellcheck=\"false\">" +
        escape_html(left_init) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Modified (B)</span><textarea id=\"df-b\" rows=\"6\" spellcheck=\"false\">" +
        escape_html(right_init) + "</textarea></div></div>"
        "<div class=\"panel\" style=\"flex:1\"><span class=\"label\">LCS Unified Diff</span><div id=\"df-out\" class=\"diff-box\"></div></div>";

    std::string js = "const DEF_A=\"" + escape_js_string(left_init) + "\";const DEF_B=\"" + escape_js_string(right_init) + "\";";
    js += R"JS(
const aEl=document.getElementById('sample-input');
const bEl=document.getElementById('df-b');
const outEl=document.getElementById('df-out');
let lastPatch='';
function computeDiff(a,b){
  const n=a.length,m=b.length;
  if(n*m>160000){
    const ops=[];let i=0,j=0;
    while(i<n||j<m){
      if(i<n&&j<m&&a[i]===b[j]){ops.push(['=',a[i],i+1,j+1]);i++;j++;}
      else if(i<n){ops.push(['-',a[i],i+1,0]);i++;}
      else{ops.push(['+',b[j],0,j+1]);j++;}
    }
    return ops;
  }
  const dp=Array.from({length:n+1},()=>new Int32Array(m+1));
  for(let i=n-1;i>=0;i--){
    for(let j=m-1;j>=0;j--){
      dp[i][j]=a[i]===b[j]?dp[i+1][j+1]+1:Math.max(dp[i+1][j],dp[i][j+1]);
    }
  }
  const ops=[];let i=0,j=0;
  while(i<n&&j<m){
    if(a[i]===b[j]){ops.push(['=',a[i],i+1,j+1]);i++;j++;}
    else if(dp[i+1][j]>=dp[i][j+1]){ops.push(['-',a[i],i+1,0]);i++;}
    else{ops.push(['+',b[j],0,j+1]);j++;}
  }
  while(i<n){ops.push(['-',a[i],i+1,0]);i++;}
  while(j<m){ops.push(['+',b[j],0,j+1]);j++;}
  return ops;
}
function render(){
  const ops=computeDiff(aEl.value.split('\n'),bEl.value.split('\n'));
  outEl.textContent='';
  let add=0,del=0,same=0,hunks=0,inHunk=false;
  const patchLines=[];
  for(const [op,line,la,lb] of ops){
    if(op==='+'){add++;if(!inHunk){hunks++;inHunk=true;}}
    else if(op==='-'){del++;if(!inHunk){hunks++;inHunk=true;}}
    else{same++;inHunk=false;}
    patchLines.push(op+' '+line);
    const row=document.createElement('div');
    row.className='dline'+(op==='+'?' dadd':(op==='-'?' ddel':''));
    const s1=document.createElement('span');s1.className='dln';s1.textContent=la||'';
    const s2=document.createElement('span');s2.className='dln';s2.textContent=lb||'';
    const s3=document.createElement('span');s3.textContent=op+' '+line;
    row.appendChild(s1);row.appendChild(s2);row.appendChild(s3);
    outEl.appendChild(row);
  }
  lastPatch=patchLines.join('\n');
  document.getElementById('df-add').textContent=String(add);
  document.getElementById('df-del').textContent=String(del);
  document.getElementById('df-same').textContent=String(same);
  document.getElementById('df-hunk').textContent=String(hunks);
}
aEl.addEventListener('input',render);bEl.addEventListener('input',render);
document.getElementById('df-swap').addEventListener('click',()=>{const t=aEl.value;aEl.value=bEl.value;bEl.value=t;render();});
document.getElementById('df-copy').addEventListener('click',()=>window.__yaverCopy(lastPatch,'Copied diff'));
window.__yaverReset=()=>{aEl.value=DEF_A;bEl.value=DEF_B;render();};
render();
)JS";

    return build_tool_shell("text-diff", "Text Diff Viewer", body, css, js);
}

std::string render_color_oklch_lab() {
    const std::string css = R"CSS(
.ramp{display:grid;grid-template-columns:repeat(9,1fr);gap:4px}
.chip{height:48px;border-radius:var(--radius);border:1px solid var(--border);cursor:pointer;display:flex;align-items:flex-end;justify-content:center;padding:3px;font-family:var(--mono);font-size:10px}
.wcag-card{border-radius:var(--radius);border:1px solid var(--border);padding:18px;font-size:16px;font-weight:600}
.pill{font-family:var(--mono);font-size:11px;padding:2px 7px;border-radius:4px;border:1px solid var(--border)}
.pass{color:var(--ok);border-color:var(--ok)}
.fail{color:var(--bad);border-color:var(--bad)}
)CSS";

    const std::string body = R"HTML(
<div class="grid2" style="flex:0">
  <div class="panel">
    <span class="label">Foreground</span>
    <div class="row"><input type="color" id="c-fg-pick" value="#ff2a9d"><input id="sample-input" value="#ff2a9d" style="width:110px"><button id="c-swap">Swap</button></div>
    <div class="mono" id="c-fg-info"></div>
  </div>
  <div class="panel">
    <span class="label">Background</span>
    <div class="row"><input type="color" id="c-bg-pick" value="#0f1115"><input id="c-bg" value="#0f1115" style="width:110px"></div>
    <div class="mono" id="c-bg-info"></div>
  </div>
</div>
<div class="panel">
  <div class="row" style="justify-content:space-between">
    <span class="label">WCAG Contrast Ratio</span>
    <div class="row"><span class="stat">Ratio: <b id="c-ratio">1.00:1</b></span><span id="p-aa" class="pill">AA</span><span id="p-aaa" class="pill">AAA</span><span id="p-aal" class="pill">AA Large</span></div>
  </div>
  <div id="c-card" class="wcag-card">The quick brown fox jumps over the lazy dog — 0123456789</div>
</div>
<div class="panel">
  <span class="label">Tint / Shade Ramp (Click to copy hex)</span>
  <div id="c-ramp" class="ramp"></div>
</div>
)HTML";

    const std::string js = R"JS(
const fgIn=document.getElementById('sample-input'),fgPk=document.getElementById('c-fg-pick');
const bgIn=document.getElementById('c-bg'),bgPk=document.getElementById('c-bg-pick');
function parseHex(h){
  h=h.trim().replace(/^#/,'');
  if(h.length===3)h=h.split('').map(c=>c+c).join('');
  if(!/^[0-9a-fA-F]{6}$/.test(h))return null;
  return[parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];
}
function toHex(r,g,b){return '#'+[r,g,b].map(x=>Math.max(0,Math.min(255,Math.round(x))).toString(16).padStart(2,'0')).join('');}
function lin(v){const s=v/255;return s<=0.04045?s/12.92:Math.pow((s+0.055)/1.055,2.4);}
function lum(rgb){return 0.2126*lin(rgb[0])+0.7152*lin(rgb[1])+0.0722*lin(rgb[2]);}
function rgbToHsl(r,g,b){
  r/=255;g/=255;b/=255;const mx=Math.max(r,g,b),mn=Math.min(r,g,b),d=mx-mn;
  let h=0,s=0,l=(mx+mn)/2;
  if(d){s=l>0.5?d/(2-mx-mn):d/(mx+mn);h=mx===r?((g-b)/d+(g<b?6:0)):mx===g?((b-r)/d+2):((r-g)/d+4);h*=60;}
  return Math.round(h)+'deg '+Math.round(s*100)+'% '+Math.round(l*100)+'%';
}
function rgbToOklch(r,g,b){
  const lr=lin(r),lg=lin(g),lb=lin(b);
  const l=Math.cbrt(0.4122214708*lr+0.5363325363*lg+0.0514459929*lb);
  const m=Math.cbrt(0.2119034982*lr+0.6806995451*lg+0.1073969566*lb);
  const s=Math.cbrt(0.0883024619*lr+0.2817188376*lg+0.6299787005*lb);
  const L=0.2104542553*l+0.7936177850*m-0.0040720468*s;
  const A=1.9779984951*l-2.4285922050*m+0.4505937099*s;
  const B=0.0259040371*l+0.7827717662*m-0.8086757660*s;
  const C=Math.hypot(A,B);
  let H=Math.atan2(B,A)*180/Math.PI;if(H<0)H+=360;
  return 'oklch('+(L*100).toFixed(1)+'% '+C.toFixed(3)+' '+H.toFixed(1)+')';
}
function setPill(id,ok,lbl){const el=document.getElementById(id);el.className='pill '+(ok?'pass':'fail');el.textContent=lbl+(ok?' PASS':' FAIL');}
function render(){
  const fg=parseHex(fgIn.value),bg=parseHex(bgIn.value);
  if(!fg||!bg)return;
  const fgH=toHex(...fg),bgH=toHex(...bg);
  fgPk.value=fgH;bgPk.value=bgH;
  document.getElementById('c-fg-info').textContent='rgb('+fg.join(', ')+')  |  hsl('+rgbToHsl(...fg)+')  |  '+rgbToOklch(...fg);
  document.getElementById('c-bg-info').textContent='rgb('+bg.join(', ')+')  |  hsl('+rgbToHsl(...bg)+')  |  '+rgbToOklch(...bg);
  const l1=lum(fg),l2=lum(bg),ratio=(Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05);
  document.getElementById('c-ratio').textContent=ratio.toFixed(2)+':1';
  setPill('p-aa',ratio>=4.5,'AA');setPill('p-aaa',ratio>=7.0,'AAA');setPill('p-aal',ratio>=3.0,'AA Large');
  const card=document.getElementById('c-card');card.style.color=fgH;card.style.background=bgH;
  const ramp=document.getElementById('c-ramp');ramp.textContent='';
  [0.85,0.65,0.45,0.22,0,-0.2,-0.4,-0.6,-0.8].forEach(f=>{
    const nr=f>=0?fg.map(c=>c+(255-c)*f):fg.map(c=>c*(1+f));
    const hx=toHex(...nr);
    const d=document.createElement('div');d.className='chip';d.style.background=hx;
    d.style.color=lum(nr)>0.35?'#111':'#f5f5f5';d.textContent=hx;
    d.addEventListener('click',()=>window.__yaverCopy(hx,'Copied '+hx));
    ramp.appendChild(d);
  });
}
fgIn.addEventListener('input',render);bgIn.addEventListener('input',render);
fgPk.addEventListener('input',()=>{fgIn.value=fgPk.value;render();});
bgPk.addEventListener('input',()=>{bgIn.value=bgPk.value;render();});
document.getElementById('c-swap').addEventListener('click',()=>{const t=fgIn.value;fgIn.value=bgIn.value;bgIn.value=t;render();});
window.__yaverReset=()=>{fgIn.value='#ff2a9d';bgIn.value='#0f1115';render();};
render();
)JS";

    return build_tool_shell("color-oklch-lab", "Color & OKLCH Contrast Lab", body, css, js);
}

std::string render_markdown_preview(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "# YAVER Offline Notes\n\nFast **pure C++20** runtime with `AVX2` and *strict CSP*.\n\n- Zero external CDNs\n- Instant split-pane rendering\n- Safe link sanitization\n\n> Built for speed and clarity.\n\n```cpp\nint main() { return 0; }\n```"
        : std::string(sample);

    const std::string css = R"CSS(
.md-out{overflow:auto;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:12px 14px;min-height:220px}
.md-out h1,.md-out h2,.md-out h3{margin:.6em 0 .3em;line-height:1.25}
.md-out code{font-family:var(--mono);background:var(--surface2);padding:1px 4px;border-radius:3px}
.md-out pre{background:var(--surface2);padding:10px;border-radius:var(--radius);overflow:auto;border:1px solid var(--border)}
.md-out pre code{background:none;padding:0}
.md-out blockquote{margin:8px 0;padding:4px 12px;border-left:3px solid var(--accent);color:var(--muted)}
.md-out a{color:var(--accent)}
)CSS";

    std::string body =
        "<div class=\"row\"><button id=\"md-copy\" class=\"primary\">Copy HTML</button>"
        "<div class=\"stats\">"
        "<div class=\"stat\">Words: <b id=\"md-words\">0</b></div>"
        "<div class=\"stat\">Chars: <b id=\"md-chars\">0</b></div>"
        "<div class=\"stat\">Read Time: <b id=\"md-read\">1 min</b></div>"
        "</div></div>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><span class=\"label\">Markdown</span><textarea id=\"sample-input\" rows=\"16\" spellcheck=\"false\">" +
        escape_html(init_text) + "</textarea></div>"
        "<div class=\"panel\"><span class=\"label\">Rendered Preview</span><div id=\"md-prev\" class=\"md-out\"></div></div>"
        "</div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),prev=document.getElementById('md-prev');
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function safeHref(u){return /^(https?:|mailto:|#)/i.test(u.trim())?esc(u.trim()):'#';}
function inline(s){
  s=esc(s);
  s=s.replace(/`([^`]+)`/g,'<code>$1</code>');
  s=s.replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/\*([^*]+)\*/g,'<em>$1</em>');
  s=s.replace(/~~([^~]+)~~/g,'<del>$1</del>');
  s=s.replace(/\[([^\]]+)\]\(([^)]+)\)/g,(_,t,u)=>'<a href="'+safeHref(u)+'" rel="noopener">'+t+'</a>');
  return s;
}
function renderMd(src){
  const lines=src.replace(/\r/g,'').split('\n');
  let out='',inCode=false,inList=false,listTag='ul';
  const closeList=()=>{if(inList){out+='</'+listTag+'>';inList=false;}};
  for(const ln of lines){
    if(ln.startsWith('```')){closeList();if(!inCode){out+='<pre><code>';inCode=true;}else{out+='</code></pre>';inCode=false;}continue;}
    if(inCode){out+=esc(ln)+'\n';continue;}
    const h=/^(#{1,6})\s+(.*)$/.exec(ln);
    if(h){closeList();const n=h[1].length;out+='<h'+n+'>'+inline(h[2])+'</h'+n+'>';continue;}
    if(/^---+$/.test(ln.trim())){closeList();out+='<hr>';continue;}
    if(ln.startsWith('> ')){closeList();out+='<blockquote>'+inline(ln.slice(2))+'</blockquote>';continue;}
    const ul=/^[-*]\s+(.*)$/.exec(ln);
    if(ul){if(!inList||listTag!=='ul'){closeList();out+='<ul>';inList=true;listTag='ul';}out+='<li>'+inline(ul[1])+'</li>';continue;}
    const ol=/^\d+\.\s+(.*)$/.exec(ln);
    if(ol){if(!inList||listTag!=='ol'){closeList();out+='<ol>';inList=true;listTag='ol';}out+='<li>'+inline(ol[1])+'</li>';continue;}
    closeList();
    if(ln.trim())out+='<p>'+inline(ln)+'</p>';
  }
  closeList();if(inCode)out+='</code></pre>';
  return out;
}
function update(){
  const raw=inp.value;
  prev.innerHTML=renderMd(raw);
  const words=(raw.trim().match(/\S+/g)||[]).length;
  document.getElementById('md-words').textContent=String(words);
  document.getElementById('md-chars').textContent=String(raw.length);
  document.getElementById('md-read').textContent=Math.max(1,Math.ceil(words/200))+' min';
}
inp.addEventListener('input',update);
document.getElementById('md-copy').addEventListener('click',()=>window.__yaverCopy(prev.innerHTML,'Copied HTML'));
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;update();};
update();
)JS";

    return build_tool_shell("markdown-preview", "Markdown Preview", body, css, js);
}

std::string render_csv_table_lab(std::string_view sample) {
    const std::string init_text = sample.empty()
        ? "name,latency_ms,score,category\nalpha,12.4,0.88,search\nbeta,8.1,0.93,ml\ngamma,19.7,0.74,tools\ndelta,6.5,0.95,ml\nepsilon,14.2,0.81,search"
        : std::string(sample);

    const std::string css = R"CSS(
.tbl-wrap{overflow:auto;border:1px solid var(--border);border-radius:var(--radius);background:var(--bg);flex:1;min-height:160px}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:12px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}
th{background:var(--surface2);cursor:pointer;position:sticky;top:0;user-select:none}
tr:hover td{background:var(--surface)}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<input id=\"csv-filter\" placeholder=\"Filter rows...\" style=\"flex:1;min-width:160px\">"
        "<button id=\"csv-copy\" class=\"primary\">Copy Filtered CSV</button>"
        "<span class=\"stat\">Rows: <b id=\"csv-rc\">0</b></span>"
        "<span class=\"stat\">Cols: <b id=\"csv-cc\">0</b></span>"
        "</div>"
        "<div class=\"panel\" style=\"flex:0\"><span class=\"label\">CSV / TSV Input</span>"
        "<textarea id=\"sample-input\" rows=\"5\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea></div>"
        "<div id=\"csv-stats\" class=\"stats\"></div>"
        "<div class=\"tbl-wrap\"><table><thead id=\"csv-hd\"></thead><tbody id=\"csv-bd\"></tbody></table></div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),flt=document.getElementById('csv-filter');
let sortCol=-1,sortAsc=true,headers=[],lastRows=[];
function parseDelim(text){
  const first=text.split('\n')[0]||'';
  const delim=(first.split('\t').length>first.split(',').length)?'\t':(first.split(';').length>first.split(',').length?';':',');
  const rows=[];let row=[],cell='',q=false;
  for(let i=0;i<text.length;i++){
    const c=text[i],n=text[i+1];
    if(q){if(c==='"'&&n==='"'){cell+='"';i++;}else if(c==='"')q=false;else cell+=c;}
    else{
      if(c==='"')q=true;
      else if(c===delim){row.push(cell);cell='';}
      else if(c==='\n'){row.push(cell);if(row.some(x=>x!==''))rows.push(row);row=[];cell='';}
      else if(c!=='\r')cell+=c;
    }
  }
  row.push(cell);if(row.some(x=>x!==''))rows.push(row);
  return rows;
}
function render(){
  const raw=parseDelim(inp.value);
  headers=raw[0]||[];
  const q=flt.value.toLowerCase();
  let rows=raw.slice(1).filter(r=>!q||r.some(c=>c.toLowerCase().includes(q)));
  if(sortCol>=0&&sortCol<headers.length){
    rows=rows.slice().sort((a,b)=>{
      const av=a[sortCol]||'',bv=b[sortCol]||'';
      const an=Number(av),bn=Number(bv);
      const cmp=(av!==''&&bv!==''&&isFinite(an)&&isFinite(bn))?(an-bn):av.localeCompare(bv);
      return sortAsc?cmp:-cmp;
    });
  }
  lastRows=rows;
  document.getElementById('csv-rc').textContent=String(rows.length);
  document.getElementById('csv-cc').textContent=String(headers.length);
  const hd=document.getElementById('csv-hd'),bd=document.getElementById('csv-bd');
  hd.textContent='';bd.textContent='';
  const hr=document.createElement('tr');
  headers.forEach((h,i)=>{
    const th=document.createElement('th');
    th.textContent=h+(sortCol===i?(sortAsc?' ▲':' ▼'):'');
    th.addEventListener('click',()=>{if(sortCol===i)sortAsc=!sortAsc;else{sortCol=i;sortAsc=true;}render();});
    hr.appendChild(th);
  });
  hd.appendChild(hr);
  rows.forEach(r=>{
    const tr=document.createElement('tr');
    headers.forEach((_,i)=>{const td=document.createElement('td');td.textContent=r[i]||'';tr.appendChild(td);});
    bd.appendChild(tr);
  });
  const stEl=document.getElementById('csv-stats');stEl.textContent='';
  headers.forEach((h,i)=>{
    const nums=rows.map(r=>r[i]).filter(x=>x!==undefined&&x.trim()!==''&&isFinite(Number(x))).map(Number);
    if(nums.length){
      const mn=Math.min(...nums),mx=Math.max(...nums),mean=nums.reduce((a,b)=>a+b,0)/nums.length;
      const d=document.createElement('div');d.className='stat';
      d.textContent=h+': min '+mn.toFixed(2)+' / max '+mx.toFixed(2)+' / mean '+mean.toFixed(2);
      stEl.appendChild(d);
    }
  });
}
inp.addEventListener('input',render);flt.addEventListener('input',render);
document.getElementById('csv-copy').addEventListener('click',()=>{
  const esc=s=>/[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
  const txt=[headers,...lastRows].map(r=>r.map(esc).join(',')).join('\n');
  window.__yaverCopy(txt,'Copied CSV');
});
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;flt.value='';sortCol=-1;render();};
render();
)JS";

    return build_tool_shell("csv-table-lab", "CSV / TSV Table Lab", body, css, js);
}

std::string render_unit_base_converter(std::string_view sample) {
    const std::string init_text = sample.empty() ? "YAVER Offline Runtime 2026" : std::string(sample);

    const std::string css = R"CSS(
.kv{display:grid;grid-template-columns:90px 1fr;gap:6px;align-items:center}
)CSS";

    std::string body =
        "<div class=\"panel\"><span class=\"label\">Text &lt;-&gt; Base64 / URL Encoding</span>"
        "<textarea id=\"sample-input\" rows=\"3\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea>"
        "<div class=\"row\">"
        "<button id=\"ub-b64e\">Base64 Encode</button><button id=\"ub-b64d\">Base64 Decode</button>"
        "<button id=\"ub-urle\">URL Encode</button><button id=\"ub-urld\">URL Decode</button>"
        "<button id=\"ub-copy\" class=\"primary\">Copy Output</button>"
        "</div><textarea id=\"ub-out\" rows=\"3\" readonly></textarea><div id=\"ub-err\" class=\"err\"></div></div>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><span class=\"label\">Integer Radix Converter (BigInt)</span>"
        "<div class=\"kv\">"
        "<span class=\"muted\">Decimal</span><input id=\"rd-10\" value=\"4096\">"
        "<span class=\"muted\">Hex (0x)</span><input id=\"rd-16\" value=\"1000\">"
        "<span class=\"muted\">Binary</span><input id=\"rd-2\" value=\"1000000000000\">"
        "<span class=\"muted\">Octal</span><input id=\"rd-8\" value=\"10000\">"
        "</div><div id=\"rd-err\" class=\"err\"></div></div>"
        "<div class=\"panel\"><span class=\"label\">Unix Epoch &lt;-&gt; ISO-8601</span>"
        "<div class=\"kv\">"
        "<span class=\"muted\">Epoch (s)</span><input id=\"ts-sec\" value=\"1766872800\">"
        "<span class=\"muted\">Epoch (ms)</span><input id=\"ts-ms\" value=\"1766872800000\">"
        "<span class=\"muted\">ISO UTC</span><input id=\"ts-iso\" value=\"\">"
        "</div><div class=\"row\"><button id=\"ts-now\">Now</button></div></div></div>";

    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input'),out=document.getElementById('ub-out'),err=document.getElementById('ub-err');
function encB64(s){const bytes=new TextEncoder().encode(s);let bin='';bytes.forEach(b=>bin+=String.fromCharCode(b));return btoa(bin);}
function decB64(s){const bin=atob(s.trim());const bytes=Uint8Array.from(bin,c=>c.charCodeAt(0));return new TextDecoder().decode(bytes);}
function runEnc(fn){err.textContent='';try{out.value=fn(inp.value);}catch(e){err.textContent=e.message;}}
document.getElementById('ub-b64e').addEventListener('click',()=>runEnc(encB64));
document.getElementById('ub-b64d').addEventListener('click',()=>runEnc(decB64));
document.getElementById('ub-urle').addEventListener('click',()=>runEnc(encodeURIComponent));
document.getElementById('ub-urld').addEventListener('click',()=>runEnc(decodeURIComponent));
document.getElementById('ub-copy').addEventListener('click',()=>window.__yaverCopy(out.value,'Copied output'));
const rErr=document.getElementById('rd-err');
function parseBigIntRadix(str,radix){
  let s=str.trim().toLowerCase().replace(/_/g,'');
  let neg=false;if(s.startsWith('-')){neg=true;s=s.slice(1);}
  if(radix===16&&s.startsWith('0x'))s=s.slice(2);
  if(radix===2&&s.startsWith('0b'))s=s.slice(2);
  if(radix===8&&s.startsWith('0o'))s=s.slice(2);
  if(!s)throw new Error('Empty number');
  const digits='0123456789abcdef'.slice(0,radix);
  let val=0n,base=BigInt(radix);
  for(const ch of s){const d=digits.indexOf(ch);if(d<0)throw new Error('Invalid base-'+radix+' digit: '+ch);val=val*base+BigInt(d);}
  return neg?-val:val;
}
function syncRadix(srcRadix){
  rErr.textContent='';
  try{
    const v=parseBigIntRadix(document.getElementById('rd-'+srcRadix).value,srcRadix);
    [10,16,2,8].forEach(r=>{if(r!==srcRadix)document.getElementById('rd-'+r).value=v.toString(r);});
  }catch(e){rErr.textContent=e.message;}
}
[10,16,2,8].forEach(r=>document.getElementById('rd-'+r).addEventListener('input',()=>syncRadix(r)));
const tsSec=document.getElementById('ts-sec'),tsMs=document.getElementById('ts-ms'),tsIso=document.getElementById('ts-iso');
function setFromMs(ms){if(!isFinite(ms))return;const d=new Date(ms);if(isNaN(d))return;tsSec.value=String(Math.floor(ms/1000));tsMs.value=String(Math.floor(ms));tsIso.value=d.toISOString();}
tsSec.addEventListener('input',()=>setFromMs(Number(tsSec.value)*1000));
tsMs.addEventListener('input',()=>setFromMs(Number(tsMs.value)));
tsIso.addEventListener('change',()=>{const t=Date.parse(tsIso.value);if(!isNaN(t))setFromMs(t);});
document.getElementById('ts-now').addEventListener('click',()=>setFromMs(Date.now()));
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;out.value='';err.textContent='';document.getElementById('rd-10').value='4096';syncRadix(10);setFromMs(Date.now());};
setFromMs(1766872800000);runEnc(encB64);
)JS";

    return build_tool_shell("unit-base-converter", "Base, Encoding & Time Converter", body, css, js);
}

std::string render_timer_pomodoro() {
    const std::string css = R"CSS(
.clock-wrap{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;padding:12px}
.clock-svg{width:200px;height:200px}
.clock-txt{font-family:var(--mono);font-size:38px;font-weight:700;font-variant-numeric:tabular-nums}
.laps{font-family:var(--mono);font-size:12px;max-height:140px;overflow:auto;width:100%}
)CSS";

    const std::string body = R"HTML(
<div class="row" style="justify-content:center">
  <button class="active" data-mode="pomo">Pomodoro 25/5</button>
  <button data-mode="down">Countdown</button>
  <button data-mode="stop">Stopwatch</button>
  <label class="row" style="gap:4px"><span class="muted">Min</span><input id="tm-min" type="number" min="1" max="180" value="25" style="width:68px"></label>
</div>
<div class="panel clock-wrap">
  <svg class="clock-svg" viewBox="0 0 120 120">
    <circle cx="60" cy="60" r="52" fill="none" stroke="var(--border)" stroke-width="6"/>
    <circle id="tm-ring" cx="60" cy="60" r="52" fill="none" stroke="var(--accent)" stroke-width="6" stroke-linecap="round"
            stroke-dasharray="326.7" stroke-dashoffset="0" transform="rotate(-90 60 60)"/>
    <text id="tm-disp" x="60" y="65" text-anchor="middle" fill="var(--text)" class="clock-txt" style="font-size:22px">25:00</text>
  </svg>
  <div class="row">
    <button id="tm-start" class="primary">Start (Space)</button>
    <button id="tm-lap">Lap (L)</button>
    <button id="tm-zero">Clear (R)</button>
    <button id="tm-chime">Test Chime</button>
  </div>
  <div id="tm-phase" class="muted mono">Ready — Focus session</div>
</div>
<div class="panel"><span class="label">Lap Log</span><div id="tm-laps" class="laps"></div></div>
)HTML";

    const std::string js = R"JS(
let mode='pomo',running=false,timerId=0,totalMs=25*60000,remainMs=25*60000,elapsedMs=0,lastTick=0,pomoBreak=false;
const disp=document.getElementById('tm-disp'),ring=document.getElementById('tm-ring'),phase=document.getElementById('tm-phase'),lapsEl=document.getElementById('tm-laps');
const C=326.7;
function fmt(ms){const s=Math.max(0,Math.ceil(ms/1000));const m=Math.floor(s/60),sec=s%60;return String(m).padStart(2,'0')+':'+String(sec).padStart(2,'0');}
function chime(){
  try{
    const ctx=new (window.AudioContext||window.webkitAudioContext)();
    [523.25,659.25,783.99].forEach((freq,i)=>{
      const osc=ctx.createOscillator(),g=ctx.createGain();
      osc.type='sine';osc.frequency.value=freq;
      g.gain.setValueAtTime(0.08,ctx.currentTime+i*0.12);
      g.gain.exponentialRampToValueAtTime(0.001,ctx.currentTime+i*0.12+0.35);
      osc.connect(g);g.connect(ctx.destination);
      osc.start(ctx.currentTime+i*0.12);osc.stop(ctx.currentTime+i*0.12+0.36);
    });
  }catch(e){}
}
function draw(){
  if(mode==='stop'){
    disp.textContent=fmt(elapsedMs);
    const frac=(elapsedMs%60000)/60000;
    ring.setAttribute('stroke-dashoffset',String(C*(1-frac)));
  }else{
    disp.textContent=fmt(remainMs);
    const frac=totalMs?remainMs/totalMs:0;
    ring.setAttribute('stroke-dashoffset',String(C*(1-frac)));
  }
}
function tick(){
  if(!running)return;
  const now=performance.now(),dt=now-lastTick;lastTick=now;
  if(mode==='stop'){elapsedMs+=dt;}
  else{
    remainMs-=dt;
    if(remainMs<=0){
      chime();
      if(mode==='pomo'){
        pomoBreak=!pomoBreak;
        totalMs=(pomoBreak?5:25)*60000;remainMs=totalMs;
        phase.textContent=pomoBreak?'Break (5 min)':'Focus (25 min)';
      }else{running=false;remainMs=0;phase.textContent='Done!';document.getElementById('tm-start').textContent='Start (Space)';}
    }
  }
  draw();
  if(running)timerId=requestAnimationFrame(tick);
}
function toggle(){
  running=!running;
  document.getElementById('tm-start').textContent=running?'Pause (Space)':'Start (Space)';
  if(running){lastTick=performance.now();timerId=requestAnimationFrame(tick);}else cancelAnimationFrame(timerId);
}
function resetMode(){
  running=false;cancelAnimationFrame(timerId);
  document.getElementById('tm-start').textContent='Start (Space)';
  pomoBreak=false;elapsedMs=0;
  const mins=Math.max(1,Math.min(180,Number(document.getElementById('tm-min').value)||25));
  totalMs=(mode==='pomo'?25:mins)*60000;remainMs=totalMs;
  phase.textContent=mode==='stop'?'Stopwatch ready':(mode==='pomo'?'Ready — Focus session':'Countdown ready');
  lapsEl.textContent='';draw();
}
document.querySelectorAll('[data-mode]').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('[data-mode]').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');mode=b.dataset.mode;resetMode();
  });
});
document.getElementById('tm-start').addEventListener('click',toggle);
document.getElementById('tm-zero').addEventListener('click',resetMode);
document.getElementById('tm-chime').addEventListener('click',chime);
document.getElementById('tm-min').addEventListener('change',()=>{if(mode==='down')resetMode();});
document.getElementById('tm-lap').addEventListener('click',()=>{
  const d=document.createElement('div');
  d.textContent='#'+(lapsEl.children.length+1)+'  '+disp.textContent+'  ('+mode+')';
  lapsEl.prepend(d);
});
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT')return;
  if(e.code==='Space'){e.preventDefault();toggle();}
  else if(e.key.toLowerCase()==='r')resetMode();
  else if(e.key.toLowerCase()==='l')document.getElementById('tm-lap').click();
});
window.__yaverReset=resetMode;
draw();
)JS";

    return build_tool_shell("timer-pomodoro", "Timer & Pomodoro", body, css, js);
}

std::string render_svg_canvas_plotter(std::string_view sample) {
    const std::string init_expr = sample.empty() ? "sin(x) * cos(x/2) + 0.2*x" : std::string(sample);

    const std::string css = R"CSS(
.plot-wrap{background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);flex:1;min-height:280px;display:flex;position:relative}
.plot-svg{width:100%;height:100%;min-height:280px;display:block}
.coords{font-family:var(--mono);font-size:12px}
)CSS";

    std::string body =
        "<div class=\"row\">"
        "<button id=\"pl-mode-fn\" class=\"active\">Math f(x)</button>"
        "<button id=\"pl-mode-csv\">CSV X,Y</button>"
        "<input id=\"sample-input\" style=\"flex:2;min-width:180px\" value=\"" + escape_html(init_expr) + "\" placeholder=\"e.g. sin(x) + 0.1*x^2\">"
        "<label class=\"mono\">x:[<input id=\"pl-xmin\" value=\"-10\" style=\"width:52px\">,<input id=\"pl-xmax\" value=\"10\" style=\"width:52px\">]</label>"
        "<span id=\"pl-coords\" class=\"stat coords\">Hover plot</span>"
        "</div>"
        "<div id=\"pl-err\" class=\"err\"></div>"
        "<div id=\"pl-csv-panel\" class=\"panel\" style=\"display:none;flex:0\">"
        "<span class=\"label\">CSV X,Y pairs (one per line)</span>"
        "<textarea id=\"pl-csv\" rows=\"4\">0,1\n1,2.4\n2,1.8\n3,3.9\n4,3.1\n5,5.2</textarea></div>"
        "<div class=\"plot-wrap\"><svg id=\"pl-svg\" class=\"plot-svg\" viewBox=\"0 0 760 360\"></svg></div>";

    std::string js = "const DEF_EXPR=\"" + escape_js_string(init_expr) + "\";";
    js += R"JS(
const exprEl=document.getElementById('sample-input'),svg=document.getElementById('pl-svg');
const errEl=document.getElementById('pl-err'),coordEl=document.getElementById('pl-coords');
const csvPanel=document.getElementById('pl-csv-panel'),csvEl=document.getElementById('pl-csv');
let mode='fn',lastBounds={xmin:-10,xmax:10,ymin:-1,ymax:1};
const FUNS={sin:Math.sin,cos:Math.cos,tan:Math.tan,asin:Math.asin,acos:Math.acos,atan:Math.atan,
  sqrt:Math.sqrt,abs:Math.abs,exp:Math.exp,log:Math.log10,ln:Math.log,floor:Math.floor,ceil:Math.ceil,min:Math.min,max:Math.max};
function tokenize(s){
  const t=[];let i=0;
  while(i<s.length){
    const c=s[i];if(/\s/.test(c)){i++;continue;}
    if(/[0-9.]/.test(c)){let j=i;while(j<s.length&&/[0-9.eE]/.test(s[j]))j++;t.push({k:'num',v:Number(s.slice(i,j))});i=j;continue;}
    if(/[a-zA-Z_]/.test(c)){let j=i;while(j<s.length&&/[a-zA-Z0-9_]/.test(s[j]))j++;t.push({k:'id',v:s.slice(i,j).toLowerCase()});i=j;continue;}
    if('+-*/^(),'.includes(c)){t.push({k:'op',v:c});i++;continue;}
    throw new Error('Unexpected char: '+c);
  }
  return t;
}
// Safe recursive-descent math evaluator (NO eval/Function).
function evalMath(tokens,xVal){
  let p=0;
  const peek=()=>tokens[p];
  const eat=()=>tokens[p++];
  function expr(){let v=term();while(peek()&&peek().k==='op'&&(peek().v==='+'||peek().v==='-')){const op=eat().v;v=op==='+'?v+term():v-term();}return v;}
  function term(){let v=pow();while(peek()&&peek().k==='op'&&(peek().v==='*'||peek().v==='/')){const op=eat().v;v=op==='*'?v*pow():v/pow();}return v;}
  function pow(){let v=unary();if(peek()&&peek().k==='op'&&peek().v==='^'){eat();v=Math.pow(v,pow());}return v;}
  function unary(){if(peek()&&peek().k==='op'&&peek().v==='-'){eat();return -unary();}if(peek()&&peek().k==='op'&&peek().v==='+'){eat();return unary();}return primary();}
  function primary(){
    const tk=eat();if(!tk)throw new Error('Unexpected end of expression');
    if(tk.k==='num')return tk.v;
    if(tk.k==='op'&&tk.v==='('){const v=expr();const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');return v;}
    if(tk.k==='id'){
      if(tk.v==='x')return xVal;
      if(tk.v==='pi')return Math.PI;
      if(tk.v==='e')return Math.E;
      const fn=FUNS[tk.v];if(!fn)throw new Error('Unknown symbol: '+tk.v);
      const op=eat();if(!op||op.v!=='(')throw new Error('Expected ( after '+tk.v);
      const args=[expr()];
      while(peek()&&peek().k==='op'&&peek().v===','){eat();args.push(expr());}
      const cl=eat();if(!cl||cl.v!==')')throw new Error('Missing )');
      return fn(...args);
    }
    throw new Error('Bad token: '+tk.v);
  }
  const r=expr();if(p<tokens.length)throw new Error('Trailing token: '+tokens[p].v);return r;
}
function el(tag,attrs){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));return n;}
function draw(){
  errEl.textContent='';svg.textContent='';
  const W=760,H=360,pad=42;
  let pts=[];
  try{
    if(mode==='fn'){
      const tks=tokenize(exprEl.value);
      const xmin=Number(document.getElementById('pl-xmin').value),xmax=Number(document.getElementById('pl-xmax').value);
      if(!isFinite(xmin)||!isFinite(xmax)||xmax<=xmin)throw new Error('Invalid X range');
      const N=280;
      for(let i=0;i<=N;i++){const x=xmin+(xmax-xmin)*i/N;const y=evalMath(tks,x);if(isFinite(y)&&Math.abs(y)<1e6)pts.push([x,y]);else pts.push([x,NaN]);}
    }else{
      csvEl.value.split('\n').forEach(ln=>{const p=ln.split(/[,\s]+/).filter(Boolean).map(Number);if(p.length>=2&&isFinite(p[0])&&isFinite(p[1]))pts.push([p[0],p[1]]);});
      pts.sort((a,b)=>a[0]-b[0]);
    }
  }catch(e){errEl.textContent=e.message;return;}
  const valid=pts.filter(p=>isFinite(p[1]));
  if(!valid.length){errEl.textContent='No finite points to plot';return;}
  const xmin=Math.min(...valid.map(p=>p[0])),xmax=Math.max(...valid.map(p=>p[0]));
  let ymin=Math.min(...valid.map(p=>p[1])),ymax=Math.max(...valid.map(p=>p[1]));
  if(ymin===ymax){ymin-=1;ymax+=1;}
  const ypad=(ymax-ymin)*0.08;ymin-=ypad;ymax+=ypad;
  const dx=Math.max(1e-9,xmax-xmin),dy=Math.max(1e-9,ymax-ymin);
  lastBounds={xmin,xmax,ymin,ymax};
  const sx=x=>pad+(x-xmin)/dx*(W-pad*2);
  const sy=y=>H-pad-(y-ymin)/dy*(H-pad*2);
  for(let g=0;g<=4;g++){
    const gx=pad+g*(W-pad*2)/4,gy=pad+g*(H-pad*2)/4;
    svg.appendChild(el('line',{x1:gx,y1:pad,x2:gx,y2:H-pad,stroke:'var(--border)','stroke-width':1}));
    svg.appendChild(el('line',{x1:pad,y1:gy,x2:W-pad,y2:gy,stroke:'var(--border)','stroke-width':1}));
    const tx=el('text',{x:gx,y:H-pad+16,'text-anchor':'middle',fill:'var(--muted)','font-size':10,'font-family':'var(--mono)'});
    tx.textContent=(xmin+dx*g/4).toFixed(2);svg.appendChild(tx);
    const ty=el('text',{x:pad-6,y:gy+3,'text-anchor':'end',fill:'var(--muted)','font-size':10,'font-family':'var(--mono)'});
    ty.textContent=(ymax-dy*g/4).toFixed(2);svg.appendChild(ty);
  }
  if(ymin<0&&ymax>0)svg.appendChild(el('line',{x1:pad,y1:sy(0),x2:W-pad,y2:sy(0),stroke:'var(--muted)','stroke-width':1.5,'stroke-dasharray':'3 3'}));
  if(xmin<0&&xmax>0)svg.appendChild(el('line',{x1:sx(0),y1:pad,x2:sx(0),y2:H-pad,stroke:'var(--muted)','stroke-width':1.5,'stroke-dasharray':'3 3'}));
  let d='',penDown=false;
  pts.forEach(([x,y])=>{if(!isFinite(y)){penDown=false;return;}d+=(penDown?'L':'M')+sx(x).toFixed(1)+','+sy(y).toFixed(1)+' ';penDown=true;});
  svg.appendChild(el('path',{d,fill:'none',stroke:'var(--accent)','stroke-width':2}));
  if(mode==='csv')valid.forEach(([x,y])=>svg.appendChild(el('circle',{cx:sx(x),cy:sy(y),r:3.5,fill:'var(--accent)'})));
}
svg.addEventListener('mousemove',e=>{
  const r=svg.getBoundingClientRect();
  const px=(e.clientX-r.left)*(760/r.width),py=(e.clientY-r.top)*(360/r.height);
  const {xmin,xmax,ymin,ymax}=lastBounds;
  const x=xmin+(px-42)/(760-84)*(xmax-xmin);
  const y=ymax-(py-42)/(360-84)*(ymax-ymin);
  coordEl.textContent='x='+x.toFixed(2)+'  y='+y.toFixed(2);
});
document.getElementById('pl-mode-fn').addEventListener('click',()=>{mode='fn';csvPanel.style.display='none';exprEl.style.display='';document.getElementById('pl-mode-fn').classList.add('active');document.getElementById('pl-mode-csv').classList.remove('active');draw();});
document.getElementById('pl-mode-csv').addEventListener('click',()=>{mode='csv';csvPanel.style.display='';exprEl.style.display='none';document.getElementById('pl-mode-csv').classList.add('active');document.getElementById('pl-mode-fn').classList.remove('active');draw();});
[exprEl,csvEl,document.getElementById('pl-xmin'),document.getElementById('pl-xmax')].forEach(n=>n.addEventListener('input',draw));
window.__yaverReset=()=>{exprEl.value=DEF_EXPR;document.getElementById('pl-xmin').value='-10';document.getElementById('pl-xmax').value='10';draw();};
draw();
)JS";

    return build_tool_shell("svg-canvas-plotter", "SVG Math & CSV Plotter", body, css, js);
}

std::string render_kanban_scratchpad() {
    const std::string css = R"CSS(
.board{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;flex:1}
.col{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:10px;display:flex;flex-direction:column;gap:8px;min-height:240px}
.card{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:8px;display:flex;flex-direction:column;gap:6px}
.card-title{font-weight:500;word-break:break-word}
.prio{font-family:var(--mono);font-size:10px;padding:1px 5px;border-radius:3px;border:1px solid var(--border);align-self:flex-start}
.prio-high{color:var(--bad);border-color:var(--bad)}
.prio-med{color:var(--warn);border-color:var(--warn)}
.prio-low{color:var(--ok);border-color:var(--ok)}
@media (max-width:720px){.board{grid-template-columns:1fr}}
)CSS";

    const std::string body = R"HTML(
<div class="row">
  <input id="sample-input" placeholder="New task title..." style="flex:2;min-width:180px">
  <select id="kb-prio"><option value="med">Med</option><option value="high">High</option><option value="low">Low</option></select>
  <button id="kb-add" class="primary">Add Card</button>
  <button id="kb-md">Copy Markdown</button>
</div>
<div class="board" id="kb-board"></div>
)HTML";

    const std::string js = R"JS(
const INIT=[
  {id:1,col:0,prio:'high',title:'Verify offline CSP headers'},
  {id:2,col:1,prio:'med',title:'Review Library04K prefetch hits'},
  {id:3,col:2,prio:'low',title:'Build C++20 knowledge module'}
];
const COLS=['Todo','Doing','Done'];
let cards=INIT.map(c=>({...c})),nextId=4;
const board=document.getElementById('kb-board');
function render(){
  board.textContent='';
  COLS.forEach((name,ci)=>{
    const col=document.createElement('div');col.className='col';
    const items=cards.filter(c=>c.col===ci);
    const hdr=document.createElement('div');hdr.className='row';hdr.style.justifyContent='space-between';
    const lbl=document.createElement('span');lbl.className='label';lbl.textContent=name;
    const cnt=document.createElement('span');cnt.className='badge';cnt.textContent=String(items.length);
    hdr.appendChild(lbl);hdr.appendChild(cnt);col.appendChild(hdr);
    items.forEach(c=>{
      const card=document.createElement('div');card.className='card';
      const p=document.createElement('span');p.className='prio prio-'+c.prio;p.textContent=c.prio.toUpperCase();
      const t=document.createElement('div');t.className='card-title';t.textContent=c.title;
      const acts=document.createElement('div');acts.className='row';
      if(ci>0){const l=document.createElement('button');l.textContent='<-';l.addEventListener('click',()=>{c.col--;render();});acts.appendChild(l);}
      if(ci<2){const r=document.createElement('button');r.textContent='->';r.addEventListener('click',()=>{c.col++;render();});acts.appendChild(r);}
      const del=document.createElement('button');del.textContent='Remove';del.addEventListener('click',()=>{cards=cards.filter(x=>x.id!==c.id);render();});
      acts.appendChild(del);
      card.appendChild(p);card.appendChild(t);card.appendChild(acts);col.appendChild(card);
    });
    board.appendChild(col);
  });
}
function add(){
  const inp=document.getElementById('sample-input');
  const title=inp.value.trim();if(!title)return;
  cards.push({id:nextId++,col:0,prio:document.getElementById('kb-prio').value,title});
  inp.value='';render();
}
document.getElementById('kb-add').addEventListener('click',add);
document.getElementById('sample-input').addEventListener('keydown',e=>{if(e.key==='Enter')add();});
document.getElementById('kb-md').addEventListener('click',()=>{
  const md=COLS.map((name,ci)=>'## '+name+'\n'+cards.filter(c=>c.col===ci).map(c=>'- ['+(ci===2?'x':' ')+'] ('+c.prio+') '+c.title).join('\n')).join('\n\n');
  window.__yaverCopy(md,'Copied Markdown');
});
window.__yaverReset=()=>{cards=INIT.map(c=>({...c}));nextId=4;render();};
render();
)JS";

    return build_tool_shell("kanban-scratchpad", "Kanban Scratchpad", body, css, js);
}

std::string render_cron_chmod_calc(std::string_view sample) {
    const std::string init_cron = (sample.empty() ? "*/15 9-17 * * 1-5" : std::string(sample));

    const std::string css = R"CSS(
.matrix{display:grid;grid-template-columns:80px repeat(3,1fr);gap:6px;align-items:center;font-family:var(--mono)}
.matrix-hd{font-size:11px;color:var(--muted);text-align:center;font-weight:600}
.chk-cell{display:flex;justify-content:center;align-items:center;background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:6px;cursor:pointer}
.runs{font-family:var(--mono);font-size:12px;background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:8px}
)CSS";

    std::string body =
        "<div class=\"panel\">"
        "<span class=\"label\">5-Field Linux Cron Explainer (min hour dom mon dow)</span>"
        "<div class=\"row\">"
        "<input id=\"sample-input\" value=\"" + escape_html(init_cron) + "\" style=\"flex:1;min-width:180px\">"
        "<button data-cron=\"*/15 * * * *\">Every 15m</button>"
        "<button data-cron=\"0 9 * * 1-5\">Weekdays 09:00</button>"
        "<button data-cron=\"0 0 1 * *\">Monthly</button>"
        "</div>"
        "<div id=\"cr-desc\" class=\"ok\"></div>"
        "<div id=\"cr-err\" class=\"err\"></div>"
        "<div class=\"runs\" id=\"cr-runs\"></div>"
        "</div>"
        "<div class=\"panel\">"
        "<span class=\"label\">chmod Octal / Symbolic Matrix</span>"
        "<div class=\"row\">"
        "<label>Octal <input id=\"cm-oct\" value=\"0755\" style=\"width:72px\"></label>"
        "<label>Symbolic <input id=\"cm-sym\" value=\"rwxr-xr-x\" style=\"width:110px\"></label>"
        "<button id=\"cm-copy\" class=\"primary\">Copy Command</button>"
        "</div>"
        "<div class=\"matrix\" id=\"cm-mat\"></div>"
        "<div class=\"mono muted\" id=\"cm-cmd\">chmod 0755 path/to/file</div>"
        "</div>";

    std::string js = "const DEF_CRON=\"" + escape_js_string(init_cron) + "\";";
    js += R"JS(
const cronIn=document.getElementById('sample-input'),crDesc=document.getElementById('cr-desc'),crErr=document.getElementById('cr-err'),crRuns=document.getElementById('cr-runs');
function expandField(f,min,max){
  const set=new Set();
  for(const part of f.split(',')){
    let step=1,range=part;
    if(part.includes('/')){const sp=part.split('/');if(sp.length!==2)throw new Error('Bad step: '+part);range=sp[0];step=Number(sp[1]);if(!Number.isInteger(step)||step<=0)throw new Error('Bad step value');}
    let a=min,b=max;
    if(range!=='*'){
      if(range.includes('-')){const r=range.split('-').map(Number);if(r.length!==2||!r.every(Number.isInteger))throw new Error('Bad range: '+range);a=r[0];b=r[1];}
      else{const n=Number(range);if(!Number.isInteger(n))throw new Error('Bad value: '+range);a=b=n;}
    }
    if(a<min||b>max||a>b)throw new Error('Out of range: '+part);
    for(let v=a;v<=b;v+=step)set.add(v);
  }
  return set;
}
function explainCron(){
  crErr.textContent='';crDesc.textContent='';crRuns.textContent='';
  const parts=cronIn.value.trim().split(/\s+/);
  if(parts.length!==5){crErr.textContent='Expected exactly 5 fields: min hour dom mon dow';return;}
  try{
    const mins=expandField(parts[0],0,59),hrs=expandField(parts[1],0,23),doms=expandField(parts[2],1,31),mons=expandField(parts[3],1,12),dows=expandField(parts[4],0,6);
    crDesc.textContent='Runs at min ['+parts[0]+'], hour ['+parts[1]+'], day ['+parts[2]+'], month ['+parts[3]+'], weekday ['+parts[4]+']';
    const d=new Date();d.setUTCSeconds(0,0);d.setUTCMinutes(d.getUTCMinutes()+1);
    const found=[];let guard=0;
    while(found.length<5&&guard<200000){
      guard++;
      if(mons.has(d.getUTCMonth()+1)&&doms.has(d.getUTCDate())&&dows.has(d.getUTCDay())&&hrs.has(d.getUTCHours())&&mins.has(d.getUTCMinutes())){
        found.push(d.toISOString().replace('T',' ').slice(0,16)+' UTC');
      }
      d.setUTCMinutes(d.getUTCMinutes()+1);
    }
    crRuns.textContent=found.length?('Next runs:\n'+found.join('\n')):'No matching run found within scan window.';
  }catch(e){crErr.textContent=e.message;}
}
cronIn.addEventListener('input',explainCron);
document.querySelectorAll('[data-cron]').forEach(b=>b.addEventListener('click',()=>{cronIn.value=b.dataset.cron;explainCron();}));
const mat=document.getElementById('cm-mat'),octIn=document.getElementById('cm-oct'),symIn=document.getElementById('cm-sym'),cmdEl=document.getElementById('cm-cmd');
let mode=0o755;
function buildMatrix(){
  mat.textContent='';
  ['','Read (4)','Write (2)','Exec (1)'].forEach(h=>{const d=document.createElement('div');d.className='matrix-hd';d.textContent=h;mat.appendChild(d);});
  [['Owner',6],['Group',3],['Other',0]].forEach(([lbl,sh])=>{
    const n=document.createElement('div');n.textContent=lbl;mat.appendChild(n);
    [4,2,1].forEach(bit=>{
      const lb=document.createElement('label');lb.className='chk-cell';
      const cb=document.createElement('input');cb.type='checkbox';cb.checked=((mode>>sh)&bit)!==0;
      cb.addEventListener('change',()=>{if(cb.checked)mode|=(bit<<sh);else mode&=~(bit<<sh);syncChmod();});
      lb.appendChild(cb);mat.appendChild(lb);
    });
  });
}
function syncChmod(){
  const o=mode.toString(8).padStart(4,'0');
  let sym='';
  [6,3,0].forEach(sh=>{sym+=((mode>>sh)&4)?'r':'-';sym+=((mode>>sh)&2)?'w':'-';sym+=((mode>>sh)&1)?'x':'-';});
  octIn.value=o;symIn.value=sym;cmdEl.textContent='chmod '+o+' path/to/file';
  buildMatrix();
}
octIn.addEventListener('input',()=>{const s=octIn.value.trim();if(/^[0-7]{3,4}$/.test(s)){mode=parseInt(s,8)&0o777;syncChmod();}});
symIn.addEventListener('input',()=>{const s=symIn.value.trim();if(/^[r-][w-][x-][r-][w-][x-][r-][w-][x-]$/.test(s)){
  let m=0;for(let i=0;i<9;i++){if(s[i]!=='-')m|=(1<<(8-i));}mode=m;syncChmod();
}});
document.getElementById('cm-copy').addEventListener('click',()=>window.__yaverCopy(cmdEl.textContent,'Copied command'));
window.__yaverReset=()=>{cronIn.value=DEF_CRON;mode=0o755;explainCron();syncChmod();};
explainCron();syncChmod();
)JS";

    return build_tool_shell("cron-chmod-calc", "Cron & chmod Calculator", body, css, js);
}

std::string render_scratchpad_fallback(std::string_view prompt, std::string_view sample) {
    const std::string init_text = sample.empty() ? std::string(prompt) : std::string(sample);
    const std::string body =
        "<div class=\"panel\" style=\"flex:1\">"
        "<div class=\"row\" style=\"justify-content:space-between\">"
        "<span class=\"label\">Ephemeral Scratchpad</span>"
        "<div class=\"row\"><button id=\"sp-copy\" class=\"primary\">Copy</button></div>"
        "</div>"
        "<textarea id=\"sample-input\" rows=\"14\" spellcheck=\"false\">" + escape_html(init_text) + "</textarea>"
        "<div class=\"stats\">"
        "<div class=\"stat\">Chars: <b id=\"sp-c\">0</b></div>"
        "<div class=\"stat\">Words: <b id=\"sp-w\">0</b></div>"
        "<div class=\"stat\">Lines: <b id=\"sp-l\">0</b></div>"
        "</div></div>";
    std::string js = "const DEFAULT_TEXT=\"" + escape_js_string(init_text) + "\";";
    js += R"JS(
const inp=document.getElementById('sample-input');
function upd(){
  const v=inp.value;
  document.getElementById('sp-c').textContent=String(v.length);
  document.getElementById('sp-w').textContent=String((v.trim().match(/\S+/g)||[]).length);
  document.getElementById('sp-l').textContent=String(v?v.split('\n').length:0);
}
inp.addEventListener('input',upd);
document.getElementById('sp-copy').addEventListener('click',()=>window.__yaverCopy(inp.value,'Copied scratchpad'));
window.__yaverReset=()=>{inp.value=DEFAULT_TEXT;upd();};
upd();
)JS";
    return build_tool_shell("scratchpad-shell", "YAVER Ephemeral Scratchpad", body, "", js);
}

struct TemplateSpec {
    CuratedTemplateInfo info;
    std::vector<std::string> phrases;
    std::string (*render)(std::string_view sample);
};

std::string render_color_wrap(std::string_view) { return render_color_oklch_lab(); }
std::string render_timer_wrap(std::string_view) { return render_timer_pomodoro(); }
std::string render_kanban_wrap(std::string_view) { return render_kanban_scratchpad(); }

const std::vector<TemplateSpec>& get_specs() {
    static const std::vector<TemplateSpec> kSpecs = {
        {{"capital-highlighter", "Capital Letter Highlighter", "text",
          "Live uppercase / capital letter highlighter with stats, color palettes, word filter, and case converters.",
          {"capital", "uppercase", "highlight", "highlighter", "letter", "letters", "caps", "case", "inspector"}, 880, 620},
         {"capital letter", "capital letters", "highlight capital", "uppercase letter", "uppercase letters", "only words with capitals", "letter highlighter"},
         render_capital_highlighter},

        {{"regex-lab", "RegExp Lab", "dev",
          "Interactive JS RegExp tester with live match highlighting, flags, capture group table, and replace preview.",
          {"regex", "regexp", "pattern", "capture", "match", "replace", "expression"}, 940, 660},
         {"regex tester", "regex lab", "regular expression", "capture group", "match highlighter"},
         render_regex_lab},

        {{"json-explorer", "JSON Explorer", "data",
          "JSON formatter, minifier, validator with line/col error locator, and collapsible tree viewer.",
          {"json", "formatter", "format", "minify", "minifier", "validator", "validate", "tree", "prettify"}, 900, 640},
         {"json formatter", "json viewer", "json explorer", "json validator", "pretty print json", "minify json"},
         render_json_explorer},

        {{"text-diff", "Text Diff Viewer", "text",
          "LCS line-by-line diff viewer with addition/removal highlights, line numbers, and hunk counters.",
          {"diff", "compare", "comparison", "patch", "lcs", "changes", "side-by-side"}, 920, 680},
         {"text diff", "diff viewer", "compare text", "line by line diff", "lcs diff"},
         render_text_diff},

        {{"color-oklch-lab", "Color & OKLCH Contrast Lab", "design",
          "Hex/RGB/HSL/OKLCH color converter, WCAG AA/AAA contrast checker, and clickable tint/shade ramp.",
          {"color", "colour", "hex", "rgb", "hsl", "oklch", "contrast", "wcag", "palette", "swatch", "tint", "shade"}, 880, 640},
         {"color converter", "color picker", "wcag contrast", "oklch", "contrast ratio", "tint shade"},
         render_color_wrap},

        {{"markdown-preview", "Markdown Preview", "writing",
          "Split-pane offline Markdown renderer with word count, reading time, and safe link sanitization.",
          {"markdown", "md", "preview", "editor", "split-pane", "reading"}, 940, 640},
         {"markdown preview", "markdown editor", "render markdown", "md preview"},
         render_markdown_preview},

        {{"csv-table-lab", "CSV / TSV Table Lab", "data",
          "CSV/TSV parser into a sortable, filterable table with per-column numeric min/max/mean statistics.",
          {"csv", "tsv", "table", "spreadsheet", "sort", "filter", "column", "dataset"}, 940, 660},
         {"csv viewer", "csv table", "tsv viewer", "csv parser", "csv lab"},
         render_csv_table_lab},

        {{"unit-base-converter", "Base, Encoding & Time Converter", "dev",
          "Base64/URL encoder-decoder, BigInt Hex/Dec/Bin/Oct converter, and Unix epoch <-> ISO-8601 converter.",
          {"base64", "urlencode", "url", "encode", "decode", "hex", "binary", "octal", "decimal", "radix", "epoch", "unix", "timestamp", "iso"}, 880, 620},
         {"base64 encode", "base64 decode", "url encode", "unix epoch", "timestamp converter", "hex to dec", "base converter", "binary converter"},
         render_unit_base_converter},

        {{"timer-pomodoro", "Timer & Pomodoro", "productivity",
          "Countdown timer, Pomodoro 25/5 cycle, and stopwatch with SVG progress ring, laps, and Web Audio chime.",
          {"timer", "pomodoro", "countdown", "stopwatch", "lap", "alarm", "chime", "focus"}, 640, 620},
         {"pomodoro timer", "countdown timer", "focus timer", "stopwatch"},
         render_timer_wrap},

        {{"svg-canvas-plotter", "SVG Math & CSV Plotter", "math",
          "Safe math expression y=f(x) and CSV X,Y plotter rendered into crisp interactive SVG with hover coordinates.",
          {"plot", "plotter", "graph", "chart", "svg", "curve", "sin", "cos", "function", "math", "scatter"}, 900, 620},
         {"plot function", "math plotter", "svg plot", "graph plotter", "xy plot", "scatter plot"},
         render_svg_canvas_plotter},

        {{"kanban-scratchpad", "Kanban Scratchpad", "productivity",
          "3-column Todo/Doing/Done ephemeral task board with priority tags and Copy Markdown export.",
          {"kanban", "board", "todo", "doing", "done", "task", "tasks", "cards", "checklist"}, 920, 620},
         {"kanban board", "task board", "todo board", "todo list"},
         render_kanban_wrap},

        {{"cron-chmod-calc", "Cron & chmod Calculator", "sysadmin",
          "5-field Linux cron expression explainer with next run preview plus interactive chmod rwx/octal matrix.",
          {"cron", "crontab", "chmod", "permissions", "octal", "symbolic", "rwx", "schedule", "linux"}, 840, 640},
         {"cron explainer", "cron expression", "crontab", "chmod calculator", "file permissions", "permission matrix"},
         render_cron_chmod_calc},
    };
    return kSpecs;
}

int score_template(const TemplateSpec& spec,
                   std::string_view lower_prompt,
                   const std::vector<std::string>& tokens) {
    int score = 0;

    if (lower_prompt.find(spec.info.id) != std::string_view::npos) {
        score += 12;
    }
    for (const auto& phrase : spec.phrases) {
        if (lower_prompt.find(phrase) != std::string_view::npos) {
            score += 8;
        }
    }
    for (const auto& kw : spec.info.keywords) {
        if (contains_token(tokens, kw)) {
            score += 2;
        }
    }

    // Guard against false positives like "what is the capital of France?"
    if (spec.info.id == "capital-highlighter") {
        const bool has_text_cue =
            contains_token(tokens, "letter") || contains_token(tokens, "letters") ||
            contains_token(tokens, "uppercase") || contains_token(tokens, "highlight") ||
            contains_token(tokens, "highlighter") || contains_token(tokens, "caps") ||
            contains_token(tokens, "case") || contains_token(tokens, "lowercase") ||
            contains_token(tokens, "text") || contains_token(tokens, "word") ||
            contains_token(tokens, "words");
        if (!has_text_cue && score < 8) {
            score = 0;
        }
    }

    return score;
}

} // namespace

std::string PopupTemplateEngine::extract_sample_text(std::string_view prompt) {
    const std::string_view p = trim_ws(prompt);
    if (p.empty()) return {};

    auto clamp_ret = [](std::string_view sv) -> std::string {
        sv = trim_ws(sv);
        if (sv.size() > kMaxSampleBytes) sv = sv.substr(0, kMaxSampleBytes);
        return std::string(sv);
    };

    // 1. Triple-backtick fenced block
    const size_t fence = p.find("```");
    if (fence != std::string_view::npos) {
        size_t start = fence + 3;
        const size_t nl = p.find('\n', start);
        if (nl != std::string_view::npos && nl - start < 24) {
            start = nl + 1;
        }
        const size_t end = p.find("```", start);
        if (end != std::string_view::npos && end > start) {
            return clamp_ret(p.substr(start, end - start));
        }
    }

    // 2. Quoted text ("..." or '...') skipping apostrophe contractions
    for (const char q : {'"', '\''}) {
        size_t pos = 0;
        while ((pos = p.find(q, pos)) != std::string_view::npos) {
            if (q == '\'' && pos > 0 && std::isalnum(static_cast<unsigned char>(p[pos - 1]))) {
                ++pos;
                continue;
            }
            const size_t close = p.find(q, pos + 1);
            if (close != std::string_view::npos && close - (pos + 1) >= 2) {
                return clamp_ret(p.substr(pos + 1, close - (pos + 1)));
            }
            ++pos;
        }
    }

    // 3. Inline backticks `...`
    const size_t bt = p.find('`');
    if (bt != std::string_view::npos) {
        const size_t close = p.find('`', bt + 1);
        if (close != std::string_view::npos && close - (bt + 1) >= 2) {
            return clamp_ret(p.substr(bt + 1, close - (bt + 1)));
        }
    }

    // 4. Explicit marker phrases like "text: ...", "sample: ...", "for: ..."
    const std::string lower = to_lower_ascii(p);
    static constexpr std::string_view kMarkers[] = {
        "sample text:", "sample:", "text:", "input:", "string:", "expression:", "for:"
    };
    for (std::string_view m : kMarkers) {
        const size_t pos = lower.find(m);
        if (pos != std::string_view::npos) {
            const std::string_view after = trim_ws(p.substr(pos + m.size()));
            if (after.size() >= 2) {
                return clamp_ret(after);
            }
        }
    }

    return {};
}

std::string PopupTemplateEngine::harden_ephemeral_html(std::string_view raw_html,
                                                       std::string_view title) {
    const std::string cleaned = strip_unsafe_tags(raw_html);
    const std::string esc_title = escape_html(title.empty() ? "YAVER Ephemeral Tool" : title);

    auto find_open_tag = [](std::string_view lower_html, std::string_view tag) -> size_t {
        const std::string pat = "<" + std::string(tag);
        size_t pos = 0;
        while (pos < lower_html.size()) {
            const size_t cstart = lower_html.find("<!--", pos);
            const size_t hit = lower_html.find(pat, pos);
            if (hit == std::string_view::npos) return std::string_view::npos;
            if (cstart != std::string_view::npos && cstart < hit) {
                const size_t cend = lower_html.find("-->", cstart + 4);
                if (cend == std::string_view::npos) return std::string_view::npos;
                pos = cend + 3;
                continue;
            }
            const size_t after = hit + pat.size();
            if (after < lower_html.size()) {
                const char c = lower_html[after];
                if (c == '>' || c == '/' || std::isspace(static_cast<unsigned char>(c))) {
                    return hit;
                }
            }
            pos = after;
        }
        return std::string_view::npos;
    };

    const bool has_doctype = istarts_with(trim_ws(cleaned), "<!doctype");
    const std::string lower = to_lower_ascii(cleaned);
    const size_t head_pos = find_open_tag(lower, "head");
    const size_t html_pos = find_open_tag(lower, "html");
    const bool has_html_tag = (html_pos != std::string_view::npos);

    // Snippet mode: wrap cleanly into a complete strict-CSP document.
    if (!has_doctype && !has_html_tag) {
        std::string out;
        out.reserve(cleaned.size() + 384);
        out += "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">";
        out += "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
        out += kStrictOfflineCspMeta;
        out += "<title>" + esc_title + "</title></head><body>";
        out += cleaned;
        out += "</body></html>";
        return out;
    }

    // Full document mode: ensure doctype and inject strict CSP right inside <head>.
    std::string out;
    out.reserve(cleaned.size() + 320);

    if (!has_doctype) {
        out += "<!doctype html>";
    }

    if (head_pos != std::string_view::npos) {
        const size_t head_end = find_tag_end(cleaned, head_pos);
        if (head_end != std::string_view::npos) {
            out.append(cleaned.data(), head_end);
            out.append(kStrictOfflineCspMeta);
            out.append(cleaned.data() + head_end, cleaned.size() - head_end);
            return out;
        }
    }

    if (html_pos != std::string_view::npos) {
        const size_t html_end = find_tag_end(cleaned, html_pos);
        if (html_end != std::string_view::npos) {
            out.append(cleaned.data(), html_end);
            out += "<head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">";
            out.append(kStrictOfflineCspMeta);
            out += "<title>" + esc_title + "</title></head>";
            out.append(cleaned.data() + html_end, cleaned.size() - html_end);
            return out;
        }
    }

    out.append(kStrictOfflineCspMeta);
    out.append(cleaned);
    return out;
}

std::string PopupTemplateEngine::build_eval_js_patch(std::string_view tweak_instruction) {
    const std::string lower = to_lower_ascii(tweak_instruction);
    const std::string sample = extract_sample_text(tweak_instruction);

    std::string body;

    // 1. Theme tweak
    if (lower.find("light mode") != std::string::npos || lower.find("light theme") != std::string::npos ||
        lower.find("switch to light") != std::string::npos || lower.find("make it light") != std::string::npos) {
        body += "if(window.__yaverSetTheme)window.__yaverSetTheme('light');"
                "else document.documentElement.dataset.theme='light';";
    } else if (lower.find("dark mode") != std::string::npos || lower.find("dark theme") != std::string::npos ||
               lower.find("switch to dark") != std::string::npos || lower.find("make it dark") != std::string::npos) {
        body += "if(window.__yaverSetTheme)window.__yaverSetTheme('dark');"
                "else document.documentElement.dataset.theme='dark';";
    } else if (lower.find("toggle theme") != std::string::npos || lower.find("toggle mode") != std::string::npos) {
        body += "if(window.__yaverSetTheme)window.__yaverSetTheme('toggle');"
                "else document.documentElement.dataset.theme=document.documentElement.dataset.theme==='light'?'dark':'light';";
    }

    // 2. Highlight / accent color tweak (explicit #rrggbb wins over named color)
    std::string accent_hex;
    for (size_t i = 0; i + 6 < lower.size(); ++i) {
        if (lower[i] == '#') {
            bool ok = true;
            for (size_t j = 1; j <= 6; ++j) {
                if (!std::isxdigit(static_cast<unsigned char>(lower[i + j]))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                accent_hex = lower.substr(i, 7);
                break;
            }
        }
    }
    if (accent_hex.empty()) {
        if (lower.find("pink") != std::string::npos || lower.find("magenta") != std::string::npos ||
            lower.find("neon") != std::string::npos) accent_hex = "#FF2A9D";
        else if (lower.find("amber") != std::string::npos || lower.find("orange") != std::string::npos ||
                 lower.find("gold") != std::string::npos || lower.find("yellow") != std::string::npos) accent_hex = "#D97706";
        else if (lower.find("emerald") != std::string::npos || lower.find("green") != std::string::npos) accent_hex = "#059669";
        else if (lower.find("cyan") != std::string::npos || lower.find("teal") != std::string::npos ||
                 lower.find("blue") != std::string::npos) accent_hex = "#0891B2";
        else if (lower.find("red") != std::string::npos || lower.find("crimson") != std::string::npos) accent_hex = "#E11D48";
    }
    if (!accent_hex.empty()) {
        const std::string esc = escape_js_string(accent_hex);
        body += "if(window.__yaverSetAccent)window.__yaverSetAccent(\"" + esc + "\");"
                "else document.documentElement.style.setProperty('--accent',\"" + esc + "\");";
    }

    // 3. Font scaling
    if (lower.find("bigger") != std::string::npos || lower.find("larger") != std::string::npos ||
        lower.find("increase font") != std::string::npos || lower.find("zoom in") != std::string::npos ||
        lower.find("font up") != std::string::npos) {
        body += "if(window.__yaverSetFont)window.__yaverSetFont(2);"
                "else document.documentElement.style.fontSize='115%';";
    } else if (lower.find("smaller") != std::string::npos || lower.find("decrease font") != std::string::npos ||
               lower.find("zoom out") != std::string::npos || lower.find("font down") != std::string::npos) {
        body += "if(window.__yaverSetFont)window.__yaverSetFont(-2);"
                "else document.documentElement.style.fontSize='90%';";
    } else if (lower.find("reset font") != std::string::npos) {
        body += "if(window.__yaverSetFont)window.__yaverSetFont(0,13);";
    }

    // 4. Title update
    static constexpr std::string_view kTitleMarkers[] = {"title:", "rename to ", "heading:"};
    for (std::string_view m : kTitleMarkers) {
        const size_t pos = lower.find(m);
        if (pos != std::string_view::npos) {
            std::string_view val = trim_ws(tweak_instruction.substr(pos + m.size()));
            if (!val.empty() && (val.front() == '"' || val.front() == '\'')) {
                const char q = val.front();
                const size_t close = val.find(q, 1);
                if (close != std::string_view::npos) {
                    val = val.substr(1, close - 1);
                }
            }
            if (!val.empty()) {
                const std::string esc = escape_js_string(val.substr(0, std::min<size_t>(val.size(), 120)));
                body += "var _t=document.getElementById('tool-title')||document.querySelector('h1');"
                        "if(_t)_t.textContent=\"" + esc + "\";document.title=\"" + esc + "\";";
            }
            break;
        }
    }

    // 5. Filter toggle for capital-highlighter
    if (lower.find("only words with capitals") != std::string::npos ||
        lower.find("only capitals") != std::string::npos ||
        lower.find("filter capitals") != std::string::npos) {
        body += "var _ck=document.getElementById('chk-cap-only');"
                "if(_ck){_ck.checked=true;_ck.dispatchEvent(new Event('change'));}";
    } else if (lower.find("show all words") != std::string::npos ||
               lower.find("all words") != std::string::npos) {
        body += "var _ck=document.getElementById('chk-cap-only');"
                "if(_ck){_ck.checked=false;_ck.dispatchEvent(new Event('change'));}";
    }

    // 6. Sample text injection (only when tweak isn't solely a title rename)
    const bool is_title_only = (lower.find("title:") != std::string::npos ||
                                lower.find("rename to ") != std::string::npos ||
                                lower.find("heading:") != std::string::npos) &&
                               lower.find("text:") == std::string::npos &&
                               lower.find("sample:") == std::string::npos;
    if (!sample.empty() && !is_title_only) {
        const std::string esc = escape_js_string(sample);
        body += "var _inp=document.getElementById('sample-input')||document.querySelector('textarea');"
                "if(_inp){_inp.value=\"" + esc + "\";"
                "_inp.dispatchEvent(new Event('input',{bubbles:true}));}";
    }

    // 7. Reset
    if (lower == "reset" || lower.find("reset tool") != std::string::npos ||
        lower.find("restore default") != std::string::npos) {
        body += "if(window.__yaverReset)window.__yaverReset();";
    }

    if (body.empty()) {
        const std::string esc = escape_js_string(trim_ws(tweak_instruction).substr(0, 80));
        body = "if(window.__yaverToast)window.__yaverToast(\"No direct patch for: " + esc + "\");";
    }

    return "(function(){try{" + body + "}catch(e){}})();";
}

std::vector<CuratedTemplateInfo> PopupTemplateEngine::list_curated_templates() const {
    const auto& specs = get_specs();
    std::vector<CuratedTemplateInfo> out;
    out.reserve(specs.size());
    for (const auto& s : specs) {
        out.push_back(s.info);
    }
    return out;
}

bool PopupTemplateEngine::get_curated_template(std::string_view template_id,
                                               PopupRenderPlan& out) const {
    const auto& specs = get_specs();
    for (const auto& s : specs) {
        if (s.info.id == template_id) {
            out = PopupRenderPlan{};
            out.matched = true;
            out.template_id = s.info.id;
            out.title = s.info.title;
            out.html = s.render("");
            out.width = s.info.width;
            out.height = s.info.height;
            out.summary = s.info.summary;
            out.source_origin = "curated";
            return true;
        }
    }
    return false;
}

PopupRenderPlan PopupTemplateEngine::plan_popup(std::string_view prompt,
                                                const Library04K* lib) const {
    const std::string lower = to_lower_ascii(prompt);
    const std::vector<std::string> tokens = split_prompt_tokens(lower);
    const std::string sample = extract_sample_text(prompt);

    const auto& specs = get_specs();
    const TemplateSpec* best_spec = nullptr;
    int best_score = 0;

    for (const auto& spec : specs) {
        const int sc = score_template(spec, lower, tokens);
        if (sc > best_score) {
            best_score = sc;
            best_spec = &spec;
        }
    }

    // Pull Library04K template hits & reference IDs when loaded.
    std::vector<std::string> ref_ids;
    std::unordered_set<std::string> seen_ids;
    std::vector<KnowledgeHit> tpl_hits;
    if (lib && lib->is_loaded()) {
        tpl_hits = lib->list_templates(prompt, 5);
        for (const auto& h : tpl_hits) {
            if (!h.id.empty() && ref_ids.size() < 6 && seen_ids.insert(h.id).second) {
                ref_ids.push_back(h.id);
            }
        }
        SearchOptions opts;
        opts.top_k = 4;
        opts.include_snippet = false;
        const auto search_hits = lib->search(prompt, opts);
        for (const auto& h : search_hits) {
            if (!h.id.empty() && ref_ids.size() < 6 && seen_ids.insert(h.id).second) {
                ref_ids.push_back(h.id);
            }
        }
    }

    PopupRenderPlan plan;
    plan.reference_ids = std::move(ref_ids);

    // 1. Strong curated match (enriched with Library04K references if any).
    if (best_spec && best_score >= 4) {
        plan.matched = true;
        plan.template_id = best_spec->info.id;
        plan.title = best_spec->info.title;
        plan.html = best_spec->render(sample);
        plan.width = best_spec->info.width;
        plan.height = best_spec->info.height;
        plan.summary = best_spec->info.summary;
        plan.source_origin = plan.reference_ids.empty() ? "curated" : "hybrid";
        return plan;
    }

    // 2. Matching Library04K HTML template/component.
    if (lib && lib->is_loaded()) {
        for (const auto& h : tpl_hits) {
            if (!h.is_html_template || h.final_score < 0.25f) continue;
            std::string body;
            KnowledgeHit meta;
            if (lib->read_doc_by_index(h.doc_idx, body, &meta, kMaxLibDocBytes) && !body.empty()) {
                const std::string title = meta.title.empty() ? h.title : meta.title;
                plan.matched = true;
                plan.template_id = meta.id.empty() ? h.id : meta.id;
                plan.title = title.empty() ? "YAVER Library Tool" : title;
                plan.html = harden_ephemeral_html(body, plan.title);
                plan.width = 900;
                plan.height = 660;
                plan.summary = meta.summary.empty() ? h.summary : meta.summary;
                plan.source_origin = "library04k";
                return plan;
            }
        }
    }

    // 3. Fallback general interactive scratchpad shell.
    plan.matched = false;
    plan.template_id = "scratchpad-shell";
    plan.title = "YAVER Ephemeral Scratchpad";
    plan.html = render_scratchpad_fallback(prompt, sample);
    plan.width = 820;
    plan.height = 560;
    plan.summary = "Clean offline interactive scratchpad ready for prompt text or live tweaks.";
    plan.source_origin = plan.reference_ids.empty() ? "curated" : "hybrid";
    return plan;
}

} // namespace yaver::knowledge
