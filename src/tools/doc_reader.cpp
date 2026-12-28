#include "tools/doc_reader.hpp"

#include "tools/mini_json.hpp"
#include "tools/proc_util.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sqlite3.h>
#include <sstream>
#include <vector>

namespace yaver::tools {

namespace fs = std::filesystem;

namespace {

inline char ascii_lower_ch(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ? static_cast<char>(u - 'A' + 'a') : static_cast<char>(u);
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower_ch(a[i]) != ascii_lower_ch(b[i])) return false;
    }
    return true;
}

inline size_t find_html_tag_gt(std::string_view html, size_t start) noexcept {
    char quote = 0;
    for (size_t j = start; j < html.size(); ++j) {
        const char c = html[j];
        if (quote != 0) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return j;
        }
    }
    // Unclosed quote in malformed HTML: fall back to raw '>' scan so rest of page isn't dropped.
    return html.find('>', start);
}

inline bool istarts_with_close_tag(std::string_view html, size_t pos, std::string_view tag_low) noexcept {
    if (pos + 2 + tag_low.size() > html.size()) return false;
    if (html[pos] != '<' || html[pos + 1] != '/') return false;
    for (size_t k = 0; k < tag_low.size(); ++k) {
        if (ascii_lower_ch(html[pos + 2 + k]) != tag_low[k]) return false;
    }
    if (pos + 2 + tag_low.size() == html.size()) return true;
    const unsigned char next = static_cast<unsigned char>(html[pos + 2 + tag_low.size()]);
    return next == '>' || next == '/' || std::isspace(next) != 0;
}

std::string lower_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
    }
    return out;
}

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    size_t b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    json::detail::append_utf8(out, cp);
}

std::string collapse_blank_lines(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    int nl_run = 0;
    bool line_has_nonspace = false;
    std::string line_buf;

    auto flush_line = [&]() {
        const std::string t = trim_ws(line_buf);
        line_buf.clear();
        if (t.empty()) {
            ++nl_run;
            if (!out.empty() && nl_run <= 1) {
                out.push_back('\n');
            }
        } else {
            nl_run = 0;
            out += t;
            out.push_back('\n');
        }
        line_has_nonspace = false;
    };

    for (char c : text) {
        if (c == '\r') continue;
        if (c == '\n') {
            flush_line();
        } else if (c == '\t') {
            if (line_has_nonspace) line_buf.push_back('\t');
        } else if (c == ' ') {
            if (!line_buf.empty() && line_buf.back() != ' ' && line_buf.back() != '\t') {
                line_buf.push_back(' ');
            }
        } else {
            line_buf.push_back(c);
            line_has_nonspace = true;
        }
    }
    if (!line_buf.empty()) flush_line();
    while (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

std::string decode_entity(std::string_view ent) {
    if (ent.empty()) return "";
    if (ent[0] == '#') {
        uint32_t cp = 0;
        if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
            for (size_t i = 2; i < ent.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(ent[i]);
                if (c >= '0' && c <= '9') cp = (cp << 4) | (c - '0');
                else if (c >= 'a' && c <= 'f') cp = (cp << 4) | (10u + c - 'a');
                else if (c >= 'A' && c <= 'F') cp = (cp << 4) | (10u + c - 'A');
                else return "";
            }
        } else {
            for (size_t i = 1; i < ent.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(ent[i]);
                if (c >= '0' && c <= '9') cp = cp * 10u + (c - '0');
                else return "";
            }
        }
        if (cp == 0 || cp > 0x10FFFFu) return "";
        std::string r;
        append_utf8_cp(r, cp);
        return r;
    }
    if (ent == "amp") return "&";
    if (ent == "lt") return "<";
    if (ent == "gt") return ">";
    if (ent == "quot") return "\"";
    if (ent == "apos") return "'";
    if (ent == "nbsp") return " ";
    if (ent == "mdash") return "\xe2\x80\x94";
    if (ent == "ndash") return "\xe2\x80\x93";
    if (ent == "hellip") return "\xe2\x80\xa6";
    if (ent == "copy") return "\xc2\xa9";
    if (ent == "rsquo" || ent == "lsquo") return "'";
    if (ent == "rdquo" || ent == "ldquo") return "\"";
    return "&" + std::string(ent) + ";";
}

std::string decode_entities_inline(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            const size_t semi = s.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 12) {
                out += decode_entity(s.substr(i + 1, semi - i - 1));
                i = semi;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

void truncate_result(DocumentResult& r, size_t max_bytes) {
    if (r.content.size() <= max_bytes) return;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(r.content[n]) & 0xC0u) == 0x80u) {
        --n;
    }
    r.content.resize(n);
    r.truncated = true;
}

std::string read_file_prefix(const std::string& path, size_t max_bytes, bool& truncated, uint64_t& file_size) {
    truncated = false;
    file_size = 0;
    std::error_code ec;
    file_size = fs::file_size(path, ec);
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    const size_t to_read = max_bytes + 1;
    std::string buf(to_read, '\0');
    in.read(buf.data(), static_cast<std::streamsize>(to_read));
    const size_t got = static_cast<size_t>(in.gcount());
    buf.resize(got);
    if (got > max_bytes) {
        buf.resize(max_bytes);
        truncated = true;
    }
    return buf;
}

std::string sanitize_text_controls(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\n' || c == '\r' || c == '\t' || c >= 0x20u) {
            out.push_back(static_cast<char>(c));
        } else if (c == 0) {
            out.push_back(' ');
        }
    }
    return out;
}

std::string make_meta_json(const std::string& format, uint64_t file_size, const json::Value::Object& extra = {}) {
    json::Value obj = json::Value::make_object();
    obj["format"] = format;
    obj["size_bytes"] = static_cast<double>(file_size);
    for (const auto& [k, v] : extra) obj[k] = v;
    return json::dump(obj);
}

std::string percent_encode_uri_path(const std::string& path) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(path.size() + 16);
    for (unsigned char c : path) {
        const bool safe = (c >= 'a' && c <= 'z') ||
                          (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') ||
                          c == '/' || c == '-' || c == '_' || c == '.' || c == '~';
        if (safe) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out;
}

std::string quote_sqlite_ident(const std::string& ident) {
    std::string out = "\"";
    for (char c : ident) {
        if (c == '"') out += "\"\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool looks_binary(std::string_view sample) {
    if (sample.empty()) return false;
    size_t nul_count = 0;
    size_t ctrl_count = 0;
    for (unsigned char c : sample) {
        if (c == 0) ++nul_count;
        else if (c < 0x09u || (c > 0x0Du && c < 0x20u)) ++ctrl_count;
    }
    if (nul_count > 0) return true;
    return (ctrl_count * 10 > sample.size());
}

std::string extract_printable_summary(std::string_view bytes, size_t max_chars) {
    std::string out;
    std::string run;
    size_t runs = 0;
    auto flush = [&]() {
        if (run.size() >= 4 && runs < 64 && out.size() < max_chars) {
            if (!out.empty()) out += " | ";
            out += run.substr(0, std::min<size_t>(run.size(), 80));
            ++runs;
        }
        run.clear();
    };
    for (unsigned char c : bytes) {
        if (c >= 0x20u && c <= 0x7Eu) {
            run.push_back(static_cast<char>(c));
        } else {
            flush();
        }
    }
    flush();
    if (out.size() > max_chars) out.resize(max_chars);
    return out;
}

int natural_slide_number(const std::string& name) {
    size_t i = name.size();
    while (i > 0 && name[i - 1] != '.') --i;
    if (i == 0) return 0;
    size_t end = i - 1;
    size_t start = end;
    while (start > 0 && std::isdigit(static_cast<unsigned char>(name[start - 1]))) --start;
    if (start == end) return 0;
    try { return std::stoi(name.substr(start, end - start)); } catch (...) { return 0; }
}

std::vector<std::string> parse_xlsx_shared_strings(std::string_view xml) {
    std::vector<std::string> out;
    size_t pos = 0;
    while ((pos = xml.find("<si", pos)) != std::string_view::npos) {
        const size_t open_end = xml.find('>', pos);
        if (open_end == std::string_view::npos) break;
        const size_t close = xml.find("</si>", open_end);
        if (close == std::string_view::npos) break;
        const std::string_view si_body = xml.substr(open_end + 1, close - open_end - 1);
        std::string combined;
        size_t tp = 0;
        while ((tp = si_body.find("<t", tp)) != std::string_view::npos) {
            const size_t gt = si_body.find('>', tp);
            if (gt == std::string_view::npos) break;
            if (gt > tp && si_body[gt - 1] == '/') {
                tp = gt + 1;
                continue;
            }
            const size_t tend = si_body.find("</t>", gt);
            if (tend == std::string_view::npos) break;
            combined += decode_entities_inline(si_body.substr(gt + 1, tend - gt - 1));
            tp = tend + 4;
        }
        out.push_back(std::move(combined));
        pos = close + 5;
    }
    return out;
}

std::string parse_xlsx_sheet_to_tsv(std::string_view xml, const std::vector<std::string>& shared) {
    std::string out;
    size_t rpos = 0;
    while ((rpos = xml.find("<row", rpos)) != std::string_view::npos) {
        const size_t rgt = xml.find('>', rpos);
        if (rgt == std::string_view::npos) break;
        if (rgt > rpos && xml[rgt - 1] == '/') {
            rpos = rgt + 1;
            continue;
        }
        const size_t rend = xml.find("</row>", rgt);
        if (rend == std::string_view::npos) break;
        const std::string_view row_body = xml.substr(rgt + 1, rend - rgt - 1);

        bool first_cell = true;
        size_t cpos = 0;
        while ((cpos = row_body.find("<c", cpos)) != std::string_view::npos) {
            if (cpos + 2 < row_body.size() &&
                !std::isspace(static_cast<unsigned char>(row_body[cpos + 2])) &&
                row_body[cpos + 2] != '>' && row_body[cpos + 2] != '/') {
                cpos += 2;
                continue;
            }
            const size_t cgt = row_body.find('>', cpos);
            if (cgt == std::string_view::npos) break;
            const std::string_view attrs = row_body.substr(cpos, cgt - cpos);
            const bool is_shared = (attrs.find("t=\"s\"") != std::string_view::npos) ||
                                   (attrs.find("t='s'") != std::string_view::npos);
            const bool is_inline = (attrs.find("t=\"inlineStr\"") != std::string_view::npos);
            if (row_body[cgt - 1] == '/') {
                cpos = cgt + 1;
                continue;
            }
            const size_t cend = row_body.find("</c>", cgt);
            if (cend == std::string_view::npos) break;
            const std::string_view cell_body = row_body.substr(cgt + 1, cend - cgt - 1);

            std::string val;
            if (is_inline) {
                const size_t tstart = cell_body.find("<t");
                if (tstart != std::string_view::npos) {
                    const size_t tgt = cell_body.find('>', tstart);
                    const size_t tend = (tgt != std::string_view::npos) ? cell_body.find("</t>", tgt) : std::string_view::npos;
                    if (tgt != std::string_view::npos && tend != std::string_view::npos) {
                        val = decode_entities_inline(cell_body.substr(tgt + 1, tend - tgt - 1));
                    }
                }
            } else {
                const size_t vstart = cell_body.find("<v>");
                if (vstart != std::string_view::npos) {
                    const size_t vend = cell_body.find("</v>", vstart + 3);
                    if (vend != std::string_view::npos) {
                        const std::string raw = decode_entities_inline(cell_body.substr(vstart + 3, vend - (vstart + 3)));
                        if (is_shared) {
                            try {
                                const size_t idx = static_cast<size_t>(std::stoul(raw));
                                val = idx < shared.size() ? shared[idx] : raw;
                            } catch (...) {
                                val = raw;
                            }
                        } else {
                            val = raw;
                        }
                    }
                }
            }
            if (!first_cell) out.push_back('\t');
            first_cell = false;
            out += val;
            cpos = cend + 4;
        }
        out.push_back('\n');
        rpos = rend + 6;
    }
    return out;
}

std::string unzip_extract_entry(const std::string& safe_path, const std::string& entry, size_t max_bytes) {
    if (entry.empty() || entry[0] == '-') return "";
    util::ExecOptions eo;
    eo.timeout_ms = 10000;
    eo.max_stdout_bytes = max_bytes;
    eo.max_stderr_bytes = 4096;
    const auto r = util::run_exec_capture({"unzip", "-p", safe_path, entry}, eo);
    if (!r.spawned || (r.exit_code != 0 && r.stdout_data.empty())) return "";
    return r.stdout_data;
}

std::vector<std::string> unzip_list_entries(const std::string& safe_path) {
    util::ExecOptions eo;
    eo.timeout_ms = 10000;
    eo.max_stdout_bytes = 256 * 1024;
    eo.max_stderr_bytes = 4096;
    const auto r = util::run_exec_capture({"unzip", "-Z1", safe_path}, eo);
    std::vector<std::string> entries;
    if (!r.spawned || r.stdout_data.empty()) return entries;
    std::istringstream iss(r.stdout_data);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) entries.push_back(std::move(line));
    }
    return entries;
}

std::string pdf_fallback_metadata(const std::string& path, uint64_t file_size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::string head(std::min<uint64_t>(file_size, 131072), '\0');
    in.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<size_t>(in.gcount()));

    std::string tail;
    if (file_size > 131072) {
        in.clear();
        const size_t tail_sz = static_cast<size_t>(std::min<uint64_t>(file_size, 65536));
        in.seekg(-static_cast<std::streamoff>(tail_sz), std::ios::end);
        tail.resize(tail_sz, '\0');
        in.read(tail.data(), static_cast<std::streamsize>(tail_sz));
        tail.resize(static_cast<size_t>(in.gcount()));
    }
    const std::string blob = head + "\n" + tail;

    std::ostringstream oss;
    const size_t nl = head.find_first_of("\r\n");
    if (nl != std::string::npos && head.rfind("%PDF-", 0) == 0) {
        oss << "PDF Header: " << head.substr(0, nl) << "\n";
    }
    oss << "File Size: " << file_size << " bytes\n";

    static const std::regex kCountRe(R"(/Count\s+(\d+))");
    int max_pages = 0;
    for (std::sregex_iterator it(blob.begin(), blob.end(), kCountRe), end; it != end; ++it) {
        try {
            max_pages = std::max(max_pages, std::stoi((*it)[1].str()));
        } catch (...) {}
    }
    if (max_pages > 0) oss << "Estimated Pages: " << max_pages << "\n";

    const char* keys[] = {"Title", "Author", "Subject", "Creator", "Producer"};
    for (const char* k : keys) {
        const std::regex re(std::string("/") + k + R"(\s*\(([^)]{0,200})\))");
        std::smatch m;
        if (std::regex_search(blob, m, re)) {
            oss << k << ": " << sanitize_text_controls(m[1].str()) << "\n";
        }
    }
    return oss.str();
}

DocumentResult read_sqlite_db(const std::string& path, uint64_t file_size, size_t max_bytes) {
    DocumentResult res;
    res.format = "sqlite";

    std::string abs_path = path;
    std::error_code ec;
    const auto canon = fs::absolute(path, ec);
    if (!ec) abs_path = canon.string();

    sqlite3* db = nullptr;
    const std::string uri_ro = "file:" + percent_encode_uri_path(abs_path) + "?mode=ro";
    int rc = sqlite3_open_v2(uri_ro.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
    if (rc != SQLITE_OK) {
        if (db) {
            sqlite3_close(db);
            db = nullptr;
        }
        const std::string uri_imm = uri_ro + "&immutable=1";
        rc = sqlite3_open_v2(uri_imm.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr);
    }
    if (rc != SQLITE_OK || !db) {
        res.error = db ? sqlite3_errmsg(db) : "failed to open sqlite db read-only";
        if (db) sqlite3_close(db);
        return res;
    }

    struct DbClose {
        sqlite3* d;
        ~DbClose() { if (d) sqlite3_close(d); }
    } closer{db};
    sqlite3_busy_timeout(db, 2000);

    std::vector<std::tuple<std::string, std::string, std::string>> objects;
    {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(
                db,
                "SELECT type, name, COALESCE(sql, '') FROM sqlite_master "
                "WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY type, name LIMIT 40;",
                -1, &stmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                auto cs = [&](int i) {
                    const unsigned char* p = sqlite3_column_text(stmt, i);
                    const int n = sqlite3_column_bytes(stmt, i);
                    return (p && n > 0) ? std::string(reinterpret_cast<const char*>(p), static_cast<size_t>(n)) : "";
                };
                objects.emplace_back(cs(0), cs(1), cs(2));
            }
            sqlite3_finalize(stmt);
        }
    }

    std::ostringstream oss;
    int tables_shown = 0;
    for (const auto& [type, name, sql] : objects) {
        oss << "== " << type << ": " << name << " ==\n";
        if (!sql.empty()) oss << sanitize_text_controls(sql) << "\n";
        if (type == "table" && tables_shown < 20) {
            const std::string qname = quote_sqlite_ident(name);
            sqlite3_stmt* cnt = nullptr;
            const std::string cnt_sql = "SELECT COUNT(*) FROM " + qname + ";";
            if (sqlite3_prepare_v2(db, cnt_sql.c_str(), -1, &cnt, nullptr) == SQLITE_OK) {
                if (sqlite3_step(cnt) == SQLITE_ROW) {
                    oss << "rows: " << sqlite3_column_int64(cnt, 0) << "\n";
                }
                sqlite3_finalize(cnt);
            }
            sqlite3_stmt* rows = nullptr;
            const std::string row_sql = "SELECT * FROM " + qname + " LIMIT 5;";
            if (sqlite3_prepare_v2(db, row_sql.c_str(), -1, &rows, nullptr) == SQLITE_OK) {
                const int cols = sqlite3_column_count(rows);
                for (int c = 0; c < cols; ++c) {
                    if (c > 0) oss << "\t";
                    const char* cn = sqlite3_column_name(rows, c);
                    oss << (cn ? cn : "?");
                }
                oss << "\n";
                while (sqlite3_step(rows) == SQLITE_ROW) {
                    for (int c = 0; c < cols; ++c) {
                        if (c > 0) oss << "\t";
                        const int ct = sqlite3_column_type(rows, c);
                        if (ct == SQLITE_NULL) {
                            oss << "NULL";
                        } else if (ct == SQLITE_BLOB) {
                            oss << "<blob " << sqlite3_column_bytes(rows, c) << " bytes>";
                        } else {
                            const unsigned char* p = sqlite3_column_text(rows, c);
                            const int n = sqlite3_column_bytes(rows, c);
                            if (p && n > 0) {
                                std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(std::min(n, 160)));
                                oss << sanitize_text_controls(s);
                                if (n > 160) oss << "...";
                            }
                        }
                    }
                    oss << "\n";
                }
                sqlite3_finalize(rows);
            }
            ++tables_shown;
        }
        oss << "\n";
        if (static_cast<size_t>(oss.tellp()) >= max_bytes) break;
    }

    json::Value::Object extra;
    extra["object_count"] = static_cast<int>(objects.size());
    extra["read_only"] = true;
    res.ok = true;
    res.metadata = make_meta_json("sqlite", file_size, extra);
    res.content = oss.str();
    truncate_result(res, max_bytes);
    return res;
}

DocumentResult read_zip_family(const std::string& path,
                               const std::string& detected,
                               uint64_t file_size,
                               size_t max_bytes) {
    DocumentResult res;
    res.format = detected;
    const std::string safe_path = util::safe_cli_path(path);
    const auto entries = unzip_list_entries(safe_path);
    if (entries.empty()) {
        res.error = "could not list zip archive entries";
        return res;
    }

    auto has_entry = [&](const std::string& target) {
        return std::find(entries.begin(), entries.end(), target) != entries.end();
    };

    // Refine format using archive contents if magic alone said "zip".
    std::string fmt = detected;
    if (fmt == "zip") {
        if (has_entry("word/document.xml")) fmt = "docx";
        else if (has_entry("xl/workbook.xml")) fmt = "xlsx";
        else if (has_entry("ppt/presentation.xml")) fmt = "pptx";
        else if (has_entry("mimetype")) {
            const std::string mt = trim_ws(unzip_extract_entry(safe_path, "mimetype", 256));
            if (mt.find("opendocument.text") != std::string::npos) fmt = "odt";
            else if (mt.find("opendocument.spreadsheet") != std::string::npos) fmt = "ods";
            else if (mt.find("opendocument.presentation") != std::string::npos) fmt = "odp";
            else if (mt.find("epub") != std::string::npos) fmt = "epub";
        } else if (has_entry("content.xml")) {
            fmt = "odt";
        }
    }
    res.format = fmt;

    std::string text;
    if (fmt == "docx" && has_entry("word/document.xml")) {
        const std::string xml = unzip_extract_entry(safe_path, "word/document.xml", std::max<size_t>(max_bytes * 8, 512 * 1024));
        text = DocReader::strip_xml_to_text(xml, false);
    } else if (fmt == "xlsx") {
        std::vector<std::string> shared;
        if (has_entry("xl/sharedStrings.xml")) {
            const std::string sxml = unzip_extract_entry(safe_path, "xl/sharedStrings.xml", 2 * 1024 * 1024);
            shared = parse_xlsx_shared_strings(sxml);
        }
        std::vector<std::string> sheets;
        for (const auto& e : entries) {
            if (e.rfind("xl/worksheets/sheet", 0) == 0 && e.size() > 4 && e.substr(e.size() - 4) == ".xml") {
                sheets.push_back(e);
            }
        }
        std::sort(sheets.begin(), sheets.end(), [](const std::string& a, const std::string& b) {
            return natural_slide_number(a) < natural_slide_number(b);
        });
        for (const auto& sh : sheets) {
            const std::string xml = unzip_extract_entry(safe_path, sh, 2 * 1024 * 1024);
            text += "=== " + sh + " ===\n" + parse_xlsx_sheet_to_tsv(xml, shared) + "\n";
            if (text.size() >= max_bytes) break;
        }
    } else if (fmt == "pptx") {
        std::vector<std::string> slides;
        for (const auto& e : entries) {
            if (e.rfind("ppt/slides/slide", 0) == 0 && e.size() > 4 && e.substr(e.size() - 4) == ".xml") {
                slides.push_back(e);
            }
        }
        std::sort(slides.begin(), slides.end(), [](const std::string& a, const std::string& b) {
            return natural_slide_number(a) < natural_slide_number(b);
        });
        for (const auto& sl : slides) {
            const std::string xml = unzip_extract_entry(safe_path, sl, 512 * 1024);
            text += "=== " + sl + " ===\n" + DocReader::strip_xml_to_text(xml, false) + "\n\n";
            if (text.size() >= max_bytes) break;
        }
    } else if ((fmt == "odt" || fmt == "ods" || fmt == "odp") && has_entry("content.xml")) {
        const std::string xml = unzip_extract_entry(safe_path, "content.xml", std::max<size_t>(max_bytes * 8, 512 * 1024));
        text = DocReader::strip_xml_to_text(xml, fmt == "ods");
    } else if (fmt == "epub") {
        std::vector<std::string> chapters;
        for (const auto& e : entries) {
            const std::string low = lower_str(e);
            if ((low.size() >= 6 && low.substr(low.size() - 6) == ".xhtml") ||
                (low.size() >= 5 && low.substr(low.size() - 5) == ".html") ||
                (low.size() >= 4 && low.substr(low.size() - 4) == ".htm")) {
                chapters.push_back(e);
            }
        }
        std::sort(chapters.begin(), chapters.end());
        for (const auto& ch : chapters) {
            const std::string html = unzip_extract_entry(safe_path, ch, 512 * 1024);
            text += "=== " + ch + " ===\n" + DocReader::strip_html_to_text(html) + "\n\n";
            if (text.size() >= max_bytes) break;
        }
    } else {
        std::ostringstream oss;
        for (size_t i = 0; i < entries.size() && i < 300; ++i) {
            oss << entries[i] << "\n";
        }
        if (entries.size() > 300) {
            oss << "... (" << (entries.size() - 300) << " more entries)\n";
        }
        text = oss.str();
    }

    json::Value::Object extra;
    extra["entry_count"] = static_cast<int>(entries.size());
    res.ok = true;
    res.metadata = make_meta_json(fmt, file_size, extra);
    res.content = std::move(text);
    truncate_result(res, max_bytes);
    return res;
}

} // namespace

std::string DocReader::detect_format(const std::string& path, std::string_view head) {
    // 1. Magic byte signatures first.
    if (head.size() >= 5 && head.substr(0, 5) == "%PDF-") return "pdf";
    if (head.size() >= 16 && head.substr(0, 16) == std::string_view("SQLite format 3\0", 16)) return "sqlite";
    if (head.size() >= 5 && head.substr(0, 5) == "{\\rtf") return "rtf";
    if (head.size() >= 4 && head.substr(0, 4) == "\x7f" "ELF") return "binary:elf";
    if (head.size() >= 8 && head.substr(0, 8) == "\x89PNG\r\n\x1a\n") return "binary:png";
    if (head.size() >= 3 && static_cast<unsigned char>(head[0]) == 0xFF &&
        static_cast<unsigned char>(head[1]) == 0xD8 && static_cast<unsigned char>(head[2]) == 0xFF) {
        return "binary:jpeg";
    }
    if (head.size() >= 6 && (head.substr(0, 6) == "GIF87a" || head.substr(0, 6) == "GIF89a")) return "binary:gif";
    if (head.size() >= 12 && head.substr(0, 4) == "RIFF") {
        const auto sub = head.substr(8, 4);
        if (sub == "WEBP") return "binary:webp";
        if (sub == "WAVE") return "binary:wav";
        if (sub == "AVI ") return "binary:avi";
        return "binary:riff";
    }
    if (head.size() >= 4 && head.substr(0, 4) == "fLaC") return "binary:flac";
    if (head.size() >= 4 && head.substr(0, 4) == "OggS") return "binary:ogg";
    if (head.size() >= 3 && head.substr(0, 3) == "ID3") return "binary:mp3";
    if (head.size() >= 8 && head.substr(4, 4) == "ftyp") return "binary:mp4";
    if (head.size() >= 4 && head.substr(0, 4) == std::string_view("\x00\x61\x73\x6d", 4)) return "binary:wasm";
    if (head.size() >= 2 && static_cast<unsigned char>(head[0]) == 0x1F &&
        static_cast<unsigned char>(head[1]) == 0x8B) {
        const std::string low = lower_str(path);
        if ((low.size() >= 7 && low.substr(low.size() - 7) == ".tar.gz") ||
            (low.size() >= 4 && low.substr(low.size() - 4) == ".tgz")) {
            return "tar.gz";
        }
        return "gzip";
    }
    if (head.size() >= 262 && head.substr(257, 5) == "ustar") return "tar";

    const std::string ext = lower_str(fs::path(path).extension().string());
    if (head.size() >= 4 && (head.substr(0, 4) == "PK\x03\x04" || head.substr(0, 4) == "PK\x05\x06")) {
        if (ext == ".docx") return "docx";
        if (ext == ".xlsx") return "xlsx";
        if (ext == ".pptx") return "pptx";
        if (ext == ".odt") return "odt";
        if (ext == ".ods") return "ods";
        if (ext == ".odp") return "odp";
        if (ext == ".epub") return "epub";
        return "zip";
    }

    if (looks_binary(head.substr(0, std::min<size_t>(head.size(), 4096)))) {
        return "binary";
    }

    // 2. Text / structured / code extensions.
    if (ext == ".md" || ext == ".markdown") return "markdown";
    if (ext == ".json" || ext == ".jsonl") return "json";
    if (ext == ".yaml" || ext == ".yml") return "yaml";
    if (ext == ".toml") return "toml";
    if (ext == ".ini" || ext == ".cfg" || ext == ".conf") return "ini";
    if (ext == ".csv") return "csv";
    if (ext == ".tsv") return "tsv";
    if (ext == ".html" || ext == ".htm" || ext == ".xhtml") return "html";
    if (ext == ".xml" || ext == ".svg" || ext == ".xsl") return "xml";
    if (ext == ".rtf") return "rtf";
    if (ext == ".pdf") return "pdf";
    if (ext == ".tar") return "tar";
    if (ext == ".db" || ext == ".sqlite" || ext == ".sqlite3") return "sqlite";

    static const std::map<std::string, const char*> kCodeExts = {
        {".c", "code:c"}, {".h", "code:c"}, {".cc", "code:cpp"}, {".cpp", "code:cpp"},
        {".cxx", "code:cpp"}, {".hpp", "code:cpp"}, {".hh", "code:cpp"},
        {".py", "code:python"}, {".rs", "code:rust"}, {".js", "code:js"}, {".jsx", "code:js"},
        {".ts", "code:ts"}, {".tsx", "code:ts"}, {".go", "code:go"}, {".sh", "code:bash"},
        {".bash", "code:bash"}, {".zsh", "code:bash"}, {".sql", "code:sql"}, {".java", "code:java"},
        {".kt", "code:kotlin"}, {".rb", "code:ruby"}, {".lua", "code:lua"}, {".zig", "code:zig"},
        {".css", "code:css"},
    };
    if (auto it = kCodeExts.find(ext); it != kCodeExts.end()) return it->second;

    const std::string low_head = lower_str(head.substr(0, std::min<size_t>(head.size(), 256)));
    if (low_head.find("<!doctype html") != std::string::npos || low_head.find("<html") != std::string::npos) {
        return "html";
    }
    if (low_head.find("<?xml") != std::string::npos) {
        return "xml";
    }
    return "text";
}

std::string DocReader::strip_html_to_text(std::string_view html) {
    std::string out;
    out.reserve(html.size());
    size_t i = 0;
    const size_t n = html.size();

    auto skip_until_close_tag = [&](std::string_view tag_low) {
        while (i < n) {
            const size_t lt = html.find('<', i);
            if (lt == std::string_view::npos) {
                i = n;
                return;
            }
            if (istarts_with_close_tag(html, lt, tag_low)) {
                const size_t gt = html.find('>', lt + 2 + tag_low.size());
                i = (gt == std::string_view::npos) ? n : gt + 1;
                return;
            }
            i = lt + 1;
        }
    };

    auto tag_eq = [](std::string_view raw_tag, std::string_view low_literal) noexcept {
        return iequals_ascii(raw_tag, low_literal);
    };

    while (i < n) {
        if (html[i] == '<') {
            if (i + 4 <= n && html.substr(i, 4) == "<!--") {
                const size_t end = html.find("-->", i + 4);
                i = (end == std::string_view::npos) ? n : end + 3;
                continue;
            }
            const size_t gt = find_html_tag_gt(html, i + 1);
            if (gt == std::string_view::npos) break;
            const std::string_view inner = html.substr(i + 1, gt - i - 1);
            i = gt + 1;

            bool closing = false;
            size_t tstart = 0;
            while (tstart < inner.size() && std::isspace(static_cast<unsigned char>(inner[tstart]))) ++tstart;
            if (tstart < inner.size() && inner[tstart] == '/') {
                closing = true;
                ++tstart;
            }
            size_t tend = tstart;
            while (tend < inner.size() &&
                   (std::isalnum(static_cast<unsigned char>(inner[tend])) || inner[tend] == '-')) {
                ++tend;
            }
            const std::string_view tag = inner.substr(tstart, tend - tstart);

            if (!closing) {
                if (tag_eq(tag, "script")) {
                    skip_until_close_tag("script");
                    continue;
                }
                if (tag_eq(tag, "style")) {
                    skip_until_close_tag("style");
                    continue;
                }
                if (tag_eq(tag, "noscript")) {
                    skip_until_close_tag("noscript");
                    continue;
                }
            }
            if (tag_eq(tag, "br") || tag_eq(tag, "hr") || tag_eq(tag, "p") || tag_eq(tag, "div") ||
                tag_eq(tag, "li") || tag_eq(tag, "tr") || tag_eq(tag, "section") ||
                tag_eq(tag, "article") || tag_eq(tag, "header") || tag_eq(tag, "footer") ||
                tag_eq(tag, "h1") || tag_eq(tag, "h2") || tag_eq(tag, "h3") ||
                tag_eq(tag, "h4") || tag_eq(tag, "h5") || tag_eq(tag, "h6") ||
                tag_eq(tag, "pre") || tag_eq(tag, "blockquote")) {
                out.push_back('\n');
            } else if (tag_eq(tag, "td") || tag_eq(tag, "th")) {
                if (!closing) out.push_back('\t');
            } else {
                out.push_back(' ');
            }
            continue;
        }
        if (html[i] == '&') {
            const size_t semi = html.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 12) {
                out += decode_entity(html.substr(i + 1, semi - i - 1));
                i = semi + 1;
                continue;
            }
        }
        out.push_back(html[i++]);
    }
    return collapse_blank_lines(out);
}

std::string DocReader::strip_xml_to_text(std::string_view xml, bool preserve_rows) {
    std::string out;
    out.reserve(xml.size());
    size_t i = 0;
    const size_t n = xml.size();
    while (i < n) {
        if (xml[i] == '<') {
            if (xml.substr(i, 9) == "<![CDATA[") {
                const size_t end = xml.find("]]>", i + 9);
                const size_t stop = (end == std::string_view::npos) ? n : end;
                out.append(xml.substr(i + 9, stop - (i + 9)));
                i = (end == std::string_view::npos) ? n : end + 3;
                continue;
            }
            if (xml.substr(i, 4) == "<!--") {
                const size_t end = xml.find("-->", i + 4);
                i = (end == std::string_view::npos) ? n : end + 3;
                continue;
            }
            if (xml.substr(i, 2) == "<?") {
                const size_t end = xml.find("?>", i + 2);
                i = (end == std::string_view::npos) ? n : end + 2;
                continue;
            }
            const size_t gt = xml.find('>', i + 1);
            if (gt == std::string_view::npos) break;
            std::string_view inner = xml.substr(i + 1, gt - i - 1);
            i = gt + 1;
            bool closing = !inner.empty() && inner[0] == '/';
            size_t tstart = closing ? 1 : 0;
            size_t tend = tstart;
            while (tend < inner.size() && !std::isspace(static_cast<unsigned char>(inner[tend])) && inner[tend] != '/') ++tend;
            const std::string tag = lower_str(inner.substr(tstart, tend - tstart));
            if (tag == "w:p" || tag == "a:p" || tag == "text:p" || tag == "text:h" ||
                tag == "w:br" || tag == "w:cr" || tag == "text:line-break" ||
                tag == "table:table-row" || tag == "row") {
                if (closing || tag == "w:br" || tag == "w:cr" || tag == "text:line-break") {
                    out.push_back('\n');
                }
            } else if (tag == "w:tab" || tag == "text:tab" ||
                       (preserve_rows && (tag == "table:table-cell" || tag == "c") && !closing)) {
                out.push_back('\t');
            }
            continue;
        }
        if (xml[i] == '&') {
            const size_t semi = xml.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 12) {
                out += decode_entity(xml.substr(i + 1, semi - i - 1));
                i = semi + 1;
                continue;
            }
        }
        out.push_back(xml[i++]);
    }
    return collapse_blank_lines(out);
}

std::string DocReader::strip_rtf_to_text(std::string_view rtf) {
    struct GroupState {
        bool skip = false;
        int uc = 1;
    };
    std::vector<GroupState> stack;
    stack.push_back({false, 1});
    std::string out;
    out.reserve(rtf.size());

    int skip_chars = 0;
    size_t i = 0;
    const size_t n = rtf.size();
    while (i < n) {
        const char c = rtf[i];
        if (c == '{') {
            stack.push_back(stack.back());
            if (i + 2 < n && rtf[i + 1] == '\\' && rtf[i + 2] == '*') {
                stack.back().skip = true;
            }
            ++i;
            continue;
        }
        if (c == '}') {
            if (stack.size() > 1) stack.pop_back();
            ++i;
            continue;
        }
        if (c == '\\') {
            ++i;
            if (i >= n) break;
            const char nc = rtf[i];
            if (nc == '\\' || nc == '{' || nc == '}') {
                if (!stack.back().skip && skip_chars == 0) out.push_back(nc);
                else if (skip_chars > 0) --skip_chars;
                ++i;
                continue;
            }
            if (nc == '\'') {
                if (i + 2 < n) {
                    auto hexv = [](unsigned char ch) -> int {
                        if (ch >= '0' && ch <= '9') return ch - '0';
                        if (ch >= 'a' && ch <= 'f') return 10 + ch - 'a';
                        if (ch >= 'A' && ch <= 'F') return 10 + ch - 'A';
                        return -1;
                    };
                    const int hi = hexv(static_cast<unsigned char>(rtf[i + 1]));
                    const int lo = hexv(static_cast<unsigned char>(rtf[i + 2]));
                    if (hi >= 0 && lo >= 0 && !stack.back().skip) {
                        const uint32_t byte = static_cast<uint32_t>((hi << 4) | lo);
                        if (skip_chars > 0) --skip_chars;
                        else append_utf8_cp(out, byte); // ISO-8859-1 / basic cp1252 subset
                    }
                    i += 3;
                } else {
                    ++i;
                }
                continue;
            }
            if (nc == '~') {
                if (!stack.back().skip) out.push_back(' ');
                ++i;
                continue;
            }
            if (nc == '-' || nc == '_') {
                if (nc == '_' && !stack.back().skip) out.push_back('-');
                ++i;
                continue;
            }
            if (nc == '\n' || nc == '\r') {
                if (!stack.back().skip) out.push_back('\n');
                ++i;
                continue;
            }
            if (!std::isalpha(static_cast<unsigned char>(nc))) {
                ++i;
                continue;
            }
            const size_t wstart = i;
            while (i < n && std::isalpha(static_cast<unsigned char>(rtf[i]))) ++i;
            const std::string word = lower_str(rtf.substr(wstart, i - wstart));

            bool has_num = false;
            int32_t num = 0;
            bool neg = false;
            if (i < n && rtf[i] == '-') {
                neg = true;
                ++i;
            }
            while (i < n && std::isdigit(static_cast<unsigned char>(rtf[i]))) {
                has_num = true;
                num = num * 10 + (rtf[i] - '0');
                ++i;
            }
            if (neg) num = -num;
            if (i < n && rtf[i] == ' ') ++i; // RTF delimiter space

            if (word == "fonttbl" || word == "colortbl" || word == "stylesheet" ||
                word == "info" || word == "pict" || word == "object" ||
                word == "header" || word == "footer" || word == "themedata" ||
                word == "colorschememapping" || word == "datastore") {
                stack.back().skip = true;
            } else if (word == "uc" && has_num) {
                stack.back().uc = std::clamp<int>(num, 0, 8);
            } else if (word == "u" && has_num) {
                if (!stack.back().skip) {
                    const uint32_t cp = num < 0 ? static_cast<uint32_t>(num + 65536) : static_cast<uint32_t>(num);
                    if (cp <= 0x10FFFFu) append_utf8_cp(out, cp);
                }
                skip_chars = stack.back().uc;
            } else if (!stack.back().skip) {
                if (word == "par" || word == "line" || word == "row") out.push_back('\n');
                else if (word == "tab" || word == "cell") out.push_back('\t');
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            ++i;
            continue;
        }
        if (!stack.back().skip) {
            if (skip_chars > 0) --skip_chars;
            else out.push_back(c);
        }
        ++i;
    }
    return collapse_blank_lines(out);
}

DocumentResult DocReader::read(const std::string& path, const DocReadOptions& opts) {
    DocumentResult res;
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) {
        res.error = "file not found: " + path;
        return res;
    }
    if (fs::is_directory(path, ec)) {
        res.error = "path is a directory: " + path;
        return res;
    }

    uint64_t file_size = 0;
    bool prefix_trunc = false;
    const std::string head = read_file_prefix(path, 8192, prefix_trunc, file_size);
    const std::string fmt = detect_format(path, head);
    const size_t max_b = opts.max_bytes > 0 ? opts.max_bytes : 65536;
    const std::string safe_path = util::safe_cli_path(path);

    if (fmt == "sqlite") {
        return read_sqlite_db(path, file_size, max_b);
    }

    if (fmt == "zip" || fmt == "docx" || fmt == "xlsx" || fmt == "pptx" ||
        fmt == "odt" || fmt == "ods" || fmt == "odp" || fmt == "epub") {
        return read_zip_family(path, fmt, file_size, max_b);
    }

    if (fmt == "pdf") {
        res.format = "pdf";
        std::vector<std::string> argv = {"pdftotext", "-layout"};
        if (opts.page > 0) {
            argv.push_back("-f");
            argv.push_back(std::to_string(opts.page));
            argv.push_back("-l");
            argv.push_back(std::to_string(opts.page));
        }
        argv.push_back("--");
        argv.push_back(safe_path);
        argv.push_back("-");

        util::ExecOptions eo;
        eo.timeout_ms = 10000;
        eo.max_stdout_bytes = max_b;
        eo.max_stderr_bytes = 4096;
        const auto pr = util::run_exec_capture(argv, eo);
        json::Value::Object extra;
        if (pr.spawned && pr.exit_code == 0 && !pr.stdout_data.empty()) {
            extra["extractor"] = "pdftotext";
            if (opts.page > 0) extra["page"] = opts.page;
            res.ok = true;
            res.content = pr.stdout_data;
            res.truncated = pr.stdout_truncated;
            res.metadata = make_meta_json("pdf", file_size, extra);
            return res;
        }
        // Fallback metadata reader if pdftotext fails or yields no text (e.g. scanned PDF).
        extra["extractor"] = "cpp_fallback_metadata";
        if (pr.timed_out) extra["pdftotext_timeout"] = true;
        res.ok = true;
        res.metadata = make_meta_json("pdf", file_size, extra);
        res.content = pdf_fallback_metadata(path, file_size);
        truncate_result(res, max_b);
        return res;
    }

    if (fmt == "tar" || fmt == "tar.gz") {
        res.format = fmt;
        util::ExecOptions eo;
        eo.timeout_ms = 10000;
        eo.max_stdout_bytes = max_b;
        eo.max_stderr_bytes = 4096;
        const std::vector<std::string> argv = (fmt == "tar.gz")
            ? std::vector<std::string>{"tar", "--force-local", "-tzf", safe_path}
            : std::vector<std::string>{"tar", "--force-local", "-tf", safe_path};
        const auto pr = util::run_exec_capture(argv, eo);
        if (!pr.spawned || pr.exit_code != 0) {
            res.error = "failed to list tar archive: " + trim_ws(pr.stderr_data);
            return res;
        }
        res.ok = true;
        res.content = sanitize_text_controls(pr.stdout_data);
        res.truncated = pr.stdout_truncated;
        res.metadata = make_meta_json(fmt, file_size);
        return res;
    }

    if (fmt == "gzip") {
        res.format = "gzip";
        util::ExecOptions eo;
        eo.timeout_ms = 10000;
        eo.max_stdout_bytes = max_b;
        eo.max_stderr_bytes = 4096;
        const auto pr = util::run_exec_capture({"gzip", "-dc", safe_path}, eo);
        if (!pr.spawned || (pr.exit_code != 0 && pr.stdout_data.empty())) {
            res.error = "failed to decompress gzip: " + trim_ws(pr.stderr_data);
            return res;
        }
        res.ok = true;
        res.truncated = pr.stdout_truncated;
        if (looks_binary(pr.stdout_data.substr(0, std::min<size_t>(pr.stdout_data.size(), 4096)))) {
            res.content = "[binary gzip payload]\nPrintable summary: " + extract_printable_summary(pr.stdout_data, 1024);
        } else {
            res.content = sanitize_text_controls(pr.stdout_data);
        }
        res.metadata = make_meta_json("gzip", file_size);
        return res;
    }

    if (fmt.rfind("binary", 0) == 0) {
        res.format = fmt;
        res.ok = true;
        std::string sample = read_file_prefix(path, std::min<size_t>(max_b, 65536), res.truncated, file_size);
        std::ostringstream oss;
        oss << "Binary file (" << fmt << "), " << file_size << " bytes.\n";
        const std::string summary = extract_printable_summary(sample, std::min<size_t>(max_b, 2048));
        if (!summary.empty()) {
            oss << "Printable summary: " << summary << "\n";
        } else {
            oss << "No printable ASCII strings found in prefix.\n";
        }
        res.metadata = make_meta_json(fmt, file_size);
        res.content = oss.str();
        truncate_result(res, max_b);
        return res;
    }

    // Text-based formats: read up to a larger bound for HTML/XML/RTF before stripping.
    const size_t raw_cap = (fmt == "html" || fmt == "xml" || fmt == "rtf")
        ? std::max<size_t>(max_b * 4, 262144)
        : max_b;
    bool raw_trunc = false;
    std::string raw = read_file_prefix(path, raw_cap, raw_trunc, file_size);
    res.format = fmt;
    res.truncated = raw_trunc;

    json::Value::Object extra;
    if (fmt == "html") {
        res.content = strip_html_to_text(raw);
    } else if (fmt == "xml") {
        res.content = strip_xml_to_text(raw, false);
    } else if (fmt == "rtf") {
        res.content = strip_rtf_to_text(raw);
    } else {
        res.content = sanitize_text_controls(raw);
        if (fmt == "json" && !raw_trunc) {
            json::Value parsed;
            std::string jerr;
            if (json::parse(raw, parsed, &jerr)) {
                extra["valid_json"] = true;
                if (parsed.is_object()) extra["key_count"] = static_cast<int>(parsed.as_object().size());
                else if (parsed.is_array()) extra["array_len"] = static_cast<int>(parsed.as_array().size());
            } else {
                extra["valid_json"] = false;
                extra["json_error"] = jerr;
            }
        } else if (fmt == "csv" || fmt == "tsv") {
            const char delim = (fmt == "tsv") ? '\t' : ',';
            size_t rows = 0;
            size_t cols = 0;
            std::istringstream iss(raw);
            std::string line;
            while (std::getline(iss, line)) {
                if (rows == 0 && !line.empty()) {
                    cols = 1 + static_cast<size_t>(std::count(line.begin(), line.end(), delim));
                }
                ++rows;
            }
            extra["rows_sampled"] = static_cast<int>(rows);
            extra["columns"] = static_cast<int>(cols);
        }
    }

    res.ok = true;
    truncate_result(res, max_b);
    res.metadata = make_meta_json(fmt, file_size, extra);
    return res;
}

} // namespace yaver::tools
