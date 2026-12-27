#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace yaver::tools {

struct DocumentResult {
    bool ok = false;
    std::string format;
    std::string metadata; // JSON summary string
    std::string content;
    bool truncated = false;
    std::string error;
};

struct DocReadOptions {
    size_t max_bytes = 65536;
    int page = 0; // 0 = all pages; >0 requests specific page when supported (e.g. PDF)
};

class DocReader {
public:
    static DocumentResult read(const std::string& path, const DocReadOptions& opts = {});

    static std::string detect_format(const std::string& path, std::string_view head_bytes);
    static std::string strip_html_to_text(std::string_view html);
    static std::string strip_xml_to_text(std::string_view xml, bool preserve_rows = false);
    static std::string strip_rtf_to_text(std::string_view rtf);
};

} // namespace yaver::tools
