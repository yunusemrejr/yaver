#include "knowledge/bg_ml_supervisor.hpp"
#include "knowledge/cognitive_controller.hpp"
#include "knowledge/knowledge_ml.hpp"
#include "knowledge/library04k.hpp"
#include "knowledge/popup_templates.hpp"
#include "knowledge/yun_bridge.hpp"
#include "popup/popup_protocol.hpp"
#include <sqlite3.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace yaver::knowledge;

namespace {

int g_failed = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): "    \
                      << (msg) << "\n";                                                         \
            ++g_failed;                                                                         \
        }                                                                                       \
    } while (0)

void test_fnv_and_tokenizer() {
    CHECK(fnv1a_32("") == 2166136261u, "FNV-1a empty");
    CHECK(fnv1a_32("hello") == 0x4f9f2cabu, "FNV-1a hello");
    std::vector<std::string> toks;
    tokenize_knowledge_text("C++20 AVX2_FMA! a 123456789012345678901234567890 ok-test", toks);
    CHECK(toks.size() == 4, "Expected 4 tokens (dropped 1-char 'a' and >24-char token)");
    CHECK(toks[0] == "c++20", "Token 0 lowercase c++20");
    CHECK(toks[1] == "avx2_fma", "Token 1 avx2_fma");
    CHECK(toks[2] == "ok", "Token 2 ok");
    CHECK(toks[3] == "test", "Token 3 test");
}

void test_avx2_i8_parity() {
    for (int dim : {0, 1, 7, 15, 16, 31, 32, 64, 96, 127, 128, 255}) {
        std::vector<int8_t> a(static_cast<size_t>(dim));
        std::vector<int8_t> b(static_cast<size_t>(dim));
        for (int i = 0; i < dim; ++i) {
            a[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 37 + 13) % 255) - 127);
            b[static_cast<size_t>(i)] = static_cast<int8_t>(((i * 53 + 7) % 255) - 127);
        }
        const int32_t s = KnowledgeSemanticEncoder::dot_i8_i8_scalar(a.data(), b.data(), dim);
        const int32_t v = KnowledgeSemanticEncoder::dot_i8_i8_avx2(a.data(), b.data(), dim);
        CHECK(s == v, "AVX2 vs scalar int8 dot parity mismatch for dim=" + std::to_string(dim));
    }
}

void test_real_archive_and_recall() {
    const std::string ykb_path = "data/library04Kn0wledge.ykb";
    CHECK(fs::exists(ykb_path), "data/library04Kn0wledge.ykb must exist");

    Library04K lib;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = lib.load(ykb_path, &err);
    const double load_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    CHECK(ok, "Failed to load real .ykb: " + err);
    if (!ok) return;

    const LibraryStats st = lib.stats();
    std::printf("[TEST] Loaded %s in %.1f ms | size=%.2f MB (raw=%.2f MB, %.2fx) | "
                "docs=%u (wiki=%u, skill=%u, comp=%u, tpl=%u) | vocab=%u sem=%ud\n",
                st.path.c_str(), load_ms, st.file_bytes / 1e6, st.raw_total_bytes / 1e6,
                st.compression_ratio, st.doc_count, st.wiki_count, st.skill_count,
                st.component_count, st.template_count, st.vocab_size, st.sem_dim);

    CHECK(st.loaded, "stats.loaded");
    CHECK(st.public_safe, "Archive must be built with public_safe flag");
    CHECK(st.has_semantic_ml, "Archive must carry distilled semantic ML");
    CHECK(st.doc_count == st.wiki_count + st.skill_count + st.component_count + st.template_count,
          "Doc source counts must sum to doc_count");
    CHECK(st.wiki_count >= 2500, "Expected >=2500 yunwiki entries");
    CHECK(st.skill_count >= 400, "Expected >=400 deduplicated yunskills entries");
    CHECK(st.component_count >= 1600, "Expected >=1600 yuncomponents entries");
    CHECK(st.template_count >= 250, "Expected >=250 HTML templates");
    CHECK(st.file_bytes <= 16ULL * 1024 * 1024, "Archive must stay compact (<=16 MB)");

    // Verify full-corpus AVX2 vs scalar semantic scoring parity on real data
    const auto& enc = lib.semantic_encoder();
    CHECK(enc.valid(), "Semantic encoder valid");
    std::vector<float> qvec;
    CHECK(enc.encode_query("lock free ring buffer futex spin wait linux", qvec), "encode_query");
    std::vector<float> sc_avx, sc_scl;
    enc.score_all_docs(qvec.data(), sc_avx);
    enc.score_all_docs_scalar(qvec.data(), sc_scl);
    CHECK(sc_avx.size() == st.doc_count && sc_scl.size() == st.doc_count, "score vector size");
    float max_diff = 0.0f;
    for (size_t i = 0; i < sc_avx.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(sc_avx[i] - sc_scl[i]));
    }
    CHECK(max_diff < 1e-5f, "Real corpus AVX2 vs scalar score parity");

    // Hybrid search relevance + latency benchmark across diverse real queries
    struct QueryExpect {
        const char* query;
        const char* expect_substr;
    };
    const std::vector<QueryExpect> checks = {
        {"highlight capital uppercase letters in text", "capital"},
        {"memory leak RAII ownership smart pointers C++", "memory"},
        {"BM25 inverted index ranking search", "bm25"},
        {"WCAG color contrast oklch palette", "color"},
        {"futex mutex spinlock linux scheduler", "scheduler"},
        {"product quantization IVF PQ vector search", "quantization"},
        {"threejs shaders webgl lighting", "threejs"},
        {"regex pattern tester matcher highlight", "regex"},
    };

    int hits_top5 = 0;
    double total_ms = 0.0;
    for (const auto& tc : checks) {
        SearchOptions opts;
        opts.top_k = 5;
        opts.include_snippet = true;
        const auto q0 = std::chrono::steady_clock::now();
        const auto res = lib.search(tc.query, opts);
        const double qms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - q0)
                               .count();
        total_ms += qms;
        CHECK(!res.empty(), std::string("Non-empty search for: ") + tc.query);
        bool matched = false;
        for (const auto& h : res) {
            std::string hay = h.id + " " + h.title + " " + h.tags + " " + h.summary;
            for (char& c : hay) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (hay.find(tc.expect_substr) != std::string::npos) {
                matched = true;
                break;
            }
        }
        if (matched) ++hits_top5;
        std::printf("  [Q] %-48s -> top1=%-32s (score=%.3f bm25=%.2f sem=%.2f) %.2f ms %s\n",
                    tc.query, res.empty() ? "-" : res[0].id.c_str(),
                    res.empty() ? 0.0f : res[0].final_score,
                    res.empty() ? 0.0f : res[0].bm25_score,
                    res.empty() ? 0.0f : res[0].semantic_score,
                    qms, matched ? "OK" : "MISS");
    }
    const double avg_ms = total_ms / static_cast<double>(checks.size());
    std::printf("[TEST] Hybrid recall@5=%d/%zu | avg query latency=%.2f ms\n",
                hits_top5, checks.size(), avg_ms);
    CHECK(hits_top5 >= 7, "Expected >=7/8 top-5 relevance hits");
    CHECK(avg_ms < 25.0, "Expected fast search latency (<25 ms including block decode)");

    // Warm cache hit test & read_doc test
    std::string body1, body2;
    KnowledgeHit meta;
    CHECK(lib.read_doc("wiki:bm25", body1, &meta), "read_doc wiki:bm25");
    CHECK(!body1.empty() && body1.find("BM25") != std::string::npos, "wiki:bm25 content");
    const uint64_t hits_before = lib.stats().cache_hits;
    CHECK(lib.read_doc("wiki:bm25", body2, nullptr), "repeat read_doc wiki:bm25");
    CHECK(body1 == body2, "repeat read identical");
    CHECK(lib.stats().cache_hits > hits_before, "LRU block cache hit on repeat read");

    for (const auto* calculation : {"What is 2 plus 2? Answer with a single digit.",
                                     "Calculate (12.5 * 4) - 3. Just the result."}) {
        CHECK(!QueryIntentRouter::route(calculation, &lib.semantic_encoder()).needs_knowledge,
              "Pure arithmetic should avoid injecting unrelated references");
    }
    CHECK(QueryIntentRouter::route("What is 2 + 2 in C++? Explain integer overflow.",
                                   &lib.semantic_encoder()).needs_knowledge,
          "A calculation inside a technical question still needs supporting context");

    // Context injection budget test
    std::vector<KnowledgeHit> inj_hits;
    const std::string ctx = lib.build_context_injection("BM25 ranking inverted index", 1800, 4, &inj_hits);
    CHECK(!ctx.empty() && ctx.size() <= 1900, "context injection respects max_chars budget");
    CHECK(!inj_hits.empty(), "context injection returned hits");

    for (const auto& hit : inj_hits) {
        CHECK(ctx.find(hit.id) != std::string::npos, "Return only references actually included");
    }
    CHECK(lib.build_context_injection("BM25 ranking inverted index", 15, 4, &inj_hits).empty() &&
          inj_hits.empty(), "Insufficient context budget must leave no phantom references");
    const auto brief = lib.build_context_injection("BM25 ranking inverted index", 150, 4, &inj_hits);
    CHECK(brief.size() <= 150 && inj_hits.size() == 1 && brief.find(inj_hits[0].id) != std::string::npos,
          "Small budgets should credit only the first included reference");

    // Source filtering & list_templates
    const auto tpls = lib.list_templates("landing page", 10);
    CHECK(!tpls.empty(), "list_templates returned HTML templates");
    for (const auto& t : tpls) {
        CHECK(t.is_html_template, "list_templates only returns HTML templates");
    }

    // Adversarial corruption test: flip byte in header and verify load rejects cleanly
    const std::string bad_path = "/tmp/test_l04k_corrupt.ykb";
    {
        std::ifstream in(ykb_path, std::ios::binary);
        std::vector<char> buf(4096);
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        buf[20] ^= 0x55; // corrupt header
        std::ofstream out(bad_path, std::ios::binary);
        out.write(buf.data(), static_cast<std::streamsize>(in.gcount()));
    }
    Library04K bad_lib;
    std::string bad_err;
    CHECK(!bad_lib.load(bad_path, &bad_err), "Corrupt archive must be rejected");
    CHECK(!bad_err.empty(), "Corrupt archive error message populated");
    std::error_code ec;
    fs::remove(bad_path, ec);
}

void test_popup_templates_and_hardening() {
    Library04K lib;
    lib.load("data/library04Kn0wledge.ykb");
    PopupTemplateEngine eng;

    const auto curated = eng.list_curated_templates();
    CHECK(curated.size() == 18, "Expected 18 curated micro-tools");
    for (const auto& c : curated) {
        PopupRenderPlan p;
        CHECK(eng.get_curated_template(c.id, p), "get_curated_template: " + c.id);
        CHECK(!p.html.empty(), "non-empty HTML for " + c.id);
        CHECK(p.html.find("Content-Security-Policy") != std::string::npos, "CSP present in " + c.id);
        // Strip standard W3C XML SVG namespace URI before asserting zero external HTTP/HTTPS fetches
        std::string sanitized = p.html;
        const std::string svg_ns = "http://www.w3.org/2000/svg";
        size_t pos = 0;
        while ((pos = sanitized.find(svg_ns, pos)) != std::string::npos) {
            sanitized.erase(pos, svg_ns.size());
        }
        CHECK(sanitized.find("https://") == std::string::npos &&
                  sanitized.find("http://") == std::string::npos,
              "Zero external HTTP/HTTPS URLs in " + c.id);
    }

    // Exact user prompt example!
    const auto plan = eng.plan_popup(
        "write and open a small quick tool for highlighting capital letters in a text: \"Hello World From YAVER\"",
        &lib);
    CHECK(plan.matched, "Capital highlighter prompt must match");
    CHECK(plan.template_id == "capital-highlighter", "Expected capital-highlighter template");
    CHECK(plan.html.find("Hello World From YAVER") != std::string::npos,
          "Sample text extracted and pre-populated");

    // False-positive guard: geography question must NOT trigger capital-letter popup
    const auto geo = eng.plan_popup("What is the capital of France?", &lib);
    CHECK(!geo.matched || geo.template_id != "capital-highlighter",
          "False-positive guard: capital of France must not trigger capital-highlighter");

    // QueryIntentRouter precision checks (true positives vs purely explanatory questions)
    const auto ir_yes = QueryIntentRouter::route(
        "write and open a small quick tool for highlighting capital letters in a text");
    CHECK(ir_yes.wants_popup_tool, "Router must detect popup intent for capital-letter tool prompt");
    const auto ir_no1 = QueryIntentRouter::route("What is the capital of France?");
    CHECK(!ir_no1.wants_popup_tool, "Router must NOT trigger popup for geography question");
    const auto ir_no2 = QueryIntentRouter::route("explain what a UI widget or HTML canvas is");
    CHECK(!ir_no2.wants_popup_tool, "Router must NOT trigger popup for purely explanatory UI question");

    // Hardening security checks: strip remote script/link/base/file URI
    const std::string hostile =
        "<html><head><base href=\"file:///etc/\">"
        "<script src=\"https://evil.example/x.js\"></script>"
        "<link rel=\"stylesheet\" href=\"http://evil.example/a.css\">"
        "</head><body><img src=\"file:///etc/passwd\"><p>Safe</p></body></html>";
    const std::string hard = PopupTemplateEngine::harden_ephemeral_html(hostile, "Test");
    CHECK(hard.find("Content-Security-Policy") != std::string::npos, "Hardened CSP injected");
    CHECK(hard.find("evil.example") == std::string::npos, "Remote script/link stripped");
    CHECK(hard.find("file:///etc") == std::string::npos, "file:// URI stripped");
    CHECK(hard.find("<base") == std::string::npos, "<base> tag stripped");

    // Regression: <header> without <head> must NOT capture CSP injection into <body>
    const std::string header_only = "<!doctype html><html><body><header>Title</header></body></html>";
    const std::string hard_hdr = PopupTemplateEngine::harden_ephemeral_html(header_only, "HdrTest");
    const size_t csp_pos = hard_hdr.find("Content-Security-Policy");
    const size_t body_pos = hard_hdr.find("<body>");
    CHECK(csp_pos != std::string::npos && body_pos != std::string::npos && csp_pos < body_pos,
          "CSP must be injected in <head> before <body>, not inside <header>");

    // EVAL_JS patch escaping safety
    const std::string js = PopupTemplateEngine::build_eval_js_patch(
        "change highlight color to neon pink and set title to \"Test</script><img onerror=alert(1)>\"");
    CHECK(!js.empty(), "EVAL_JS patch generated");
    CHECK(js.find("</script>") == std::string::npos, "JS patch must escape </script>");
}

void test_reranker_and_bg_supervisor_low_cpu() {
    Library04K lib;
    lib.load("data/library04Kn0wledge.ykb");
    KnowledgeRerankerMLP reranker;

    // Test reranker scoring + feedback + JSON roundtrip
    RerankFeatures f_good{};
    f_good.bm25_norm = 0.9f;
    f_good.semantic_cos = 0.85f;
    f_good.title_exact = 1.0f;
    f_good.src_wiki = 1.0f;
    f_good.quality_prior = 1.1f;

    RerankFeatures f_bad{};
    f_bad.bm25_norm = 0.05f;
    f_bad.semantic_cos = 0.02f;
    f_bad.src_template = 1.0f;
    f_bad.quality_prior = 0.9f;

    CHECK(reranker.score(f_good) > reranker.score(f_bad), "Reranker priors rank good > bad");
    reranker.update_feedback(f_good, 1.0f, 0.02f);
    reranker.update_feedback(f_bad, 0.0f, 0.02f);
    const auto j = reranker.to_json();
    KnowledgeRerankerMLP reranker2;
    CHECK(reranker2.from_json(j), "Reranker JSON roundtrip");
    CHECK(std::fabs(reranker.score(f_good) - reranker2.score(f_good)) < 1e-4f,
          "Reranker restored score parity");

    // Start BackgroundMLSupervisor and test prefetch, drift, healing, evolution, and <0.5% idle CPU!
    BackgroundMLSupervisor sup;
    sup.start(&lib, &reranker, 5000);
    CHECK(sup.is_running(), "Supervisor started");

    // A submitted or cleared draft cancels speculative decompression.
    sup.notify_typing("this text will be cleared");
    sup.notify_typing("");
    sup.notify_typing("  /kb stats");
    std::this_thread::sleep_for(std::chrono::milliseconds(220));
    CHECK(sup.snapshot()->prefetches_completed == 0, "Don't fetch cleared drafts or commands");
    for (int i = 0; i < 10; ++i) {
        sup.notify_typing("highlight capital " + std::to_string(i));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    sup.notify_typing("highlight capital letters text tool");
    // Feed steady high-reward baseline, then sudden drop to trigger CUSUM/Page-Hinkley drift
    for (int i = 0; i < 8; ++i) {
        BgMlObservation obs;
        obs.query = "bm25 inverted index";
        obs.reward = 0.90f;
        obs.latency_ms = 40.0f;
        obs.top_source = 0;
        obs.rerank_feedback.push_back({f_good, 1.0f});
        obs.rerank_feedback.push_back({f_bad, 0.0f});
        sup.notify_observation(std::move(obs));
    }
    for (int i = 0; i < 10; ++i) {
        BgMlObservation obs;
        obs.query = "broken noisy query";
        obs.reward = 0.05f;
        obs.latency_ms = 1200.0f;
        obs.tool_ok = false;
        obs.top_source = 3;
        sup.notify_observation(std::move(obs));
    }
    // Inject NaN observation to verify self-healing watchdog catches & heals cleanly
    {
        BgMlObservation nan_obs;
        nan_obs.query = "nan probe";
        nan_obs.reward = std::numeric_limits<float>::quiet_NaN();
        nan_obs.latency_ms = std::numeric_limits<float>::infinity();
        sup.notify_observation(std::move(nan_obs));
    }
    sup.trigger_health_check();

    // Wait briefly for burst processing, then sleep 1.5s completely idle and trigger 1 health tick to refresh CPU ratio!
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    sup.trigger_health_check();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    const auto snap = sup.snapshot();
    CHECK(snap != nullptr, "Snapshot non-null");
    std::printf("[TEST] BgMLSupervisor: gen=%llu obs=%llu prefetch=%llu drift=%d heals=%llu "
                "evol_tested=%llu evol_acc=%llu bg_cpu=%.4f%% last=%s\n",
                static_cast<unsigned long long>(snap->generation),
                static_cast<unsigned long long>(snap->observations),
                static_cast<unsigned long long>(snap->prefetches_completed),
                snap->drift_detected ? 1 : 0,
                static_cast<unsigned long long>(snap->heals_performed),
                static_cast<unsigned long long>(snap->evolutions_tested),
                static_cast<unsigned long long>(snap->evolutions_accepted),
                snap->bg_cpu_ratio * 100.0,
                snap->last_event.c_str());

    CHECK(snap->observations >= 18, "Processed all observations");
    CHECK(snap->prefetches_completed == 1, "Rapid typing should prefetch only the final draft");
    CHECK(snap->drift_detected, "CUSUM/Page-Hinkley detected concept drift");
    CHECK(std::isfinite(snap->ema_reward) && std::isfinite(snap->cusum_stat),
          "Self-healing kept snapshot finite after NaN/Inf injection");
    CHECK(snap->bg_cpu_ratio < 0.02, "Background ML thread idle CPU must stay tiny (<2% even right after burst)");

    // Atomic state save/load roundtrip
    const auto st_path = (fs::temp_directory_path() /
        ("test_bg_ml_" + std::to_string(getpid()) + ".json")).string();
    CHECK(sup.save_state(st_path), "save_state succeeded");
    BackgroundMLSupervisor sup2;
    CHECK(sup2.load_state(st_path), "load_state succeeded");
    CHECK(sup2.snapshot()->observations == snap->observations, "Restored observation count");
    const auto original = sup2.to_json();
    CHECK(original.at("replay").as_array().size() == 16, "Ratings survive a restart");
    sup2.rate_reference(0, f_good, true);
    CHECK(sup2.to_json().at("replay").as_array().size() == 17, "Rating adds one sample");
    CHECK(sup2.from_json(original) && sup2.to_json().at("replay").as_array().size() == 16,
          "Rolling back rejected feedback must also restore replay");
    auto invalid = original;
    invalid["replay"][size_t{0}][size_t{12}] = -1;
    CHECK(!sup2.from_json(invalid) && sup2.to_json().at("replay").as_array().size() == 16,
          "Invalid feedback cannot replace a valid checkpoint");
    std::error_code ec;
    fs::remove(st_path, ec);

    sup.observe_turn(BgMlObservation{});
    CHECK(sup.snapshot()->observations == snap->observations + 1, "Turn is visible before checkpoint");
    for (int i = 0; i < 24; ++i) sup.notify_observation(BgMlObservation{});
    sup.stop();
    CHECK(sup.snapshot()->observations == snap->observations + 25, "Stop drains accepted observations");
    CHECK(!sup.is_running(), "Supervisor stopped cleanly");
    CHECK(snap->recommended_temp_delta <= 0.0f,
          "Negative drift must sharpen decoding (temp_delta <= 0), not raise randomness");
}

void test_yun_bridge_readonly_offline_and_cognitive_controller() {
    // 1. Build a small isolated read-only yuncontext library.db + yunusnotes dir
    const fs::path tmp = fs::temp_directory_path() / ("test_yun_ro_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp / "notes" / "core");
    fs::create_directories(tmp / "yuncomp" / "examples");
    {
        std::ofstream nf(tmp / "notes" / "core" / "standing.md");
        nf << "# Standing Offline Rule\nAlways run bounded builds and verify results offline.\n";
    }
    {
        std::ofstream cf(tmp / "yuncomp" / "examples" / "kalman-filter.json");
        cf << R"({"id":"kalman-filter","title":"Kalman RTS Smoother","category":"ML","language":"Python","summary":"Scalar random-walk Kalman filter and Rauch smoother.","keywords":["kalman","smoother"],"body":"def kalman(): pass"})";
    }
    const fs::path mock_wiki = tmp / "mock_yunwiki.sh";
    {
        std::ofstream wf(mock_wiki);
        wf << "#!/bin/sh\n"
              "if [ \"$1\" = \"search\" ]; then\n"
              "  if [ \"$YUN_RAG\" != \"off\" ]; then exit 2; fi\n"
              "  printf '%s\\n' '{\"hits\":[{\"slug\":\"bloom-filter\",\"title\":\"Bloom filter\",\"category\":\"computer-science\",\"score\":1.0,\"sections\":[{\"ref\":\"bloom-filter#summary\",\"heading\":\"\",\"score\":0.96,\"snippet\":\"A Bloom filter is a compact probabilistic set.\"},{\"ref\":\"bloom-filter#when-to-use\",\"heading\":\"When to use\",\"score\":1.0,\"snippet\":\"Use a Bloom filter when memory is tight.\"}]}]}'\n"
              "  exit 0\n"
              "fi\n"
              "if [ \"$1\" = \"get\" ]; then\n"
              "  printf 'Bloom filter section content for %s\\n' \"$2\"\n"
              "  exit 0\n"
              "fi\n"
              "exit 1\n";
    }
    fs::permissions(mock_wiki, fs::perms::owner_all, fs::perm_options::replace, ec);
    const std::string lib_db = (tmp / "library.db").string();
    {
        sqlite3* db = nullptr;
        CHECK(sqlite3_open(lib_db.c_str(), &db) == SQLITE_OK, "Create temp yuncontext library.db");
        const char* ddl =
            "CREATE TABLE cards (id INTEGER PRIMARY KEY, ref TEXT, topic TEXT, topic_title TEXT, "
            "title TEXT, keys TEXT, gist TEXT, body TEXT, check_line TEXT, hash INTEGER, file TEXT, line INTEGER);"
            "CREATE VIRTUAL TABLE cards_fts USING fts5(title, keys, gist, body, content='cards', content_rowid='id');"
            "INSERT INTO cards VALUES (1,'card01','cpp','C++','Check AVX2 parity','avx2 simd quant',"
            "'Compare scalar and AVX2 kernels on edge sizes.','Always validate non-multiple-of-32 tails.','make test',1,'c.md',1);"
            "INSERT INTO cards_fts(rowid,title,keys,gist,body) VALUES (1,'Check AVX2 parity','avx2 simd quant',"
            "'Compare scalar and AVX2 kernels on edge sizes.','Always validate non-multiple-of-32 tails.');";
        CHECK(sqlite3_exec(db, ddl, nullptr, nullptr, nullptr) == SQLITE_OK, "Populate temp library.db");
        sqlite3_close(db);
    }

    const auto mtime_before = fs::last_write_time(lib_db, ec);
    YunLiveBridge bridge;
    YunBridgeConfig ycfg;
    ycfg.home_dir = tmp.string();
    ycfg.workspace_root = tmp.string();
    ycfg.yuncontext_library_db = lib_db;
    ycfg.yunusnotes_dir = (tmp / "notes").string();
    ycfg.yuncomponents_dir = (tmp / "yuncomp").string();
    ycfg.yunwiki_bin = mock_wiki.string();
    CHECK(bridge.init(ycfg), "YunLiveBridge initializes cleanly offline");
    const auto st = bridge.status();
    CHECK(st.strictly_read_only, "YunLiveBridge is strictly read-only");
    CHECK(st.has_yuncontext_library && st.yuncontext_cards == 1, "Opened temp yuncontext library.db RO");
    CHECK(st.has_yunusnotes && st.yunusnotes_docs == 1, "Indexed temp yunusnotes offline");
    CHECK(st.has_yuncomponents_live && st.has_yunwiki_cli, "Detected live yuncomponents + yunwiki CLI");

    // Verify FTS5 query sanitizer handles punctuation/quotes safely
    const std::string safe_q = YunLiveBridge::build_safe_fts5_query("what? \"avx2\": (parity) --test!");
    CHECK(!safe_q.empty() && safe_q.find('?') == std::string::npos, "Safe FTS5 query strips unsafe chars");

    UnifiedSearchOptions opts;
    opts.is_online = false;
    opts.allow_online_cli = false;
    opts.top_k = 4;
    const auto hits = bridge.search("AVX2 parity bounded builds", opts);
    CHECK(!hits.empty(), "Offline unified search returns hits from yuncontext card + yunusnotes");

    // Verify unfiltered unified search also discovers live yuncomponents examples
    const auto comp_hits = bridge.search("kalman smoother", opts);
    bool found_comp = false;
    for (const auto& ch : comp_hits) {
        if (ch.source == YunSource::YUNCOMPONENTS_LIVE && ch.id == "kalman-filter") found_comp = true;
    }
    CHECK(found_comp, "Unfiltered offline unified search discovers live yuncomponents examples");

    // Verify offline yunwiki CLI parses nested sections[] JSON and enforces YUN_RAG=off
    UnifiedSearchOptions wopts = opts;
    wopts.source_filter = static_cast<int>(YunSource::YUNWIKI_LIVE);
    wopts.include_yunwiki_cli = true;
    const auto wiki_hits = bridge.search("bloom filter", wopts);
    CHECK(!wiki_hits.empty() && wiki_hits[0].source == YunSource::YUNWIKI_LIVE &&
          wiki_hits[0].id == "bloom-filter#when-to-use" &&
          wiki_hits[0].snippet.find("memory is tight") != std::string::npos,
          "Offline yunwiki CLI parses nested sections[] JSON with YUN_RAG=off");
    std::string wiki_body;
    CHECK(bridge.read_item(YunSource::YUNWIKI_LIVE, "bloom-filter#when-to-use", wiki_body) &&
          wiki_body.find("bloom-filter#when-to-use") != std::string::npos,
          "Offline read_item retrieves yunwiki section via yunwiki get");

    std::string card_body;
    CHECK(bridge.read_item(YunSource::YUNCONTEXT_CARD, "card01", card_body) &&
          card_body.find("non-multiple-of-32") != std::string::npos,
          "Read-only read_item retrieves full yuncontext guidance card");
    bridge.shutdown();
    CHECK(fs::last_write_time(lib_db, ec) == mtime_before,
          "Read-only yuncontext access NEVER modifies database mtime");
    fs::remove_all(tmp, ec);

    // 2. CognitiveController: deterministic math, follow-ups, popup patches, tool norm & rep cleanup
    std::string math_ans;
    CHECK(CognitiveController::try_solve_math_directly("what is (128 * 37) + 2^10?", math_ans) &&
          math_ans.find("5760") != std::string::npos, "Deterministic math solves (128*37)+2^10 = 5760");
    CHECK(CognitiveController::try_solve_math_directly("15% of 240", math_ans) &&
          math_ans.find("36") != std::string::npos, "Deterministic math solves percentage");
    CHECK(CognitiveController::try_solve_math_directly("255 to hex", math_ans) &&
          math_ans.find("0xFF") != std::string::npos, "Deterministic math converts base");
    CHECK(CognitiveController::try_solve_math_directly("100 km to miles", math_ans) &&
          math_ans.find("62.13") != std::string::npos, "Deterministic math converts units");
    CHECK(!CognitiveController::try_solve_math_directly("explain why 2+2=4 in Peano arithmetic", math_ans),
          "Deterministic math never hijacks conceptual questions");

    CognitiveController cc;
    ActivePopupState no_pop{};
    auto p1 = cc.plan_turn("Compare Redis and Memcached caching", false, no_pop);
    cc.record_turn(p1, "1. Redis supports persistence and rich data structures.\n2. Memcached is a simple multi-threaded KV cache.");
    auto p2 = cc.plan_turn("Explain the second one in more detail", false, no_pop);
    CHECK(p2.is_followup && p2.rewritten_query.find("Memcached") != std::string::npos &&
          !p2.discourse_hint.empty(), "Follow-up ordinal resolves 'the second one' to Memcached");

    ActivePopupState open_pop{7, "data-chart-studio", "Data Chart Studio"};
    auto p3 = cc.plan_turn("switch to dark mode", false, open_pop);
    CHECK(p3.wants_popup_patch && !p3.wants_popup_open, "Normal follow-up triggers popup live patch");

    auto p4 = cc.plan_turn("explain regex no popup just text", false, no_pop);
    CHECK(p4.cancel_popup && !p4.wants_popup_open, "Explicit 'no popup' cancels popup intent");

    std::string tname = "search_web";
    yaver::json::Value targs = yaver::json::Value::make_object();
    targs["q"] = "cpp20";
    CognitiveController::normalize_tool_call(tname, targs);
    CHECK(tname == "web_search" && targs.get_string("query") == "cpp20",
          "normalize_tool_call repairs tool name and argument aliases");

    const std::string dirty =
        "Caching reduces latency by storing hot values near the CPU. "
        "Caching reduces latency by storing hot values near the CPU. "
        "Caching reduces latency by storing hot values near the CPU.\n```cpp\nint x = 1;";
    const auto ver = CognitiveController::verify_and_clean_response(dirty);
    CHECK(ver.trimmed_repetition && ver.closed_code_fence &&
          ver.cleaned_text.find("```") != std::string::npos,
          "Response verifier strips sentence loops and closes unclosed code fence");

    // 3. Upgraded PopupTemplateEngine (18 templates, single CSP, report viewer) & YPOP response frames
    PopupTemplateEngine pte;
    CHECK(pte.list_curated_templates().size() >= 18, "At least 18 curated offline HTML studio tools");
    PopupRenderPlan chart_plan;
    CHECK(pte.get_curated_template("data-chart-studio", chart_plan) &&
          chart_plan.html.find("connect-src 'none'") != std::string::npos,
          "New data-chart-studio has strict offline CSP");
    const size_t csp1 = chart_plan.html.find("Content-Security-Policy");
    const size_t csp2 = (csp1 == std::string::npos) ? std::string::npos
                                                    : chart_plan.html.find("Content-Security-Policy", csp1 + 1);
    CHECK(csp1 != std::string::npos && csp2 == std::string::npos,
          "Exactly one strict CSP meta tag (no double-CSP)");
    const std::string rpt = PopupTemplateEngine::build_report_popup_html("Audit Report", "## Summary\nAll good.");
    CHECK(rpt.find("Audit Report") != std::string::npos && rpt.find("connect-src 'none'") != std::string::npos,
          "build_report_popup_html generates hardened offline report viewer");
    CHECK(yaver::popup::is_response_frame_type(yaver::popup::FrameType::ACK) &&
          yaver::popup::is_response_frame_type(yaver::popup::FrameType::EVAL_RESULT) &&
          yaver::popup::is_response_frame_type(yaver::popup::FrameType::JS_ERROR),
          "Bidirectional YPOP response frame types registered");
}

} // namespace

int main() {
    test_fnv_and_tokenizer();
    test_avx2_i8_parity();
    test_real_archive_and_recall();
    test_popup_templates_and_hardening();
    test_reranker_and_bg_supervisor_low_cpu();
    test_yun_bridge_readonly_offline_and_cognitive_controller();

    if (g_failed == 0) {
        std::cout << "[PASS] test_library04k: ALL CHECKS PASSED!\n";
        return 0;
    }
    std::cerr << "[FAIL] test_library04k: " << g_failed << " check(s) failed!\n";
    return 1;
}
