#include "knowledge/library04k.hpp"
#include "knowledge/popup_templates.hpp"
#include "memory/jarvis_memory.hpp"
#include "popup/popup_manager.hpp"
#include "tools/connectivity.hpp"
#include "tools/doc_reader.hpp"
#include "tools/mini_json.hpp"
#include "tools/proc_util.hpp"
#include "tools/tool_runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sqlite3.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace yaver;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << label << "\n";
    }
}

void write_bytes(const fs::path& p, std::string_view data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string read_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string make_temp_dir(const char* tag) {
    std::string tmpl = (fs::temp_directory_path() / (std::string("yaver_") + tag + "_XXXXXX")).string();
    char* res = ::mkdtemp(tmpl.data());
    if (!res) {
        std::cerr << "mkdtemp failed\n";
        std::exit(2);
    }
    return std::string(res);
}

void test_mini_json() {
    json::Value v;
    std::string err;
    const std::string src = R"({"name":"YAVER","ok":true,"n":-42.5,"tr":"Türkçe şğıöüç","emoji":"\uD83D\uDE80","arr":[1,null,false],"nested":{"a":"b\nc"}})";
    check(json::parse(src, v, &err), "mini_json parse valid: " + err);
    check(v.get_string("name") == "YAVER", "mini_json string");
    check(v.get_bool("ok") == true, "mini_json bool");
    check(v.get_double("n") == -42.5, "mini_json negative float");
    check(v.get_string("tr") == "Türkçe şğıöüç", "mini_json utf8 turkish");
    check(v.get_string("emoji") == "\xF0\x9F\x9A\x80", "mini_json surrogate pair");
    check(v["arr"].is_array() && v["arr"].as_array().size() == 3, "mini_json array");
    check(v["nested"].get_string("a") == "b\nc", "mini_json escaped newline");

    const std::string dumped = json::dump(v);
    json::Value roundtrip;
    check(json::parse(dumped, roundtrip, &err), "mini_json roundtrip parse");
    check(roundtrip.get_string("tr") == "Türkçe şğıöüç", "mini_json roundtrip utf8");

    json::Value bad;
    check(!json::parse("{bad}", bad, &err), "mini_json rejects invalid key");
    check(!json::parse("01", bad, &err), "mini_json rejects leading zero");
    check(!json::parse("[1,2] trailing", bad, &err), "mini_json rejects trailing garbage");
}

void test_jarvis_memory_persistence(const fs::path& dir) {
    const std::vector<float> emb_a = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> emb_b = {0.0f, 1.0f, 0.0f, 0.0f};
    const std::vector<float> emb_q = {0.98f, 0.10f, 0.0f, 0.0f};

    {
        memory::JarvisMemory mem(dir.string());
        check(mem.is_open(), "JarvisMemory opens");
        check(mem.voice_enabled() == true, "voice_enabled defaults to 1");
        check(mem.set_kv_cursor(77), "set_kv_cursor");
        check(mem.set_voice_enabled(false), "set_voice_enabled false");

        // All 7 living docs auto-initialized.
        const auto docs = mem.doc_list();
        for (const char* req : memory::JarvisMemory::kLivingDocs) {
            bool found = false;
            for (const auto& d : docs) if (d == req) found = true;
            check(found, std::string("living doc exists: ") + req);
        }

        const int64_t id1 = mem.record_turn_and_persist(
            "user", "My name is Yunus. Remember that AVX2 Q4_0 kernels require 64-byte alignment.", "", "", emb_a);
        const int64_t id2 = mem.record_turn_and_persist(
            "assistant", "Noted: keeping builds bounded to -j4 on Ryzen 5 7530U.", "", "", emb_b);
        check(id1 > 0 && id2 > id1, "record_turn_and_persist assigns monotonic ids");
        check(mem.save_fact("compiler", "g++ -std=c++20 -O2", "build", 0.95, emb_a), "save_fact");

        std::string derr;
        check(mem.doc_append("decisions_log.md", "- Always preserve WAL FULL checkpoints.", &derr), "doc_append");
        check(!mem.doc_append("../escape.md", "nope", &derr), "doc_append blocks path traversal");
        check(!mem.doc_read("../escape.md", derr, nullptr), "doc_read blocks path traversal");
    }

    // Reopen fresh instance at same data_dir to verify Single Continuous Entity survives restart.
    {
        memory::JarvisMemory mem2(dir.string());
        check(mem2.is_open(), "JarvisMemory reopens");
        check(mem2.lifetime_turns() == 2, "lifetime_turns persisted == 2");
        check(mem2.kv_cursor() == 77, "kv_cursor persisted == 77");
        check(mem2.voice_enabled() == false, "voice_enabled persisted == false");

        const auto recent = mem2.get_recent_turns(5);
        check(recent.size() == 2 && recent[0].content.find("AVX2") != std::string::npos, "recent turns survive restart");

        // FTS5 BM25 keyword search (also test special punctuation safety).
        const auto fts_hits = mem2.search_memory("AVX2 alignment (test): \"OR\"", {}, 5);
        check(!fts_hits.empty() && fts_hits[0].content.find("AVX2") != std::string::npos,
              "FTS5 BM25 recall survives restart and handles special chars");

        // Embedding cosine search without matching keywords.
        const auto emb_hits = mem2.search_memory("zzz_no_keyword_match", emb_q, 5);
        check(!emb_hits.empty(), "embedding cosine recall survives restart");

        // Pre-turn recall context combines everything within max_chars budget.
        const std::string ctx = mem2.build_recall_context("AVX2 compiler", emb_q, 600);
        check(!ctx.empty() && ctx.size() <= 600, "build_recall_context respects max_chars");
        check(ctx.find("lifetime_turns=2") != std::string::npos, "build_recall_context includes lifetime_turns");
        check(ctx.find("AVX2") != std::string::npos, "build_recall_context recalls turn/fact");

        // Living docs survived restart + active_context.md auto-updated.
        std::string dec, act;
        check(mem2.doc_read("decisions_log.md", dec), "doc_read decisions_log.md");
        check(dec.find("WAL FULL") != std::string::npos, "decisions_log.md survived restart");
        check(mem2.doc_read("active_context.md", act), "doc_read active_context.md");
        check(act.find("Lifetime Turns:** 2") != std::string::npos, "active_context.md updated");
        check(act.find("Yunus") != std::string::npos, "auto-extracted user_name fact in active_context.md");
    }
}

void test_memory_corrections(const fs::path& dir) {
    {
        memory::JarvisMemory store(dir.string());
        store.record_turn_and_persist("user", "Call me Robin.");
        store.record_turn_and_persist("user", "Actually, call me Güneş.");
        store.record_turn_and_persist("user", "Don’t call me Robin.");
        store.record_turn_and_persist("user", "Translate 'call me Alex' into German.");
        store.record_turn_and_persist("user", "My name is not Alex.");
        store.record_turn_and_persist("user", "What if I prefer coffee?");
        store.save_fact("editor", "old_editor", "settings", .95, {1, 0});
        store.save_fact("editor", "new_editor", "settings", .95);
    }
    memory::JarvisMemory restored(dir.string());
    restored.record_turn_and_persist("user", "Translate this passage:\nCall me Morgan.");
    const auto facts = restored.get_facts();
    bool name_ok = false;
    for (const auto& fact : facts) {
        if (fact.key == "user_preferred_name") name_ok = fact.value == "Güneş";
        check(fact.key != "user_name" && fact.key != "user_preference",
              "Questions and negatives must not become durable preferences");
    }
    check(name_ok, "Latest explicit name survives negation, quoted text, UTF-8 and restart");
    check(restored.search_memory("unrelated", {1, 0}).empty(),
          "Overwriting a fact must invalidate its old semantic vector");
    const auto recall = restored.build_recall_context("What should you call me?", {}, 500);
    check(recall.find("Güneş") != std::string::npos && recall.find("Robin") == std::string::npos &&
          recall.find("Alex") == std::string::npos, "Personal recall should prefer the current name");
    restored.record_turn_and_persist("user", "Call me First.");
    restored.record_turn_and_persist("assistant", "Hello First!");
    restored.record_turn_and_persist("user", "Call me Second.");
    const auto changed = restored.build_recall_context("name", {}, 800);
    check(changed.find("First") == std::string::npos && changed.find("Second") != std::string::npos,
          "Superseded declarations and their acknowledgements must not compete with the current fact");
    restored.record_turn_and_persist("user", "Don't call me Second.");
    check(restored.personal_answer("What should you call me?").empty() &&
          restored.build_recall_context("name", {}, 800).find("Second") == std::string::npos,
          "Matching retraction must retire the old name");
    restored.record_turn_and_persist("user", "Call me Third.");
    check(restored.personal_answer("What should you call me?").find("Third") != std::string::npos,
          "A new preference can follow an explicit retraction");
    for (const auto* text : {"Call me a taxi.", "Call me back later.", "Please call me when ready.",
                              "Call me at 3.", "Call me Jane and open my notes.", "Call me in five minutes.",
                              "Call me tonight."}) {
        restored.record_turn_and_persist("user", text);
    }
    check(restored.personal_answer("What should you call me?").find("Third") != std::string::npos,
          "Requests for a phone call or a taxi must not replace a name");
    restored.record_turn_and_persist("user", "Merhaba! Benim adım Güneş.");
    restored.record_turn_and_persist("user", "Bana Deniz diye hitap et.");
    restored.record_turn_and_persist("user", "Düzeltme: Bana İpek diye hitap et.");
    restored.record_turn_and_persist("user", "Bana Deniz diye hitap etme.");
    restored.record_turn_and_persist("user", "Aktif projem YAVER.");
    restored.record_turn_and_persist("user", "Adım ne");
    restored.record_turn_and_persist("user", "Aktif projem ne");
    for (const auto* text : {"Adım adım açıkla.", "Adım Deniz mi", "Adım ne hatırlıyor musun",
                              "Bana Deniz değil İpek diye hitap et."}) {
        restored.record_turn_and_persist("user", text);
    }
    check(restored.personal_answer("Adım ne?") == "Adının Güneş olduğunu söylemiştin." &&
          restored.personal_answer("Bana nasıl hitap ediyorsun?") == "Sana İpek diye hitap etmemi istemiştin." &&
          restored.personal_answer("What should you call me?") == "You asked me to call you İpek.",
          "Turkish and English share corrected identity, with separate real and preferred names");
    check(restored.personal_answer("Hangi proje üzerinde çalışıyorum?").find("YAVER") != std::string::npos,
          "Recall the current project in Turkish");
    restored.record_turn_and_persist("user", "Bana artık İpek diye hitap etme.");
    restored.record_turn_and_persist("user", "Adım Güneş değil.");
    check(restored.personal_answer("Benim adım ne?").empty(), "Turkish retractions retire matching names");
    restored.record_turn_and_persist("user", "Call me An.");
    check(restored.personal_answer("What should you call me?") == "You asked me to call you An.",
          "A standalone short name can resemble an article");
}

void test_prompt_recall(const fs::path& dir) {
    memory::JarvisMemory store(dir.string());
    const std::vector<float> query{1, 0, 0};
    const auto current = store.record_turn_and_persist("user", "unique current request", "", "", query);
    check(store.build_recall_context("unique current request", query, 500, current).empty(),
          "Fresh context should not contain the current request or default doc templates");
    store.record_turn_and_persist("user", "Plum orchard irrigation schedule", "", "", {0, 1, 0});
    for (int i = 0; i < 7; ++i) store.record_turn_and_persist("assistant", "unrelated message");
    store.record_turn_and_persist("assistant", "partial generation", "", "{\"aborted\":true}");
    const auto ask = store.record_turn_and_persist("user", "watering fruit trees", "", "", {0, 1, 0});
    const auto warm = store.build_recall_context("watering fruit trees", {0, 1, 0}, 300, ask, false);
    check(warm.find("Plum orchard") != std::string::npos && warm.find("watering") == std::string::npos &&
          warm.find("unrelated") == std::string::npos, "Semantic history reaches a later turn without echo");
    const auto cold = store.build_recall_context("watering fruit trees", {0, 1, 0}, 1000, ask, true);
    check(cold.find("partial generation") == std::string::npos, "Cancelled replies must stay out of context");
    check(store.build_recall_context("unknown", {}, 7, ask, true).size() <= 7, "Tiny recall budget");
    store.record_turn_and_persist("user", "I prefer tea. Actually, I prefer coffee.");
    store.record_turn_and_persist("user", "```text\nI prefer juice.\n```");
    const auto facts = store.get_facts();
    check(facts.size() == 1 && facts.front().value == "coffee", "Last declaration wins, fenced examples ignored");
}

void test_delete_shield_and_permissions(const fs::path& ws, const fs::path& data_dir) {
    tools::ConnectivityMonitor net(false); // keep offline/no background thread
    memory::JarvisMemory mem(data_dir.string());

    bool allow_perm = false;
    tools::PermissionRequest last_req;
    int perm_calls = 0;

    tools::ToolRuntimeConfig cfg;
    cfg.workspace_root = ws.string();
    cfg.data_dir = data_dir.string();
    cfg.memory = &mem;
    cfg.connectivity = &net;
    cfg.permission_cb = [&](const tools::PermissionRequest& req) {
        ++perm_calls;
        last_req = req;
        return allow_perm;
    };
    tools::ToolRuntime rt(cfg);

    check(tools::ToolRuntime::tool_names().size() == 27, "exactly 27 tools registered");

    // SSRF guard must block loopback, RFC1918, metadata, and .local URLs even offline/online
    {
        for (const char* bad_url : {
                 "http://127.0.0.1/admin",
                 "http://localhost:8080/secret",
                 "http://169.254.169.254/latest/meta-data/",
                 "http://10.0.0.1/internal",
                 "http://[::1]/test"}) {
            json::Value uargs = json::Value::make_object();
            uargs["url"] = bad_url;
            const auto ur = rt.execute("web_fetch", uargs);
            check(!ur.ok, std::string("SSRF guard rejects ") + bad_url);
        }
    }

    // computer_search must find files and content while pruning noise directories (node_modules, build)
    {
        fs::create_directories(ws / "src_mod");
        fs::create_directories(ws / "node_modules" / "pkg");
        {
            std::ofstream f(ws / "src_mod" / "alpha_kernel.cpp");
            f << "// unique_yaver_needle_token_42\nint alpha_kernel_entry() { return 42; }\n";
        }
        {
            std::ofstream f(ws / "node_modules" / "pkg" / "noise.js");
            f << "// unique_yaver_needle_token_42\n";
        }
        json::Value cs_args = json::Value::make_object();
        cs_args["query"] = "unique_yaver_needle_token_42";
        const auto cr = rt.execute("computer_search", cs_args);
        check(cr.ok && cr.output.find("alpha_kernel.cpp") != std::string::npos,
              "computer_search locates needle in project source");
        check(cr.output.find("node_modules") == std::string::npos,
              "computer_search prunes node_modules noise");
    }

    // Hard DeleteShield checks.
    const std::vector<std::string> bad_cmds = {
        "rm -rf /tmp/something",
        "unlink foo.txt",
        "git reset --hard HEAD~1",
        "find . -name '*.tmp' -delete",
        "git clean -fdx",
        "shred -u secret.txt",
        "truncate -s 0 app.log",
        "dd if=/dev/zero of=/tmp/disk.img bs=1M count=1",
        "python3 -c \"import os; os.remove('x')\"",
        "bash -c 'rm -f bar'",
        "find . -type f | xargs rm",
        "perl -e 'unlink \"foo\"'",
        ": > important.log",
    };
    for (const auto& cmd : bad_cmds) {
        json::Value args = json::Value::make_object();
        args["command"] = cmd;
        const auto tr = rt.execute("run_terminal", args);
        check(!tr.ok && tr.blocked_delete && tr.manual_command == cmd,
              "DeleteShield blocks: " + cmd);
        check(tr.output.find(cmd) != std::string::npos,
              "DeleteShield returns exact manual command: " + cmd);
    }

    // sandbox_exec also enforces DeleteShield.
    {
        json::Value args = json::Value::make_object();
        args["command"] = "rm -rf .";
        const auto tr = rt.execute("sandbox_exec", args);
        check(!tr.ok && tr.blocked_delete, "sandbox_exec enforces DeleteShield");
    }

    // Safe read-only commands run without permission prompt.
    {
        const int before = perm_calls;
        json::Value args = json::Value::make_object();
        args["command"] = "ls -la && echo hello_ro";
        const auto tr = rt.execute("run_terminal", args);
        check(tr.ok && tr.output.find("hello_ro") != std::string::npos && perm_calls == before,
              "read-only run_terminal skips permission prompt");
    }

    // Security regression checks for is_read_only_command() and DeleteShield depth limit.
    {
        check(!tools::ToolRuntime::is_read_only_command("echo \"$(touch x)\""),
              "reject double-quoted $(...) in is_read_only_command");
        check(!tools::ToolRuntime::is_read_only_command("echo \"`id`\""),
              "reject double-quoted backticks in is_read_only_command");
        check(!tools::ToolRuntime::is_read_only_command("ls 2>/dev/nullfoo"),
              "reject 2>/dev/nullfoo redirection");
        check(tools::ToolRuntime::is_read_only_command("ls 2>/dev/null"),
              "allow benign 2>/dev/null redirection");
        check(!tools::ToolRuntime::is_read_only_command("curl -so /tmp/x https://example.com"),
              "reject curl combined short flag -so");
        check(!tools::ToolRuntime::is_read_only_command("curl -sO https://example.com/a"),
              "reject curl combined short flag -sO");
        check(!tools::ToolRuntime::is_read_only_command("curl -X POST https://example.com"),
              "reject curl -X POST");
        check(!tools::ToolRuntime::is_read_only_command("rg --pre=sh x"),
              "reject rg --pre=sh");
        check(!tools::ToolRuntime::is_read_only_command("sort -o /tmp/out file"),
              "reject sort -o");
        check(!tools::ToolRuntime::is_read_only_command("git -c core.sshCommand=id status"),
              "reject git -c");
        check(tools::ToolRuntime::is_read_only_command("git status"),
              "allow plain git status");
        check(tools::ToolRuntime::is_read_only_command("curl -sL https://example.com"),
              "allow read-only curl -sL");
        const std::string deep_sub = "echo $(echo $(echo $(echo $(echo $(echo hi)))))";
        const auto ds = tools::DeleteShield::check_command(deep_sub);
        check(ds.blocked, "DeleteShield fails closed on nesting depth > 4");
    }

    // Offline web_search/web_fetch return immediately without network hang.
    {
        json::Value sargs = json::Value::make_object();
        sargs["query"] = "sqlite fts5";
        const auto sr = rt.execute("web_search", sargs);
        check(!sr.ok && sr.offline, "web_search offline notice");

        json::Value fargs = json::Value::make_object();
        fargs["url"] = "https://example.com";
        const auto fr = rt.execute("web_fetch", fargs);
        check(!fr.ok && fr.offline, "web_fetch offline notice");

        json::Value bad_url = json::Value::make_object();
        bad_url["url"] = "file:///etc/passwd";
        const auto br = rt.execute("web_fetch", bad_url);
        check(!br.ok && !br.offline, "web_fetch blocks file:// URL");
    }

    // Permission denied blocks write_file & edit_file.
    const fs::path target = ws / "sample.txt";
    write_bytes(target, "line1\nvalue = 4096;\nline3\n");
    allow_perm = false;
    {
        json::Value wargs = json::Value::make_object();
        wargs["path"] = "sample.txt";
        wargs["content"] = "overwritten\n";
        const auto wr = rt.execute("write_file", wargs);
        check(!wr.ok && wr.denied && read_bytes(target) == "line1\nvalue = 4096;\nline3\n",
              "write_file denied preserves file");

        json::Value eargs = json::Value::make_object();
        eargs["path"] = "sample.txt";
        eargs["old_text"] = "value = 4096;";
        eargs["new_text"] = "value = 8192;";
        const auto er = rt.execute("edit_file", eargs);
        check(!er.ok && er.denied && read_bytes(target).find("4096") != std::string::npos,
              "edit_file denied preserves file");
        check(last_req.preview_diff_or_cmd.find("-value = 4096;") != std::string::npos &&
              last_req.preview_diff_or_cmd.find("+value = 8192;") != std::string::npos,
              "edit_file permission preview contains real unified diff");
    }

    // Permission approved allows edit_file and creates .yaver.bak backup.
    allow_perm = true;
    {
        json::Value eargs = json::Value::make_object();
        eargs["path"] = "sample.txt";
        eargs["old_text"] = "value = 4096;";
        eargs["new_text"] = "value = 8192;";
        const auto er = rt.execute("edit_file", eargs);
        check(er.ok, "edit_file approved succeeds");
        check(read_bytes(target).find("value = 8192;") != std::string::npos, "edit_file updated target");
        const fs::path bak = target.string() + ".yaver.bak";
        check(fs::exists(bak) && read_bytes(bak).find("value = 4096;") != std::string::npos,
              "edit_file created .yaver.bak backup");
    }

    // Mutating run_terminal triggers permission callback.
    allow_perm = false;
    {
        const int before = perm_calls;
        json::Value args = json::Value::make_object();
        args["command"] = "touch should_not_exist.txt";
        const auto tr = rt.execute("run_terminal", args);
        check(!tr.ok && tr.denied && perm_calls == before + 1 && !fs::exists(ws / "should_not_exist.txt"),
              "mutating run_terminal gated by PermissionCallback");
    }

    // Sandbox exec + bridge_stage -> bridge_diff -> bridge_apply end-to-end.
    {
        json::Value sx = json::Value::make_object();
        sx["command"] = "/usr/bin/python3 -c \"print('SANDBOX_OK')\"";
        const auto sr = rt.execute("sandbox_exec", sx);
        check(sr.ok && sr.output.find("SANDBOX_OK") != std::string::npos,
              "sandbox_exec runs python3 cleanly (" + sr.data.get_string("sandbox_mode") + ")");

        const fs::path host_f = ws / "cfg.ini";
        write_bytes(host_f, "threads=4\nmode=safe\n");

        json::Value stg = json::Value::make_object();
        stg["path"] = "cfg.ini";
        stg["old_text"] = "threads=4";
        stg["new_text"] = "threads=2";
        const auto stgr = rt.execute("bridge_stage", stg);
        check(stgr.ok, "bridge_stage succeeds");
        const std::string stage_id = stgr.data.get_string("stage_id");
        check(!stage_id.empty(), "bridge_stage returns stage_id");
        check(stgr.data.get_string("original_sha256").size() == 64, "bridge_stage computes SHA-256");
        check(fs::exists(data_dir / "bridge" / "manifest.json"),
              "bridge manifest stored outside sandbox_dir_");
        check(!fs::exists(fs::path(rt.sandbox_dir()) / "manifest.json"),
              "bridge manifest absent from sandbox_dir_");

        json::Value df = json::Value::make_object();
        df["stage_id"] = stage_id;
        const auto dfr = rt.execute("bridge_diff", df);
        check(dfr.ok && dfr.output.find("-threads=4") != std::string::npos &&
              dfr.output.find("+threads=2") != std::string::npos,
              "bridge_diff returns unified diff");

        // Denied apply leaves host untouched.
        allow_perm = false;
        json::Value ap = json::Value::make_object();
        ap["stage_id"] = stage_id;
        const auto apr_deny = rt.execute("bridge_apply", ap);
        check(!apr_deny.ok && apr_deny.denied && read_bytes(host_f).find("threads=4") != std::string::npos,
              "bridge_apply denied preserves host file");

        // Approved apply updates host + writes .yaver.bak.
        allow_perm = true;
        const auto apr_ok = rt.execute("bridge_apply", ap);
        check(apr_ok.ok && read_bytes(host_f).find("threads=2") != std::string::npos,
              "bridge_apply approved updates host file");
        check(read_bytes(host_f.string() + ".yaver.bak").find("threads=4") != std::string::npos,
              "bridge_apply created .yaver.bak backup");
    }

    // Memory & doc tools through ToolRuntime.
    {
        json::Value mf = json::Value::make_object();
        mf["key"] = "hw_note";
        mf["fact"] = "Keep threads <= 4 on Ryzen 5 7530U";
        mf["tags"] = json::Value::make_array();
        mf["tags"].push_back("hardware");
        check(rt.execute("memory_save_fact", mf).ok, "memory_save_fact via ToolRuntime");

        json::Value ms = json::Value::make_object();
        ms["query"] = "Ryzen";
        const auto msr = rt.execute("memory_search", ms);
        check(msr.ok && msr.output.find("Ryzen") != std::string::npos, "memory_search via ToolRuntime");

        check(rt.execute("doc_list", json::Value::make_object()).ok, "doc_list via ToolRuntime");

        allow_perm = true;
        json::Value da = json::Value::make_object();
        da["name"] = "tool_lessons.md";
        da["text"] = "- Verified bwrap sandbox isolation.";
        check(rt.execute("doc_append", da).ok, "doc_append via ToolRuntime");

        json::Value dr = json::Value::make_object();
        dr["name"] = "tool_lessons.md";
        const auto drr = rt.execute("doc_read", dr);
        check(drr.ok && drr.output.find("bwrap sandbox") != std::string::npos, "doc_read via ToolRuntime");
    }

    // list_dir, find_files, grep_text, read_file.
    {
        json::Value ld = json::Value::make_object();
        ld["path"] = ".";
        check(rt.execute("list_dir", ld).output.find("cfg.ini") != std::string::npos, "list_dir");

        json::Value ff = json::Value::make_object();
        ff["root"] = ".";
        ff["pattern"] = "*.ini";
        check(rt.execute("find_files", ff).output.find("cfg.ini") != std::string::npos, "find_files");

        json::Value gt = json::Value::make_object();
        gt["path"] = ".";
        gt["pattern"] = "threads=2";
        check(rt.execute("grep_text", gt).output.find("cfg.ini") != std::string::npos, "grep_text");

        json::Value rf = json::Value::make_object();
        rf["path"] = "cfg.ini";
        rf["start_line"] = 1;
        rf["end_line"] = 2;
        check(rt.execute("read_file", rf).output.find("1: threads=2") != std::string::npos, "read_file");
    }
}

void test_doc_reader(const fs::path& dir) {
    // JSON
    const fs::path jf = dir / "test.json";
    write_bytes(jf, R"({"alpha":1,"beta":"hello"})");
    const auto jr = tools::DocReader::read(jf.string());
    check(jr.ok && jr.format == "json" && jr.metadata.find("\"valid_json\":true") != std::string::npos,
          "DocReader JSON");

    // HTML
    const fs::path hf = dir / "test.html";
    write_bytes(hf, "<!doctype html><html><head><style>body{color:red}</style><script>alert(1)</script></head>"
                    "<body><h1>Title &amp; More</h1><p>Hello&#32;<b>world</b>!</p></body></html>");
    const auto hr = tools::DocReader::read(hf.string());
    check(hr.ok && hr.format == "html" && hr.content.find("Title & More") != std::string::npos &&
          hr.content.find("alert") == std::string::npos && hr.content.find("color:red") == std::string::npos,
          "DocReader HTML strips scripts/styles and decodes entities");

    // RTF
    const fs::path rf = dir / "test.rtf";
    write_bytes(rf, R"({\rtf1\ansi{\fonttbl{\f0 Arial;}}{\colortbl;\red0\green0\blue0;}\b Hello\b0  \par World \u231?c!})");
    const auto rr = tools::DocReader::read(rf.string());
    check(rr.ok && rr.format == "rtf" && rr.content.find("Hello") != std::string::npos &&
          rr.content.find("World") != std::string::npos && rr.content.find("Arial") == std::string::npos,
          "DocReader RTF strips control words and destinations");

    // SQLite3
    const fs::path sf = dir / "sample.sqlite";
    {
        sqlite3* db = nullptr;
        check(sqlite3_open(sf.c_str(), &db) == SQLITE_OK, "create test sqlite db");
        sqlite3_exec(db, "CREATE TABLE notes(id INTEGER PRIMARY KEY, body TEXT, raw BLOB);"
                         "INSERT INTO notes(body, raw) VALUES('hello sqlite', X'01020304');",
                     nullptr, nullptr, nullptr);
        sqlite3_close(db);
    }
    const auto sr = tools::DocReader::read(sf.string());
    check(sr.ok && sr.format == "sqlite" && sr.content.find("hello sqlite") != std::string::npos &&
          sr.content.find("<blob 4 bytes>") != std::string::npos,
          "DocReader SQLite read-only schema + sample rows");

    // Minimal valid DOCX (ZIP containing word/document.xml) generated with Python zipfile.
    const fs::path dx = dir / "sample.docx";
    const auto pr = util::run_exec_capture({
        "/usr/bin/python3", "-c",
        "import zipfile, sys\n"
        "with zipfile.ZipFile(sys.argv[1], 'w') as z:\n"
        "  z.writestr('word/document.xml', "
        "'<w:document><w:body><w:p><w:r><w:t>Hello DOCX &amp; YAVER</w:t></w:r></w:p></w:body></w:document>')\n",
        dx.string()
    });
    check(pr.spawned && pr.exit_code == 0, "generate sample.docx");
    const auto dr = tools::DocReader::read(dx.string());
    check(dr.ok && dr.format == "docx" && dr.content.find("Hello DOCX & YAVER") != std::string::npos,
          "DocReader ZIP/DOCX extracts word/document.xml");

    // Binary ELF magic detection (must never emit raw control bytes).
    const fs::path bf = dir / "fake.bin";
    std::string bin_data = std::string("\x7f" "ELF\x02\x01\x01\x00\x00\x00\x01\x02", 12) + "READABLE_MARKER";
    write_bytes(bf, bin_data);
    const auto br = tools::DocReader::read(bf.string());
    bool has_ctrl = false;
    for (unsigned char c : br.content) {
        if (c < 0x09u || (c > 0x0Du && c < 0x20u)) has_ctrl = true;
    }
    check(br.ok && br.format == "binary:elf" && !has_ctrl &&
          br.content.find("READABLE_MARKER") != std::string::npos,
          "DocReader binary ELF safe printable summary");

    // XLSX shared strings + sheet TSV extraction
    const fs::path xf = dir / "sample.xlsx";
    const auto xpr = util::run_exec_capture({
        "/usr/bin/python3", "-c",
        "import zipfile, sys\n"
        "with zipfile.ZipFile(sys.argv[1], 'w') as z:\n"
        "  z.writestr('xl/workbook.xml', '<workbook/>')\n"
        "  z.writestr('xl/sharedStrings.xml', '<sst><si><t>Tool</t></si><si><t>Status</t></si></sst>')\n"
        "  z.writestr('xl/worksheets/sheet1.xml', '<worksheet><sheetData>"
        "<row><c t=\"s\"><v>0</v></c><c t=\"s\"><v>1</v></c></row>"
        "<row><c t=\"inlineStr\"><is><t>YAVER</t></is></c><c><v>19</v></c></row>"
        "</sheetData></worksheet>')\n",
        xf.string()
    });
    check(xpr.spawned && xpr.exit_code == 0, "generate sample.xlsx");
    const auto xr = tools::DocReader::read(xf.string());
    check(xr.ok && xr.format == "xlsx" && xr.content.find("Tool\tStatus") != std::string::npos &&
          xr.content.find("YAVER\t19") != std::string::npos,
          "DocReader XLSX sharedStrings + inlineStr + numeric TSV");

    // PDF fallback metadata reader (minimal header/catalog without stream text)
    const fs::path pf = dir / "meta.pdf";
    write_bytes(pf, "%PDF-1.7\n1 0 obj << /Type /Pages /Count 3 >> endobj\n"
                    "2 0 obj << /Title (YAVER Spec) /Author (Yunus) >> endobj\n%%EOF\n");
    const auto pfr = tools::DocReader::read(pf.string());
    check(pfr.ok && pfr.format == "pdf" && pfr.content.find("Estimated Pages: 3") != std::string::npos &&
          pfr.content.find("YAVER Spec") != std::string::npos,
          "DocReader PDF fallback metadata reader");
}

void test_connectivity_raii() {
    const auto t0 = std::chrono::steady_clock::now();
    {
        tools::ConnectivityMonitor mon(true, std::chrono::seconds(15));
        (void)mon.status_label();
        mon.stop();
        mon.stop(); // idempotent
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    check(ms < 3000, "ConnectivityMonitor RAII start/stop returns promptly (" + std::to_string(ms) + "ms)");
}

void test_tool_call_parser() {
    const std::string reply =
        "<think>\nLet me mention <tool_call>{\"name\":\"rm\",\"arguments\":{\"path\":\"nope\"}}</tool_call> as an example.\n</think>\n"
        "Checking now:\n"
        "<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\"src\"}}</tool_call>\n"
        "<tool_call> {\"name\": \"grep_text\", \"arguments\": {\"path\": \"src\", \"pattern\": \"Yaver\"}} </tool_call>\n"
        "<tool_call>not valid json</tool_call>";
    std::vector<std::string> errs;
    const auto calls = tools::ToolRuntime::parse_tool_calls(reply, &errs);
    check(calls.size() == 2, "parse_tool_calls skips <think> and malformed JSON");
    check(calls[0].name == "list_dir" && calls[0].arguments.get_string("path") == "src",
          "parse_tool_calls call[0]");
    check(calls[1].name == "grep_text" && calls[1].arguments.get_string("pattern") == "Yaver",
          "parse_tool_calls call[1]");
    check(errs.size() == 1, "parse_tool_calls reports malformed block");
    errs.clear();
    const auto invalid = tools::ToolRuntime::parse_tool_calls(
        R"(<tool_call>{"name":"list_dir","arguments":"{"}</tool_call>)"
        R"(<tool_call>{"name":"list_dir","args":[]}</tool_call>)", &errs);
    check(invalid.empty() && errs.size() == 2, "Malformed arguments cannot fall back to tool defaults");
}

void test_knowledge_and_popup_tools(const fs::path& ws, const fs::path& data_dir) {
    memory::JarvisMemory mem(data_dir.string());
    tools::ConnectivityMonitor net(false, std::chrono::seconds(60));
    knowledge::Library04K kb;
    const bool kb_loaded = kb.discover_and_load(".", data_dir.string());
    knowledge::PopupTemplateEngine tpl;
    popup::PopupManager popups;

    std::vector<popup::PopupEvent> events;
    popups.set_test_sink([&](const popup::PopupEvent& ev) { events.push_back(ev); });

    tools::ToolRuntimeConfig cfg;
    cfg.workspace_root = ws.string();
    cfg.data_dir = data_dir.string();
    cfg.memory = &mem;
    cfg.connectivity = &net;
    cfg.knowledge = &kb;
    cfg.popup_templates = &tpl;
    cfg.popups = &popups;
    tools::ToolRuntime rt(cfg);

    if (kb_loaded) {
        json::Value sargs = json::Value::make_object();
        sargs["query"] = "inverted index compression";
        sargs["top_k"] = 3;
        const auto sr = rt.execute("knowledge_search", sargs);
        check(sr.ok && sr.data["hits"].as_array().size() >= 1,
              "knowledge_search returns ranked results from library04Kn0wledge");
        const std::string first_id = sr.data["hits"][0].get_string("id");
        json::Value rargs = json::Value::make_object();
        rargs["id"] = first_id;
        rargs["max_bytes"] = 4096;
        const auto rr = rt.execute("knowledge_read", rargs);
        check(rr.ok && !rr.output.empty(), "knowledge_read decompresses document from .ykb");
    }

    // Open an ephemeral HTML popup for highlighting capital letters
    {
        json::Value pargs = json::Value::make_object();
        pargs["prompt"] = "write and open a small quick tool for highlighting capital letters in a text";
        const auto pr = rt.execute("popup_open", pargs);
        check(pr.ok, "popup_open succeeded for capital letters highlighter");
        check(!events.empty() && events.back().type == popup::FrameType::LOAD_HTML,
              "popup_open emitted LOAD_HTML frame");
        check(events.back().payload.find("Content-Security-Policy") != std::string::npos,
              "popup_open hardened HTML with strict offline CSP");
        check(popups.open_count() == 1, "popup stays open until closed");

        // Verify zero standalone .html files were created on disk!
        bool found_html_on_disk = false;
        for (const auto& dir : {ws, data_dir}) {
            std::error_code ec;
            for (const auto& ent : fs::recursive_directory_iterator(dir, ec)) {
                if (ent.is_regular_file(ec) && ent.path().extension() == ".html") {
                    found_html_on_disk = true;
                }
            }
        }
        check(!found_html_on_disk, "ephemeral popup created zero standalone .html files on disk");

        // Verify JarvisMemory retained full HTML code & metadata
        const auto hist = mem.get_recent_popups(5);
        check(!hist.empty() && hist[0].html_code.size() > 200 && hist[0].saved_path.empty(),
              "JarvisMemory retained ephemeral popup HTML code with empty saved_path");

        // Live-patch popup via popup_update without closing it
        json::Value uargs = json::Value::make_object();
        uargs["tweak"] = "switch to dark mode and increase font size";
        const auto ur = rt.execute("popup_update", uargs);
        check(ur.ok && events.size() >= 2 && events.back().type == popup::FrameType::EVAL_JS,
              "popup_update live-patched open popup via EVAL_JS");

        // popup_list reports open popup and memory history
        const auto lr = rt.execute("popup_list", json::Value::make_object());
        check(lr.ok && lr.data["open"].as_array().size() == 1 && lr.data["history"].as_array().size() >= 1,
              "popup_list returns open popups and history");

        // Close popup and confirm it is gone
        check(popups.close_popup(popups.latest_open_id()), "close_popup removes active popup");
        check(popups.open_count() == 0, "closed popup is gone");
    }
}

} // namespace

int main() {
    const std::string root = make_temp_dir("memtools");
    const fs::path base(root);
    const fs::path mem_dir = base / "mem";
    const fs::path ws_dir = base / "ws";
    const fs::path rt_data = base / "rt_data";
    const fs::path docs_dir = base / "docs";
    const fs::path kb_ws = base / "kb_ws";
    const fs::path kb_data = base / "kb_data";
    fs::create_directories(ws_dir);
    fs::create_directories(docs_dir);
    fs::create_directories(kb_ws);
    fs::create_directories(kb_data);

    test_mini_json();
    test_jarvis_memory_persistence(mem_dir);
    test_memory_corrections(base / "corrections");
    test_prompt_recall(base / "recall");
    test_delete_shield_and_permissions(ws_dir, rt_data);
    test_doc_reader(docs_dir);
    test_tool_call_parser();
    test_knowledge_and_popup_tools(kb_ws, kb_data);
    test_connectivity_raii();

    // UTF-8 Turkish case-folding & anti-repetition recall filter regression
    {
        const fs::path tr_dir = base / "tr_mem";
        fs::create_directories(tr_dir);
        memory::JarvisMemory tr_mem(tr_dir.string());
        check(tr_mem.record_turn_and_persist("user", "Benim adım İSMAİL") > 0,
              "Record Turkish uppercase name declaration");
        check(tr_mem.personal_answer("Adım ne?").find("İSMAİL") != std::string::npos,
              "Recall Turkish uppercase name");
        check(tr_mem.record_turn_and_persist("user", "Adım İsmail değil") > 0,
              "Retract Turkish name across UTF-8 case difference (İSMAİL vs İsmail)");
        check(tr_mem.personal_answer("Adım ne?").empty(),
              "Retracted Turkish name is no longer answered");
        // Repetitive assistant turns must be filtered from recall context
        const std::string rep_loop =
            "The server failed to start because of port conflict. "
            "The server failed to start because of port conflict. "
            "The server failed to start because of port conflict. "
            "The server failed to start because of port conflict.";
        check(tr_mem.record_turn_and_persist("assistant", rep_loop) > 0, "Record repetitive turn");
        const std::string ctx = tr_mem.build_recall_context("port conflict", {}, 1200, 0, true);
        check(ctx.find("port conflict") == std::string::npos,
              "Repetitive historical assistant turn is excluded from recall context");
    }

    // Note: intentionally not deleting test temp files from C++ runtime code.
    std::cout << "Passed: " << g_pass << ", Failed: " << g_fail << ", TempDir: " << root << "\n";
    return g_fail == 0 ? 0 : 1;
}
