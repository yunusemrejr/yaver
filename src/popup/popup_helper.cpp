#include "popup/popup_protocol.hpp"

#include <glib-unix.h>
#include <gtk/gtk.h>
#include <webkit2/webkit2.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {

using namespace yaver::popup;

constexpr int kResponseWriteTimeoutMs = 150;

class ScopedSigpipeBlock {
public:
    ScopedSigpipeBlock() noexcept {
        sigemptyset(&pipe_set_);
        sigaddset(&pipe_set_, SIGPIPE);
        sigset_t old_set{};
        if (::pthread_sigmask(SIG_BLOCK, &pipe_set_, &old_set) == 0) {
            guarded_ = true;
            was_blocked_ = (sigismember(&old_set, SIGPIPE) == 1);
            old_set_ = old_set;
        }
    }

    ~ScopedSigpipeBlock() noexcept {
        if (!guarded_) return;
        if (!was_blocked_) {
            struct timespec zero{0, 0};
            while (::sigtimedwait(&pipe_set_, nullptr, &zero) > 0 || errno == EINTR) {}
        }
        ::pthread_sigmask(SIG_SETMASK, &old_set_, nullptr);
    }

    ScopedSigpipeBlock(const ScopedSigpipeBlock&) = delete;
    ScopedSigpipeBlock& operator=(const ScopedSigpipeBlock&) = delete;

private:
    sigset_t pipe_set_{};
    sigset_t old_set_{};
    bool guarded_ = false;
    bool was_blocked_ = false;
};

struct AppState {
    GtkWidget* window = nullptr;
    WebKitWebView* webview = nullptr;
    bool shown = false;
    bool pending_load_ack = false;
    bool closed_sent = false;

    // Incremental frame parser state (zero memmove overhead).
    uint8_t header_buf[sizeof(FrameHeader)]{};
    size_t header_got = 0;
    bool reading_payload = false;
    FrameType current_type = FrameType::CLOSE;
    uint32_t payload_expected = 0;
    std::string payload_buf;
};

bool write_response_frame(FrameType type, std::string_view payload) noexcept {
    if (!is_response_frame_type(type)) return false;
    if (payload.size() > kMaxResponsePayloadBytes) {
        payload = payload.substr(0, kMaxResponsePayloadBytes);
    }
    const std::string frame = encode_frame(type, payload);
    if (frame.empty()) return false;

    ScopedSigpipeBlock sigpipe_guard;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(kResponseWriteTimeoutMs);
    size_t offset = 0;
    while (offset < frame.size()) {
        const ssize_t wr = ::write(STDOUT_FILENO, frame.data() + offset, frame.size() - offset);
        if (wr > 0) {
            offset += static_cast<size_t>(wr);
            continue;
        }
        if (wr == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const auto rem_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd{};
        pfd.fd = STDOUT_FILENO;
        pfd.events = POLLOUT;
        const int pr = ::poll(&pfd, 1, static_cast<int>(std::max<int64_t>(1, rem_ms)));
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            return false;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    }
    return true;
}

void emit_closed_once(AppState* app, std::string_view reason = "") noexcept {
    if (!app || app->closed_sent) return;
    app->closed_sent = true;
    write_response_frame(FrameType::CLOSED, reason);
}

int run_self_check() {
    auto fail = [](const char* msg) -> int {
        std::fprintf(stderr, "yaver-popup --self-check FAILED: %s\n", msg);
        return 1;
    };

    if (std::memcmp(kMagic, "YPOP", 4) != 0) return fail("magic mismatch");
    if (sizeof(FrameHeader) != 12) return fail("header size mismatch");

    // Frame encode/decode round-trip.
    const std::string load_payload = encode_load_html("Hello — Popup", 900, 620, "<html><body>Hi</body></html>");
    if (load_payload.empty()) return fail("encode_load_html returned empty");
    const std::string load_frame = encode_frame(FrameType::LOAD_HTML, load_payload);
    if (load_frame.size() != sizeof(FrameHeader) + load_payload.size()) return fail("encode_frame size mismatch");

    FrameType ft = FrameType::CLOSE;
    uint32_t plen = 0;
    if (!decode_header(reinterpret_cast<const uint8_t*>(load_frame.data()), load_frame.size(), ft, plen)) {
        return fail("decode_header failed for valid LOAD_HTML frame");
    }
    if (ft != FrameType::LOAD_HTML || plen != load_payload.size()) return fail("decode_header values mismatch");

    std::string out_title;
    std::string out_html;
    int out_w = 0;
    int out_h = 0;
    if (!decode_load_html(std::string_view(load_frame.data() + sizeof(FrameHeader), plen),
                          out_title, out_w, out_h, out_html)) {
        return fail("decode_load_html failed");
    }
    if (out_title != "Hello — Popup" || out_w != 900 || out_h != 620 ||
        out_html != "<html><body>Hi</body></html>") {
        return fail("decode_load_html round-trip mismatch");
    }

    // EVAL_JS and CLOSE round-trip.
    const std::string js_frame = encode_frame(FrameType::EVAL_JS, "document.title='ok';");
    if (!decode_header(reinterpret_cast<const uint8_t*>(js_frame.data()), js_frame.size(), ft, plen) ||
        ft != FrameType::EVAL_JS || plen != 20) {
        return fail("EVAL_JS frame round-trip failed");
    }
    const std::string close_frame = encode_frame(FrameType::CLOSE, "");
    if (!decode_header(reinterpret_cast<const uint8_t*>(close_frame.data()), close_frame.size(), ft, plen) ||
        ft != FrameType::CLOSE || plen != 0) {
        return fail("CLOSE frame round-trip failed");
    }

    // Bidirectional response frames (ACK, EVAL_RESULT, JS_ERROR, CLOSED).
    for (const FrameType rt : {FrameType::ACK, FrameType::EVAL_RESULT, FrameType::JS_ERROR, FrameType::CLOSED}) {
        const std::string rframe = encode_frame(rt, "ok");
        if (!decode_header(reinterpret_cast<const uint8_t*>(rframe.data()), rframe.size(), ft, plen) ||
            ft != rt || plen != 2 || !is_response_frame_type(ft) || is_request_frame_type(ft)) {
            return fail("response frame round-trip failed");
        }
    }

    // Reject malformed headers and oversized payloads.
    std::string bad = load_frame;
    bad[0] = 'X';
    if (decode_header(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), ft, plen)) {
        return fail("accepted bad magic");
    }
    bad = load_frame;
    bad[5] = 1;
    if (decode_header(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), ft, plen)) {
        return fail("accepted non-zero reserved byte");
    }
    bad = load_frame;
    bad[4] = 99;
    if (decode_header(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), ft, plen)) {
        return fail("accepted unknown frame type");
    }
    bad = load_frame;
    write_u32_le(bad.data() + 8, kMaxPayloadBytes + 1u);
    if (decode_header(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), ft, plen)) {
        return fail("accepted oversized payload length");
    }
    if (decode_load_html(std::string_view("short", 5), out_title, out_w, out_h, out_html)) {
        return fail("accepted truncated LOAD_HTML payload");
    }
    std::string bad_load = load_payload;
    write_u32_le(bad_load.data() + 8, static_cast<uint32_t>(bad_load.size()));
    if (decode_load_html(bad_load, out_title, out_w, out_h, out_html)) {
        return fail("accepted overflowing title_len");
    }

    // Reject oversized encode_frame.
    const std::string too_big(kMaxPayloadBytes + 1u, 'a');
    if (!encode_frame(FrameType::EVAL_JS, too_big).empty()) {
        return fail("encode_frame allowed payload > 4 MiB");
    }

    // Clamping and title sanitization.
    if (clamp_width(10) != 360 || clamp_width(9999) != 1600 || clamp_width(800) != 800) {
        return fail("clamp_width failed");
    }
    if (clamp_height(10) != 260 || clamp_height(9999) != 1100 || clamp_height(600) != 600) {
        return fail("clamp_height failed");
    }
    if (sanitize_title("  Hi\r\nThere\x01!  ") != "Hi There !") {
        return fail("sanitize_title failed");
    }

    // Strict offline CSP invariant + injection checks.
    if (kStrictOfflineCspMeta.find("connect-src 'none'") == std::string_view::npos) {
        return fail("kStrictOfflineCspMeta missing connect-src 'none'");
    }
    const std::string injected_plain = inject_strict_offline_csp("<h1>Hello</h1>");
    if (injected_plain.find(kStrictOfflineCspMeta) != 0) {
        return fail("CSP not prepended to fragment");
    }

    const std::string doc_with_head = "<!DOCTYPE html><html><HEAD lang=\"en\"><title>T</title></HEAD><body>x</body></html>";
    const std::string injected_head = inject_strict_offline_csp(doc_with_head);
    const size_t head_end = doc_with_head.find('>', doc_with_head.find("<HEAD")) + 1;
    if (injected_head.find(kStrictOfflineCspMeta) != head_end) {
        return fail("CSP not inserted right after <HEAD>");
    }

    const std::string commented =
        "<!-- <head><meta http-equiv=\"Content-Security-Policy\" content=\"default-src *\"> -->"
        "<html><head><script>const s = '<meta http-equiv=\"Content-Security-Policy\" content=\"default-src *\">';</script></head></html>";
    const std::string injected_commented = inject_strict_offline_csp(commented);
    if (injected_commented.find(kStrictOfflineCspMeta) == std::string::npos) {
        return fail("commented or scripted fake CSP bypassed injection");
    }

    // RCDATA / template decoy CSP checks.
    for (const char* tag_name : {"title", "textarea", "template"}) {
        const std::string decoy =
            std::string("<!doctype html><html><head><") + tag_name + ">" +
            std::string(kStrictOfflineCspMeta) + "</" + tag_name + "></head></html>";
        const std::string out = inject_strict_offline_csp(decoy);
        if (out == decoy || out.find(kStrictOfflineCspMeta) != std::string("<!doctype html><html><head>").size()) {
            return fail("RCDATA/template decoy bypassed strict offline CSP injection");
        }
    }

    const std::string weak_csp =
        "<!doctype html><html><head><META HTTP-EQUIV='content-security-policy' CONTENT=\"default-src *\"></head></html>";
    if (inject_strict_offline_csp(weak_csp).find(kStrictOfflineCspMeta) == std::string::npos) {
        return fail("weak CSP bypassed strict offline CSP injection");
    }

    const std::string exact_existing =
        std::string("<!doctype html><html><head>") + std::string(kStrictOfflineCspMeta) + "</head></html>";
    if (inject_strict_offline_csp(exact_existing) != exact_existing) {
        return fail("double-injected CSP when exact strict CSP already present");
    }

    const std::string doc_html_only = "<!DOCTYPE html><html lang=\"en\"><body>Hi</body></html>";
    const std::string injected_html_only = inject_strict_offline_csp(doc_html_only);
    if (injected_html_only.find("<head>" + std::string(kStrictOfflineCspMeta) + "</head>") == std::string::npos) {
        return fail("CSP not wrapped in <head> when <html> exists without <head>");
    }

    return 0;
}

bool is_allowed_uri(const gchar* uri) noexcept {
    if (!uri || !*uri) return false;
    // Allow ONLY about:blank for top-level navigation; blocks both external URLs and
    // top-level data:text/html navigation (which would otherwise escape our injected CSP).
    // Inline img-src data: / font-src data: subresources are unaffected by navigation policy.
    return std::strcmp(uri, "about:blank") == 0;
}

gboolean on_decide_policy(WebKitWebView* /*webview*/,
                          WebKitPolicyDecision* decision,
                          WebKitPolicyDecisionType decision_type,
                          gpointer /*user_data*/) {
    switch (decision_type) {
        case WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION: {
            auto* nav_decision = WEBKIT_NAVIGATION_POLICY_DECISION(decision);
            WebKitNavigationAction* action = webkit_navigation_policy_decision_get_navigation_action(nav_decision);
            WebKitURIRequest* req = action ? webkit_navigation_action_get_request(action) : nullptr;
            const gchar* uri = req ? webkit_uri_request_get_uri(req) : nullptr;
            if (is_allowed_uri(uri)) {
                webkit_policy_decision_use(decision);
            } else {
                webkit_policy_decision_ignore(decision);
            }
            return TRUE;
        }
        case WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION:
            webkit_policy_decision_ignore(decision);
            return TRUE;
        case WEBKIT_POLICY_DECISION_TYPE_RESPONSE: {
            auto* resp_decision = WEBKIT_RESPONSE_POLICY_DECISION(decision);
            WebKitURIRequest* req = webkit_response_policy_decision_get_request(resp_decision);
            const gchar* uri = req ? webkit_uri_request_get_uri(req) : nullptr;
            if (is_allowed_uri(uri)) {
                webkit_policy_decision_use(decision);
            } else {
                webkit_policy_decision_ignore(decision);
            }
            return TRUE;
        }
        default:
            webkit_policy_decision_ignore(decision);
            return TRUE;
    }
}

void on_load_changed(WebKitWebView* /*webview*/, WebKitLoadEvent load_event, gpointer user_data) {
    auto* app = static_cast<AppState*>(user_data);
    if (load_event == WEBKIT_LOAD_FINISHED && app->pending_load_ack) {
        app->pending_load_ack = false;
        write_response_frame(FrameType::ACK, "loaded");
    }
}

gboolean on_load_failed(WebKitWebView* /*webview*/,
                        WebKitLoadEvent /*load_event*/,
                        const gchar* /*failing_uri*/,
                        GError* error,
                        gpointer user_data) {
    auto* app = static_cast<AppState*>(user_data);
    if (error && g_error_matches(error, WEBKIT_NETWORK_ERROR, WEBKIT_NETWORK_ERROR_CANCELLED)) {
        return FALSE;
    }
    if (app->pending_load_ack) {
        app->pending_load_ack = false;
        const char* msg = (error && error->message) ? error->message : "load failed";
        write_response_frame(FrameType::JS_ERROR, msg);
    }
    return FALSE;
}

void on_eval_js_finished(GObject* source_object, GAsyncResult* res, gpointer /*user_data*/) {
    GError* gerr = nullptr;
    JSCValue* val = webkit_web_view_evaluate_javascript_finish(
        WEBKIT_WEB_VIEW(source_object), res, &gerr);
    if (gerr) {
        const char* msg = gerr->message ? gerr->message : "JavaScript evaluation error";
        write_response_frame(FrameType::JS_ERROR, msg);
        g_error_free(gerr);
        return;
    }
    if (val) {
        if (jsc_value_is_string(val) || jsc_value_is_number(val) || jsc_value_is_boolean(val)) {
            gchar* s = jsc_value_to_string(val);
            if (s) {
                write_response_frame(FrameType::EVAL_RESULT, s);
                g_free(s);
            }
        } else if (jsc_value_is_object(val) || jsc_value_is_array(val)) {
            gchar* s = jsc_value_to_json(val, 0);
            if (s) {
                write_response_frame(FrameType::EVAL_RESULT, s);
                g_free(s);
            }
        } else {
            write_response_frame(FrameType::EVAL_RESULT, "");
        }
        g_object_unref(val);
    }
}

void on_window_destroy(GtkWidget* /*widget*/, gpointer user_data) {
    auto* app = static_cast<AppState*>(user_data);
    emit_closed_once(app, "window");
    gtk_main_quit();
}

gboolean on_unix_signal(gpointer user_data) {
    auto* app = static_cast<AppState*>(user_data);
    emit_closed_once(app, "signal");
    gtk_main_quit();
    return G_SOURCE_REMOVE;
}

bool dispatch_frame(AppState* app) {
    switch (app->current_type) {
        case FrameType::LOAD_HTML: {
            std::string title;
            std::string html;
            int width = 0;
            int height = 0;
            if (!decode_load_html(app->payload_buf, title, width, height, html)) {
                return false;
            }
            const int w = clamp_width(width);
            const int h = clamp_height(height);
            const std::string clean_title = sanitize_title(title);
            std::string window_title = clean_title.empty()
                ? std::string("YAVER Temporary Popup")
                : (clean_title + " \xE2\x80\x94 YAVER Temporary Popup");
            gchar* valid_title = g_utf8_make_valid(window_title.c_str(), static_cast<gssize>(window_title.size()));
            gtk_window_set_title(GTK_WINDOW(app->window), valid_title);
            g_free(valid_title);

            if (!app->shown) {
                gtk_window_set_default_size(GTK_WINDOW(app->window), w, h);
            }
            gtk_window_resize(GTK_WINDOW(app->window), w, h);
            app->pending_load_ack = true;
            const std::string csp_html = inject_strict_offline_csp(html);
            webkit_web_view_load_html(app->webview, csp_html.c_str(), "about:blank");
            if (!app->shown) {
                gtk_widget_show_all(app->window);
                app->shown = true;
            }
            gtk_window_present(GTK_WINDOW(app->window));
            return true;
        }
        case FrameType::EVAL_JS: {
            if (!app->payload_buf.empty()) {
                webkit_web_view_evaluate_javascript(
                    app->webview,
                    app->payload_buf.data(),
                    static_cast<gssize>(app->payload_buf.size()),
                    nullptr,
                    nullptr,
                    nullptr,
                    on_eval_js_finished,
                    nullptr);
            } else {
                write_response_frame(FrameType::EVAL_RESULT, "");
            }
            return true;
        }
        case FrameType::CLOSE:
            emit_closed_once(app, "close");
            return false;
        default:
            return false;
    }
}

gboolean on_stdin_ready(GIOChannel* /*source*/, GIOCondition condition, gpointer user_data) {
    auto* app = static_cast<AppState*>(user_data);

    while (true) {
        if (!app->reading_payload) {
            const size_t need = sizeof(FrameHeader) - app->header_got;
            const ssize_t n = ::read(STDIN_FILENO, app->header_buf + app->header_got, need);
            if (n > 0) {
                app->header_got += static_cast<size_t>(n);
                if (app->header_got == sizeof(FrameHeader)) {
                    FrameType ft = FrameType::CLOSE;
                    uint32_t plen = 0;
                    if (!decode_header(app->header_buf, sizeof(FrameHeader), ft, plen) ||
                        !is_request_frame_type(ft)) {
                        emit_closed_once(app, "protocol");
                        gtk_main_quit();
                        return G_SOURCE_REMOVE;
                    }
                    app->header_got = 0;
                    app->current_type = ft;
                    app->payload_expected = plen;
                    app->payload_buf.clear();
                    if (plen == 0) {
                        if (!dispatch_frame(app)) {
                            gtk_main_quit();
                            return G_SOURCE_REMOVE;
                        }
                    } else {
                        app->payload_buf.reserve(plen);
                        app->reading_payload = true;
                    }
                }
                continue;
            }
            if (n == 0) {
                emit_closed_once(app, "eof");
                gtk_main_quit();
                return G_SOURCE_REMOVE;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            emit_closed_once(app, "ioerr");
            gtk_main_quit();
            return G_SOURCE_REMOVE;
        }

        const size_t have = app->payload_buf.size();
        const size_t need = app->payload_expected - have;
        char chunk[16384];
        const size_t want = std::min(need, sizeof(chunk));
        const ssize_t n = ::read(STDIN_FILENO, chunk, want);
        if (n > 0) {
            app->payload_buf.append(chunk, static_cast<size_t>(n));
            if (app->payload_buf.size() == app->payload_expected) {
                app->reading_payload = false;
                const bool keep_going = dispatch_frame(app);
                // Clear payload immediately after loading into WebKit so RAM is released promptly.
                app->payload_buf.clear();
                if (app->payload_buf.capacity() > 65536u) {
                    app->payload_buf.shrink_to_fit();
                }
                if (!keep_going) {
                    gtk_main_quit();
                    return G_SOURCE_REMOVE;
                }
            }
            continue;
        }
        if (n == 0) {
            emit_closed_once(app, "eof");
            gtk_main_quit();
            return G_SOURCE_REMOVE;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        emit_closed_once(app, "ioerr");
        gtk_main_quit();
        return G_SOURCE_REMOVE;
    }

    if ((condition & (G_IO_HUP | G_IO_ERR)) != 0) {
        emit_closed_once(app, "hup");
        gtk_main_quit();
        return G_SOURCE_REMOVE;
    }
    return G_SOURCE_CONTINUE;
}

} // namespace

int main(int argc, char** argv) {
    bool warm_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-check") == 0 && argc == 2) {
            return run_self_check();
        }
        if (std::strcmp(argv[i], "--warm") == 0) {
            warm_mode = true;
        }
    }

    std::signal(SIGPIPE, SIG_IGN);
    gtk_init(&argc, &argv);

    const int in_flags = ::fcntl(STDIN_FILENO, F_GETFL, 0);
    if (in_flags >= 0) {
        ::fcntl(STDIN_FILENO, F_SETFL, in_flags | O_NONBLOCK);
    }
    const int out_flags = ::fcntl(STDOUT_FILENO, F_GETFL, 0);
    if (out_flags >= 0) {
        ::fcntl(STDOUT_FILENO, F_SETFL, out_flags | O_NONBLOCK);
    }

    AppState app;
    app.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(app.window), "YAVER Temporary Popup");
    gtk_window_set_default_size(GTK_WINDOW(app.window), 920, 640);
    g_signal_connect(app.window, "destroy", G_CALLBACK(on_window_destroy), &app);

    // Strictly ephemeral context: zero disk cache, cookies, IndexedDB, localStorage, or favicons.
    WebKitWebContext* context = webkit_web_context_new_ephemeral();
    webkit_web_context_set_cache_model(context, WEBKIT_CACHE_MODEL_DOCUMENT_VIEWER);

    GtkWidget* webview_widget = webkit_web_view_new_with_context(context);
    g_object_unref(context);
    app.webview = WEBKIT_WEB_VIEW(webview_widget);

    WebKitSettings* settings = webkit_settings_new();
    webkit_settings_set_allow_file_access_from_file_urls(settings, FALSE);
    webkit_settings_set_allow_universal_access_from_file_urls(settings, FALSE);
    webkit_settings_set_enable_developer_extras(settings, FALSE);
    webkit_settings_set_enable_write_console_messages_to_stdout(settings, FALSE);
    webkit_settings_set_enable_media_stream(settings, FALSE);
    webkit_settings_set_enable_javascript(settings, TRUE);
    webkit_settings_set_hardware_acceleration_policy(settings, WEBKIT_HARDWARE_ACCELERATION_POLICY_ON_DEMAND);
    webkit_web_view_set_settings(app.webview, settings);
    g_object_unref(settings);

    g_signal_connect(app.webview, "decide-policy", G_CALLBACK(on_decide_policy), nullptr);
    g_signal_connect(app.webview, "load-changed", G_CALLBACK(on_load_changed), &app);
    g_signal_connect(app.webview, "load-failed", G_CALLBACK(on_load_failed), &app);
    gtk_container_add(GTK_CONTAINER(app.window), webview_widget);

    // In --warm mode, keep the window hidden and pre-spawn the ephemeral WebProcess on an
    // empty CSP-locked about:blank document so the first LOAD_HTML displays near-instantly.
    if (warm_mode) {
        const std::string warm_html = inject_strict_offline_csp("<!doctype html><html><head></head><body></body></html>");
        webkit_web_view_load_html(app.webview, warm_html.c_str(), "about:blank");
    }

    GIOChannel* stdin_ch = g_io_channel_unix_new(STDIN_FILENO);
    g_io_channel_set_encoding(stdin_ch, nullptr, nullptr);
    g_io_channel_set_buffered(stdin_ch, FALSE);
    g_io_channel_set_close_on_unref(stdin_ch, FALSE);
    const guint watch_id = g_io_add_watch(
        stdin_ch,
        static_cast<GIOCondition>(G_IO_IN | G_IO_HUP | G_IO_ERR),
        on_stdin_ready,
        &app);
    g_io_channel_unref(stdin_ch);

    const guint term_id = g_unix_signal_add(SIGTERM, on_unix_signal, &app);
    const guint int_id = g_unix_signal_add(SIGINT, on_unix_signal, &app);

    gtk_main();

    emit_closed_once(&app, "exit");
    if (watch_id > 0 && g_main_context_find_source_by_id(nullptr, watch_id)) g_source_remove(watch_id);
    if (term_id > 0 && g_main_context_find_source_by_id(nullptr, term_id)) g_source_remove(term_id);
    if (int_id > 0 && g_main_context_find_source_by_id(nullptr, int_id)) g_source_remove(int_id);
    return 0;
}
