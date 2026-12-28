#pragma once

#include "tools/tool_runtime.hpp"

namespace yaver::app {

// A permission decision is independent of the success of other tools in this step.
struct ToolOutcome {
    bool attempted = false;
    bool failed = false;
    bool declined = false;

    void record(const tools::ToolResult& result, bool& last_tool_ok, int& error_streak) {
        if (result.denied && !result.blocked_delete) {
            declined = true;
            return;
        }
        attempted = true;
        last_tool_ok = result.ok && !result.blocked_delete;
        failed |= !last_tool_ok;
        error_streak = last_tool_ok ? 0 : (error_streak < 5 ? error_streak + 1 : 5);
    }

    float reward() const {
        if (failed) return -0.5f;
        return attempted && !declined ? 0.25f : 0.0f;
    }

    void merge(const ToolOutcome& step) {
        attempted |= step.attempted;
        failed |= step.failed;
        declined |= step.declined;
    }
};

} // namespace yaver::app
