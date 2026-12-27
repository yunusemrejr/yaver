#include "app/yaver_app.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    yaver::app::AppOptions opts;
    std::string cli_err;
    if (!yaver::app::YaverApp::parse_cli(argc, argv, opts, &cli_err)) {
        std::cerr << "[YAVER] " << cli_err << "\n\n" << yaver::app::YaverApp::usage_text();
        return 2;
    }

    yaver::app::YaverApp app(std::move(opts));
    return app.run();
}
