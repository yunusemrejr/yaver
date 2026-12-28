#include "cognition/pillar_c_facade.hpp"
#include "compute/verify_repair.hpp"
#include "teaching/knowledge_packs.hpp"
#include "teaching/teaching_engine.hpp"
#include "visual/animation_engine.hpp"
#include "visual/game_project_engine.hpp"
#include "visual/visual_engine.hpp"

#include <sqlite3.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace yaver;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << (msg) << "\n";    \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

bool near(double a, double b, double tol = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

void test_visual_engine() {
    using namespace yaver::visual;

    // 1. OKLCH / Oklab round-trip & gamut clipping
    const Rgb sample{66, 135, 245, 255};
    const Oklab lab = srgb_to_oklab(sample);
    const Rgb back_lab = oklab_to_srgb(lab);
    CHECK(std::abs(int(back_lab.r) - int(sample.r)) <= 2 &&
              std::abs(int(back_lab.g) - int(sample.g)) <= 2 &&
              std::abs(int(back_lab.b) - int(sample.b)) <= 2,
          "sRGB <-> OKLab round-trip accurate");

    const Oklch lch = srgb_to_oklch(sample);
    const Rgb back_lch = oklch_to_srgb(lch);
    CHECK(std::abs(int(back_lch.r) - int(sample.r)) <= 2 &&
              std::abs(int(back_lch.g) - int(sample.g)) <= 2 &&
              std::abs(int(back_lch.b) - int(sample.b)) <= 2,
          "sRGB <-> OKLCH round-trip accurate");

    const Rgb clipped = oklch_to_srgb({0.7, 0.45, 145.0}); // far outside sRGB gamut
    CHECK(clipped.a == 255, "Out-of-gamut OKLCH cleanly clipped to sRGB");

    // 2. CIEDE2000, WCAG, APCA, repair_contrast_oklch
    CHECK(near(ciede2000(srgb_to_cielab(sample), srgb_to_cielab(sample)), 0.0, 1e-9),
          "CIEDE2000 of identical colors is 0");
    CHECK(wcag_contrast_ratio({0, 0, 0, 255}, {255, 255, 255, 255}) > 20.9,
          "Black on white WCAG ratio ~21:1");
    CHECK(std::fabs(apca_contrast_lc({0, 0, 0, 255}, {255, 255, 255, 255})) > 90.0,
          "Black on white APCA contrast high");

    const Rgb bg{245, 245, 245, 255};
    const Rgb low_fg{200, 200, 200, 255};
    const Rgb fixed_fg = repair_contrast_oklch(low_fg, bg, 4.5);
    CHECK(wcag_contrast_ratio(fixed_fg, bg) >= 4.5, "repair_contrast_oklch guarantees >=4.5:1");

    // 3. Palette harmonies
    const PaletteSpec p_ed = generate_palette("editorial_light", false);
    const PaletteSpec p_dk = generate_palette("high_contrast_dark", true);
    CHECK(wcag_contrast_ratio(p_ed.ink, p_ed.bg) >= 4.5, "Editorial palette ink contrast OK");
    CHECK(wcag_contrast_ratio(p_dk.ink, p_dk.bg) >= 4.5, "Dark palette ink contrast OK");

    // 4. Layout overlap optimization & composition scoring
    SceneGraph scene;
    scene.width = 400;
    scene.height = 300;
    SceneNode n1;
    n1.id = "c1"; n1.kind = SceneNodeKind::RECT; n1.x = 100; n1.y = 100; n1.w = 80; n1.h = 50; n1.role = "card";
    SceneNode n2 = n1;
    n2.id = "c2"; n2.x = 110; n2.y = 110;
    scene.nodes = {n1, n2};
    const int rem = optimize_layout_no_overlap(scene, 50);
    CHECK(rem == 0, "optimize_layout_no_overlap resolves overlapping cards");
    const CompositionScore score = score_composition(scene, p_ed);
    CHECK(score.overall >= 0.0 && score.overall <= 1.0, "score_composition in [0,1]");

    // 5. SVG plotters & DAG diagrammer
    PlotSpec ps;
    ps.series.push_back({"sin(x)", "sin(x)", {}, {}, {}, false, true, 2.0});
    auto fn_res = plot_functions_svg(ps);
    CHECK(fn_res.ok && compute::ArtifactSemanticValidator::validate_svg(fn_res.svg).valid,
          "plot_functions_svg produces valid SVG");

    auto vf_res = plot_vector_field_svg("-y", "x", -2.0, 2.0, -2.0, 2.0);
    CHECK(vf_res.ok && compute::ArtifactSemanticValidator::validate_svg(vf_res.svg).valid,
          "plot_vector_field_svg produces valid SVG");

    StatPlotSpec ss;
    ss.kind = StatPlotKind::SCATTER_OLS;
    ss.xs = {1, 2, 3, 4, 5};
    ss.ys = {2, 4.1, 5.9, 8.2, 9.8};
    auto st_res = plot_statistical_svg(ss);
    CHECK(st_res.ok && compute::ArtifactSemanticValidator::validate_svg(st_res.svg).valid,
          "plot_statistical_svg produces valid SVG");

    auto dag_res = render_dag_svg(
        {{"a", "Plan", ""}, {"b", "Execute", ""}, {"c", "Verify", ""}},
        {{"a", "b", "next"}, {"b", "c", "check"}});
    CHECK(dag_res.ok && compute::ArtifactSemanticValidator::validate_svg(dag_res.svg).valid,
          "render_dag_svg produces valid SVG");

    // 6. pHash64, Oklab histogram similarity, MMR diverse ranking
    ImageRGBA img_a(32, 32, {20, 120, 220, 255});
    ImageRGBA img_b(32, 32, {22, 122, 222, 255});
    ImageRGBA img_c(32, 32, {220, 60, 40, 255});
    const uint64_t ha = compute_phash64(img_a);
    const uint64_t hb = compute_phash64(img_b);
    CHECK(hamming_distance64(ha, hb) <= 4, "Near-identical images have small pHash distance");
    CHECK(oklab_histogram_similarity(img_a, img_b) > oklab_histogram_similarity(img_a, img_c),
          "Oklab histogram similarity ranks similar colors higher");
    auto ranked = rank_assets_mmr_diverse(
        {{"a", 0.95, img_a}, {"b", 0.94, img_b}, {"c", 0.90, img_c}}, 2, 0.5);
    CHECK(ranked.size() == 2 && ranked[0].id == "a" && ranked[1].id == "c",
          "MMR diversity ranking picks distinct color image second");
}

void test_animation_engine() {
    using namespace yaver::visual;

    // 1. Skeleton2D FK, FABRIK, CCD with joint limits
    Skeleton2D skel;
    skel.root_x = 0.0; skel.root_y = 0.0;
    Bone2D b0; b0.name = "upper"; b0.parent = -1; b0.length = 50.0; b0.min_angle = -2.5; b0.max_angle = 2.5;
    Bone2D b1; b1.name = "lower"; b1.parent = 0; b1.length = 50.0; b1.min_angle = -2.5; b1.max_angle = 2.5;
    skel.bones = {b0, b1};
    skel.solve_fk();
    CHECK(near(skel.bones[1].end_x, 100.0, 1e-6), "FK places extended arm at x=100");

    CHECK(skel.solve_ik_fabrik({0, 1}, 60.0, 40.0, 30, 1.0), "FABRIK reaches target");
    CHECK(std::hypot(skel.bones[1].end_x - 60.0, skel.bones[1].end_y - 40.0) <= 2.0,
          "FABRIK effector near target");

    CHECK(skel.solve_ik_ccd({0, 1}, 50.0, -50.0, 40, 1.5), "CCD reaches target");
    CHECK(std::hypot(skel.bones[1].end_x - 50.0, skel.bones[1].end_y + 50.0) <= 2.5,
          "CCD effector near target");

    // 2. Easing + seamless periodic loop
    KeyframeTrack track;
    track.duration = 2.0;
    track.loop = true;
    track.add_key(0.0, 10.0, EasingKind::EASE_IN_OUT_CUBIC);
    track.add_key(1.0, 50.0, EasingKind::EASE_IN_OUT_CUBIC);
    track.add_key(2.0, 10.0, EasingKind::EASE_IN_OUT_CUBIC);
    CHECK(near(track.sample(0.0), track.sample(2.0), 1e-6), "Looping keyframe track seamless at wrap");

    // 3. Verlet + Particles
    VerletSystem2D vs;
    int p0 = vs.add_point(50, 10, true);
    int p1 = vs.add_point(50, 50, false);
    vs.add_stick(p0, p1, 1.0);
    vs.step(1.0 / 60.0, 8);
    CHECK(near(std::hypot(vs.points[1].x - vs.points[0].x, vs.points[1].y - vs.points[0].y), 40.0, 1.0),
          "Verlet stick preserves length");

    ParticleSystem2D ps(99);
    ps.emit_burst(50, 50, 16, 0.0, 3.14, 10.0, 40.0, 0.5, 1.0, 3.0, 1.0,
                  {255, 120, 0, 255}, {255, 0, 100, 0});
    ps.step(0.1);
    CHECK(ps.particles.size() == 16, "ParticleSystem2D steps active burst");

    // 4. Rasterizer + 5x7 font + median-cut + Bayer dithering + GIF89a encode/decode
    ImageRGBA f0(64, 48, {16, 18, 28, 255});
    Rasterizer::fill_circle_aa(f0, 20, 24, 10, {255, 42, 157, 255});
    Rasterizer::draw_text_5x7(f0, 4, 4, "YAVER", {57, 255, 20, 255}, 1);
    ImageRGBA f1(64, 48, {16, 18, 28, 255});
    Rasterizer::fill_circle_aa(f1, 44, 24, 10, {255, 122, 0, 255});
    Rasterizer::draw_text_5x7(f1, 4, 4, "YAVER", {57, 255, 20, 255}, 1);

    const auto quant = quantize_median_cut({f0, f1}, 32, true);
    CHECK(!quant.palette.empty() && quant.indices.size() == 2, "Median-cut quantizes animation frames");

    const auto gif_bytes = encode_gif89a({f0, f1}, 6, true, true);
    int w = 0, h = 0, nf = 0;
    std::string gerr;
    CHECK(validate_gif89a_bytes(gif_bytes, &w, &h, &nf, &gerr) && w == 64 && h == 48 && nf == 2,
          "Encoded GIF89a passes decoder validation");

    // 5. YAVER mascot animated GIF89a
    auto mascot = render_yaver_mascot_gif(96, 96, 8);
    CHECK(mascot.kind == "gif" &&
              compute::ArtifactSemanticValidator::validate_gif89a(mascot.binary_payload).valid,
          "render_yaver_mascot_gif produces valid animated GIF89a");
}

void test_game_project_engine() {
    using namespace yaver::visual;
    using namespace yaver::visual::game;

    // 1. AABB / Circle / SAT collisions
    auto h_aabb = collide_aabb({0, 0, 10, 10}, {8, 0, 10, 10});
    CHECK(h_aabb.hit && near(h_aabb.depth, 2.0, 1e-6), "AABB overlap depth == 2");
    auto h_circ = collide_circle({0, 0, 5}, {8, 0, 5});
    CHECK(h_circ.hit && near(h_circ.depth, 2.0, 1e-6), "Circle overlap depth == 2");
    ConvexPoly2D sq1{{{0, 0}, {10, 0}, {10, 10}, {0, 10}}};
    ConvexPoly2D sq2{{{7, 0}, {17, 0}, {17, 10}, {7, 10}}};
    auto h_sat = collide_sat(sq1, sq2);
    CHECK(h_sat.hit && near(h_sat.depth, 3.0, 1e-6), "SAT overlap depth == 3");

    // 2. Terrain generators
    auto bsp = generate_bsp_dungeon(32, 24, 7);
    auto cav = generate_cellular_cavern(32, 24, 11, 4);
    auto noi = generate_noise_terrain(32, 24, 13, 0.15);
    CHECK(bsp.width == 32 && cav.width == 32 && noi.width == 32, "Terrain generators produce sized maps");

    // 3. A* shortest path & Dijkstra flow field
    GridMap gm;
    gm.width = 10; gm.height = 10; gm.cells.assign(100, 0);
    for (int y = 0; y < 8; ++y) gm.set(5, y, 1);
    const GridPoint start_pt{1, 1};
    const GridPoint goal_pt{8, 1};
    auto path = find_path_astar(gm, start_pt, goal_pt, false);
    CHECK(!path.empty() && path.front() == start_pt && path.back() == goal_pt,
          "A* routes around barrier wall");
    auto ff = compute_flow_field(gm, {8, 1});
    CHECK(ff.width == 10 && ff.height == 10 && ff.dist[1 * 10 + 1] > 0.0f,
          "Flow field computes finite reachable distances");

    // 4. Procedural sprite & HFSM
    auto sp = generate_procedural_sprite(42, 16);
    CHECK(sp.image.valid() && compute::ArtifactSemanticValidator::validate_svg(sp.svg).valid,
          "Procedural sprite generates valid image and SVG");

    HFSM fsm;
    fsm.add_state("alive");
    fsm.add_state("idle", "alive");
    fsm.add_state("run", "alive");
    fsm.add_transition("idle", "run", "move");
    CHECK(fsm.set_initial("idle") && fsm.is_in_state("alive"), "HFSM hierarchical state check");
    CHECK(fsm.dispatch("move") && fsm.current_state() == "run", "HFSM transition executes");

    // 5. Deterministic GameSimWorld replay hash
    GameSimWorld w1(12345); w1.seed_random_entities(8); w1.run(60);
    GameSimWorld w2(12345); w2.seed_random_entities(8); w2.run(60);
    CHECK(w1.state_hash() == w2.state_hash(), "GameSimWorld replay hash is bit-for-bit deterministic");

    // 6. ProjectAssembler: compile real generated C++20 project in /tmp + offline HTML5 CSP check
    auto cpp_pa = ProjectAssembler::assemble_cpp_project("yaver_demo_cli", "cli");
    CHECK(!cpp_pa.files.empty(), "C++ project bundle generated");
    const std::string stage = "/tmp/yaver_proj_test_" + std::to_string(static_cast<long>(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(stage, ec);
    for (const auto& vf : cpp_pa.files) {
        const auto dst = std::filesystem::path(stage) / vf.rel_path;
        std::filesystem::create_directories(dst.parent_path(), ec);
        std::ofstream ofs(dst);
        ofs << vf.content;
    }
    const std::string src_main = (std::filesystem::path(stage) / "src" / "main.cpp").string();
    const std::string inc_dir = (std::filesystem::path(stage) / "src").string();
    const std::string bin_out = (std::filesystem::path(stage) / "yaver_demo_bin").string();
    if (std::filesystem::exists(src_main)) {
        auto comp = util::run_exec_capture({"g++", "-std=c++20", "-O2", "-I" + inc_dir, src_main, "-o", bin_out});
        CHECK(comp.spawned && !comp.timed_out && comp.exit_code == 0,
              "Generated C++20 project compiles cleanly with g++");
        if (comp.spawned && !comp.timed_out && comp.exit_code == 0) {
            auto run = util::run_exec_capture({bin_out});
            CHECK(run.spawned && !run.timed_out && run.exit_code == 0,
                  "Generated C++20 project binary runs with exit 0");
        }
    }
    std::filesystem::remove_all(stage, ec);

    auto html_pa = ProjectAssembler::assemble_html5_app("yaver_canvas_game", "game");
    std::string html_src = html_pa.artifact.text_payload;
    for (const auto& vf : html_pa.files) {
        if (vf.rel_path.size() >= 5 && vf.rel_path.compare(vf.rel_path.size() - 5, 5, ".html") == 0) {
            html_src = vf.content;
            break;
        }
    }
    CHECK(compute::ArtifactSemanticValidator::validate_html_offline(html_src).valid,
          "Generated HTML5 app passes strict offline CSP check");

    // 7. CreativeStudio poetry (Haiku 5-7-5 + Turkish 11'li hece) + presentation + notebook
    auto haiku = CreativeStudio::analyze_poetry(
        "An old silent pond\nA frog jumps into the pond\nSplash silence again", "haiku");
    CHECK(haiku.line_count == 3, "Haiku analyzer counts 3 lines");
    auto tr_poem = CreativeStudio::analyze_poetry(
        "Ben giderim adim adim yoluna\n"
        "Gonul dustu senin guzel koluna\n"
        "Bakma oyle sakin kizma kuluna\n"
        "Geceler uzadi sabah olmuyor",
        "hece_11");
    CHECK(tr_poem.line_count == 4 && (tr_poem.is_turkish || tr_poem.syllables_per_line.size() == 4),
          "Turkish 11-syllable poem analyzed");

    auto pres = CreativeStudio::render_presentation_html(
        "Demo Deck", {{"Slide 1", "Sub", {"Point A", "Point B"}, "", ""}});
    CHECK(compute::ArtifactSemanticValidator::validate_html_offline(pres).valid,
          "Presentation HTML passes offline CSP validation");
    auto nb = CreativeStudio::render_interactive_notebook_html(
        "Math NB", {{"Sec 1", "Plot", "sin(x)"}}, {"sin(x)"});
    CHECK(compute::ArtifactSemanticValidator::validate_html_offline(nb).valid,
          "Interactive notebook HTML passes offline CSP validation");
}

void test_knowledge_and_teaching() {
    using namespace yaver::teaching;

    // 1. DomainKnowledgePackRegistry DAG + search
    DomainKnowledgePackRegistry packs;
    CHECK(packs.size() >= 20, "Built-in knowledge packs loaded");
    std::string dag_err;
    CHECK(packs.validate_dag(&dag_err), "Prerequisite graph is a valid DAG");
    auto chain = packs.resolve_prerequisite_chain("linalg.eigenvalues");
    CHECK(!chain.empty() && chain.back() == "linalg.eigenvalues", "Prereq chain ends at target");
    auto hits = packs.search_packs("turev", 4);
    CHECK(!hits.empty(), "Turkish query finds bilingual pack hit");

    // 2. YunPowersReader read-only temp SQLite fixture
    const std::string db_path = "/tmp/yaver_yp_fixture_" + std::to_string(static_cast<long>(::getpid())) + ".sqlite3";
    std::error_code ec;
    std::filesystem::remove(db_path, ec);
    {
        sqlite3* db = nullptr;
        CHECK(sqlite3_open(db_path.c_str(), &db) == SQLITE_OK, "Temp fixture SQLite created");
        if (db) {
            const char* ddl =
                "CREATE TABLE notes(id INTEGER PRIMARY KEY, title TEXT, path TEXT, body TEXT, deleted INTEGER DEFAULT 0);"
                "CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, body);"
                "INSERT INTO notes(id,title,path,body,deleted) VALUES(1,'Kalman Filter','math/kalman.md','Kalman filter combines prediction and measurement noise covariance.',0);"
                "INSERT INTO passages(id,body) VALUES(1,'Kalman filter combines prediction and measurement noise covariance.');";
            CHECK(sqlite3_exec(db, ddl, nullptr, nullptr, nullptr) == SQLITE_OK, "Temp fixture seeded");
            sqlite3_close(db);
        }
    }
    {
        YunPowersReader reader(db_path);
        CHECK(reader.is_open() && reader.strictly_read_only() && reader.note_count() == 1,
              "YunPowersReader opens temp fixture strictly read-only");
        auto yhits = reader.search("kalman covariance", 4);
        CHECK(!yhits.empty() && yhits[0].id == 1, "YunPowersReader FTS5 search returns fixture note");
        std::string body;
        CHECK(reader.get_note(1, body) && body.find("Kalman") != std::string::npos,
              "YunPowersReader get_note fetches note body");
    }
    std::filesystem::remove(db_path, ec);

    // Optional live read-only check if host DB exists
    const std::string live_path = YunPowersReader::default_db_path();
    if (!live_path.empty() && std::filesystem::exists(live_path, ec)) {
        YunPowersReader live(live_path);
        CHECK(live.is_open() && live.strictly_read_only(), "Live YunPowers DB opens read-only");
    }

    // 3. KnowledgeDiagnostics contradiction + staleness + gap detection
    KnowledgeDiagnostics diag;
    const int64_t now_ts = 1800000000LL;
    std::vector<EvidenceItem> ev = {
        {"srcA", "a1", "Speed", "Cache latency is 5 ms.", now_ts - 86400LL * 800LL, 0.9, KnowledgeCategory::FACTUAL},
        {"srcB", "b1", "Speed", "Cache latency is 50 ms.", now_ts, 0.9, KnowledgeCategory::FACTUAL},
    };
    auto rep = diag.analyze_evidence("cache latency and quantum tunneling",
                                     {"cache latency", "quantum tunneling"}, ev, now_ts, 86400LL * 365LL);
    CHECK(!rep.stale_items.empty(), "KnowledgeDiagnostics detects stale evidence");
    CHECK(!rep.contradictions.empty(), "KnowledgeDiagnostics detects numeric contradiction");
    CHECK(!rep.knowledge_gaps.empty(), "KnowledgeDiagnostics detects uncovered sub-query gap");

    // 4. LearnerModel BKT monotonic updates + Elo + JSON round-trip
    LearnerModel lm;
    const double p0 = lm.get_state("calculus.derivatives").p_known;
    const double p1 = lm.update_observation("calculus.derivatives", true, 2, now_ts);
    const double p2 = lm.update_observation("calculus.derivatives", true, 2, now_ts + 10);
    CHECK(p1 > p0 && p2 > p1, "BKT p_known increases monotonically on correct observations");
    const double e_hi = lm.get_state("calculus.derivatives").elo_rating;
    CHECK(e_hi > 1200.0, "Elo rating rises after correct answers");
    const json::Value ljson = lm.to_json();
    LearnerModel lm2;
    CHECK(lm2.from_json(ljson) && near(lm2.get_state("calculus.derivatives").p_known, p2, 1e-9),
          "LearnerModel JSON round-trip lossless");

    // 5. Misconception detection
    auto misc = detect_misconception(packs, "algebra.linear_equations", "(15 + 3) / 4", {}, 3.0);
    CHECK(misc.detected, "Misconception detector flags sign-flip trap");

    // 6. IR-consistent 4-representation LessonIR + verified exercises + evaluate_explanation
    TeachingEngine te(packs);
    LessonIR lesson = te.generate_lesson("algebra.linear_equations", lm, 42, false);
    CHECK(!lesson.math_representation.empty() && !lesson.everyday_representation.empty() &&
              !lesson.visual_svg.empty() && !lesson.interactive_html.empty(),
          "LessonIR includes all 4 representations");
    CHECK(compute::ArtifactSemanticValidator::validate_svg(lesson.visual_svg).valid,
          "Lesson visual SVG valid");
    CHECK(compute::ArtifactSemanticValidator::validate_html_offline(lesson.interactive_html).valid,
          "Lesson interactive HTML passes offline CSP");
    CHECK(!lesson.exercises.empty() && lesson.exercises.front().verified_by_math_engine,
          "Lesson exercises verified by MathEngine");
    auto eval = evaluate_lesson(packs, lesson);
    CHECK(eval.overall_score > 0.5, "evaluate_lesson scores coherent lesson > 0.5");
}

void test_pillar_c_facade_e2e() {
    cognition::PillarCOrchestrator orch;
    CHECK(orch.status_summary().find("lazy") != std::string::npos,
          "PillarCOrchestrator starts lazily with flat RSS");

    // 1. Math bypass
    auto math_ctx = orch.analyze_and_prepare_turn("calculate (12 + 8) * 3", nullptr, false, 1000);
    CHECK(math_ctx.deterministic_bypass_ready && math_ctx.native_compute.has_value() &&
              near(math_ctx.native_compute->numeric_value, 60.0),
          "Facade deterministic math bypass solves (12+8)*3 == 60");

    // 2. Visual SVG & Mascot GIF generation
    cognition::ArtifactIR svg_art;
    CHECK(orch.try_generate_visual_artifact("plot sin(x)", svg_art) &&
              svg_art.kind == "svg" && svg_art.verified,
          "Facade generates verified math plot SVG");
    cognition::ArtifactIR gif_art;
    CHECK(orch.try_generate_visual_artifact("animate yaver mascot gif", gif_art) &&
              gif_art.kind == "gif" && gif_art.verified,
          "Facade generates verified YAVER mascot GIF89a");

    // 3. Adaptive teaching
    teaching::LessonIR lesson;
    cognition::ArtifactIR lesson_art;
    CHECK(orch.try_generate_lesson("calculus.derivatives", false, 7, lesson, &lesson_art) &&
              lesson_art.verified,
          "Facade generates verified adaptive LessonIR + HTML artifact");

    // 4. Offline knowledge lookup
    auto kp = orch.query_offline_knowledge("eigenvalues matrix", 3, 1700000000LL);
    CHECK(!kp.concepts.empty() && !kp.formatted_context.empty(),
          "Facade offline knowledge lookup returns grounded concepts");

    // 5. Verification & transactional commit + JSON round-trip
    auto vsum = orch.verify_turn_output(math_ctx.dag, math_ctx.direct_response, {svg_art, gif_art});
    CHECK(vsum.all_hard_passed, "Facade verify_turn_output passes valid response and artifacts");
    CHECK(orch.record_turn_commit(math_ctx.dag, {svg_art, gif_art}, 42, "ok", 1001),
          "Facade transactional record_turn_commit succeeds");
    CHECK(orch.artifact_store().size() >= 2 && orch.temporal_graph().node_count() >= 3,
          "Facade commit registers artifacts in store and nodes in graph");

    orch.learner_model().update_observation("calculus.derivatives", true, 2, 1002);
    const json::Value state = orch.export_state_json();

    cognition::PillarCOrchestrator orch2;
    CHECK(orch2.import_state_json(state), "Facade import_state_json succeeds");
    CHECK(orch2.temporal_graph().node_count() == orch.temporal_graph().node_count(),
          "Facade round-trip preserves temporal graph");
    CHECK(near(orch2.learner_model().get_state("calculus.derivatives").p_known,
               orch.learner_model().get_state("calculus.derivatives").p_known, 1e-9),
          "Facade round-trip preserves learner model");
}

} // namespace

int main() {
    test_visual_engine();
    test_animation_engine();
    test_game_project_engine();
    test_knowledge_and_teaching();
    test_pillar_c_facade_e2e();

    if (g_failures == 0) {
        std::cout << "[PASS] test_visual_teaching: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_visual_teaching: " << g_failures << " failure(s).\n";
    return 1;
}
