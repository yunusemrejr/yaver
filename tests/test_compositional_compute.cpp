#include "cognition/compositional_planner.hpp"
#include "cognition/ir.hpp"
#include "compute/grammar_decoder.hpp"
#include "compute/math_engine.hpp"
#include "compute/verify_repair.hpp"
#include "memory_graph/temporal_graph.hpp"
#include "tools/mini_json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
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

bool near(double a, double b, double tol = 1e-9) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

bool contains_str(const std::vector<std::string>& v, const std::string& target) {
    return std::find(v.begin(), v.end(), target) != v.end();
}

void test_compositional_planner() {
    cognition::CompositionalPlanner planner;

    // 1. Multilingual EN + TR + ES prompts
    {
        auto dag_en = planner.plan("Plot sin(x) and calculate derivative of x^3 + 2*x without external libraries.");
        CHECK(dag_en.has_negations, "EN negation detected");
        CHECK(dag_en.is_compound, "Compound EN prompt detected");
        CHECK(dag_en.nodes.size() >= 2, "Compound EN DAG has multiple nodes");
        CHECK(dag_en.topo_order.size() == dag_en.nodes.size(), "EN topo_order covers all nodes");

        auto dag_tr = planner.plan("Bana turev konusunu orneklerle ogret ve basit bir grafik ciz, ingilizce olmadan.");
        CHECK(contains_str(dag_tr.detected_languages, "tr"), "Turkish language detected");
        CHECK(dag_tr.has_negations, "Turkish 'olmadan' negation detected");

        // Multilingual mixed EN + TR
        auto dag_mix = planner.plan("Please solve 2*x + 4 = 10 ve adim adim acikla");
        CHECK(dag_mix.is_multilingual || dag_mix.detected_languages.size() >= 1, "Mixed prompt parsed");
    }

    // 2. Spanish "sin" (without) vs math "sin(x)" regression
    {
        auto dag_es = planner.plan("Explica como funciona la gravedad sin formulas complejas");
        CHECK(dag_es.has_negations, "Spanish 'sin' detected as negation");
        CHECK(dag_es.dominant_intent != cognition::IntentDim::COMPUTE_MATH,
              "Spanish 'sin' must NOT trigger COMPUTE_MATH");

        auto dag_math = planner.plan("Calculate sin(x) at x = 1.5");
        CHECK(dag_math.dominant_intent == cognition::IntentDim::COMPUTE_MATH,
              "Math 'sin(x)' triggers COMPUTE_MATH");
        bool negated_sin = false;
        for (const auto& c : dag_math.constraints) {
            if (c.negated && c.value.find("sin") != std::string::npos) negated_sin = true;
        }
        CHECK(!negated_sin, "Math 'sin(x)' must NOT be treated as negation");
    }

    // 3. Compound multi-objective DAG topo-sort & cycle guard
    {
        std::vector<cognition::PlanNode> nodes(3);
        nodes[0].id = "a";
        nodes[1].id = "b";
        nodes[2].id = "c";
        std::vector<cognition::PlanEdge> edges = {
            {"a", "b", "depends_on"},
            {"b", "c", "depends_on"},
        };
        bool had_cycle = false;
        auto order = cognition::CompositionalPlanner::compute_topo_order(nodes, edges, &had_cycle);
        CHECK(!had_cycle, "Acyclic DAG reports no cycle");
        CHECK(order.size() == 3 && order[0] == "a" && order[1] == "b" && order[2] == "c",
              "Topo order respects directed edges");

        edges.push_back({"c", "a", "depends_on"});
        had_cycle = false;
        auto cyc_order = cognition::CompositionalPlanner::compute_topo_order(nodes, edges, &had_cycle);
        CHECK(had_cycle, "Cycle guard flags cycle");
        CHECK(cyc_order.size() == 3, "Cycle guard returns bounded fallback order");
    }

    // 4. Dynamic replan_on_failure
    {
        auto dag = planner.plan("Build a C++20 chart app and verify SVG output");
        CHECK(!dag.nodes.empty(), "DAG has node to fail");
        const size_t n_before = dag.nodes.size();
        const std::string target_id = dag.nodes.front().id;
        dag.nodes.front().budget.max_retries = 2;
        const bool replanned = planner.replan_on_failure(dag, target_id, "compile error");
        CHECK(replanned, "replan_on_failure succeeds within retry budget");
        CHECK(dag.nodes.size() >= n_before, "replan_on_failure updates DAG");
        CHECK(dag.topo_order.size() == dag.nodes.size(), "topo_order remains consistent after replan");
        CHECK(!planner.replan_on_failure(dag, "nonexistent_node_xyz", "err"),
              "replan_on_failure rejects missing node");
    }

    // 5. Completion verifier rejecting negation violations & passing valid outputs
    {
        auto dag = planner.plan("Explain recursion without python");
        CHECK(dag.has_negations, "Negation constraint extracted for 'without python'");
        auto bad = planner.verify_completion(dag, "Here is a python example: def f(): return f()", {});
        CHECK(!bad.all_hard_passed, "Verifier rejects negation violation");
        CHECK(dag.overall_state == cognition::LifecycleState::FAILED, "DAG marked FAILED on violation");

        auto dag_ok = planner.plan("Explain recursion without python");
        auto good = planner.verify_completion(
            dag_ok,
            "Recursion solves a problem by reducing it to smaller base-case subproblems in C++.",
            {});
        CHECK(good.all_hard_passed, "Verifier passes clean compliant output");
        CHECK(dag_ok.overall_state == cognition::LifecycleState::VERIFIED, "DAG marked VERIFIED");
    }

    // 6. Outperforming keyword baseline on compound negated prompt
    {
        const std::string p = "Plot sin(x) as SVG, teach chain rule step by step, without python";
        auto full_dag = planner.plan(p);
        auto base_dag = planner.decompose_keyword_baseline(p);
        CHECK(full_dag.objectives.size() >= base_dag.objectives.size(),
              "CompositionalPlanner extracts >= objectives vs baseline");
        CHECK(full_dag.constraints.size() > base_dag.constraints.size(),
              "CompositionalPlanner extracts richer constraints than baseline");
    }
}

void test_temporal_knowledge_graph() {
    memory_graph::TemporalKnowledgeGraph g;

    // 1. Zero-delete bi-temporal supersession
    memory_graph::TemporalNode r1;
    r1.kind = memory_graph::GraphNodeKind::REQUIREMENT;
    r1.partition = memory_graph::MemoryPartition::PREFERENCE;
    r1.key = "language";
    r1.label = "language=english";
    r1.content = "english";
    r1.valid_from_ts = 100;
    const std::string r1_id = g.add_node(r1);
    CHECK(!r1_id.empty(), "Initial requirement inserted");

    memory_graph::TemporalNode r2;
    r2.kind = memory_graph::GraphNodeKind::REQUIREMENT;
    r2.partition = memory_graph::MemoryPartition::PREFERENCE;
    r2.key = "language";
    r2.label = "language=turkish";
    r2.content = "turkish";
    const std::string r2_id = g.supersede_node(r1_id, r2, 200);
    CHECK(!r2_id.empty() && r2_id != r1_id, "Supersession creates new node");
    CHECK(g.node_count() == 2, "Zero-delete preserves old node");
    CHECK(g.active_node_count() == 1, "Only superseding node is active");
    const auto* old_n = g.get_node(r1_id);
    const auto* new_n = g.get_node(r2_id);
    CHECK(old_n && old_n->valid_to_ts == 200, "Old node closed at ts=200");
    CHECK(new_n && new_n->version == 2, "New node version incremented");

    // 2. Selective invalidation isolating dependent branch vs unaffected sibling
    memory_graph::TemporalNode src_a;
    src_a.label = "SpecA";
    src_a.content = "SpecA";
    const std::string a_id = g.add_node(src_a);

    memory_graph::TemporalNode sib_b;
    sib_b.label = "SiblingB";
    sib_b.content = "SiblingB";
    const std::string b_id = g.add_node(sib_b);

    cognition::ArtifactIR art_a;
    art_a.handle = "art://aaaa000000000001";
    art_a.title = "ChartA";
    art_a.kind = "svg";
    const std::string art_a_id = g.register_artifact(art_a, {a_id}, 210);

    cognition::ArtifactIR art_b;
    art_b.handle = "art://bbbb000000000002";
    art_b.title = "ChartB";
    art_b.kind = "svg";
    const std::string art_b_id = g.register_artifact(art_b, {b_id}, 210);

    const auto inv = g.compute_invalidation_set(a_id);
    CHECK(contains_str(inv, art_a_id), "Dependent artifact flagged for invalidation");
    CHECK(!contains_str(inv, art_b_id), "Unaffected sibling artifact NOT invalidated");
    CHECK(!contains_str(inv, a_id), "Changed root excluded from invalidation list");

    // 3. Follow-up requirement preservation & correction supersession
    cognition::CompositionalPlanner planner;
    auto followup_dag = planner.plan("Actually switch the chart palette to dark mode");
    auto analysis = g.analyze_followup(followup_dag, 220);
    CHECK(!analysis.preserved_requirements.empty(), "Active requirement preserved on follow-up");

    // 4. Transactional begin_tx / rollback_tx atomicity
    const size_t before_tx = g.node_count();
    const uint64_t tx = g.begin_tx(99);
    memory_graph::TemporalNode tmp;
    tmp.label = "RolledBack";
    tmp.content = "Should vanish on rollback";
    const std::string tmp_id = g.add_node(tmp);
    CHECK(g.node_count() == before_tx + 1, "Node visible inside open tx");
    CHECK(g.rollback_tx(tx), "rollback_tx succeeds");
    CHECK(g.node_count() == before_tx && g.get_node(tmp_id) == nullptr,
          "Rollback atomically restores pre-tx graph state");

    // 5. JSON round-trip
    const json::Value exported = g.to_json();
    memory_graph::TemporalKnowledgeGraph restored;
    CHECK(restored.from_json(exported), "TemporalKnowledgeGraph JSON import succeeds");
    CHECK(restored.node_count() == g.node_count(), "Round-trip preserves node count");
    CHECK(restored.edge_count() == g.edge_count(), "Round-trip preserves edge count");
    CHECK(restored.active_node_count() == g.active_node_count(), "Round-trip preserves active count");
}

void test_math_engine() {
    using namespace yaver::compute;

    // 1. Exact Rational
    Rational a(1, 3), b(1, 6);
    CHECK((a + b) == Rational(1, 2), "Rational 1/3 + 1/6 == 1/2");
    CHECK((a * b) == Rational(1, 18), "Rational 1/3 * 1/6 == 1/18");
    CHECK((a / b) == Rational(2, 1), "Rational (1/3)/(1/6) == 2");
    Rational pow_out;
    CHECK(Rational::checked_pow(Rational(2, 3), 3, pow_out) && pow_out == Rational(8, 27),
          "Rational checked_pow (2/3)^3 == 8/27");

    // 2. CAS simplify/expand/diff vs Dual vs AutodiffTape vs central finite diff (<1e-9)
    std::string err;
    auto expr = parse_expr("sin(x^2) + exp(0.5*x) * cos(x)", &err);
    CHECK(expr != nullptr && err.empty(), "CAS parses composite expression");
    auto diff_expr = simplify(differentiate(expr, "x", 1));
    const double x0 = 1.23;
    const double d_sym = eval(diff_expr, {{"x", x0}}, &err);
    const Dual d_fwd = eval_dual(expr, {{"x", Dual(x0, 1.0)}}, &err);

    AutodiffTape tape;
    const int vx = tape.var(x0);
    const int out = tape.build(expr, {{"x", vx}}, &err);
    tape.backward(out);
    const double d_rev = tape.grad(vx);

    const double h = 1e-6;
    const double d_fd = (eval(expr, {{"x", x0 + h}}) - eval(expr, {{"x", x0 - h}})) / (2.0 * h);
    CHECK(near(d_sym, d_fwd.deriv, 1e-11), "Symbolic diff matches forward Dual");
    CHECK(near(d_sym, d_rev, 1e-11), "Symbolic diff matches reverse AutodiffTape");
    CHECK(near(d_sym, d_fd, 1e-9), "Symbolic diff matches central finite diff (<1e-9)");

    auto exp_expr = expand(parse_expr("(x + 2) * (x - 3)"));
    CHECK(near(eval(exp_expr, {{"x", 5.0}}), 14.0, 1e-12), "CAS expand preserves value");

    // 3. Durand-Kerner roots & Brent/Newton
    auto poly = solve_polynomial_roots({1.0, -6.0, 11.0, -6.0}); // (x-1)(x-2)(x-3)
    CHECK(poly.converged && poly.real_roots.size() == 3 && poly.max_residual < 1e-9,
          "Durand-Kerner finds cubic roots accurately");
    auto br = find_root_brent([](double x) { return x * x - 2.0; }, 1.0, 2.0);
    CHECK(br.converged && near(br.root, std::sqrt(2.0), 1e-10), "Brent finds sqrt(2)");
    auto nw = find_root_newton(parse_expr("x^3 - 8"), "x", 1.5);
    CHECK(nw.converged && near(nw.root, 2.0, 1e-10), "Newton finds cube root of 8");

    // 4. LU / inverse / QR / Jacobi symmetric eigen
    Matrix A(3, 3);
    A(0, 0) = 4; A(0, 1) = 1; A(0, 2) = 0;
    A(1, 0) = 1; A(1, 1) = 3; A(1, 2) = 1;
    A(2, 0) = 0; A(2, 1) = 1; A(2, 2) = 2;
    std::vector<double> rhs = {5.0, 5.0, 3.0};
    auto lu = solve_lu(A, rhs);
    CHECK(lu.ok && near(lu.x[0], 1.0, 1e-10) && near(lu.x[1], 1.0, 1e-10) && near(lu.x[2], 1.0, 1e-10),
          "LU solves tridiagonal system exactly");
    auto inv = inverse(A);
    CHECK(inv.ok && (matmul(A, inv.matrix).rows == 3), "Matrix inverse succeeds");
    auto qr = qr_decompose(A);
    CHECK(qr.ok && qr.orthogonality_error < 1e-10 && qr.reconstruction_error < 1e-10,
          "QR decomposition orthogonal and accurate");
    auto eig = jacobi_eigen_symmetric(A);
    CHECK(eig.converged && eig.max_residual < 1e-9 && eig.orthogonality_error < 1e-9,
          "Jacobi symmetric eigen converges with low residual");

    // 5. Adaptive Simpson & Gauss-Legendre
    constexpr double kPi = 3.14159265358979323846;
    auto simp = integrate_adaptive_simpson([](double x) { return std::sin(x); }, 0.0, kPi);
    CHECK(simp.converged && near(simp.value, 2.0, 1e-9), "Adaptive Simpson integrates sin(x) over [0,pi]");
    auto gl = integrate_gauss_legendre_8([](double x) { return std::sin(x); }, 0.0, kPi, 2);
    CHECK(gl.converged && near(gl.value, 2.0, 1e-10), "Gauss-Legendre 8 integrates sin(x) over [0,pi]");

    // 6. RK45 ODE: y' = -y, y(0) = 1 => y(2) = e^-2
    auto ode = solve_ode_rk45(
        [](double, const std::vector<double>& y) { return std::vector<double>{-y[0]}; },
        0.0, 2.0, {1.0}, 1e-9, 1e-11);
    CHECK(ode.ok && near(ode.ys.back()[0], std::exp(-2.0), 1e-7), "RK45 solves exponential decay");

    // 7. 7-SI DimUnit + temperature conversion
    auto km = convert_units(1.0, "km", "m");
    CHECK(km.ok && near(km.value, 1000.0, 1e-9), "1 km == 1000 m");
    auto tf = convert_units(100.0, "C", "F");
    CHECK(tf.ok && near(tf.value, 212.0, 1e-9), "100 C == 212 F");
    auto bad_u = convert_units(1.0, "m", "s");
    CHECK(!bad_u.ok, "Incompatible SI dimensions rejected");

    // 8. 2D/3D geometry + convex hull
    auto hit = segment_intersection({0, 0}, {2, 2}, {0, 2}, {2, 0});
    CHECK(hit.hit && near(hit.point.x, 1.0, 1e-9) && near(hit.point.y, 1.0, 1e-9), "Segment intersection");
    auto hull = convex_hull_2d({{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0.5, 0.5}});
    CHECK(hull.size() == 4 && near(std::fabs(polygon_signed_area(hull)), 1.0, 1e-9),
          "Convex hull excludes interior point and preserves area");
    auto rp = ray_plane_intersection({0, 0, 5}, {0, 0, -1}, {0, 0, 0}, {0, 0, 1});
    CHECK(rp.hit && near(rp.t, 5.0, 1e-9), "Ray-plane intersection");

    // 9. Stats / OLS / Welch / Bayes
    auto ols = ols_linear_regression({1, 2, 3, 4, 5}, {3, 5, 7, 9, 11});
    CHECK(ols.ok && near(ols.slope, 2.0, 1e-9) && near(ols.intercept, 1.0, 1e-9) && near(ols.r2, 1.0, 1e-9),
          "OLS exact linear recovery");
    auto wt = welch_t_test({10, 11, 10.5, 10.2, 11.1}, {1, 1.5, 1.2, 0.9, 1.1});
    CHECK(wt.ok && wt.p_value < 1e-3, "Welch t-test detects separated means");
    auto bp = bayesian_beta_binomial_update(1.0, 1.0, 8.0, 10.0);
    CHECK(near(bp.alpha, 9.0) && near(bp.beta, 3.0) && near(bp.mean, 0.75), "Beta-binomial posterior");

    // 10. AC-3 + MRV CSP 8-Queens
    auto q8 = CspSolver::solve_n_queens(8);
    CHECK(q8.solved && q8.assignment.size() == 8, "8-Queens solved");
    bool valid_q = true;
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            if (q8.assignment[i] == q8.assignment[j] ||
                std::abs(q8.assignment[i] - q8.assignment[j]) == std::abs(i - j)) {
                valid_q = false;
            }
        }
    }
    CHECK(valid_q, "8-Queens placement satisfies all row/diagonal constraints");

    // 11. Nelder-Mead / Armijo / Simplex LP
    auto nm = optimize_nelder_mead(
        [](const std::vector<double>& v) { return (v[0] - 3.0) * (v[0] - 3.0) + (v[1] + 2.0) * (v[1] + 2.0); },
        {0.0, 0.0});
    CHECK(nm.converged && near(nm.x[0], 3.0, 1e-4) && near(nm.x[1], -2.0, 1e-4), "Nelder-Mead converges");
    auto arm = optimize_gradient_armijo(parse_expr("(x-1)^2 + (y+2)^2"), {"x", "y"}, {4.0, 3.0});
    CHECK(arm.converged && near(arm.x[0], 1.0, 1e-5) && near(arm.x[1], -2.0, 1e-5),
          "Armijo gradient descent converges");
    Matrix A_lp(2, 2);
    A_lp(0, 0) = 2; A_lp(0, 1) = 1;
    A_lp(1, 0) = 1; A_lp(1, 1) = 2;
    auto lp = solve_linear_program_simplex({3.0, 2.0}, A_lp, {10.0, 8.0});
    CHECK(lp.status == LpStatus::OPTIMAL && near(lp.objective, 16.0, 1e-6),
          "Simplex LP achieves optimal objective 16");

    // 12. N-body energy conservation
    std::vector<BodyState> bodies = {
        {1.0, {-0.5, 0.0, 0.0}, {0.0, -0.5, 0.0}},
        {1.0, {0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}},
    };
    auto nb = simulate_nbody_gravity(bodies, 1.0, 0.002, 500, 0.01);
    CHECK(std::fabs(nb.energy_drift_rel) < 1e-2, "N-body energy drift bounded");

    // 13. Autonomous ComputeRegistry
    ComputeRegistry reg;
    CHECK(!reg.list_capabilities().empty(), "ComputeRegistry lists capabilities");
    auto ir_arith = reg.try_solve_autonomous("(12 + 8) * 3");
    CHECK(ir_arith && ir_arith->verified && near(ir_arith->numeric_value, 60.0),
          "ComputeRegistry solves arithmetic");
    auto ir_unit = reg.try_solve_autonomous("100 C to F");
    CHECK(ir_unit && ir_unit->verified && near(ir_unit->numeric_value, 212.0),
          "ComputeRegistry solves unit conversion");
    auto ir_diff = reg.try_solve_autonomous("diff x^3 wrt x");
    CHECK(ir_diff && ir_diff->verified && !ir_diff->result_text.empty(),
          "ComputeRegistry solves symbolic derivative");
}

void test_grammar_and_handles() {
    using namespace yaver::compute;

    // 1. Synthetic byte-level vocab for JsonSchemaConstraint
    std::vector<std::string> toks;
    for (const char* s : {"{", "}", "[", "]", ":", ",", "\"", "tool", "args", "search",
                          "calc", "ok", "true", "false", "null", "0", "1", "2", " ", "a", "b"}) {
        toks.emplace_back(s);
    }
    auto vocab = std::make_shared<VocabMaskIndex>(toks);
    auto schema = JsonSchema::tool_call_schema({"search", "calc"});
    JsonSchemaConstraint jc(schema, vocab);

    std::vector<float> logits(toks.size(), 0.0f);
    const size_t allowed = jc.mask_logits(logits.data(), logits.size());
    CHECK(allowed > 0, "JsonSchemaConstraint allows tokens in initial state");
    CHECK(logits[0] > -1e30f, "'{' allowed at JSON start");
    CHECK(logits[1] < -1e30f, "'}' masked at JSON start");

    // Forced next token check (first char must be '{')
    const int32_t forced = jc.forced_next_token();
    CHECK(forced == 0, "forced_next_token returns '{' ID");

    // Lossless snapshot / restore rollback
    const auto snap = jc.snapshot();
    CHECK(jc.accept_bytes("{\"tool\":\"search\",\"args\":{}}"), "Valid tool JSON accepted");
    CHECK(jc.is_complete(), "Complete JSON reaches terminal state");
    jc.restore(snap);
    CHECK(!jc.is_complete(), "restore() rolls back completion state");
    CHECK(!jc.accept_bytes("{\"tool\":\"forbidden\"}"), "Enum rejects disallowed tool");

    // 2. EbnfGrammarConstraint
    std::string err;
    EbnfGrammarConstraint ebnf("root ::= \"hi\" \" \" (\"a\" | \"b\")", "root", vocab, &err);
    CHECK(ebnf.is_valid() && err.empty(), "EBNF compiles cleanly");
    const auto esnap = ebnf.snapshot();
    CHECK(ebnf.accept_bytes("hi a") && ebnf.is_complete(), "EBNF accepts valid string");
    ebnf.restore(esnap);
    CHECK(!ebnf.is_complete(), "EBNF restore rolls back state");
    CHECK(!ebnf.accept_bytes("hi c"), "EBNF rejects invalid alternative");

    // 3. DeterministicToolBuilder
    json::Value args = json::Value::make_object();
    args["q"] = "yaver";
    auto built = DeterministicToolBuilder::build_tool_call("search", args, {"search", "calc"}, &err);
    CHECK(built.has_value(), "DeterministicToolBuilder builds allowed tool call");
    auto denied = DeterministicToolBuilder::build_tool_call("rm", args, {"search", "calc"}, &err);
    CHECK(!denied.has_value(), "DeterministicToolBuilder rejects disallowed tool");

    // 4. ArtifactHandleStore SHA-256 content addressing
    ArtifactHandleStore store;
    cognition::ArtifactIR art;
    art.kind = "svg";
    art.title = "demo";
    art.text_payload = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\"></svg>";
    const std::string h1 = store.put(art);
    CHECK(h1.rfind("art://", 0) == 0 && h1.size() == 22, "SHA-256 handle has art://<16-hex> format");
    CHECK(store.exists(h1) && store.get(h1).has_value(), "Artifact retrievable by handle");
    CHECK(store.latest_by_title("demo").has_value(), "Artifact retrievable by title");
}

void test_verify_repair() {
    using namespace yaver::compute;

    // 1. CompilerRepairEngine repairs missing header/std::/semicolon in isolated /tmp dir
    const std::string broken_cpp =
        "int main() {\n"
        "    cout << \"REPAIRED_OK\" << endl\n"
        "    return 0;\n"
        "}\n";
    auto rep = CompilerRepairEngine::repair_cpp_source(broken_cpp, "g++", 5, "", true, 10000);
    CHECK(rep.ok, "CompilerRepairEngine repairs and compiles broken C++");
    CHECK(rep.run_exec.spawned && !rep.run_exec.timed_out && rep.run_exec.exit_code == 0 &&
              rep.run_exec.stdout_data.find("REPAIRED_OK") != std::string::npos,
          "Repaired C++ binary executes and prints REPAIRED_OK");
    if (!rep.staging_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(rep.staging_dir, ec);
    }

    // 2. ExecutionVerifier deterministic replay
    auto replay = ExecutionVerifier::verify_deterministic_replay({"/bin/echo", "YAVER_DET_42"}, 2);
    CHECK(replay.all_succeeded && replay.deterministic && replay.hashes.size() == 2,
          "ExecutionVerifier confirms deterministic replay");

    // 3. PropertyTestHarness shrinking
    auto prop_ok = PropertyTestHarness::check_int_property(
        [](int64_t x) { return (x + 0) == x; }, 100, -100, 100, 123);
    CHECK(prop_ok.passed, "PropertyTestHarness passes valid identity property");

    auto prop_fail = PropertyTestHarness::check_int_property(
        [](int64_t x) { return x < 5; }, 200, 0, 1000, 456);
    CHECK(!prop_fail.passed && !prop_fail.counterexample.empty(),
          "PropertyTestHarness finds and reports counterexample");

    // 4. ArtifactSemanticValidator
    CHECK(ArtifactSemanticValidator::validate_svg(
              "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\"><rect width=\"5\" height=\"5\"/></svg>")
              .valid,
          "Validator accepts clean SVG");
    CHECK(!ArtifactSemanticValidator::validate_svg("<div>not svg</div>").valid,
          "Validator rejects non-SVG");
    CHECK(ArtifactSemanticValidator::validate_html_offline(
              "<!doctype html><html><head><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none';\"></head><body>ok</body></html>")
              .valid,
          "Validator accepts offline CSP HTML");
    CHECK(!ArtifactSemanticValidator::validate_html_offline(
              "<html><head><script src=\"https://evil.example/a.js\"></script></head></html>")
              .valid,
          "Validator rejects external script URL in offline HTML");

    // 5. Regression tests for Prof. 5b65 mathematical audit fixes
    {
        // (a) Heat 1D CFL substepping preserves diffusion physics at r_cfl > 0.5
        std::vector<double> u0(21, 0.0);
        u0[10] = 1.0;
        const auto h_ref = simulate_heat_1d(u0, 1.0, 0.1, 0.002, 10); // r=0.2, T=0.02
        const auto h_big = simulate_heat_1d(u0, 1.0, 0.1, 0.010, 2);  // r=1.0 (>0.5), T=0.02 via substep
        CHECK(h_ref.stable && !h_big.stable, "Heat1D reports CFL stability honestly");
        CHECK(h_big.conservation_error < 1e-12, "Heat1D substep preserves thermal conservation");
        CHECK(std::abs(h_big.u_final[10] - h_ref.u_final[10]) < 0.03,
              "Heat1D CFL substepping matches physical diffusion timescale");

        // (b) Simplex iteration limit is distinct from UNBOUNDED
        Matrix A(2, 2);
        A(0, 0) = 1; A(0, 1) = 1;
        A(1, 0) = 2; A(1, 1) = 1;
        const auto lp_lim = solve_linear_program_simplex({3.0, 2.0}, A, {4.0, 5.0}, 1);
        CHECK(lp_lim.status == LpStatus::ITERATION_LIMIT,
              "Simplex max_iter=1 returns ITERATION_LIMIT, not UNBOUNDED");

        // (c) RK45 aborts cleanly on non-finite RHS without burning max_steps
        auto bad_ode = solve_ode_rk45(
            [](double, const std::vector<double>&) {
                return std::vector<double>{std::numeric_limits<double>::quiet_NaN()};
            },
            0.0, 1.0, {1.0}, 1e-6, 1e-6, 50);
        CHECK(!bad_ode.ok && bad_ode.steps_taken == 0,
              "RK45 aborts immediately on non-finite RHS");

        // (d) mask_logits masks out-of-range tail [vocab->vocab_size(), vocab_size) to -INF
        auto small_vocab = std::make_shared<VocabMaskIndex>(
            std::vector<std::string>{"{", "}", "\"", "a", ":", "1", ","});
        auto sc = JsonSchema::make_object();
        sc.properties.emplace_back("a", JsonSchema::make_integer());
        sc.required.push_back("a");
        JsonSchemaConstraint jc(sc, small_vocab);
        std::vector<float> logits(12, 0.5f);
        jc.mask_logits(logits.data(), logits.size());
        bool tail_masked = true;
        for (size_t i = small_vocab->vocab_size(); i < logits.size(); ++i) {
            if (!std::isinf(logits[i]) || logits[i] > 0.0f) tail_masked = false;
        }
        CHECK(tail_masked, "JsonSchemaConstraint masks tail logits past vocab_size to -INF");

        // (e) >64 schema properties track required & duplicate keys cleanly (including snapshot/restore)
        auto big_schema = JsonSchema::make_object();
        for (int i = 0; i < 70; ++i) {
            big_schema.properties.emplace_back("k" + std::to_string(i), JsonSchema::make_integer());
        }
        big_schema.required.push_back("k68");
        auto big_vocab = std::make_shared<VocabMaskIndex>(
            std::vector<std::string>{"{", "}", "\"", "k68", ":", "1", ","});
        JsonSchemaConstraint big_jc(big_schema, big_vocab);
        CHECK(big_jc.accept_bytes("{\"k68\":1"), "Schema accepts property index 68");
        auto snap68 = big_jc.snapshot();
        CHECK(!big_jc.can_accept_bytes(",\"k68\":1}"), "Schema blocks duplicate key at index 68");
        big_jc.restore(snap68);
        CHECK(big_jc.accept_bytes("}") && big_jc.is_complete(),
              "Schema >64-prop required tracking survives snapshot/restore and completes");
    }
}

} // namespace

int main() {
    test_compositional_planner();
    test_temporal_knowledge_graph();
    test_math_engine();
    test_grammar_and_handles();
    test_verify_repair();

    if (g_failures == 0) {
        std::cout << "[PASS] test_compositional_compute: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] test_compositional_compute: " << g_failures << " failure(s).\n";
    return 1;
}
