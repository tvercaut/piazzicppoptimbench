// Non-regression test on Bundle Adjustment in the Large, for Ceres' solvers
// and Ipopt
// (slow: built and registered only with -DPIAZZIBENCH_SLOW_TESTS=ON, then
// run with `ctest -L '^slow$'`, or `ctest -L very_slow` for the large
// problems: `-L slow`, a regular expression, runs both),
// as torch-piazzi's tests/test_bal_benchmark.py.
//
// Each (solver, problem, start) run of tests/bal_baseline.json runs again
// with the BAL settings (bal_settings) and is compared with the rules of
// torch-piazzi:
//
// - a run that solved the problem (4 correct digits of the best known cost)
//   must not lose more than one digit, and a run with more than 5 digits
//   must keep 5 of them;
// - it must not need many more evaluations (25 % and 5 more);
// - a run that did not solve the problem must not newly claim convergence.
//
// Improvements pass. Regenerate the baseline after a confirmed improvement
// (scripts/bal_baseline.py). A test whose BAL file is missing says so and
// is reported as skipped.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "piazzibench/benchmark.hpp"
#include "piazzibench/runner.hpp"
#include "piazzibench/solver.hpp"

namespace {

constexpr double digits_slack = 1.0;  // digits a solved run may lose
constexpr double margin = 5.0;        // digits a solved run must keep
constexpr double evals_factor = 1.25;
constexpr int evals_extra = 5;

const nlohmann::json& baseline() {
  static const nlohmann::json runs = [] {
    std::ifstream in(PIAZZIBENCH_BAL_BASELINE);
    if (!in) {
      throw std::runtime_error("cannot read " +
                               std::string(PIAZZIBENCH_BAL_BASELINE));
    }
    return nlohmann::json::parse(in).at("runs");
  }();
  return runs;
}

// Runs the baseline's solvers on `name` and compares each run with its
// baseline entry.
void check_problem(std::string_view name) {
  piazzibench::BenchmarkProblem problem;
  try {
    problem = piazzibench::get_problem(name);
  } catch (const std::runtime_error& error) {
    MESSAGE("BAL data not available: " << error.what());
    return;
  }
  int runs = 0;
  for (const auto& [key, before] : baseline().items()) {
    const auto first = key.find('|');
    const auto second = key.find('|', first + 1);
    if (key.substr(first + 1, second - first - 1) != name) {
      continue;
    }
    const std::string solver = key.substr(0, first);
    if (!std::ranges::contains(piazzibench::available_solvers(), solver)) {
      continue;  // a solver this build lacks (Ipopt)
    }
    ++runs;
    const auto start = std::stoul(key.substr(second + 1)) - 1;
    const auto run = piazzibench::run_benchmark(
        name, problem, start, solver, piazzibench::bal_settings(solver));
    // floored to a tenth, as the baseline
    const double digits = std::floor(run.digits.value_or(0.0) * 10) / 10;
    const int evals = run.report.n_fun + run.report.n_jac;
    const double lre = before.at("lre").get<double>();
    INFO(key, ": ", before.dump(), " -> lre ", digits, ", evals ", evals,
         ", converged ", run.report.converged, " (", run.message, ")");
    if (lre >= piazzibench::solved_digits) {
      CHECK(digits >= std::min(lre - digits_slack, margin));
      CHECK(evals <=
            (evals_factor * before.at("evals").get<double>()) + evals_extra);
    } else {
      const bool known_plateau = before.at("converged").get<bool>();
      CHECK_FALSE((run.report.converged &&
                   digits < piazzibench::solved_digits && !known_plateau));
    }
  }
  CHECK(runs > 0);  // the baseline covers the problem
}

}  // namespace

// The slow tier: torch-piazzi's BAL_PROBLEMS.
TEST_CASE("bal.ladybug_49") { check_problem("bal.ladybug_49"); }
TEST_CASE("bal.ladybug_73") { check_problem("bal.ladybug_73"); }
TEST_CASE("bal.trafalgar_21") { check_problem("bal.trafalgar_21"); }
TEST_CASE("bal.trafalgar_50") { check_problem("bal.trafalgar_50"); }
TEST_CASE("bal.dubrovnik_16") { check_problem("bal.dubrovnik_16"); }
// The very slow tier: the other BAL problems.
TEST_CASE("bal.dubrovnik_88") { check_problem("bal.dubrovnik_88"); }
TEST_CASE("bal.ladybug_138") { check_problem("bal.ladybug_138"); }
TEST_CASE("bal.venice_52") { check_problem("bal.venice_52"); }
