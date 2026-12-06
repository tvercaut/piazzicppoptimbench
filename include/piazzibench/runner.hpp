#pragma once

// Benchmark runs and their JSON report, as torch-piazzi's
// src/piazzi/benchmark/_runner.py and _cli.py (commit 235c2c0): what
// `piazzibench run` writes.

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "piazzibench/benchmark.hpp"
#include "piazzibench/problem.hpp"
#include "piazzibench/report.hpp"
#include "piazzibench/solver.hpp"

namespace piazzibench {

// The version of the report's format (torch-piazzi's SCHEMA_VERSION).
inline constexpr int report_schema_version = 1;

// A run is solved when its final cost has this many correct digits, as
// Ceres' MGH example and torch-piazzi count them.
inline constexpr double solved_digits = 4.0;

// The digits of a cost at or below the best known one (torch-piazzi's
// MAX_COST_DIGITS).
inline constexpr double max_cost_digits = 12.0;

// torch-piazzi's iteration budget of the BAL regression benchmark
// (BAL_BUDGET).
inline constexpr int bal_budget = 100;

// One run: a solver on a problem from one of its starts, scored.
struct BenchmarkRun {
  std::string problem;  // the name asked for: "mgh.pb1", not "scipy.rosen"
  std::string solver;
  std::size_t start = 0;  // index into BenchmarkProblem::starts
  SolverOptions options;
  ProblemParameters parameters{};  // those the problem was built with
  int nvar = 0;                    // its degrees of freedom (tangent size)
  // The cost of one Jacobian evaluation in value-only evaluations (see
  // system_cost); empty when the run was unsupported, as in torch-piazzi.
  std::optional<double> system_cost{};
  SolveReport report{};  // empty when the run did not happen
  // Why the run ended, as in torch-piazzi: "converged" (the solver says
  // so), "max_iter" (out of iterations), "non_finite" (the final cost is
  // not finite), "unknown" (anything else, such as a solver that returned
  // no point), "unsupported" (the solver takes no bounds, or no residual
  // blocks, and the problem has some) or "exception" (the run threw;
  // `message` says why).
  std::string status{};
  std::string message{};
  // Correct digits of the final cost against the known optimum (see
  // BenchmarkProblem::log_relative_error), or against the best known cost
  // (best_known_digits), when both are known and finite.
  std::optional<double> digits{};
  bool solved = false;  // digits >= solved_digits
  // Whether the row holds the start and the point reached (x0 and x). A
  // report that leaves them out (BAL's, see BenchmarkSelection::keep_x) has
  // them cleared from `report` too.
  bool keep_x = true;
};

// The JSON row of a run in a report (torch-piazzi's names where it has
// them: objective, iter, elapsed_time). The row also has the fields that
// torch-piazzi's report renderer requires (its _report.py), so that its
// report.js draws these reports: n_system (torch-piazzi's name for n_jac,
// which is kept), n_fun_grad (always 0: every solver here gets residuals
// and Jacobians, never a cost and its gradient), system_cost, parameters,
// nvar and ncon (always 0), and x0 and x unless `keep_x` is false.
void to_json(nlohmann::json& json, const BenchmarkRun& run);

// The cost of one evaluation of the residuals and their Jacobian, in
// evaluations of the residuals alone: the weight w of n_system in the
// weighted measure n_fun + 2 n_fun_grad + w n_system of torch-piazzi's
// report (its _runner.system_cost). 1 + n for a dense problem, whose Jets
// carry n derivatives (n the tangent size), and 1 + k for a problem with
// residual blocks, k the most degrees of freedom that one block sees (12 for
// a bundle adjustment: a pose, the intrinsics and a point).
[[nodiscard]] double system_cost(const LeastSquaresProblem& problem);

// Runs `solver` on `problem` (asked for as `name`) from `starts[start]`,
// and scores it. Never throws for what the run does: a solver that throws
// gives a run with status "exception". Throws std::out_of_range for a
// start the problem does not have.
[[nodiscard]] BenchmarkRun run_benchmark(std::string_view name,
                                         const BenchmarkProblem& problem,
                                         std::size_t start,
                                         std::string_view solver,
                                         const SolverOptions& options);

// The correct digits of `cost` against problem.best_known_cost, as
// torch-piazzi's best_known_digits: -log10((cost - best) / best), between 0
// and max_cost_digits, and max_cost_digits for a cost at or below the best
// known one (a better local minimum, not a wrong answer); 0 for a cost that
// is not finite. Throws std::logic_error if the problem has no best known
// cost.
[[nodiscard]] double best_known_digits(const BenchmarkProblem& problem,
                                       double cost);

// The options of a solver in the BAL regression benchmark, as torch-piazzi's
// BAL_SOLVERS: bal_budget iterations, Ceres' default tolerances.
[[nodiscard]] SolverOptions bal_settings(std::string_view solver);

// The options of a solver in the MGH regression benchmark, as Ceres' MGH
// example runs it (examples/more_garbow_hillstrom.cc): every tolerance at
// 1e-18, so that a run stops on stagnation or its budget, and 1000
// iterations; 5000 for the line searches, torch-piazzi's budget for its
// scalar minimisers. Ipopt keeps its own stopping rule, with 1000
// iterations.
[[nodiscard]] SolverOptions mgh_settings(std::string_view solver);

// The names that match any of `patterns`, in the order of `names`, where a
// pattern's '*' matches any run of characters ("mgh.*", "ceres.*").
[[nodiscard]] std::vector<std::string> match(
    const std::vector<std::string>& names,
    const std::vector<std::string>& patterns);

// What `piazzibench run` runs: problems and solvers by name or pattern.
struct BenchmarkSelection {
  // Names or patterns of problems: canonical names, aliases ("mgh.pb1") and
  // bounded variants ("mgh.pb3:bounded") all match. A problem matched under
  // two names runs once, under the first.
  std::vector<std::string> problems;
  // Names or patterns of solvers among those of this build; all of them
  // when empty.
  std::vector<std::string> solvers{};
  // The starts to run (indices); the first three of each problem when
  // empty (x0, 10 x0 and 100 x0 for MGH).
  std::vector<std::size_t> starts{};
  std::optional<int> max_iterations{};  // overrides the settings' budget
  bool mgh_settings = false;          // mgh_settings(solver) for each solver
  bool bal_settings = false;          // bal_settings(solver) for each solver
  // Whether the rows hold the start and the point reached (x0 and x). Left
  // empty, they do, except for a problem with large_parameters (BAL): its
  // vectors have tens to hundreds of thousands of values, which makes the
  // report of a full run hundreds of megabytes, and nothing reads them (the
  // pages need only the cost and the counts). The report's "run" metadata
  // records the choice ("keep_x": null when left to the problem).
  std::optional<bool> keep_x{};
};

// Runs a selection and returns its report, as torch-piazzi's: schema
// version, "run" metadata (versions, settings, and what `metadata` adds),
// "problems", "runs" and "failures" (problems that could not be run, such
// as a BAL problem whose file is missing). `checkpoint`, if given, gets the
// report so far after each problem, to keep what has run. Throws
// std::invalid_argument when a pattern matches nothing, a start or the
// budget is invalid, or both settings are asked for.
[[nodiscard]] nlohmann::json run_benchmarks(
    const BenchmarkSelection& selection, const nlohmann::json& metadata = {},
    const std::function<void(const nlohmann::json&)>& checkpoint = {});

}  // namespace piazzibench
