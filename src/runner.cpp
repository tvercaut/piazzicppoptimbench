// Benchmark runs and their report, as torch-piazzi's
// src/piazzi/benchmark/_runner.py and _cli.py (commit 235c2c0).

#include "piazzibench/runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "piazzibench/benchmark.hpp"
#include "piazzibench/problem.hpp"
#include "piazzibench/solver.hpp"
#include "piazzibench/version.hpp"

namespace piazzibench {

namespace {

// Ceres' MGH example: every tolerance at 1e-18, 1000 iterations.
constexpr double mgh_tolerance = 1e-18;
constexpr int mgh_budget = 1000;
// torch-piazzi's MGH budget for its scalar minimisers (MGH_SCALAR_BUDGET).
constexpr int mgh_line_search_budget = 5000;

bool is_line_search(std::string_view solver) {
  return solver == "ceres.lbfgs" || solver == "ceres.bfgs" ||
         solver == "ceres.ncg";
}

// Whether `text` matches `pattern`, where '*' matches any run of
// characters.
bool glob(std::string_view pattern, std::string_view text) {
  const auto star = pattern.find('*');
  if (star == std::string_view::npos) {
    return pattern == text;
  }
  const std::string_view head = pattern.substr(0, star);
  if (!text.starts_with(head)) {
    return false;
  }
  const std::string_view rest = pattern.substr(star + 1);
  for (std::size_t skip = head.size(); skip <= text.size(); ++skip) {
    if (glob(rest, text.substr(skip))) {
      return true;
    }
  }
  return false;
}

nlohmann::json settings_json(const SolverOptions& options) {
  return {
      {"max_iterations", options.max_iterations},
      {"function_tolerance", options.function_tolerance},
      {"parameter_tolerance", options.parameter_tolerance},
      {"gradient_tolerance", options.gradient_tolerance},
  };
}

bool all_finite(const std::vector<double>& x) {
  return std::ranges::all_of(x, [](double v) { return std::isfinite(v); });
}

}  // namespace

void to_json(nlohmann::json& json, const BenchmarkRun& run) {
  const SolveReport& report = run.report;
  json = {
      {"problem", run.problem},
      {"canonical_name", report.problem},
      {"solver", run.solver},
      {"parameters", run.parameters},
      {"nvar", run.nvar},
      {"ncon", 0},
      {"start", run.start},
      {"settings", settings_json(run.options)},
      {"status", run.status},
      {"message", run.message},
      {"initial_objective", report.initial_cost},
      {"objective", report.final_cost},
      {"digits", run.digits},
      {"solved", run.solved},
      {"converged", report.converged},
      {"iter", report.iterations},
      {"n_fun", report.n_fun},
      {"n_jac", report.n_jac},
      {"n_system", report.n_jac},
      {"n_fun_grad", 0},
      {"system_cost", run.system_cost},
      {"elapsed_time", report.wall_time_s},
  };
  if (run.keep_x) {
    json["x0"] = report.x0;
    json["x"] = report.x;
  }
}

BenchmarkRun run_benchmark(std::string_view name,
                           const BenchmarkProblem& problem, std::size_t start,
                           std::string_view solver,
                           const SolverOptions& options) {
  BenchmarkRun run{
      .problem = std::string(name),
      .solver = std::string(solver),
      .start = start,
      .options = options,
      .parameters = problem.parameters,
  };
  const std::vector<double>& x0 = problem.starts.at(start);
  run.report.problem = problem.name();
  run.report.solver = solver;
  run.report.x0 = x0;
  try {
    // throws for a parameter block that its manifold does not allow
    run.nvar = problem.problem->tangent_size();
    // supports_bounds throws, as solve would, for a solver this build lacks
    if (problem.problem->has_bounds() && !supports_bounds(solver)) {
      run.status = "unsupported";
      run.message = "solver does not support bounds";
      return run;
    }
    if (problem.problem->blocks() != nullptr && !supports_blocks(solver)) {
      run.status = "unsupported";
      run.message = "solver does not support residual blocks or manifolds";
      return run;
    }
    run.system_cost = system_cost(*problem.problem);
    run.report = solve(*problem.problem, solver, options, x0);
  } catch (const std::exception& error) {
    run.status = "exception";
    run.message = error.what();
    return run;
  }
  run.message = run.report.message;
  const auto& cost = run.report.final_cost;
  const bool finite =
      cost && std::isfinite(*cost) && all_finite(run.report.x);
  std::optional<double> digits;
  if (finite && problem.optimal_cost) {
    digits = problem.log_relative_error(*cost);
  } else if (finite && problem.best_known_cost) {
    digits = best_known_digits(problem, *cost);
  }
  if (digits && std::isfinite(*digits)) {
    run.digits = digits;
    run.solved = *digits >= solved_digits;
  }
  if (cost && !finite) {
    run.status = "non_finite";
  } else if (run.report.converged) {
    run.status = "converged";  // what the solver reports, not checked here
  } else if (cost && run.report.iterations >= options.max_iterations) {
    run.status = "max_iter";
  } else {
    run.status = "unknown";
  }
  return run;
}

double system_cost(const LeastSquaresProblem& problem) {
  const ResidualBlocks* blocks = problem.blocks();
  if (blocks == nullptr) {
    return 1.0 + problem.tangent_size();
  }
  const auto layouts = blocks->parameter_blocks();
  int most = 0;
  for (int block = 0; block < blocks->n_blocks(); ++block) {
    int seen = 0;
    for (const int index : blocks->block_parameters(block)) {
      const auto& layout = layouts[static_cast<std::size_t>(index)];
      seen += tangent_size(layout.manifold, layout.size);
    }
    most = std::max(most, seen);
  }
  return 1.0 + most;
}

double best_known_digits(const BenchmarkProblem& problem, double cost) {
  if (!problem.best_known_cost) {
    throw std::logic_error(problem.name() + " has no best known cost");
  }
  if (!std::isfinite(cost)) {
    return 0.0;
  }
  const double best = *problem.best_known_cost;
  const double excess = (cost - best) / best;
  return excess <= 0.0
             ? max_cost_digits
             : std::min(std::max(-std::log10(excess), 0.0), max_cost_digits);
}

SolverOptions bal_settings(std::string_view /*solver*/) {
  return {.max_iterations = bal_budget};
}

SolverOptions mgh_settings(std::string_view solver) {
  if (solver.starts_with("ceres.")) {
    return {
        .max_iterations =
            is_line_search(solver) ? mgh_line_search_budget : mgh_budget,
        .function_tolerance = mgh_tolerance,
        .parameter_tolerance = mgh_tolerance,
        .gradient_tolerance = mgh_tolerance,
    };
  }
  return {.max_iterations = mgh_budget};
}

std::vector<std::string> match(const std::vector<std::string>& names,
                               const std::vector<std::string>& patterns) {
  std::vector<std::string> matched;
  for (const auto& name : names) {
    if (std::ranges::any_of(patterns, [&name](const std::string& pattern) {
          return glob(pattern, name);
        })) {
      matched.push_back(name);
    }
  }
  return matched;
}

nlohmann::json run_benchmarks(
    const BenchmarkSelection& selection, const nlohmann::json& metadata,
    const std::function<void(const nlohmann::json&)>& checkpoint) {
  if (selection.max_iterations && *selection.max_iterations <= 0) {
    throw std::invalid_argument("the budget must be positive");
  }
  if (selection.mgh_settings && selection.bal_settings) {
    throw std::invalid_argument(
        "the MGH and the BAL settings cannot both be used");
  }
  // Every name a problem can be asked for, canonical names first, then
  // aliases, each followed by its own aliases.
  std::vector<std::string> names;
  for (const auto& listing : list_problems()) {
    names.push_back(listing.name);
    std::ranges::copy(listing.aliases, std::back_inserter(names));
  }
  const auto unmatched = [](const std::vector<std::string>& candidates,
                            const std::vector<std::string>& patterns,
                            std::string_view what) {
    for (const auto& pattern : patterns) {
      if (match(candidates, {pattern}).empty()) {
        throw std::invalid_argument("no " + std::string(what) + " matches '" +
                                    pattern + "'");
      }
    }
  };
  unmatched(names, selection.problems, "problem");
  const std::vector<std::string> available = available_solvers();
  unmatched(available, selection.solvers, "solver");
  // In the order the patterns ask for them, not the registry's.
  std::vector<std::string> problems;
  for (const auto& pattern : selection.problems) {
    for (auto& name : match(names, {pattern})) {
      if (std::ranges::find(problems, name) == problems.end()) {
        problems.push_back(std::move(name));
      }
    }
  }
  const std::vector<std::string> solvers =
      selection.solvers.empty() ? available
                                : match(available, selection.solvers);

  nlohmann::json run = metadata;
  run["piazzibench"] = {{"version", version}};
  run["software"] = solver_versions();
  run["mgh_settings"] = selection.mgh_settings;
  run["bal_settings"] = selection.bal_settings;
  run["max_iterations"] = selection.max_iterations;
  // null: left to the problem (BenchmarkProblem::large_parameters)
  run["keep_x"] = selection.keep_x;
  nlohmann::json report = {
      {"schema_version", report_schema_version},
      {"run", std::move(run)},
      {"problems", nlohmann::json::array()},
      {"runs", nlohmann::json::array()},
      {"failures", nlohmann::json::array()},
  };
  std::set<std::string> seen;  // canonical names: a problem runs once
  for (const auto& name : problems) {
    BenchmarkProblem problem;
    try {
      problem = get_problem(name);
    } catch (const std::exception& error) {
      // A data file that is missing or cannot be read (std::runtime_error),
      // or too large for memory (std::bad_alloc): the others still run, as
      // in torch-piazzi. A bad name cannot get here: the patterns only
      // matched listed problems.
      nlohmann::json failure;
      failure["problem"] = name;
      failure["message"] = error.what();
      report["failures"].push_back(std::move(failure));
      if (checkpoint) {
        checkpoint(report);
      }
      continue;
    }
    if (!seen.insert(problem.name()).second) {
      continue;
    }
    std::vector<std::size_t> starts = selection.starts;
    if (starts.empty()) {  // the first three, x0, 10 x0 and 100 x0 for MGH
      const std::size_t first = std::min<std::size_t>(3, problem.starts.size());
      for (std::size_t s = 0; s < first; ++s) {
        starts.push_back(s);
      }
    }
    if (const auto missing = std::ranges::find_if(
            starts, [&](std::size_t s) { return s >= problem.starts.size(); });
        missing != starts.end()) {
      nlohmann::json failure;
      failure["problem"] = name;
      failure["message"] =
          name + " has no start at index " + std::to_string(*missing);
      report["failures"].push_back(std::move(failure));
      if (checkpoint) {
        checkpoint(report);
      }
      continue;
    }
    report["problems"].push_back({
        {"name", name},
        {"canonical_name", problem.name()},
        {"title", problem.title},
        {"parameters", problem.parameters},
        // the degrees of freedom, as torch-piazzi: fewer than the values
        // of x for a problem on a manifold
        {"nvar", problem.problem->tangent_size()},
        {"m", problem.problem->n_residuals()},
        {"has_bounds", problem.problem->has_bounds()},
        {"optimal_cost", problem.optimal_cost},
        {"best_known_cost", problem.best_known_cost},
        {"reference", problem.reference},
    });
    for (const std::size_t start : starts) {
      for (const auto& solver : solvers) {
        SolverOptions options;
        if (selection.mgh_settings) {
          options = mgh_settings(solver);
        } else if (selection.bal_settings) {
          options = bal_settings(solver);
        }
        if (selection.max_iterations) {
          options.max_iterations = *selection.max_iterations;
        }
        BenchmarkRun result =
            run_benchmark(name, problem, start, solver, options);
        // The vectors of a large problem are dropped as soon as the run is
        // scored (it has used them), not only from the row, so that a full
        // run does not hold them all in memory.
        result.keep_x = selection.keep_x.value_or(!problem.large_parameters);
        if (!result.keep_x) {
          result.report.x0 = {};
          result.report.x = {};
        }
        report["runs"].push_back(std::move(result));
      }
    }
    if (checkpoint) {
      checkpoint(report);
    }
  }
  return report;
}

}  // namespace piazzibench
