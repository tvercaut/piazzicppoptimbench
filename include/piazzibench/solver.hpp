#pragma once

#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "piazzibench/problem.hpp"
#include "piazzibench/report.hpp"

namespace piazzibench {

// Options shared by every solver adapter.
struct SolverOptions {
  int max_iterations = 50;  // as Ceres' max_num_iterations
  // Ceres' stopping tolerances (Solver::Options); unset, Ceres' defaults
  // (1e-6, 1e-8 and 1e-10). Ipopt has no such rules, and refuses to run
  // with any of them set rather than ignore it.
  std::optional<double> function_tolerance{};
  std::optional<double> parameter_tolerance{};
  std::optional<double> gradient_tolerance{};
  bool verbose = false;  // print the solver's own progress to stdout
};

// Names of the solvers compiled into this build, in order: Ceres' methods
// ("ceres.lm", "ceres.dogleg", "ceres.dogleg-subspace", "ceres.lbfgs",
// "ceres.bfgs", "ceres.ncg") and, when built with Ipopt
// (PIAZZIBENCH_WITH_IPOPT), "ipopt.lbfgs".
[[nodiscard]] std::vector<std::string> available_solvers();

// The versions of the solver libraries in this build: "ceres", and "ipopt"
// when built with it.
[[nodiscard]] std::map<std::string, std::string> solver_versions();

// Whether the named solver takes bounds: Ceres' line-search methods do not.
// Throws std::invalid_argument for an unknown solver.
[[nodiscard]] bool supports_bounds(std::string_view solver);

// Whether the named solver takes a problem with residual blocks (and
// manifolds), such as a bundle adjustment: Ceres' methods do, except BFGS
// (its dense inverse Hessian would not fit in memory). Ipopt does, in a
// chart fixed at the starting point, but takes no bounds with them. Throws
// std::invalid_argument for an unknown solver.
[[nodiscard]] bool supports_blocks(std::string_view solver);

// Minimise `problem` with the named solver, from `x0`, or from the
// problem's own x0 when `x0` is empty (to run a BenchmarkProblem from its
// other starts, pass starts[1], ...). Throws std::invalid_argument for an
// unknown solver, one this build lacks, a problem with bounds or residual
// blocks for a solver that takes none, or an x0 of the wrong size or
// outside the bounds: Ceres would refuse such a start and Ipopt would move
// it, so the solvers would not run the same problem.
[[nodiscard]] SolveReport solve(const LeastSquaresProblem& problem,
                                std::string_view solver,
                                const SolverOptions& options = {},
                                std::span<const double> x0 = {});

}  // namespace piazzibench
