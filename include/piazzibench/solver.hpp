#pragma once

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
  bool verbose = false;     // print the solver's own progress to stdout
};

// Names of the solvers compiled into this build, e.g. "ceres.lm" and, when
// built with Ipopt (PIAZZIBENCH_WITH_IPOPT), "ipopt.lbfgs".
[[nodiscard]] std::vector<std::string> available_solvers();

// Minimise `problem` with the named solver, from `x0`, or from the
// problem's own x0 when `x0` is empty (to run a BenchmarkProblem from its
// other starts, pass starts[1], ...). Throws std::invalid_argument for an
// unknown solver, one this build lacks, or an x0 of the wrong size or
// outside the bounds: Ceres would refuse such a start and Ipopt would move
// it, so the solvers would not run the same problem.
[[nodiscard]] SolveReport solve(const LeastSquaresProblem& problem,
                                std::string_view solver,
                                const SolverOptions& options = {},
                                std::span<const double> x0 = {});

}  // namespace piazzibench
