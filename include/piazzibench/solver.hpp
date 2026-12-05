#pragma once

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

// Minimise `problem` from its starting point with the named solver. Throws
// std::invalid_argument for an unknown solver, or one this build lacks.
[[nodiscard]] SolveReport solve(const LeastSquaresProblem& problem,
                                std::string_view solver,
                                const SolverOptions& options = {});

}  // namespace piazzibench
