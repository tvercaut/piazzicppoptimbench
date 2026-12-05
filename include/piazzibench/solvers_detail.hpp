#pragma once

// The solver adapters behind `piazzibench::solve`, one per back end. Each
// takes a problem, the starting point (of the problem's size, checked by
// `solve`) and options, and returns a SolveReport, without printing unless
// `options.verbose` is set.

#include <span>

#include "piazzibench/config.hpp"
#include "piazzibench/problem.hpp"
#include "piazzibench/report.hpp"
#include "piazzibench/solver.hpp"

namespace piazzibench::detail {

// Ceres' trust-region Levenberg-Marquardt solver ("ceres.lm").
[[nodiscard]] SolveReport solve_ceres_lm(const LeastSquaresProblem& problem,
                                         std::span<const double> x0,
                                         const SolverOptions& options);

#if PIAZZIBENCH_HAS_IPOPT
// Ipopt's interior-point method with a limited-memory (L-BFGS) Hessian
// approximation ("ipopt.lbfgs"): only the cost and its gradient are given.
[[nodiscard]] SolveReport solve_ipopt_lbfgs(
    const LeastSquaresProblem& problem, std::span<const double> x0,
    const SolverOptions& options);
#endif

}  // namespace piazzibench::detail
