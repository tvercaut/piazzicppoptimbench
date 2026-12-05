#pragma once

// The solver adapters behind `piazzibench::solve`, one per back end. Each
// takes a problem, the starting point (of the problem's size, checked by
// `solve`) and options, and returns a SolveReport, without printing unless
// `options.verbose` is set.

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "piazzibench/config.hpp"
#include "piazzibench/problem.hpp"
#include "piazzibench/report.hpp"
#include "piazzibench/solver.hpp"

namespace piazzibench::detail {

// The methods of Ceres' Solver that run on a whole least-squares problem.
// The trust-region ones (with a dense QR linear solver) take bounds; the
// line-search ones minimise 0.5 * |r|^2 from its gradient J^T r and do not.
enum class CeresMethod : std::uint8_t {
  levenberg_marquardt,  // "ceres.lm"
  dogleg,               // "ceres.dogleg": Powell's dogleg
  subspace_dogleg,      // "ceres.dogleg-subspace": two-dimensional subspace
  lbfgs,                // "ceres.lbfgs"
  bfgs,                 // "ceres.bfgs"
  nonlinear_cg,         // "ceres.ncg": Fletcher-Reeves, Ceres' default
};

// The version of Ceres this build uses.
[[nodiscard]] std::string ceres_version();

// One of Ceres' methods, reported under `name`.
[[nodiscard]] SolveReport solve_ceres(CeresMethod method,
                                      std::string_view name,
                                      const LeastSquaresProblem& problem,
                                      std::span<const double> x0,
                                      const SolverOptions& options);

#if PIAZZIBENCH_HAS_IPOPT
// Ipopt's interior-point method with a limited-memory (L-BFGS) Hessian
// approximation ("ipopt.lbfgs"): only the cost and its gradient are given.
// The version of Ipopt this build uses.
[[nodiscard]] std::string ipopt_version();

[[nodiscard]] SolveReport solve_ipopt_lbfgs(
    const LeastSquaresProblem& problem, std::span<const double> x0,
    const SolverOptions& options);
#endif

}  // namespace piazzibench::detail
