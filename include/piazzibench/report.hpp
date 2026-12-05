#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace piazzibench {

// Outcome of one solver run on one problem, in a solver-independent form.
//
// The fields mirror the run records of torch-piazzi's benchmark
// (`python -m piazzi.benchmark run`) so that reports from both projects can
// be compared: every evaluation is counted by kind, and `converged` is only
// true when the solver itself reports convergence (not merely a usable
// point).
struct SolveReport {
  std::string problem;  // canonical problem name, e.g. "toy.hello"
  std::string solver;   // e.g. "ceres.lm"
  std::vector<double> x0;
  std::vector<double> x;
  double initial_cost = 0.0;  // 0.5 * ||r(x0)||^2
  double final_cost = 0.0;    // 0.5 * ||r(x)||^2
  int iterations = 0;
  int n_fun = 0;  // residual-only evaluations
  int n_jac = 0;  // residual and Jacobian evaluations
  bool converged = false;
  std::string message;  // why the run stopped, from the solver
  double wall_time_s = 0.0;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(SolveReport, problem, solver, x0, x,
                                   initial_cost, final_cost, iterations,
                                   n_fun, n_jac, converged, message,
                                   wall_time_s)

}  // namespace piazzibench
