#include "piazzibench/toy_problem.hpp"

#include <ceres/ceres.h>

namespace piazzibench {

namespace {

// r(x) = 10 - x
struct HelloWorldResidual {
  template <typename T>
  bool operator()(const T* const x, T* residual) const {
    residual[0] = T(10.0) - x[0];
    return true;
  }
};

}  // namespace

SolveReport solve_hello_world(const HelloWorldOptions& options) {
  double x = options.x0;

  ceres::Problem problem;
  problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<HelloWorldResidual, 1, 1>(
          new HelloWorldResidual),
      nullptr,
      &x);

  ceres::Solver::Options solver_options;
  solver_options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
  solver_options.linear_solver_type = ceres::DENSE_QR;
  solver_options.max_num_iterations = options.max_iterations;
  solver_options.minimizer_progress_to_stdout = options.verbose;
  solver_options.logging_type =
      options.verbose ? ceres::PER_MINIMIZER_ITERATION : ceres::SILENT;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);

  SolveReport report;
  report.problem = "toy.hello";
  report.solver = "ceres.lm";
  report.x0 = {options.x0};
  report.x = {x};
  report.initial_cost = summary.initial_cost;
  report.final_cost = summary.final_cost;
  report.iterations = static_cast<int>(summary.iterations.size()) - 1;
  report.n_fun = summary.num_residual_evaluations;
  report.n_jac = summary.num_jacobian_evaluations;
  report.converged = summary.termination_type == ceres::CONVERGENCE;
  report.message = summary.message;
  report.wall_time_s = summary.total_time_in_seconds;
  return report;
}

}  // namespace piazzibench
