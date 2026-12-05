// Ceres Solver adapters.

#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <ceres/ceres.h>

#include "piazzibench/solvers_detail.hpp"

namespace piazzibench::detail {

namespace {

// The whole problem as a single Ceres residual block over a single parameter
// block. Ceres counts its own evaluations (residuals only, or residuals and
// Jacobian), with the same meaning as n_fun and n_jac.
class ProblemCostFunction final : public ceres::CostFunction {
 public:
  explicit ProblemCostFunction(const LeastSquaresProblem& problem)
      : m_problem(&problem) {
    set_num_residuals(problem.n_residuals());
    mutable_parameter_block_sizes()->push_back(problem.n_parameters());
  }

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const auto n = static_cast<std::size_t>(m_problem->n_parameters());
    const auto m = static_cast<std::size_t>(m_problem->n_residuals());
    const std::span<double> jacobian =
        (jacobians != nullptr && jacobians[0] != nullptr)
            ? std::span<double>(jacobians[0], m * n)
            : std::span<double>();
    return m_problem->evaluate(std::span<const double>(parameters[0], n),
                               std::span<double>(residuals, m), jacobian);
  }

 private:
  const LeastSquaresProblem* m_problem;
};

}  // namespace

SolveReport solve_ceres_lm(const LeastSquaresProblem& problem,
                           std::span<const double> x0,
                           const SolverOptions& options) {
  std::vector<double> x(x0.begin(), x0.end());

  ceres::Problem ceres_problem;
  ceres_problem.AddResidualBlock(new ProblemCostFunction(problem), nullptr,
                                 x.data());
  for (int j = 0; j < problem.n_parameters(); ++j) {
    const auto i = static_cast<std::size_t>(j);
    if (std::isfinite(problem.lower()[i])) {
      ceres_problem.SetParameterLowerBound(x.data(), j, problem.lower()[i]);
    }
    if (std::isfinite(problem.upper()[i])) {
      ceres_problem.SetParameterUpperBound(x.data(), j, problem.upper()[i]);
    }
  }

  ceres::Solver::Options solver_options;
  solver_options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
  solver_options.linear_solver_type = ceres::DENSE_QR;
  solver_options.max_num_iterations = options.max_iterations;
  solver_options.minimizer_progress_to_stdout = options.verbose;
  solver_options.logging_type =
      options.verbose ? ceres::PER_MINIMIZER_ITERATION : ceres::SILENT;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &ceres_problem, &summary);

  SolveReport report;
  report.problem = problem.name();
  report.solver = "ceres.lm";
  report.x0.assign(x0.begin(), x0.end());
  // summary.iterations starts with iteration 0, the starting point. It is
  // empty when Ceres rejected the problem or the options before evaluating
  // anything (costs of -1 in the summary): then there is no cost and no
  // point to report.
  if (!summary.iterations.empty()) {
    report.x = std::move(x);
    report.initial_cost = summary.initial_cost;
    report.final_cost = summary.final_cost;
    report.iterations = static_cast<int>(summary.iterations.size()) - 1;
  }
  report.n_fun = summary.num_residual_evaluations;
  report.n_jac = summary.num_jacobian_evaluations;
  report.converged = summary.termination_type == ceres::CONVERGENCE;
  report.message = summary.message;
  report.wall_time_s = summary.total_time_in_seconds;
  return report;
}

}  // namespace piazzibench::detail
