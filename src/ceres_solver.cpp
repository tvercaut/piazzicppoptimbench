// Ceres Solver adapters.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ceres/ceres.h>
#include <glog/logging.h>  // glog, or Ceres' miniglog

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

// Ceres logs through glog, warnings included (nonlinear CG warns of a
// restart at every iteration where it restarts), whatever
// Solver::Options::logging_type says. Unless the run is verbose, this keeps
// glog to fatal messages for the duration of a solve, and then restores the
// level it found: an adapter prints nothing unless asked. Ceres' miniglog
// (a build without glog, such as Conan's) fixes its level when Ceres is
// compiled, and cannot be quieted.
class QuietLogging {
 public:
  explicit QuietLogging([[maybe_unused]] bool verbose) {
#ifndef CERCES_INTERNAL_MINIGLOG_GLOG_LOGGING_H_
    if (!verbose) {
      FLAGS_minloglevel = google::GLOG_FATAL;
    }
#endif
  }
  ~QuietLogging() {
#ifndef CERCES_INTERNAL_MINIGLOG_GLOG_LOGGING_H_
    FLAGS_minloglevel = m_level;
#endif
  }
  QuietLogging(const QuietLogging&) = delete;
  QuietLogging(QuietLogging&&) = delete;
  QuietLogging& operator=(const QuietLogging&) = delete;
  QuietLogging& operator=(QuietLogging&&) = delete;

 private:
#ifndef CERCES_INTERNAL_MINIGLOG_GLOG_LOGGING_H_
  int m_level = FLAGS_minloglevel;
#endif
};

// Ceres' options for each method of the family (see solvers_detail.hpp).
void configure(CeresMethod method, ceres::Solver::Options& solver_options) {
  switch (method) {
    case CeresMethod::levenberg_marquardt:
      solver_options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
      break;
    case CeresMethod::dogleg:
      solver_options.trust_region_strategy_type = ceres::DOGLEG;
      solver_options.dogleg_type = ceres::TRADITIONAL_DOGLEG;
      break;
    case CeresMethod::subspace_dogleg:
      solver_options.trust_region_strategy_type = ceres::DOGLEG;
      solver_options.dogleg_type = ceres::SUBSPACE_DOGLEG;
      break;
    case CeresMethod::lbfgs:
      solver_options.minimizer_type = ceres::LINE_SEARCH;
      solver_options.line_search_direction_type = ceres::LBFGS;
      break;
    case CeresMethod::bfgs:
      solver_options.minimizer_type = ceres::LINE_SEARCH;
      solver_options.line_search_direction_type = ceres::BFGS;
      break;
    case CeresMethod::nonlinear_cg:
      solver_options.minimizer_type = ceres::LINE_SEARCH;
      solver_options.line_search_direction_type =
          ceres::NONLINEAR_CONJUGATE_GRADIENT;
      break;
  }
}

}  // namespace

std::string ceres_version() { return CERES_VERSION_STRING; }

SolveReport solve_ceres(CeresMethod method, std::string_view name,
                        const LeastSquaresProblem& problem,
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
  configure(method, solver_options);
  // The linear solver of the trust-region methods; the line-search ones
  // need none.
  solver_options.linear_solver_type = ceres::DENSE_QR;
  solver_options.max_num_iterations = options.max_iterations;
  // Unset tolerances keep Ceres' defaults.
  solver_options.function_tolerance =
      options.function_tolerance.value_or(solver_options.function_tolerance);
  solver_options.parameter_tolerance =
      options.parameter_tolerance.value_or(solver_options.parameter_tolerance);
  solver_options.gradient_tolerance =
      options.gradient_tolerance.value_or(solver_options.gradient_tolerance);
  solver_options.minimizer_progress_to_stdout = options.verbose;
  solver_options.logging_type =
      options.verbose ? ceres::PER_MINIMIZER_ITERATION : ceres::SILENT;

  ceres::Solver::Summary summary;
  {
    const QuietLogging quiet(options.verbose);
    ceres::Solve(solver_options, &ceres_problem, &summary);
  }

  SolveReport report;
  report.problem = problem.name();
  report.solver = name;
  report.x0.assign(x0.begin(), x0.end());
  // Ceres leaves the costs at -1 when it rejected the problem or the
  // options before evaluating anything: then there is no cost and no point
  // to report. Otherwise summary.iterations starts with iteration 0, the
  // starting point, except when a line search converges at the start, where
  // it is empty.
  if (summary.initial_cost >= 0.0) {
    report.x = std::move(x);
    report.initial_cost = summary.initial_cost;
    report.final_cost = summary.final_cost;
    report.iterations =
        std::max(static_cast<int>(summary.iterations.size()) - 1, 0);
  }
  // The line-search methods count a cost-only evaluation as a residual
  // evaluation and a cost-and-gradient one as a Jacobian evaluation, which
  // is what they are here.
  report.n_fun = summary.num_residual_evaluations;
  report.n_jac = summary.num_jacobian_evaluations;
  report.converged = summary.termination_type == ceres::CONVERGENCE;
  report.message = summary.message;
  report.wall_time_s = summary.total_time_in_seconds;
  return report;
}

}  // namespace piazzibench::detail
