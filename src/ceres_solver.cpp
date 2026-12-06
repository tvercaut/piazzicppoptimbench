// Ceres Solver adapters.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ceres/ceres.h>
#include <glog/logging.h>  // glog, or Ceres' miniglog

#include "piazzibench/manifold_detail.hpp"
#include "piazzibench/shared_override_detail.hpp"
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

// One residual block of a problem with residual blocks.
class BlockCostFunction final : public ceres::CostFunction {
 public:
  BlockCostFunction(const ResidualBlocks& blocks, int block)
      : m_blocks(&blocks), m_block(block) {
    set_num_residuals(blocks.block_size(block));
    const auto parameter_blocks = blocks.parameter_blocks();
    for (const int index : blocks.block_parameters(block)) {
      mutable_parameter_block_sizes()->push_back(
          parameter_blocks[static_cast<std::size_t>(index)].size);
    }
  }

  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const std::size_t n = parameter_block_sizes().size();
    return m_blocks->evaluate(
        m_block, std::span(parameters, n),
        std::span(residuals, static_cast<std::size_t>(num_residuals())),
        jacobians == nullptr ? std::span<double* const>()
                             : std::span<double* const>(jacobians, n));
  }

 private:
  const ResidualBlocks* m_blocks;
  int m_block;
};

// Manifold::se3_left for ceres::AutoDiffManifold.
struct Se3Left {
  template <typename T>
  bool Plus(const T* x, const T* delta, T* x_plus_delta) const {
    se3_left_plus(x, delta, x_plus_delta);
    return true;
  }
  template <typename T>
  bool Minus(const T* y, const T* x, T* y_minus_x) const {
    se3_left_minus(y, x, y_minus_x);
    return true;
  }
};

// The problem in Ceres: a single residual block over a single parameter
// block for a dense problem, or its residual blocks, with their manifolds,
// for a sparse one. `x` holds the parameters, which Ceres updates.
class CeresProblem {
 public:
  CeresProblem(const LeastSquaresProblem& problem, std::vector<double>& x)
      : m_problem(problem_options()) {
    const ResidualBlocks* blocks = problem.blocks();
    if (blocks == nullptr) {
      m_problem.AddResidualBlock(new ProblemCostFunction(problem), nullptr,
                                 x.data());
      m_blocks.emplace_back(0, x.size());
    } else {
      add_blocks(*blocks, x);
    }
    for (const auto& [offset, size] : m_blocks) {
      for (std::size_t j = 0; j < size; ++j) {
        const std::size_t i = offset + j;
        const auto index = static_cast<int>(j);
        if (std::isfinite(problem.lower()[i])) {
          m_problem.SetParameterLowerBound(&x[offset], index,
                                           problem.lower()[i]);
        }
        if (std::isfinite(problem.upper()[i])) {
          m_problem.SetParameterUpperBound(&x[offset], index,
                                           problem.upper()[i]);
        }
      }
    }
  }

  ceres::Problem& get() { return m_problem; }

  // The parameter blocks to eliminate first, if any: the first group of
  // a Schur solver's ordering.
  [[nodiscard]] const std::vector<double*>& eliminated() const {
    return m_eliminated;
  }

 private:
  // The manifolds are owned here, since several parameter blocks share
  // one.
  static ceres::Problem::Options problem_options() {
    ceres::Problem::Options options;
    options.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    return options;
  }

  void add_blocks(const ResidualBlocks& blocks, std::vector<double>& x) {
    const auto parameter_blocks = blocks.parameter_blocks();
    std::vector<double*> pointers;
    for (const ParameterBlockLayout& block : parameter_blocks) {
      double* values = &x[static_cast<std::size_t>(block.offset)];
      m_problem.AddParameterBlock(values, block.size, manifold(block));
      m_blocks.emplace_back(static_cast<std::size_t>(block.offset),
                            static_cast<std::size_t>(block.size));
      pointers.push_back(values);
      if (block.eliminate) {
        m_eliminated.push_back(values);
      }
    }
    std::vector<double*> block_values;
    for (int b = 0; b < blocks.n_blocks(); ++b) {
      block_values.clear();
      for (const int index : blocks.block_parameters(b)) {
        block_values.push_back(pointers[static_cast<std::size_t>(index)]);
      }
      m_problem.AddResidualBlock(new BlockCostFunction(blocks, b), nullptr,
                                 block_values);
    }
  }

  ceres::Manifold* manifold(const ParameterBlockLayout& block) {
    switch (block.manifold) {
      case Manifold::euclidean:
        return nullptr;
      case Manifold::se3_left:
        if (!m_se3_left) {
          m_se3_left =
              std::make_unique<ceres::AutoDiffManifold<Se3Left, 16, 6>>();
        }
        return m_se3_left.get();
    }
    return nullptr;
  }

  // Declared before m_problem, which refers to it: destroyed after it.
  std::unique_ptr<ceres::Manifold> m_se3_left;
  ceres::Problem m_problem;
  // Offset and size of each parameter block in x.
  std::vector<std::pair<std::size_t, std::size_t>> m_blocks;
  std::vector<double*> m_eliminated;
};

// The linear solver of the trust-region methods (the line-search ones need
// none): dense QR for a dense problem, and for a sparse one the Schur
// complement when it has blocks to eliminate (a bundle adjustment), sparse
// Cholesky otherwise; dense when Ceres was built without any sparse library.
void configure_linear_solver(CeresProblem& problem,
                             bool has_blocks,
                             ceres::Solver::Options& solver_options) {
  if (!has_blocks) {
    solver_options.linear_solver_type = ceres::DENSE_QR;
    return;
  }
  const bool sparse = ceres::IsSparseLinearAlgebraLibraryTypeAvailable(
      solver_options.sparse_linear_algebra_library_type);
  if (problem.eliminated().empty()) {
    solver_options.linear_solver_type =
        sparse ? ceres::SPARSE_NORMAL_CHOLESKY : ceres::DENSE_QR;
    return;
  }
  solver_options.linear_solver_type =
      sparse ? ceres::SPARSE_SCHUR : ceres::DENSE_SCHUR;
  auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
  for (double* values : problem.eliminated()) {
    ordering->AddElementToGroup(values, 0);
  }
  // Group 1 for the others: Ceres needs every parameter block in a group.
  std::vector<double*> blocks;
  problem.get().GetParameterBlocks(&blocks);
  for (double* values : blocks) {
    if (!ordering->IsMember(values)) {
      ordering->AddElementToGroup(values, 1);
    }
  }
  solver_options.linear_solver_ordering = std::move(ordering);
}

// Ceres logs through glog, warnings included (nonlinear CG warns of a
// restart at every iteration where it restarts), whatever
// Solver::Options::logging_type says. Unless the run is verbose, this keeps
// glog to fatal messages for the duration of a solve, and then restores the
// level it found, also when solves overlap on several threads: an adapter
// prints nothing unless asked. A verbose solve that overlaps a quiet one is
// quiet too. Ceres' miniglog (a build without glog, such as Conan's) fixes
// its level when Ceres is compiled, and cannot be quieted.
class QuietLogging {
 public:
  explicit QuietLogging([[maybe_unused]] bool verbose) {
#ifndef CERCES_INTERNAL_MINIGLOG_GLOG_LOGGING_H_
    if (!verbose) {
      static SharedOverrideState state;
      m_override.emplace(FLAGS_minloglevel, google::GLOG_FATAL, state);
    }
#endif
  }

 private:
  std::optional<SharedOverride> m_override;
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
  CeresProblem ceres_problem(problem, x);

  ceres::Solver::Options solver_options;
  configure(method, solver_options);
  configure_linear_solver(ceres_problem, problem.blocks() != nullptr,
                          solver_options);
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
    ceres::Solve(solver_options, &ceres_problem.get(), &summary);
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
