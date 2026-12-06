// Ipopt adapter, compiled only when PIAZZIBENCH_WITH_IPOPT finds Ipopt.
//
// Ipopt solves general constrained problems; a least-squares problem is given
// to it as the minimisation of f(x) = 0.5 * ||r(x)||^2 under the problem's
// bounds, with no other constraints, the gradient J^T r and no Hessian
// (hessian_approximation = limited-memory). Every call Ipopt makes goes
// through a CountingEvaluator, so n_fun and n_jac count what Ipopt asked for.
//
// Ipopt only knows flat vectors, so a problem with residual blocks and
// manifolds (a bundle adjustment) is given to it in a chart around the
// starting point: Ipopt's variables are the tangent coordinates delta, from
// 0, of x = x0 plus delta, block by block (R^n blocks add, SE(3) blocks
// compose as in Manifold::se3_left), and the gradient with respect to delta
// is the chain rule through that map. The poses stay rigid transforms, as
// with Ceres' manifolds, but the chart is fixed, where Ceres' moves with the
// iterate. This is torch-piazzi's FixedAnchor chart (src/piazzi/_charts.py,
// commit 235c2c0), which it gives its scipy back ends for a manifold.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <ceres/jet.h>

#include <IpIpoptApplication.hpp>
#include <IpSolveStatistics.hpp>
#include <IpTNLP.hpp>
#include <IpoptConfig.h>

#include "piazzibench/counting_evaluator.hpp"
#include "piazzibench/manifold_detail.hpp"
#include "piazzibench/solvers_detail.hpp"

namespace piazzibench::detail {

namespace {

using Ipopt::Index;
using Ipopt::Number;

// Ipopt treats bounds beyond +/-1e19 (nlp_lower_bound_inf and
// nlp_upper_bound_inf) as absent.
constexpr Number no_bound = 1e20;

std::string status_message(Ipopt::ApplicationReturnStatus status) {
  // Written out rather than switched on, so that this compiles with the
  // older Ipopt of some Linux distributions (Maximum_WallTime_Exceeded, for
  // instance, is new in 3.14).
  using enum Ipopt::ApplicationReturnStatus;
  if (status == Solve_Succeeded) {
    return "Optimal solution found.";
  }
  if (status == Solved_To_Acceptable_Level) {
    return "Solved to acceptable level (not to the requested tolerance).";
  }
  if (status == Search_Direction_Becomes_Too_Small) {
    return "Search direction becomes too small.";
  }
  if (status == Diverging_Iterates) {
    return "Iterates diverging.";
  }
  if (status == Maximum_Iterations_Exceeded) {
    return "Maximum number of iterations exceeded.";
  }
  if (status == Restoration_Failed) {
    return "Restoration phase failed.";
  }
  if (status == Error_In_Step_Computation) {
    return "Error in step computation.";
  }
  if (status == Invalid_Number_Detected) {
    return "Invalid number in NLP function or derivative detected.";
  }
  return "Ipopt stopped with return status " +
         std::to_string(static_cast<int>(status)) + ".";
}

// The map from Ipopt's variables to the problem's parameters: the identity
// for a dense problem, and for one with residual blocks the chart around x0
// described above.
class Chart {
 public:
  Chart(const LeastSquaresProblem& problem, std::span<const double> x0)
      : m_x0(x0.begin(), x0.end()),
        m_blocks(problem.blocks() == nullptr
                     ? std::span<const ParameterBlockLayout>()
                     : problem.blocks()->parameter_blocks()),
        m_size(problem.blocks() == nullptr ? problem.n_parameters()
                                           : problem.tangent_size()) {}

  // The number of Ipopt's variables.
  [[nodiscard]] int size() const { return m_size; }
  [[nodiscard]] bool is_identity() const { return m_blocks.empty(); }

  // The parameters x for the variables delta.
  void to_ambient(std::span<const double> delta, std::span<double> x) const {
    if (is_identity()) {
      std::ranges::copy(delta, x.begin());
      return;
    }
    std::size_t t = 0;
    for (const ParameterBlockLayout& block : m_blocks) {
      const auto a = static_cast<std::size_t>(block.offset);
      const auto n = static_cast<std::size_t>(block.size);
      if (block.manifold == Manifold::se3_left) {
        se3_left_plus(&m_x0[a], &delta[t], &x[a]);
        t += 6;
      } else {
        for (std::size_t j = 0; j < n; ++j) {
          x[a + j] = m_x0[a + j] + delta[t + j];
        }
        t += n;
      }
    }
  }

  // The gradient with respect to delta from that with respect to x, at the
  // variables delta.
  void pull_back(std::span<const double> delta,
                 std::span<const double> x_gradient,
                 std::span<double> delta_gradient) const {
    if (is_identity()) {
      std::ranges::copy(x_gradient, delta_gradient.begin());
      return;
    }
    using Jet = ceres::Jet<double, 6>;
    std::size_t t = 0;
    for (const ParameterBlockLayout& block : m_blocks) {
      const auto a = static_cast<std::size_t>(block.offset);
      const auto n = static_cast<std::size_t>(block.size);
      if (block.manifold != Manifold::se3_left) {
        std::copy_n(&x_gradient[a], n, &delta_gradient[t]);
        t += n;
        continue;
      }
      std::array<Jet, 16> x0;
      std::array<Jet, 6> d;
      std::array<Jet, 16> x;
      for (std::size_t j = 0; j < 16; ++j) {
        x0[j] = Jet(m_x0[a + j]);
      }
      for (std::size_t j = 0; j < 6; ++j) {
        d[j] = Jet(delta[t + j], static_cast<int>(j));
      }
      se3_left_plus(x0.data(), d.data(), x.data());
      for (std::size_t j = 0; j < 6; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 16; ++i) {
          sum += x[i].v[static_cast<std::ptrdiff_t>(j)] * x_gradient[a + i];
        }
        delta_gradient[t + j] = sum;
      }
      t += 6;
    }
  }

 private:
  std::vector<double> m_x0;
  std::span<const ParameterBlockLayout> m_blocks;
  int m_size;
};

// The problem as an Ipopt TNLP, unconstrained apart from its bounds.
class LeastSquaresTnlp final : public Ipopt::TNLP {
 public:
  LeastSquaresTnlp(const LeastSquaresProblem& problem,
                   std::span<const double> x0)
      : m_evaluator(problem),
        m_chart(problem, x0),
        m_x0(x0.begin(), x0.end()),
        m_x(x0.size()),
        m_gradient(x0.size()) {}

  [[nodiscard]] const CountingEvaluator& evaluator() const {
    return m_evaluator;
  }
  // The point and cost Ipopt returned, once it has finished.
  [[nodiscard]] const std::vector<double>& x() const { return m_x; }
  [[nodiscard]] double final_cost() const { return m_final_cost; }

  bool get_nlp_info(Index& n, Index& m, Index& nnz_jac_g, Index& nnz_h_lag,
                    IndexStyleEnum& index_style) override {
    n = m_chart.size();
    m = 0;
    nnz_jac_g = 0;
    nnz_h_lag = 0;
    index_style = C_STYLE;
    return true;
  }

  bool get_bounds_info(Index n, Number* x_l, Number* x_u, Index /*m*/,
                       Number* /*g_l*/, Number* /*g_u*/) override {
    if (!m_chart.is_identity()) {
      // no bounds in a chart (solve_ipopt_lbfgs refuses them)
      std::fill_n(x_l, n, -no_bound);
      std::fill_n(x_u, n, no_bound);
      return n == m_chart.size();
    }
    const auto size = static_cast<std::size_t>(n);
    std::ranges::transform(problem().lower(), x_l, [](double l) {
      return std::isfinite(l) ? l : -no_bound;
    });
    std::ranges::transform(problem().upper(), x_u, [](double u) {
      return std::isfinite(u) ? u : no_bound;
    });
    return size == m_x0.size();
  }

  bool get_starting_point(Index n, bool init_x, Number* x, bool init_z,
                          Number* /*z_L*/, Number* /*z_U*/, Index /*m*/,
                          bool init_lambda, Number* /*lambda*/) override {
    if (!init_x || init_z || init_lambda || n != m_chart.size()) {
      return false;
    }
    if (m_chart.is_identity()) {
      std::ranges::copy(m_x0, x);
    } else {
      std::fill_n(x, n, 0.0);  // the chart's origin is the starting point
    }
    return true;
  }

  bool eval_f(Index n, const Number* x, bool /*new_x*/,
              Number& obj_value) override {
    const auto cost = m_evaluator.cost(ambient(x, n));
    if (!cost) {
      return false;
    }
    obj_value = *cost;
    return true;
  }

  bool eval_grad_f(Index n, const Number* x, bool /*new_x*/,
                   Number* grad_f) override {
    const std::span<const double> point = ambient(x, n);
    if (m_chart.is_identity()) {
      return m_evaluator.gradient(
          point, std::span<double>(grad_f, static_cast<std::size_t>(n)));
    }
    if (!m_evaluator.gradient(point, m_gradient)) {
      return false;
    }
    m_chart.pull_back(as_span(x, n), m_gradient,
                      std::span<double>(grad_f, static_cast<std::size_t>(n)));
    return true;
  }

  bool eval_g(Index /*n*/, const Number* /*x*/, bool /*new_x*/, Index /*m*/,
              Number* /*g*/) override {
    return true;
  }

  bool eval_jac_g(Index /*n*/, const Number* /*x*/, bool /*new_x*/,
                  Index /*m*/, Index /*nele_jac*/, Index* /*iRow*/,
                  Index* /*jCol*/, Number* /*values*/) override {
    return true;
  }

  void finalize_solution(Ipopt::SolverReturn /*status*/, Index n,
                         const Number* x, const Number* /*z_L*/,
                         const Number* /*z_U*/, Index /*m*/,
                         const Number* /*g*/, const Number* /*lambda*/,
                         Number obj_value, const Ipopt::IpoptData* /*ip_data*/,
                         Ipopt::IpoptCalculatedQuantities* /*ip_cq*/) override {
    const std::span<const double> point = ambient(x, n);
    m_x.assign(point.begin(), point.end());
    m_final_cost = obj_value;
  }

 private:
  [[nodiscard]] const LeastSquaresProblem& problem() const {
    return m_evaluator.problem();
  }

  static std::span<const double> as_span(const Number* x, Index n) {
    return {x, static_cast<std::size_t>(n)};
  }

  // The problem's parameters for Ipopt's variables x (a view of x itself
  // for a dense problem, otherwise of m_point, overwritten by each call).
  std::span<const double> ambient(const Number* x, Index n) {
    if (m_chart.is_identity()) {
      return as_span(x, n);
    }
    m_chart.to_ambient(as_span(x, n), m_point);
    return m_point;
  }

  CountingEvaluator m_evaluator;
  Chart m_chart;
  std::vector<double> m_x0;
  std::vector<double> m_point = std::vector<double>(m_x0.size());
  std::vector<double> m_x;
  std::vector<double> m_gradient;
  double m_final_cost = 0.0;
};

// 0.5 * ||r(x0)||^2, evaluated outside the solver's counts, or nothing if r
// cannot be evaluated at x0.
std::optional<double> initial_cost(const LeastSquaresProblem& problem,
                                   std::span<const double> x0) {
  std::vector<double> r(static_cast<std::size_t>(problem.n_residuals()));
  if (!problem.evaluate(x0, r)) {
    return std::nullopt;
  }
  double sum = 0.0;
  for (const double ri : r) {
    sum += ri * ri;
  }
  return 0.5 * sum;
}

}  // namespace

std::string ipopt_version() { return IPOPT_VERSION; }

SolveReport solve_ipopt_lbfgs(const LeastSquaresProblem& problem,
                              std::span<const double> x0,
                              const SolverOptions& options) {
  SolveReport report;
  report.problem = problem.name();
  report.solver = "ipopt.lbfgs";
  report.x0.assign(x0.begin(), x0.end());
  report.initial_cost = initial_cost(problem, x0);

  // The chart has no bounds: Ipopt's variables are not the parameters.
  if (problem.blocks() != nullptr && problem.has_bounds()) {
    report.message =
        "ipopt.lbfgs takes no bounds on a problem with residual blocks.";
    return report;
  }

  // Ceres' stopping rules have no counterpart in Ipopt: running without
  // them would not be the run that was asked for.
  if (options.function_tolerance || options.parameter_tolerance ||
      options.gradient_tolerance) {
    report.message =
        "ipopt.lbfgs takes no function, parameter or gradient tolerance "
        "(Ceres' stopping rules).";
    return report;
  }

  const Ipopt::SmartPtr<Ipopt::IpoptApplication> app =
      IpoptApplicationFactory();
  // Held, not dereferenced from the temporary: the analyzer cannot see that
  // the application keeps its own reference to the options.
  const Ipopt::SmartPtr<Ipopt::OptionsList> ipopt_options = app->Options();
  // Ipopt relaxes every bound slightly (bound_relax_factor) and, since 3.14,
  // returns its last iterate as is, which can lie just outside the problem's
  // bounds; honor_original_bounds projects it back, so that the reported x
  // is feasible. Ipopt's cost is that of the iterate before the projection,
  // which differs by about the relaxation (1e-8 relative).
  // A rejected value would leave Ipopt's default in place (3000 iterations
  // for a negative max_iter, say), so a rejection stops the run instead.
  // sb (suppress banner) hides the copyright banner that Ipopt otherwise
  // prints on its first run, whatever the print level.
  const bool options_ok =
      ipopt_options->SetIntegerValue("print_level", options.verbose ? 5 : 0) &&
      ipopt_options->SetStringValue("sb", "yes") &&
      ipopt_options->SetStringValue("hessian_approximation",
                                    "limited-memory") &&
      ipopt_options->SetStringValue("honor_original_bounds", "yes") &&
      ipopt_options->SetIntegerValue("max_iter", options.max_iterations);
  if (!options_ok) {
    report.message = "Ipopt rejected the solver options (max_iterations = " +
                     std::to_string(options.max_iterations) + ").";
    return report;
  }

  const auto start = std::chrono::steady_clock::now();
  // "" skips Ipopt's params file, which it would otherwise read from the
  // working directory (ipopt.opt), so that a run depends only on the problem
  // and the options above.
  Ipopt::ApplicationReturnStatus status = app->Initialize("");
  // Owned by the SmartPtr, as Ipopt requires.
  auto* tnlp = new LeastSquaresTnlp(problem, x0);
  const Ipopt::SmartPtr<Ipopt::TNLP> tnlp_ptr = tnlp;
  if (status == Ipopt::Solve_Succeeded) {
    status = app->OptimizeTNLP(tnlp_ptr);
  }
  report.wall_time_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();

  report.converged = status == Ipopt::Solve_Succeeded;
  report.message = status_message(status);
  report.n_fun = tnlp->evaluator().n_fun();
  report.n_jac = tnlp->evaluator().n_jac();
  if (const auto stats = app->Statistics(); Ipopt::IsValid(stats)) {
    report.iterations = stats->IterationCount();
  }
  // finalize_solution is only called once Ipopt has a point to return; a
  // run that failed before that (an invalid option, say) reports none.
  if (!tnlp->x().empty()) {
    report.x = tnlp->x();
    report.final_cost = tnlp->final_cost();
  }
  return report;
}

}  // namespace piazzibench::detail
