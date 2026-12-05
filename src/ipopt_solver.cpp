// Ipopt adapter, compiled only when PIAZZIBENCH_WITH_IPOPT finds Ipopt.
//
// Ipopt solves general constrained problems; a least-squares problem is given
// to it as the minimisation of f(x) = 0.5 * ||r(x)||^2 under the problem's
// bounds, with no other constraints, the gradient J^T r and no Hessian
// (hessian_approximation = limited-memory). Every call Ipopt makes goes
// through a CountingEvaluator, so n_fun and n_jac count what Ipopt asked for.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <IpIpoptApplication.hpp>
#include <IpSolveStatistics.hpp>
#include <IpTNLP.hpp>
#include <IpoptConfig.h>

#include "piazzibench/counting_evaluator.hpp"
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

// The problem as an Ipopt TNLP, unconstrained apart from its bounds.
class LeastSquaresTnlp final : public Ipopt::TNLP {
 public:
  LeastSquaresTnlp(const LeastSquaresProblem& problem,
                   std::span<const double> x0)
      : m_evaluator(problem), m_x0(x0.begin(), x0.end()) {}

  [[nodiscard]] const CountingEvaluator& evaluator() const {
    return m_evaluator;
  }
  // The point and cost Ipopt returned, once it has finished.
  [[nodiscard]] const std::vector<double>& x() const { return m_x; }
  [[nodiscard]] double final_cost() const { return m_final_cost; }

  bool get_nlp_info(Index& n, Index& m, Index& nnz_jac_g, Index& nnz_h_lag,
                    IndexStyleEnum& index_style) override {
    n = problem().n_parameters();
    m = 0;
    nnz_jac_g = 0;
    nnz_h_lag = 0;
    index_style = C_STYLE;
    return true;
  }

  bool get_bounds_info(Index n, Number* x_l, Number* x_u, Index /*m*/,
                       Number* /*g_l*/, Number* /*g_u*/) override {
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
    if (!init_x || init_z || init_lambda ||
        static_cast<std::size_t>(n) != m_x0.size()) {
      return false;
    }
    std::ranges::copy(m_x0, x);
    return true;
  }

  bool eval_f(Index n, const Number* x, bool /*new_x*/,
              Number& obj_value) override {
    const auto cost = m_evaluator.cost(as_span(x, n));
    if (!cost) {
      return false;
    }
    obj_value = *cost;
    return true;
  }

  bool eval_grad_f(Index n, const Number* x, bool /*new_x*/,
                   Number* grad_f) override {
    return m_evaluator.gradient(
        as_span(x, n),
        std::span<double>(grad_f, static_cast<std::size_t>(n)));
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
    const auto point = as_span(x, n);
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

  CountingEvaluator m_evaluator;
  std::vector<double> m_x0;
  std::vector<double> m_x;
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
