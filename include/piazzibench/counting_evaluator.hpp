#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "piazzibench/problem.hpp"

namespace piazzibench {

// Evaluates a LeastSquaresProblem on behalf of a solver and counts what it
// computes, by kind, as torch-piazzi does: `n_fun` for residuals only and
// `n_jac` for residuals and Jacobian.
//
// The last point is cached, so a solver that asks for the cost and then for
// the gradient at the same x (as Ipopt does, through separate callbacks) is
// charged for one evaluation, not two: the residuals, then the Jacobian if
// it is needed (one n_fun and one n_jac, since the residuals were computed
// first), or the Jacobian alone if it was asked for first (one n_jac). A
// failed evaluation is counted too, since the solver paid for it.
//
// A problem with residual blocks has no dense Jacobian here (it would not fit
// in memory for a bundle adjustment): `evaluate_jacobian` then computes the
// residuals and the gradient J^T r block by block, `gradient` returns it
// (with respect to the ambient coordinates) and `jacobian()` is empty.
class CountingEvaluator {
 public:
  explicit CountingEvaluator(const LeastSquaresProblem& problem);

  [[nodiscard]] const LeastSquaresProblem& problem() const {
    return *m_problem;
  }

  // Residuals at x (counted as n_fun unless cached); false if they cannot be
  // evaluated there. On success, `residuals()` holds them.
  [[nodiscard]] bool evaluate_residuals(std::span<const double> x);
  // Residuals and Jacobian at x (counted as n_jac unless cached). On
  // success, `residuals()` and `jacobian()` (row-major) hold them; see above
  // for a problem with residual blocks.
  [[nodiscard]] bool evaluate_jacobian(std::span<const double> x);

  [[nodiscard]] std::span<const double> residuals() const { return m_r; }
  [[nodiscard]] std::span<const double> jacobian() const { return m_jac; }

  // 0.5 * ||r(x)||^2, or nothing if r cannot be evaluated at x.
  [[nodiscard]] std::optional<double> cost(std::span<const double> x);
  // Gradient J(x)^T r(x) of the cost into `gradient` (n_parameters values).
  [[nodiscard]] bool gradient(std::span<const double> x,
                              std::span<double> gradient);

  [[nodiscard]] int n_fun() const { return m_n_fun; }
  [[nodiscard]] int n_jac() const { return m_n_jac; }

 private:
  enum class Cached : std::uint8_t { nothing, residuals, jacobian };

  [[nodiscard]] bool is_cached_at(std::span<const double> x,
                                  Cached at_least) const;

  const LeastSquaresProblem* m_problem;
  std::vector<double> m_x;
  std::vector<double> m_r;
  std::vector<double> m_jac;
  std::vector<double> m_grad;  // J^T r, for a problem with residual blocks
  Cached m_cached = Cached::nothing;
  int m_n_fun = 0;
  int m_n_jac = 0;
};

}  // namespace piazzibench
