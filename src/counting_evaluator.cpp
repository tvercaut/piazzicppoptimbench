#include "piazzibench/counting_evaluator.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>

#include "piazzibench/blocks_detail.hpp"

namespace piazzibench {

CountingEvaluator::CountingEvaluator(const LeastSquaresProblem& problem)
    : m_problem(&problem),
      m_x(static_cast<std::size_t>(problem.n_parameters())),
      m_r(static_cast<std::size_t>(problem.n_residuals())),
      m_jac(problem.blocks() == nullptr ? m_x.size() * m_r.size() : 0),
      m_grad(problem.blocks() == nullptr ? 0 : m_x.size()) {}

bool CountingEvaluator::is_cached_at(std::span<const double> x,
                                     Cached at_least) const {
  if (m_cached == Cached::nothing ||
      (at_least == Cached::jacobian && m_cached != Cached::jacobian)) {
    return false;
  }
  return std::ranges::equal(x, m_x);
}

bool CountingEvaluator::evaluate_residuals(std::span<const double> x) {
  if (is_cached_at(x, Cached::residuals)) {
    return true;
  }
  if (x.size() != m_x.size()) {
    throw std::invalid_argument("CountingEvaluator: wrong size of x");
  }
  ++m_n_fun;
  std::ranges::copy(x, m_x.begin());
  const bool ok = m_problem->evaluate(m_x, m_r);
  m_cached = ok ? Cached::residuals : Cached::nothing;
  return ok;
}

bool CountingEvaluator::evaluate_jacobian(std::span<const double> x) {
  if (is_cached_at(x, Cached::jacobian)) {
    return true;
  }
  if (x.size() != m_x.size()) {
    throw std::invalid_argument("CountingEvaluator: wrong size of x");
  }
  ++m_n_jac;
  std::ranges::copy(x, m_x.begin());
  const ResidualBlocks* blocks = m_problem->blocks();
  const bool ok = blocks == nullptr
                      ? m_problem->evaluate(m_x, m_r, m_jac)
                      : detail::evaluate_blocks_gradient(*blocks, m_x, m_r,
                                                         m_grad);
  m_cached = ok ? Cached::jacobian : Cached::nothing;
  return ok;
}

std::optional<double> CountingEvaluator::cost(std::span<const double> x) {
  if (!evaluate_residuals(x)) {
    return std::nullopt;
  }
  double sum = 0.0;
  for (const double r : m_r) {
    sum += r * r;
  }
  return 0.5 * sum;
}

bool CountingEvaluator::gradient(std::span<const double> x,
                                 std::span<double> gradient) {
  if (gradient.size() != m_x.size()) {
    throw std::invalid_argument("CountingEvaluator: wrong size of gradient");
  }
  if (!evaluate_jacobian(x)) {
    return false;
  }
  if (m_problem->blocks() != nullptr) {
    std::ranges::copy(m_grad, gradient.begin());
    return true;
  }
  const std::size_t n = m_x.size();
  std::ranges::fill(gradient, 0.0);
  for (std::size_t i = 0; i < m_r.size(); ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      gradient[j] += m_jac[(i * n) + j] * m_r[i];
    }
  }
  return true;
}

}  // namespace piazzibench
