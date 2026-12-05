#include "piazzibench/problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace piazzibench {

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

std::vector<double> bounds_or(std::vector<double> bounds, std::size_t n,
                              double unbounded, const char* which) {
  if (bounds.empty()) {
    return std::vector<double>(n, unbounded);
  }
  if (bounds.size() != n) {
    throw std::invalid_argument(std::string(which) +
                                " bounds: one per parameter expected");
  }
  return bounds;
}

}  // namespace

LeastSquaresProblem::LeastSquaresProblem(std::string name, int n_residuals,
                                         std::vector<double> x0,
                                         std::vector<double> lower,
                                         std::vector<double> upper)
    : m_name(std::move(name)),
      m_n_residuals(n_residuals),
      m_x0(std::move(x0)),
      m_lower(bounds_or(std::move(lower), m_x0.size(), -inf, "lower")),
      m_upper(bounds_or(std::move(upper), m_x0.size(), inf, "upper")) {
  if (m_n_residuals <= 0 || m_x0.empty()) {
    throw std::invalid_argument(m_name + ": no residuals or no parameters");
  }
}

bool LeastSquaresProblem::has_bounds() const {
  return std::ranges::any_of(m_lower, [](double l) { return l > -inf; }) ||
         std::ranges::any_of(m_upper, [](double u) { return u < inf; });
}

bool LeastSquaresProblem::evaluate(std::span<const double> x,
                                   std::span<double> residuals,
                                   std::span<double> jacobian) const {
  const auto n = static_cast<std::size_t>(n_parameters());
  const auto m = static_cast<std::size_t>(m_n_residuals);
  if (x.size() != n || residuals.size() != m ||
      (!jacobian.empty() && jacobian.size() != m * n)) {
    throw std::invalid_argument(m_name + ": wrong size in evaluate");
  }
  return do_evaluate(x, residuals, jacobian);
}

}  // namespace piazzibench
