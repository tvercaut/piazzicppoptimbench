#pragma once

#include <span>
#include <string>
#include <vector>

namespace piazzibench {

// A nonlinear least-squares problem: minimise 0.5 * ||r(x)||^2 over x in R^n,
// optionally subject to bounds lower <= x <= upper, with r: R^n -> R^m.
//
// This is the solver-independent form that every back end consumes: Ceres,
// Ipopt and the others only see `evaluate`, so a problem is defined once and
// run with any of them. Problems are defined in the library (see
// `autodiff_detail.hpp` for the usual way, from a residual functor templated
// on the scalar type), and looked up by their canonical name, as in
// torch-piazzi.
class LeastSquaresProblem {
 public:
  virtual ~LeastSquaresProblem() = default;

  [[nodiscard]] const std::string& name() const { return m_name; }
  [[nodiscard]] int n_residuals() const { return m_n_residuals; }
  [[nodiscard]] int n_parameters() const {
    return static_cast<int>(m_x0.size());
  }
  [[nodiscard]] std::span<const double> x0() const { return m_x0; }
  // Bounds on x, one per parameter, with -inf and +inf where there is none.
  [[nodiscard]] std::span<const double> lower() const { return m_lower; }
  [[nodiscard]] std::span<const double> upper() const { return m_upper; }
  [[nodiscard]] bool has_bounds() const;

  // Residuals at x (n_parameters values) into `residuals` (n_residuals
  // values) and, unless `jacobian` is empty, the Jacobian dr/dx into
  // `jacobian`, row-major (n_residuals x n_parameters, as in Ceres).
  // Returns false when r cannot be evaluated at x. Throws
  // std::invalid_argument when a size does not match.
  //
  // Calls are not counted here: back ends go through a CountingEvaluator.
  [[nodiscard]] bool evaluate(std::span<const double> x,
                              std::span<double> residuals,
                              std::span<double> jacobian = {}) const;

 protected:
  // Empty bounds mean unbounded; otherwise one value per parameter.
  LeastSquaresProblem(std::string name, int n_residuals,
                      std::vector<double> x0, std::vector<double> lower = {},
                      std::vector<double> upper = {});

  LeastSquaresProblem(const LeastSquaresProblem&) = default;
  LeastSquaresProblem(LeastSquaresProblem&&) = default;
  LeastSquaresProblem& operator=(const LeastSquaresProblem&) = default;
  LeastSquaresProblem& operator=(LeastSquaresProblem&&) = default;

 private:
  // Called by `evaluate` once the sizes are checked; `jacobian` is either
  // empty or of size n_residuals * n_parameters.
  [[nodiscard]] virtual bool do_evaluate(std::span<const double> x,
                                         std::span<double> residuals,
                                         std::span<double> jacobian) const = 0;

  std::string m_name;
  int m_n_residuals;
  std::vector<double> m_x0;
  std::vector<double> m_lower;
  std::vector<double> m_upper;
};

}  // namespace piazzibench
