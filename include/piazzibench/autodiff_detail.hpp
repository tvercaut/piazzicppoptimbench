#pragma once

// Problems defined from a residual functor templated on the scalar type, with
// the Jacobian from forward-mode automatic differentiation with Ceres' Jet.
// Library sources only: this header needs Ceres' include directories, which
// the library does not pass on to its users.

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <ceres/jet.h>

#include "piazzibench/problem.hpp"

namespace piazzibench::detail {

// A LeastSquaresProblem whose residuals are computed by a functor with
//
//   template <typename T>
//   bool operator()(std::span<const T> x, std::span<T> residuals) const;
//
// (or returning void when the residuals can always be evaluated), called with
// T = double for the residuals and T = ceres::Jet<double, Stride> for the
// residuals and the Jacobian, so that any back end gets exact derivatives
// from a single definition of the problem. The sizes are those of the spans,
// so one functor serves every size of a problem whose size is a parameter; a
// C++20 template lambda, []<typename T>(std::span<const T> x, std::span<T>
// r) { ... }, is enough for most.
//
// The Jacobian takes ceil(n / Stride) evaluations of the functor with Jets,
// each seeded with Stride of the parameters, as Ceres'
// DynamicAutoDiffCostFunction does. It is counted as one evaluation of the
// Jacobian (n_jac), which is what it is to the solver.
template <typename Functor, int Stride = 8>
class AutoDiffProblem final : public LeastSquaresProblem {
  static_assert(Stride > 0);

 public:
  AutoDiffProblem(std::string name, int n_residuals, std::vector<double> x0,
                  Functor functor = {}, std::vector<double> lower = {},
                  std::vector<double> upper = {})
      : LeastSquaresProblem(std::move(name), n_residuals, std::move(x0),
                            std::move(lower), std::move(upper)),
        m_functor(std::move(functor)) {}

 private:
  template <typename T>
  [[nodiscard]] bool call(std::span<const T> x, std::span<T> residuals) const {
    if constexpr (std::is_void_v<decltype(m_functor(x, residuals))>) {
      m_functor(x, residuals);
      return true;
    } else {
      return m_functor(x, residuals);
    }
  }

  [[nodiscard]] bool do_evaluate(std::span<const double> x,
                                 std::span<double> residuals,
                                 std::span<double> jacobian) const override {
    if (jacobian.empty()) {
      return call(x, residuals);
    }
    using Jet = ceres::Jet<double, Stride>;
    const std::size_t n = x.size();
    const std::size_t m = residuals.size();
    std::vector<Jet> x_jet(n);
    std::vector<Jet> r_jet(m);
    constexpr auto stride = static_cast<std::size_t>(Stride);
    for (std::size_t first = 0; first < n; first += stride) {
      const std::size_t count = std::min(stride, n - first);
      for (std::size_t j = 0; j < n; ++j) {
        x_jet[j] = Jet(x[j]);
      }
      for (std::size_t k = 0; k < count; ++k) {
        x_jet[first + k].v[static_cast<Eigen::Index>(k)] = 1.0;
      }
      if (!call(std::span<const Jet>(x_jet), std::span<Jet>(r_jet))) {
        return false;
      }
      for (std::size_t i = 0; i < m; ++i) {
        residuals[i] = r_jet[i].a;
        for (std::size_t k = 0; k < count; ++k) {
          jacobian[(i * n) + first + k] =
              r_jet[i].v[static_cast<Eigen::Index>(k)];
        }
      }
    }
    return true;
  }

  Functor m_functor;
};

}  // namespace piazzibench::detail
