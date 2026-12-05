#pragma once

// Problems defined from a residual functor templated on the scalar type, with
// the Jacobian from forward-mode automatic differentiation with Ceres' Jet.
// Library sources only: this header needs Ceres' include directories, which
// the library does not pass on to its users.

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ceres/jet.h>

#include "piazzibench/problem.hpp"

namespace piazzibench::detail {

// A LeastSquaresProblem with n_residuals = M and n_parameters = N known at
// compile time, whose residuals are computed by a functor with
//
//   template <typename T>
//   bool operator()(const T* x, T* residuals) const;
//
// called with T = double for the residuals and T = ceres::Jet<double, N> for
// the residuals and the Jacobian, so that any back end gets exact
// derivatives from a single definition of the problem.
template <typename Functor, int M, int N>
class AutoDiffProblem final : public LeastSquaresProblem {
  static_assert(M > 0 && N > 0);

 public:
  AutoDiffProblem(std::string name, std::vector<double> x0,
                  Functor functor = {}, std::vector<double> lower = {},
                  std::vector<double> upper = {})
      : LeastSquaresProblem(std::move(name), M, std::move(x0),
                            std::move(lower), std::move(upper)),
        m_functor(std::move(functor)) {}

 private:
  [[nodiscard]] bool do_evaluate(std::span<const double> x,
                                 std::span<double> residuals,
                                 std::span<double> jacobian) const override {
    if (jacobian.empty()) {
      return m_functor(x.data(), residuals.data());
    }
    using Jet = ceres::Jet<double, N>;
    std::array<Jet, N> x_jet;
    for (std::size_t j = 0; j < N; ++j) {
      x_jet[j] = Jet(x[j], static_cast<int>(j));
    }
    std::array<Jet, M> r_jet;
    if (!m_functor(x_jet.data(), r_jet.data())) {
      return false;
    }
    for (std::size_t i = 0; i < M; ++i) {
      residuals[i] = r_jet[i].a;
      for (std::size_t j = 0; j < N; ++j) {
        jacobian[(i * N) + j] = r_jet[i].v[static_cast<Eigen::Index>(j)];
      }
    }
    return true;
  }

  Functor m_functor;
};

}  // namespace piazzibench::detail
