// scipy.optimize.rosen, the n-dimensional Rosenbrock function, as a
// least-squares problem: "scipy.rosen" of torch-piazzi's
// src/piazzi/benchmark/_scipy.py (commit 5d4c03f), which is also problem 1
// of Moré, Garbow and Hillstrom ("mgh.pb1", an alias with n = 2). Only this
// problem of the family is ported so far.

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "piazzibench/autodiff_detail.hpp"
#include "piazzibench/benchmark.hpp"
#include "piazzibench/benchmark_detail.hpp"

namespace piazzibench::detail {

namespace {

// 10 (x[i+1] - x[i]^2) for i < n - 1, then 1 - x[i] for i < n - 1, in this
// order, as in torch-piazzi: |r|^2 is SciPy's rosen(x).
struct RosenResiduals {
  template <typename T>
  void operator()(std::span<const T> x, std::span<T> r) const {
    const std::size_t pairs = x.size() - 1;
    for (std::size_t i = 0; i < pairs; ++i) {
      r[i] = 10.0 * (x[i + 1] - (x[i] * x[i]));
      r[pairs + i] = 1.0 - x[i];
    }
  }
};

BenchmarkProblem build_rosen(const ProblemParameters& given) {
  const ProblemParameters parameters =
      with_defaults("scipy.rosen", {{"n", 2}}, given);
  const int n = parameters.at("n");
  if (n < 2) {
    throw std::invalid_argument(
        "the Rosenbrock function needs n >= 2 parameters, not " +
        std::to_string(n));
  }
  // The pair repeated over n entries.
  const auto start = [n](double first, double second) {
    std::vector<double> x(static_cast<std::size_t>(n));
    for (std::size_t j = 0; j < x.size(); ++j) {
      x[j] = j % 2 == 0 ? first : second;
    }
    return x;
  };
  return {
      .problem = std::make_shared<AutoDiffProblem<RosenResiduals>>(
          "scipy.rosen", 2 * (n - 1), start(-1.2, 1.0)),
      .title = "Rosenbrock, n=" + std::to_string(n),
      // The three starts of Moré, Garbow and Hillstrom (and Ceres): x0, 10 x0
      // and 100 x0 from the classic x0; then the start of SciPy's tests, and
      // the origin.
      .starts = {start(-1.2, 1.0), start(-12.0, 10.0), start(-120.0, 100.0),
                 start(-2.0, 1.0), start(0.0, 0.0),
      },
      .x_star = std::vector<double>(static_cast<std::size_t>(n), 1.0),
      .optimal_cost = 0.0,
      .parameters = parameters,
      .reference =
          "Rosenbrock (1960); scipy.optimize.rosen. For n = 2 this is "
          "problem 1 of Moré, Garbow and Hillstrom, from (-1.2, 1). For n >= "
          "4 there is also a local minimum near (-1, 1, ..., 1).",
  };
}

}  // namespace

std::vector<RegisteredProblem> scipy_problems() {
  return {{.name = "scipy.rosen", .build = build_rosen}};
}

}  // namespace piazzibench::detail
