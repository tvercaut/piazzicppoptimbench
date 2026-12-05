#include "piazzibench/toy_problem.hpp"

#include <limits>
#include <memory>
#include <span>
#include <vector>

#include "piazzibench/autodiff_detail.hpp"

namespace piazzibench {

namespace {

// r(x) = 10 - x
struct HelloWorldResidual {
  template <typename T>
  void operator()(std::span<const T> x, std::span<T> residual) const {
    residual[0] = 10.0 - x[0];
  }
};

using HelloWorld = detail::AutoDiffProblem<HelloWorldResidual>;

}  // namespace

std::unique_ptr<LeastSquaresProblem> make_hello_world(double x0) {
  return std::make_unique<HelloWorld>("toy.hello", 1, std::vector<double>{x0});
}

std::unique_ptr<LeastSquaresProblem> make_hello_world_bounded(double x0) {
  return std::make_unique<HelloWorld>(
      "toy.hello:bounded", 1, std::vector<double>{x0}, HelloWorldResidual{},
      std::vector<double>{-std::numeric_limits<double>::infinity()},
      std::vector<double>{5.0});
}

}  // namespace piazzibench
