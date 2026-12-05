#include "piazzibench/toy_problem.hpp"

#include <memory>
#include <vector>

#include "piazzibench/autodiff_detail.hpp"

namespace piazzibench {

namespace {

// r(x) = 10 - x
struct HelloWorldResidual {
  template <typename T>
  bool operator()(const T* x, T* residual) const {
    residual[0] = T(10.0) - x[0];
    return true;
  }
};

}  // namespace

std::unique_ptr<LeastSquaresProblem> make_hello_world(double x0) {
  return std::make_unique<detail::AutoDiffProblem<HelloWorldResidual, 1, 1>>(
      "toy.hello", std::vector<double>{x0});
}

}  // namespace piazzibench
