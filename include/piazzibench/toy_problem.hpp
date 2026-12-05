#pragma once

#include <memory>

#include "piazzibench/problem.hpp"

namespace piazzibench {

// toy.hello: minimise 0.5 * (10 - x)^2, as in Ceres' own helloworld.cc. The
// minimiser is x = 10 with a cost of 0.
[[nodiscard]] std::unique_ptr<LeastSquaresProblem> make_hello_world(
    double x0 = 0.5);

// toy.hello:bounded: the same residual under the bound x <= 5, which moves
// the minimiser onto the bound: x = 5 with a cost of 12.5. It checks that
// each back end passes bounds on. x0 should be feasible (x0 <= 5).
[[nodiscard]] std::unique_ptr<LeastSquaresProblem> make_hello_world_bounded(
    double x0 = 0.5);

}  // namespace piazzibench
