#pragma once

// What each family of benchmark problems gives the registry of
// `get_problem` (src/benchmark.cpp): one builder per canonical name.

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "piazzibench/benchmark.hpp"

namespace piazzibench::detail {

// Builds a problem from the parameters that the caller gave (not yet checked
// against those of the problem).
using ProblemBuilder =
    std::function<BenchmarkProblem(const ProblemParameters&)>;

struct RegisteredProblem {
  std::string name;
  ProblemBuilder build;
};

// "scipy.rosen", the n-dimensional Rosenbrock function (src/scipy.cpp).
[[nodiscard]] std::vector<RegisteredProblem> scipy_problems();

// "mgh.pb2" to "mgh.pb35", and the bounded variants "mgh.pb3:bounded", ...
// (src/mgh.cpp). Problem 1 is the alias "mgh.pb1" of "scipy.rosen".
[[nodiscard]] std::vector<RegisteredProblem> mgh_problems();

// "bal.ladybug_49", ...: bundle adjustment in the large (src/bal.cpp). The
// data files are read when a problem is built, not when it is listed.
[[nodiscard]] std::vector<RegisteredProblem> bal_problems();

// `given` completed with `defaults`. Throws std::invalid_argument, naming
// the problem, when `given` has a parameter that `defaults` has not.
[[nodiscard]] ProblemParameters with_defaults(
    std::string_view name, const ProblemParameters& defaults,
    const ProblemParameters& given);

}  // namespace piazzibench::detail
