#include <algorithm>
#include <stdexcept>
#include <string>

#include <doctest/doctest.h>

#include "piazzibench/config.hpp"
#include "piazzibench/solver.hpp"
#include "piazzibench/toy_problem.hpp"

namespace {

bool is_available(const std::string& name) {
  return std::ranges::contains(piazzibench::available_solvers(), name);
}

}  // namespace

TEST_CASE("the solver list matches the back ends compiled in") {
  CHECK(is_available("ceres.lm"));
  CHECK(is_available("ipopt.lbfgs") ==
        static_cast<bool>(PIAZZIBENCH_HAS_IPOPT));
}

TEST_CASE("an unknown solver is an error") {
  const auto problem = piazzibench::make_hello_world();
  CHECK_THROWS_WITH_AS((void)piazzibench::solve(*problem, "nope.nope"),
                       "Unknown solver: nope.nope", std::invalid_argument);
}

#if !PIAZZIBENCH_HAS_IPOPT
TEST_CASE("a solver this build lacks says how to get it") {
  const auto problem = piazzibench::make_hello_world();
  CHECK_THROWS_WITH_AS(
      (void)piazzibench::solve(*problem, "ipopt.lbfgs"),
      doctest::Contains("built without it (PIAZZIBENCH_WITH_IPOPT)"),
      std::invalid_argument);
}
#endif
