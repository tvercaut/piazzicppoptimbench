#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

TEST_CASE("every solver starts from the x0 it is given") {
  // The problem's own x0 is 0.5: a solver that ignored the start given would
  // report it, and an initial cost of 45.125 instead of 84.5.
  const auto problem = piazzibench::make_hello_world(0.5);
  const std::vector<double> x0{-3.0};
  for (const auto& solver : piazzibench::available_solvers()) {
    CAPTURE(solver);
    const auto report = piazzibench::solve(*problem, solver, {}, x0);
    CHECK(report.x0 == x0);
    CHECK(report.initial_cost.value_or(-1.0) == doctest::Approx(84.5));
    CHECK(report.converged);
    REQUIRE(report.x.size() == 1);
    CHECK(report.x[0] == doctest::Approx(10.0).epsilon(1e-7));
    // and an empty start is the problem's own
    CHECK(piazzibench::solve(*problem, solver).x0 == std::vector{0.5});
  }
}

TEST_CASE("a start of the wrong size is an error") {
  const auto problem = piazzibench::make_hello_world();
  const std::vector<double> x0{1.0, 2.0};
  CHECK_THROWS_WITH_AS((void)piazzibench::solve(*problem, "ceres.lm", {}, x0),
                       "toy.hello: a start of 2 values for 1 parameters",
                       std::invalid_argument);
}

TEST_CASE("a start outside the bounds is an error, for every solver") {
  // Ceres would refuse it and Ipopt move it inside: the same call would run
  // different problems.
  const auto problem = piazzibench::make_hello_world_bounded();  // x <= 5
  for (const double x0 : {6.0, std::numeric_limits<double>::quiet_NaN()}) {
    CAPTURE(x0);
    const std::vector<double> start{x0};
    for (const auto& solver : piazzibench::available_solvers()) {
      CAPTURE(solver);
      CHECK_THROWS_WITH_AS(
          (void)piazzibench::solve(*problem, solver, {}, start),
          "toy.hello:bounded: x0[0] is outside the bounds",
          std::invalid_argument);
    }
  }
  CHECK(piazzibench::solve(*problem, "ceres.lm", {}, std::vector{5.0})
            .converged);
}
