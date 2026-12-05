// Ipopt-specific checks, built only when PIAZZIBENCH_WITH_IPOPT finds Ipopt.
// Convergence on the toy problems is checked for every solver in
// test_toy_problem.cpp.

#include <doctest/doctest.h>

#include "piazzibench/solver.hpp"
#include "piazzibench/toy_problem.hpp"

TEST_CASE("ipopt.lbfgs reports why it stopped") {
  const auto problem = piazzibench::make_hello_world(1e3);
  const auto report = piazzibench::solve(*problem, "ipopt.lbfgs");
  CHECK(report.converged);
  CHECK(report.message == "Optimal solution found.");
  CHECK(report.iterations >= 1);
  // Ipopt evaluates the cost at every trial point and the gradient at
  // every accepted one, through the counting evaluator.
  CHECK(report.n_fun + report.n_jac >= report.iterations);
  CHECK(report.wall_time_s >= 0.0);
}

TEST_CASE("ipopt.lbfgs is not converged when out of iterations") {
  const auto problem = piazzibench::make_hello_world(1e3);
  const auto report =
      piazzibench::solve(*problem, "ipopt.lbfgs", {.max_iterations = 0});
  CHECK_FALSE(report.converged);
  CHECK(report.message == "Maximum number of iterations exceeded.");
  CHECK(report.iterations == 0);
  // Ipopt still returns its current point, the starting point here.
  REQUIRE(report.x.size() == 1);
  CHECK(report.x[0] == doctest::Approx(1e3));
}
