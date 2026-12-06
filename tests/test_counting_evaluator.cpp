#include <stdexcept>
#include <vector>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "piazzibench/counting_evaluator.hpp"
#include "piazzibench/toy_problem.hpp"

using piazzibench::CountingEvaluator;

TEST_CASE("CountingEvaluator counts residuals and Jacobians by kind") {
  const auto problem = piazzibench::make_hello_world();
  CountingEvaluator evaluator(*problem);
  const std::vector<double> x{4.0};
  const std::vector<double> y{7.0};
  std::vector<double> g(1);

  // The cost (residuals) then the gradient (Jacobian) at the same point:
  // one of each, as the residuals had to be computed first.
  REQUIRE(evaluator.cost(x) == doctest::Approx(18.0));
  CHECK(evaluator.n_fun() == 1);
  CHECK(evaluator.n_jac() == 0);
  REQUIRE(evaluator.gradient(x, g));
  CHECK(g[0] == doctest::Approx(-6.0));
  CHECK(evaluator.n_fun() == 1);
  CHECK(evaluator.n_jac() == 1);

  // Both again at the same point: cached, nothing counted.
  REQUIRE(evaluator.cost(x));
  REQUIRE(evaluator.gradient(x, g));
  CHECK(evaluator.n_fun() == 1);
  CHECK(evaluator.n_jac() == 1);

  // The gradient first at a new point covers the cost there too.
  REQUIRE(evaluator.gradient(y, g));
  CHECK(g[0] == doctest::Approx(-3.0));
  REQUIRE(evaluator.cost(y) == doctest::Approx(4.5));
  CHECK(evaluator.n_fun() == 1);
  CHECK(evaluator.n_jac() == 2);

  // Going back to an earlier point is a new evaluation: one point is cached.
  REQUIRE(evaluator.cost(x));
  CHECK(evaluator.n_fun() == 2);
  CHECK(evaluator.n_jac() == 2);
  CHECK(evaluator.residuals()[0] == 6.0);
}

TEST_CASE("CountingEvaluator checks the sizes") {
  const auto problem = piazzibench::make_hello_world();
  CountingEvaluator evaluator(*problem);
  const std::vector<double> x(2);
  std::vector<double> g(2);
  CHECK_THROWS_AS((void)evaluator.cost(x), std::invalid_argument);
  CHECK_THROWS_AS((void)evaluator.gradient(std::vector<double>{1.0}, g),
                  std::invalid_argument);
  CHECK(evaluator.n_fun() == 0);
  CHECK(evaluator.n_jac() == 0);
}
