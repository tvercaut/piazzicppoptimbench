#include <vector>

#include <doctest/doctest.h>

#include "piazzibench/toy_problem.hpp"

TEST_CASE("hello world converges to x = 10") {
  // Ceres stops on its parameter tolerance (relative step below 1e-8), so
  // x is accurate to about 1e-8, not to machine precision.
  for (const double x0 : {0.5, -3.0, 10.0, 1e3}) {
    CAPTURE(x0);
    const auto report = piazzibench::solve_hello_world({.x0 = x0});
    CHECK(report.converged);
    CHECK(report.x.at(0) == doctest::Approx(10.0).epsilon(1e-7));
    CHECK(report.final_cost <= 1e-12);
    CHECK(report.final_cost <= report.initial_cost);
    CHECK(report.n_jac >= 1);
  }
}

TEST_CASE("hello world reports the problem and solver names") {
  const auto report = piazzibench::solve_hello_world();
  CHECK(report.problem == "toy.hello");
  CHECK(report.solver == "ceres.lm");
  CHECK(report.x0 == std::vector<double>{0.5});
}

TEST_CASE("report round-trips through JSON") {
  const auto report = piazzibench::solve_hello_world();
  const nlohmann::json json = report;
  CHECK(json.at("converged").get<bool>());
  const auto back = json.get<piazzibench::SolveReport>();
  CHECK(back.x == report.x);
  CHECK(back.n_fun == report.n_fun);
  CHECK(back.message == report.message);
}

TEST_CASE("max_iterations caps the iteration count") {
  // A residual that is linear in x is solved in one LM step from any start,
  // so a cap of one iteration is enough; zero is not allowed by Ceres.
  const auto report =
      piazzibench::solve_hello_world({.x0 = 0.5, .max_iterations = 1});
  CHECK(report.iterations <= 1);
}
