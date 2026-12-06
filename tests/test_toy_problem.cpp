#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "piazzibench/solver.hpp"
#include "piazzibench/toy_problem.hpp"

namespace {

// A cost of a report, NaN if it has none, so that a check on it fails.
double or_nan(const std::optional<double>& cost) {
  return cost.value_or(std::numeric_limits<double>::quiet_NaN());
}

}  // namespace

TEST_CASE("hello world is r(x) = 10 - x") {
  const auto problem = piazzibench::make_hello_world(-3.0);
  CHECK(problem->name() == "toy.hello");
  CHECK(problem->n_residuals() == 1);
  CHECK(problem->n_parameters() == 1);
  CHECK(problem->x0()[0] == -3.0);
  CHECK_FALSE(problem->has_bounds());
  CHECK(problem->lower()[0] == -std::numeric_limits<double>::infinity());
  CHECK(problem->upper()[0] == std::numeric_limits<double>::infinity());

  const std::vector<double> x{4.0};
  std::vector<double> r(1);
  std::vector<double> jac(1);
  REQUIRE(problem->evaluate(x, r));
  CHECK(r[0] == 6.0);
  r[0] = 0.0;
  REQUIRE(problem->evaluate(x, r, jac));
  CHECK(r[0] == 6.0);
  CHECK(jac[0] == -1.0);
}

TEST_CASE("evaluate checks the sizes") {
  const auto problem = piazzibench::make_hello_world();
  std::vector<double> x(2);
  std::vector<double> r(1);
  std::vector<double> jac(2);
  CHECK_THROWS_AS((void)problem->evaluate(x, r), std::invalid_argument);
  x.resize(1);
  CHECK_THROWS_AS((void)problem->evaluate(x, r, jac), std::invalid_argument);
}

TEST_CASE("every solver converges to x = 10 on hello world") {
  // Ceres stops on its parameter tolerance (relative step below 1e-8) and
  // Ipopt on its scaled optimality error (tol = 1e-8), so x is accurate to
  // about 1e-8 to 1e-7, not to machine precision.
  for (const auto& solver : piazzibench::available_solvers()) {
    for (const double x0 : {0.5, -3.0, 10.0, 1e3}) {
      CAPTURE(solver);
      CAPTURE(x0);
      const auto problem = piazzibench::make_hello_world(x0);
      const auto report = piazzibench::solve(*problem, solver);
      CHECK(report.problem == "toy.hello");
      CHECK(report.solver == solver);
      CHECK(report.x0 == std::vector<double>{x0});
      CHECK(report.converged);
      REQUIRE(report.x.size() == 1);
      CHECK(report.x[0] == doctest::Approx(10.0).epsilon(1e-7));
      REQUIRE(report.initial_cost);
      REQUIRE(report.final_cost);
      CHECK(or_nan(report.initial_cost) ==
            doctest::Approx(0.5 * (10 - x0) * (10 - x0)));
      CHECK(or_nan(report.final_cost) <= 1e-12);
      CHECK(or_nan(report.final_cost) <= or_nan(report.initial_cost));
      CHECK(report.n_jac >= 1);
      CHECK_FALSE(report.message.empty());
    }
  }
}

TEST_CASE("hello world under a bound is r(x) = 10 - x with x <= 5") {
  const auto problem = piazzibench::make_hello_world_bounded(-3.0);
  CHECK(problem->name() == "toy.hello:bounded");
  CHECK(problem->has_bounds());
  CHECK(problem->lower()[0] == -std::numeric_limits<double>::infinity());
  CHECK(problem->upper()[0] == 5.0);
}

TEST_CASE("every solver stops on the bound x = 5") {
  // The unconstrained minimiser x = 10 is infeasible, so a solver that
  // dropped the bound would end there with a cost of 0 instead of 12.5.
  // Ipopt relaxes the bound by about 1e-8 while it iterates; the adapter
  // has it project its answer back, so x never exceeds the bound.
  for (const auto& solver : piazzibench::available_solvers()) {
    if (!piazzibench::supports_bounds(solver)) {
      continue;  // refused, as test_solver.cpp checks
    }
    for (const double x0 : {0.5, -3.0, 4.0}) {
      CAPTURE(solver);
      CAPTURE(x0);
      const auto problem = piazzibench::make_hello_world_bounded(x0);
      const auto report = piazzibench::solve(*problem, solver);
      CHECK(report.problem == "toy.hello:bounded");
      CHECK(report.converged);
      REQUIRE(report.x.size() == 1);
      CHECK(report.x[0] <= 5.0);
      CHECK(report.x[0] == doctest::Approx(5.0).epsilon(1e-6));
      REQUIRE(report.final_cost);
      CHECK(or_nan(report.final_cost) == doctest::Approx(12.5).epsilon(1e-6));
    }
  }
}

TEST_CASE("report round-trips through JSON") {
  const auto problem = piazzibench::make_hello_world();
  const auto report = piazzibench::solve(*problem, "ceres.lm");
  const nlohmann::json json = report;
  CHECK(json.at("converged").get<bool>());
  const auto back = json.get<piazzibench::SolveReport>();
  CHECK(back.x == report.x);
  CHECK(back.n_fun == report.n_fun);
  CHECK(back.message == report.message);
}

TEST_CASE("a report without costs round-trips through JSON") {
  piazzibench::SolveReport report;
  report.solver = "ipopt.lbfgs";
  const nlohmann::json json = report;
  CHECK(json.at("initial_cost").is_null());
  CHECK(json.at("final_cost").is_null());
  const auto back = json.get<piazzibench::SolveReport>();
  CHECK_FALSE(back.initial_cost);
  CHECK_FALSE(back.final_cost);
}

TEST_CASE("Ceres rejecting its options reports no iteration, cost or point") {
  // Ceres refuses a negative max_num_iterations before evaluating anything,
  // and its summary then holds no iteration and costs of -1.
  const auto problem = piazzibench::make_hello_world();
  const auto report =
      piazzibench::solve(*problem, "ceres.lm", {.max_iterations = -1});
  CHECK_FALSE(report.converged);
  CHECK(report.iterations == 0);
  CHECK_FALSE(report.initial_cost);
  CHECK_FALSE(report.final_cost);
  CHECK(report.x.empty());
  CHECK_FALSE(report.message.empty());
}

TEST_CASE("max_iterations caps the iteration count of Ceres") {
  // A residual that is linear in x is solved in one LM step from any start,
  // so a cap of one iteration is enough; zero is not allowed by Ceres.
  const auto problem = piazzibench::make_hello_world();
  const auto report =
      piazzibench::solve(*problem, "ceres.lm", {.max_iterations = 1});
  CHECK(report.iterations <= 1);
}
