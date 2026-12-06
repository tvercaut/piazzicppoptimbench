#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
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
      if (!piazzibench::supports_bounds(solver)) {
        continue;  // refused for its bounds (below)
      }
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

TEST_CASE("Ceres' line searches take no bounds, and say so") {
  // Ceres refuses bounds with its line-search minimiser: a problem with
  // bounds is refused before Ceres sees it, never run without them.
  const auto bounded = piazzibench::make_hello_world_bounded();
  for (const std::string solver : {"ceres.lbfgs", "ceres.bfgs", "ceres.ncg"}) {
    CAPTURE(solver);
    CHECK_FALSE(piazzibench::supports_bounds(solver));
    CHECK_THROWS_WITH_AS(
        (void)piazzibench::solve(*bounded, solver),
        doctest::Contains("does not take bounds, which toy.hello:bounded has"),
        std::invalid_argument);
  }
  for (const std::string solver :
       {"ceres.lm", "ceres.dogleg", "ceres.dogleg-subspace"}) {
    CAPTURE(solver);
    CHECK(piazzibench::supports_bounds(solver));
  }
  CHECK_THROWS_AS((void)piazzibench::supports_bounds("nope.nope"),
                  std::invalid_argument);
}

TEST_CASE("the tolerances reach Ceres, and Ipopt refuses them") {
  // From x0 = 0.5 on hello world, LM stops on its parameter tolerance
  // (relative step below 1e-8 by default); with a tolerance of 0 it can
  // only stop otherwise.
  const auto problem = piazzibench::make_hello_world(0.5);
  const auto by_default = piazzibench::solve(*problem, "ceres.lm");
  CHECK(by_default.message.starts_with("Parameter tolerance reached"));
  const piazzibench::SolverOptions zero{
      .function_tolerance = 0.0,
      .parameter_tolerance = 0.0,
      .gradient_tolerance = 0.0,
  };
  const auto strict = piazzibench::solve(*problem, "ceres.lm", zero);
  CHECK_FALSE(strict.message.starts_with("Parameter tolerance reached"));
  if (is_available("ipopt.lbfgs")) {
    const auto ipopt = piazzibench::solve(*problem, "ipopt.lbfgs",
                                          {.gradient_tolerance = 1e-12});
    CHECK_FALSE(ipopt.converged);
    CHECK(ipopt.n_fun + ipopt.n_jac == 0);
    CHECK(ipopt.message.starts_with("ipopt.lbfgs takes no"));
  }
}

TEST_CASE("a line search that starts at the minimum reports its point") {
  // Ceres' line search converges before recording iteration 0 there: the
  // run still has a point and costs, which must not be dropped.
  const auto problem = piazzibench::make_hello_world(10.0);
  for (const std::string solver : {"ceres.lbfgs", "ceres.bfgs", "ceres.ncg"}) {
    CAPTURE(solver);
    const auto report = piazzibench::solve(*problem, solver);
    CHECK(report.converged);
    CHECK(report.x == std::vector{10.0});
    CHECK(report.initial_cost == 0.0);
    CHECK(report.final_cost == 0.0);
    CHECK(report.iterations == 0);
  }
}
