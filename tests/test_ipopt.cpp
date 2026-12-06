// Ipopt-specific checks, built only when PIAZZIBENCH_WITH_IPOPT finds Ipopt.
// Convergence on the toy problems is checked for every solver in
// test_toy_problem.cpp.

#include <filesystem>
#include <fstream>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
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

TEST_CASE("ipopt.lbfgs stops when Ipopt rejects an option") {
  // Without the check, Ipopt would keep its default max_iter (3000) and
  // solve the problem as if the option had been accepted.
  const auto problem = piazzibench::make_hello_world(1e3);
  const auto report =
      piazzibench::solve(*problem, "ipopt.lbfgs", {.max_iterations = -1});
  CHECK_FALSE(report.converged);
  CHECK(report.message ==
        "Ipopt rejected the solver options (max_iterations = -1).");
  CHECK(report.x.empty());
  CHECK_FALSE(report.final_cost);
  CHECK(report.n_fun + report.n_jac == 0);
}

TEST_CASE("ipopt.lbfgs ignores an ipopt.opt file in the working directory") {
  // Ipopt reads ipopt.opt from the working directory unless told not to; a
  // file asking for a single iteration would stop this run short.
  const auto dir = std::filesystem::temp_directory_path() /
                   "piazzibench_test_ipopt_opt";
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "ipopt.opt") << "max_iter 1\n";
  const auto cwd = std::filesystem::current_path();
  std::filesystem::current_path(dir);
  const auto problem = piazzibench::make_hello_world(1e3);
  const auto report = piazzibench::solve(*problem, "ipopt.lbfgs");
  std::filesystem::current_path(cwd);
  std::filesystem::remove_all(dir);
  CHECK(report.converged);
  CHECK(report.iterations > 1);
}
