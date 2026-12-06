// Benchmark runs, their scoring and the report of `piazzibench run`.

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "piazzibench/benchmark.hpp"
#include "piazzibench/runner.hpp"
#include "piazzibench/solver.hpp"

namespace {

using piazzibench::get_problem;
using piazzibench::run_benchmark;

}  // namespace

TEST_CASE("patterns match names with '*'") {
  const std::vector<std::string> names{
      "mgh.pb1", "mgh.pb12", "mgh.pb3:bounded", "scipy.rosen", "ceres.lm",
  };
  using piazzibench::match;
  CHECK(match(names, {"mgh.*"}) ==
        std::vector<std::string>{"mgh.pb1", "mgh.pb12", "mgh.pb3:bounded"});
  CHECK(match(names, {"mgh.pb1"}) == std::vector<std::string>{"mgh.pb1"});
  CHECK(match(names, {"*:bounded"}) ==
        std::vector<std::string>{"mgh.pb3:bounded"});
  CHECK(match(names, {"*.pb1*"}) ==
        std::vector<std::string>{"mgh.pb1", "mgh.pb12"});
  CHECK(match(names, {"scipy.*", "ceres.lm"}) ==
        std::vector<std::string>{"scipy.rosen", "ceres.lm"});
  CHECK(match(names, {"*"}).size() == names.size());
  CHECK(match(names, {"mgh"}).empty());
}

TEST_CASE("the MGH settings are those of Ceres' MGH example") {
  const auto lm = piazzibench::mgh_settings("ceres.lm");
  CHECK(lm.max_iterations == 1000);
  CHECK(lm.function_tolerance == 1e-18);
  CHECK(lm.parameter_tolerance == 1e-18);
  CHECK(lm.gradient_tolerance == 1e-18);
  CHECK(piazzibench::mgh_settings("ceres.lbfgs").max_iterations == 5000);
  const auto ipopt = piazzibench::mgh_settings("ipopt.lbfgs");
  CHECK(ipopt.max_iterations == 1000);
  CHECK_FALSE(ipopt.function_tolerance);
  CHECK_FALSE(ipopt.gradient_tolerance);
}

TEST_CASE("a run is scored against the known optimum") {
  const auto pb = get_problem("mgh.pb4");
  const auto run = run_benchmark("mgh.pb4", pb, 1, "ceres.lm",
                                 piazzibench::mgh_settings("ceres.lm"));
  CHECK(run.problem == "mgh.pb4");
  CHECK(run.solver == "ceres.lm");
  CHECK(run.start == 1);
  CHECK(run.report.x0 == pb.starts[1]);
  CHECK(run.status == "converged");
  CHECK(run.message == run.report.message);
  REQUIRE(run.digits);
  CHECK(run.digits.value_or(0.0) >= piazzibench::solved_digits);
  CHECK(run.solved);

  const nlohmann::json row = run;
  CHECK(row.at("problem") == "mgh.pb4");
  CHECK(row.at("canonical_name") == "mgh.pb4");
  CHECK(row.at("start") == 1);
  CHECK(row.at("settings").at("max_iterations") == 1000);
  CHECK(row.at("objective") == run.report.final_cost.value_or(-1.0));
  CHECK(row.at("iter") == run.report.iterations);
  CHECK(row.at("n_jac") == run.report.n_jac);
  CHECK(row.at("solved") == true);
}

TEST_CASE("a run out of iterations is max_iter, and not solved") {
  const auto pb = get_problem("mgh.pb1");  // scipy.rosen, under its alias
  const auto run =
      run_benchmark("mgh.pb1", pb, 0, "ceres.lm", {.max_iterations = 2});
  CHECK(run.problem == "mgh.pb1");
  CHECK(run.report.problem == "scipy.rosen");
  CHECK(run.status == "max_iter");
  CHECK_FALSE(run.report.converged);
  CHECK_FALSE(run.solved);
}

TEST_CASE("a solver that takes no bounds is unsupported on a bounded one") {
  const auto pb = get_problem("mgh.pb3:bounded");
  const auto run = run_benchmark("mgh.pb3:bounded", pb, 0, "ceres.lbfgs", {});
  CHECK(run.status == "unsupported");
  CHECK(run.message == "solver does not support bounds");
  CHECK(run.report.n_fun + run.report.n_jac == 0);
  CHECK_FALSE(run.report.final_cost);
  CHECK_FALSE(run.digits);
  CHECK_FALSE(run.solved);
}

TEST_CASE("a run that throws is an exception, with its message") {
  auto pb = get_problem("mgh.pb3:bounded");  // 0 <= x1 <= 1
  pb.starts[0][0] = 2.0;
  const auto run = run_benchmark("mgh.pb3:bounded", pb, 0, "ceres.lm", {});
  CHECK(run.status == "exception");
  CHECK(run.message == "mgh.pb3:bounded: x0[0] is outside the bounds");
  CHECK_FALSE(run.solved);
  // a solver this build lacks is an exception too, also on a bounded problem
  for (const char* name : {"mgh.pb3", "mgh.pb3:bounded"}) {
    CAPTURE(name);
    const auto unknown =
        run_benchmark(name, get_problem(name), 0, "nope.nope", {});
    CHECK(unknown.status == "exception");
    CHECK(unknown.message == "Unknown solver: nope.nope");
  }
  CHECK_THROWS_AS((void)run_benchmark("mgh.pb3", get_problem("mgh.pb3"), 3,
                                      "ceres.lm", {}),
                  std::out_of_range);
}

TEST_CASE("a run without a known optimum has no digits") {
  const auto pb = get_problem("mgh.pb6", {{"m", 4}});  // known for m = 10
  const auto run = run_benchmark("mgh.pb6", pb, 0, "ceres.lm", {});
  CHECK(run.report.final_cost);
  CHECK_FALSE(run.digits);
  CHECK_FALSE(run.solved);
}

TEST_CASE("run_benchmarks runs a selection into a report") {
  const piazzibench::BenchmarkSelection selection{
      .problems = {"mgh.pb1", "scipy.rosen", "mgh.pb3:bounded"},
      .solvers = {"ceres.lm", "ceres.lbfgs"},
      .mgh_settings = true,
  };
  int checkpoints = 0;
  const auto report = piazzibench::run_benchmarks(
      selection, {{"command", "test"}},
      [&checkpoints](const nlohmann::json& partial) {
        ++checkpoints;
        CHECK(partial.at("problems").size() ==
              static_cast<std::size_t>(checkpoints));
      });
  CHECK(report.at("schema_version") == piazzibench::report_schema_version);
  const auto& run = report.at("run");
  CHECK(run.at("command") == "test");
  CHECK(run.at("mgh_settings") == true);
  CHECK(run.at("software").contains("ceres"));
  // scipy.rosen is mgh.pb1: it runs once, under the name asked for first
  const auto& problems = report.at("problems");
  REQUIRE(problems.size() == 2);
  CHECK(checkpoints == 2);
  CHECK(problems[0].at("name") == "mgh.pb1");
  CHECK(problems[0].at("canonical_name") == "scipy.rosen");
  CHECK(problems[0].at("nvar") == 2);
  CHECK(problems[1].at("name") == "mgh.pb3:bounded");
  CHECK(problems[1].at("has_bounds") == true);
  // three starts and two solvers each, L-BFGS unsupported on the bounded one
  const auto& runs = report.at("runs");
  REQUIRE(runs.size() == 12);
  CHECK(runs[0].at("start") == 0);
  CHECK(runs[0].at("solver") == "ceres.lm");
  CHECK(runs[1].at("solver") == "ceres.lbfgs");
  CHECK(runs[5].at("start") == 2);
  int unsupported = 0;
  for (const auto& row : runs) {
    if (row.at("problem") == "mgh.pb3:bounded" &&
        row.at("solver") == "ceres.lbfgs") {
      CHECK(row.at("status") == "unsupported");
      ++unsupported;
    } else {
      CHECK(row.at("solved") == true);
    }
  }
  CHECK(unsupported == 3);
  CHECK(report.at("failures").empty());
}

TEST_CASE("run_benchmarks: starts, budget and patterns") {
  // a start that one problem has (scipy.rosen has five) and another not
  const piazzibench::BenchmarkSelection selection{
      .problems = {"scipy.rosen", "mgh.pb2"},
      .solvers = {"ceres.lm"},
      .starts = {4},
      .max_iterations = 3,
  };
  const auto report = piazzibench::run_benchmarks(selection);
  REQUIRE(report.at("runs").size() == 1);
  CHECK(report.at("runs")[0].at("start") == 4);
  CHECK(report.at("runs")[0].at("settings").at("max_iterations") == 3);
  REQUIRE(report.at("failures").size() == 1);
  CHECK(report.at("failures")[0].at("message") ==
        "mgh.pb2 has no start at index 4");

  CHECK_THROWS_WITH_AS((void)piazzibench::run_benchmarks({.problems = {"x.*"}}),
                       "no problem matches 'x.*'", std::invalid_argument);
  CHECK_THROWS_WITH_AS(
      (void)piazzibench::run_benchmarks(
          {.problems = {"mgh.pb2"}, .solvers = {"nope.*"}}),
      "no solver matches 'nope.*'", std::invalid_argument);
  CHECK_THROWS_AS((void)piazzibench::run_benchmarks(
                      {.problems = {"mgh.pb2"}, .max_iterations = 0}),
                  std::invalid_argument);
}
