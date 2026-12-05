// Command-line entry point of piazzicppoptimbench.
//
// For now it only runs a toy problem (`piazzibench hello`) with any of the
// solvers compiled in. The MGH and BAL benchmarks ported from torch-piazzi
// will be added as further subcommands that write the same JSON run records.

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

#include <CLI/CLI.hpp>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "piazzibench/solver.hpp"
#include "piazzibench/toy_problem.hpp"
#include "piazzibench/version.hpp"

int main(int argc, char** argv) {
  CLI::App app{"piazzibench: C++ optimiser benchmarks (MGH, BAL) with Ceres"};
  app.set_version_flag("--version", std::string(piazzibench::version));
  app.require_subcommand(1);

  auto* hello = app.add_subcommand(
      "hello", "Minimise 0.5 * (10 - x)^2 (toy problem toy.hello)");
  double x0 = 0.5;
  std::string solver = "ceres.lm";
  piazzibench::SolverOptions options;
  std::string out_path;
  hello->add_option("--x0", x0, "Starting point")->capture_default_str();
  hello->add_option("-s,--solver", solver, "Solver")
      ->capture_default_str()
      ->check(CLI::IsMember(piazzibench::available_solvers()));
  hello->add_option("--max-iter", options.max_iterations,
                    "Maximum number of iterations")
      ->capture_default_str()
      ->check(CLI::PositiveNumber);
  hello->add_option("-o,--out", out_path,
                    "Write the JSON report to this file instead of stdout");
  hello->add_flag("-v,--verbose", options.verbose,
                  "Print the solver's per-iteration progress");

  CLI11_PARSE(app, argc, argv);

  if (*hello) {
    const auto problem = piazzibench::make_hello_world(x0);
    const auto report = piazzibench::solve(*problem, solver, options);
    const double final_cost =
        report.final_cost.value_or(std::numeric_limits<double>::quiet_NaN());
    spdlog::info("{}: x = [{}] -> [{}] ({} iterations, cost {:.3e}): {}",
                 report.solver, fmt::join(report.x0, ", "),
                 fmt::join(report.x, ", "), report.iterations, final_cost,
                 report.message);

    const nlohmann::json json = report;
    if (out_path.empty()) {
      std::cout << json.dump(2) << '\n';
    } else {
      std::ofstream out(out_path);
      if (!out) {
        spdlog::error("Cannot open {} for writing", out_path);
        return EXIT_FAILURE;
      }
      out << json.dump(2) << '\n';
    }
    return report.converged ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
