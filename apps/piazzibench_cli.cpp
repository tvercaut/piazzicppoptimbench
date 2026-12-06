// Command-line entry point of piazzicppoptimbench.
//
// `piazzibench hello` runs a toy problem with any of the solvers compiled
// in; `piazzibench list` lists the problems and the solvers; `piazzibench
// run` runs problems with solvers (MGH, and BAL once its files are
// downloaded) and writes a JSON report in the format of torch-piazzi's
// (`python -m piazzi.benchmark run`).

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <CLI/CLI.hpp>
#include <spdlog/fmt/chrono.h>
#include <spdlog/fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "piazzibench/benchmark.hpp"
#include "piazzibench/runner.hpp"
#include "piazzibench/solver.hpp"
#include "piazzibench/toy_problem.hpp"
#include "piazzibench/version.hpp"

namespace {

// Writes `json` to `path`, replacing what was there. False if the file
// cannot be written.
bool write_json(const std::string& path, const nlohmann::json& json) {
  std::ofstream out(path);
  out << json.dump(2) << '\n';
  return static_cast<bool>(out);
}

// What `run` records about itself, to repeat or compare a run.
nlohmann::json run_metadata(int argc, char** argv,
                            const std::string& runner) {
  std::string command = "piazzibench";
  for (const char* arg :
       std::span(argv, static_cast<std::size_t>(argc)).subspan(1)) {
    command += ' ';
    command += arg;
  }
  const auto now = std::chrono::floor<std::chrono::seconds>(
      std::chrono::system_clock::now());
  return {
      {"runner", runner},
      {"command", command},
      {"date", fmt::format("{:%Y-%m-%dT%H:%M:%SZ}", now)},
      {"system", {{"cores", std::thread::hardware_concurrency()}}},
  };
}

}  // namespace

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

  auto* list = app.add_subcommand(
      "list", "List the problems (with their aliases) or the solvers");
  std::string what = "problems";
  std::string family;
  list->add_option("what", what, "problems or solvers")
      ->capture_default_str()
      ->check(CLI::IsMember({"problems", "solvers"}));
  list->add_option("--family", family,
                   "Only the problems of this family (mgh, scipy, bal)");

  auto* run = app.add_subcommand(
      "run", "Run problems with solvers and write a JSON report");
  piazzibench::BenchmarkSelection selection;
  std::optional<int> max_iterations;
  std::string report_path;
  std::string runner = "local";
  run->add_option("-p,--problem", selection.problems,
                  "Problem name, alias or pattern such as 'mgh.*' "
                  "(repeatable)")
      ->required();
  run->add_option("-s,--solver", selection.solvers,
                  "Solver name or pattern such as 'ceres.*' (repeatable; all "
                  "by default)");
  run->add_option("--start", selection.starts,
                  "Start index (repeatable; 0, 1 and 2 by default)");
  run->add_option("--max-iter", max_iterations,
                  "Iteration budget of every run")
      ->check(CLI::PositiveNumber);
  auto* mgh = run->add_flag("--mgh-settings", selection.mgh_settings,
                            "Ceres' MGH settings: tolerances at 1e-18 and "
                            "1000 iterations (5000 for line searches)");
  run->add_flag("--bal-settings", selection.bal_settings,
                "torch-piazzi's BAL settings: 100 iterations")
      ->excludes(mgh);
  bool keep_x = false;
  bool no_x = false;
  auto* keep = run->add_flag(
      "--keep-x", keep_x,
      "Keep the start and final parameters (x0, x) of BAL rows, which the "
      "report leaves out by default: they make a full BAL report hundreds "
      "of megabytes");
  run->add_flag("--no-x", no_x,
                "Leave x0 and x out of every row (MGH rows keep them by "
                "default)")
      ->excludes(keep);
  run->add_option("-o,--out", report_path, "The JSON report")->required();
  run->add_option("--runner", runner,
                  "A label for the machine and build, such as "
                  "'macos-arm64', which names the report on the "
                  "benchmark pages")
      ->capture_default_str();

  CLI11_PARSE(app, argc, argv);

  if (*list) {
    if (what == "solvers") {
      for (const auto& name : piazzibench::available_solvers()) {
        std::cout << name << '\t'
                  << (piazzibench::supports_bounds(name) ? "bounds"
                                                         : "no bounds")
                  << '\n';
      }
    } else {
      for (const auto& listing : piazzibench::list_problems(family)) {
        std::cout << listing.name;
        if (!listing.aliases.empty()) {
          std::cout << '\t'
                    << fmt::format("{}", fmt::join(listing.aliases, ", "));
        }
        std::cout << '\n';
      }
    }
    return EXIT_SUCCESS;
  }

  if (*run) {
    selection.max_iterations = max_iterations;
    if (keep_x || no_x) {
      selection.keep_x = keep_x;
    }
    nlohmann::json report;
    try {
      report = piazzibench::run_benchmarks(
          selection, run_metadata(argc, argv, runner),
          [&report_path](const nlohmann::json& partial) {
            if (!write_json(report_path, partial)) {
              throw std::runtime_error("cannot write " + report_path);
            }
          });
    } catch (const std::exception& error) {
      spdlog::error("{}", error.what());
      return EXIT_FAILURE;
    }
    if (!write_json(report_path, report)) {
      spdlog::error("Cannot write {}", report_path);
      return EXIT_FAILURE;
    }
    std::size_t solved = 0;
    for (const auto& row : report["runs"]) {
      solved += row["solved"].get<bool>() ? 1 : 0;
    }
    // Flushed before the failures are logged: spdlog writes to the console
    // directly on Windows, past std::cout's buffer, and would come first.
    std::cout << "solved " << solved << " of " << report["runs"].size()
              << " runs; report in " << report_path << '\n' << std::flush;
    for (const auto& failure : report["failures"]) {
      spdlog::error("{}", failure["message"].get<std::string>());
    }
    return report["failures"].empty() ? EXIT_SUCCESS : EXIT_FAILURE;
  }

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
