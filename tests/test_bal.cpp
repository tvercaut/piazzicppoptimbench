// Bundle adjustment in the large: reading BAL files, the problem and its
// SE(3) manifold against values from torch-piazzi (tests/bal_reference.hpp),
// and its runs with Ceres. The tests on BAL's own problems need their files
// (cmake -P scripts/download_bal.cmake), and say so when they are missing.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "bal_reference.hpp"  // NOLINT(build/include_subdir): generated
#include "piazzibench/bal_detail.hpp"
#include "piazzibench/benchmark.hpp"
#include "piazzibench/counting_evaluator.hpp"
#include "piazzibench/manifold_detail.hpp"
#include "piazzibench/runner.hpp"
#include "piazzibench/solver.hpp"

namespace {

namespace ref = bal_reference_values;
using piazzibench::detail::make_bal_problem;
using piazzibench::detail::read_bal;

// A file in a folder of its own under the temporary directory, removed with
// it. The folder's name is unique to the object, since CTest runs each test
// case in its own process, several at a time with -j: a shared name would
// let one test remove the file another is reading.
class TemporaryFile {
 public:
  TemporaryFile(std::string_view name, std::span<const char> content)
      : m_dir(std::filesystem::temp_directory_path() /
              ("piazzibench_test_bal_" + std::string(name) + "_" +
               std::to_string(std::random_device()()))) {
    std::filesystem::create_directories(m_dir);
    std::ofstream out(path(), std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
  }
  TemporaryFile(const TemporaryFile&) = delete;
  TemporaryFile(TemporaryFile&&) = delete;
  TemporaryFile& operator=(const TemporaryFile&) = delete;
  TemporaryFile& operator=(TemporaryFile&&) = delete;
  ~TemporaryFile() {
    std::error_code error;
    std::filesystem::remove_all(m_dir, error);
  }

  [[nodiscard]] std::filesystem::path path() const { return m_dir / "file"; }
  [[nodiscard]] const std::filesystem::path& dir() const { return m_dir; }

 private:
  std::filesystem::path m_dir;
};

template <std::size_t N>
std::span<const char> as_chars(const std::array<unsigned char, N>& bytes) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
  return {reinterpret_cast<const char*>(bytes.data()), N};
}

std::span<const char> as_chars(std::string_view text) {
  return {text.data(), text.size()};
}

// Sets an environment variable for the life of the object, and then gives
// it back the value it had (or unsets it), so that later tests in the same
// process see the caller's environment.
class ScopedEnvironment {
 public:
  ScopedEnvironment(const char* name, const std::string& value)
      : m_name(name), m_previous(get(name)) {
    set(value.c_str());
  }
  ScopedEnvironment(const ScopedEnvironment&) = delete;
  ScopedEnvironment(ScopedEnvironment&&) = delete;
  ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;
  ScopedEnvironment& operator=(ScopedEnvironment&&) = delete;
  ~ScopedEnvironment() { set(m_previous ? m_previous->c_str() : ""); }

  // The value of a variable, if it is set (and not empty).
  static std::optional<std::string> get(const char* name) {
#ifdef _WIN32
    char* value = nullptr;
    std::size_t size = 0;
    if (_dupenv_s(&value, &size, name) != 0 || value == nullptr) {
      return std::nullopt;
    }
    std::string copy(value);
    std::free(value);  // NOLINT(cppcoreguidelines-no-malloc): _dupenv_s's
    return copy.empty() ? std::nullopt : std::optional(copy);
#else
    const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
    if (value == nullptr || *value == '\0') {
      return std::nullopt;
    }
    return std::string(value);
#endif
  }

 private:
  void set(const char* value) const {
#ifdef _WIN32
    _putenv_s(m_name, value);
#else
    if (*value == '\0') {
      unsetenv(m_name);  // NOLINT(concurrency-mt-unsafe)
    } else {
      setenv(m_name, value, 1);  // NOLINT(concurrency-mt-unsafe)
    }
#endif
  }

  const char* m_name;
  std::optional<std::string> m_previous;
};

std::shared_ptr<const piazzibench::LeastSquaresProblem> tiny_problem() {
  const TemporaryFile file("tiny", as_chars(ref::tiny_bal_text));
  return make_bal_problem("bal.tiny", read_bal(file.path()));
}

// The largest |R^T R - I| over the poses of a BAL vector, and whether their
// last rows are exactly (0, 0, 0, 1).
double orthogonality_error(std::span<const double> x, int n_cameras,
                           bool& last_rows) {
  double error = 0.0;
  last_rows = true;
  for (int c = 0; c < n_cameras; ++c) {
    const auto pose = x.subspan(19 * static_cast<std::size_t>(c), 16);
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        double dot = 0.0;
        for (std::size_t k = 0; k < 3; ++k) {
          dot += pose[(4 * k) + i] * pose[(4 * k) + j];
        }
        error = std::max(error, std::abs(dot - (i == j ? 1.0 : 0.0)));
      }
    }
    last_rows = last_rows && pose[12] == 0.0 && pose[13] == 0.0 &&
                pose[14] == 0.0 && pose[15] == 1.0;
  }
  return error;
}

}  // namespace

TEST_CASE("SE(3) on the left is torch-piazzi's") {
  std::array<double, 16> y{};
  piazzibench::detail::se3_left_plus(ref::se3_x.data(), ref::se3_delta.data(),
                                     y.data());
  for (std::size_t k = 0; k < y.size(); ++k) {
    CHECK(y[k] == doctest::Approx(ref::se3_plus[k]).epsilon(1e-14));
  }
  std::array<double, 6> delta{};
  piazzibench::detail::se3_left_minus(ref::se3_other.data(),
                                      ref::se3_x.data(), delta.data());
  for (std::size_t k = 0; k < delta.size(); ++k) {
    CHECK(delta[k] == doctest::Approx(ref::se3_minus[k]).epsilon(1e-12));
  }
  // minus inverts plus
  std::array<double, 6> back{};
  piazzibench::detail::se3_left_minus(y.data(), ref::se3_x.data(),
                                      back.data());
  for (std::size_t k = 0; k < back.size(); ++k) {
    CHECK(back[k] == doctest::Approx(ref::se3_delta[k]).epsilon(1e-12));
  }
  // plus(x, 0) is x exactly, as in torch-piazzi
  const std::array<double, 6> zero{};
  piazzibench::detail::se3_left_plus(ref::se3_x.data(), zero.data(),
                                     y.data());
  CHECK(std::ranges::equal(y, ref::se3_x));
}

TEST_CASE("a BAL file is read as text or compressed with bzip2") {
  const TemporaryFile text("text", as_chars(ref::tiny_bal_text));
  const TemporaryFile one("bz2", as_chars(ref::tiny_bal_bz2));
  const TemporaryFile two("bz2_two", as_chars(ref::tiny_bal_bz2_two_streams));
  const auto data = read_bal(text.path());
  CHECK(data.n_cameras == 2);
  CHECK(data.n_points == 3);
  CHECK(data.n_observations() == 5);
  CHECK(data.camera_indices == std::vector<int>{0, 0, 0, 1, 1});
  CHECK(data.point_indices == std::vector<int>{0, 1, 2, 0, 2});
  CHECK(data.observations[2] == 40.5);
  CHECK(data.cameras[6] == 500.0);
  CHECK(data.points.back() == -9.0);
  for (const auto* file : {&one, &two}) {
    const auto compressed = read_bal(file->path());
    CHECK(compressed.cameras == data.cameras);
    CHECK(compressed.points == data.points);
    CHECK(compressed.observations == data.observations);
    CHECK(compressed.camera_indices == data.camera_indices);
    CHECK(compressed.point_indices == data.point_indices);
  }
}

TEST_CASE("an invalid BAL file is refused") {
  const auto refused = [](std::string_view name, std::span<const char> bytes) {
    const TemporaryFile file(name, bytes);
    CHECK_THROWS_AS((void)read_bal(file.path()), std::runtime_error);
  };
  // cut short, inside the bzip2 stream
  refused("cut", as_chars(ref::tiny_bal_bz2).first(100));
  const std::string text(ref::tiny_bal_text);
  refused("short", as_chars(std::string_view(text).substr(0, 200)));
  const std::string longer = text + "1.0\n";
  refused("long", as_chars(longer));
  std::string bad_camera = text;
  bad_camera.replace(bad_camera.find("\n1 2 "), 4, "\n7 2");  // camera 7 of 2
  refused("index", as_chars(bad_camera));
  refused("empty", as_chars(std::string_view("0 3 5\n")));
  // values that strtod reads but a BAL file cannot have
  std::string not_finite = text;
  not_finite.replace(not_finite.find("-2.500000e+01"), 13, "nan");
  refused("nan", as_chars(not_finite));
  std::string infinite = text;
  infinite.replace(infinite.find("5.0000000000000000e+02"), 22, "inf");
  refused("inf", as_chars(infinite));
  // an index beyond int, whose conversion would be undefined
  std::string huge_index = text;
  huge_index.replace(0, 1, "1e20");
  refused("huge_index", as_chars(huge_index));
  // headers that announce more than the file holds, or sizes beyond int,
  // refused before anything is allocated from them
  refused("too_many", as_chars(std::string_view("1 1 999999999\n0 0 1 2\n")));
  refused("beyond_int",
          as_chars(std::string_view("1 800000000 1\n0 0 1 2\n")));
  CHECK_THROWS_AS((void)read_bal("does/not/exist.bz2"), std::runtime_error);
}

TEST_CASE("the BAL problem is torch-piazzi's") {
  const auto problem = tiny_problem();
  CHECK(problem->n_parameters() == (2 * 19) + (3 * 3));
  CHECK(problem->n_residuals() == 10);
  CHECK(problem->tangent_size() == (2 * 9) + (3 * 3));
  CHECK(problem->has_manifold());
  CHECK_FALSE(problem->has_bounds());
  const auto* blocks = problem->blocks();
  REQUIRE(blocks != nullptr);
  CHECK(blocks->n_blocks() == 5);
  CHECK(blocks->parameter_blocks().size() == 7);  // 2 x (pose, intrinsics)
  // observation 4 sees camera 1 (blocks 2 and 3) and point 2 (block 6)
  CHECK(std::ranges::equal(blocks->block_parameters(4),
                           std::array{2, 3, 6}));
  CHECK(blocks->parameter_blocks()[6].eliminate);

  const auto x0 = problem->x0();
  REQUIRE(x0.size() == ref::tiny_x0.size());
  for (std::size_t j = 0; j < x0.size(); ++j) {
    CHECK(x0[j] == doctest::Approx(ref::tiny_x0[j]).epsilon(1e-15));
  }
  const std::size_t m = ref::tiny_residuals.size();
  const std::size_t n = x0.size();
  std::vector<double> r(m);
  std::vector<double> jacobian(m * n);
  REQUIRE(problem->evaluate(x0, r, jacobian));
  for (std::size_t i = 0; i < m; ++i) {
    CHECK(r[i] == doctest::Approx(ref::tiny_residuals[i]).epsilon(1e-12));
  }
  // J^T r, with respect to the ambient vector, as torch-piazzi's autograd
  for (std::size_t j = 0; j < n; ++j) {
    double gradient = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      gradient += jacobian[(i * n) + j] * r[i];
    }
    CHECK(gradient ==
          doctest::Approx(ref::tiny_gradient[j]).epsilon(1e-10).scale(1e-6));
  }
}

TEST_CASE("Ceres solves a bundle adjustment on SE(3)") {
  const auto problem = tiny_problem();
  for (const std::string solver : {"ceres.lm", "ceres.dogleg", "ceres.lbfgs"}) {
    CAPTURE(solver);
    const auto report = piazzibench::solve(*problem, solver);
    INFO(report.iterations, " iterations: ", report.message);
    REQUIRE(report.final_cost.has_value());
    REQUIRE(report.initial_cost.has_value());
    const double initial = report.initial_cost.value_or(0.0);
    const double final_cost = report.final_cost.value_or(initial);
    // The tiny problem is degenerate: 10 residuals for 27 degrees of
    // freedom, and point 1 seen by one camera only, so the Gauss-Newton
    // system is singular. LM's damping solves it everywhere (to about
    // 1e-12); where dogleg's Gauss-Newton step and L-BFGS's 50 iterations
    // end depends on the platform's rounding (dogleg: 6e-22 on macOS, 6e3 on
    // Ubuntu with ASan; L-BFGS: 2.5 and 6e3), so they only have to make
    // progress, on the manifold.
    if (solver == "ceres.lm") {
      CHECK(final_cost < 1e-6 * initial);
    } else {
      CHECK(final_cost < 0.5 * initial);
    }
    CHECK(report.n_jac > 0);
    // Ceres steps on the manifold: the poses stay rigid transforms.
    bool last_rows = false;
    CHECK(orthogonality_error(report.x, 2, last_rows) < 1e-12);
    CHECK(last_rows);
  }
}

TEST_CASE("solvers without residual blocks refuse a bundle adjustment") {
  const auto problem = tiny_problem();
  CHECK(piazzibench::supports_blocks("ceres.lm"));
  CHECK(piazzibench::supports_blocks("ceres.ncg"));
  CHECK_FALSE(piazzibench::supports_blocks("ceres.bfgs"));
  CHECK_THROWS_AS((void)piazzibench::solve(*problem, "ceres.bfgs"),
                  std::invalid_argument);
  // the benchmark runner reports it, rather than running or throwing
  const std::vector<double> x0(problem->x0().begin(), problem->x0().end());
  const piazzibench::BenchmarkProblem benchmark{
      .problem = problem, .starts = {x0},
  };
  const auto run =
      piazzibench::run_benchmark("bal.tiny", benchmark, 0, "ceres.bfgs", {});
  CHECK(run.status == "unsupported");
}

namespace {

// A problem with residual blocks and bounds, which no solver takes together.
class BoundedBlocks final : public piazzibench::LeastSquaresProblem {
 public:
  explicit BoundedBlocks(const piazzibench::LeastSquaresProblem& problem)
      : LeastSquaresProblem(
            "bounded", problem.n_residuals(),
            std::vector<double>(problem.x0().begin(), problem.x0().end()),
            std::vector<double>(problem.x0().size(), -1e9),
            std::vector<double>(problem.x0().size(), 1e9)),
        m_problem(&problem) {}

  [[nodiscard]] const piazzibench::ResidualBlocks* blocks() const override {
    return m_problem->blocks();
  }

 private:
  [[nodiscard]] bool do_evaluate(std::span<const double> x,
                                 std::span<double> residuals,
                                 std::span<double> jacobian) const override {
    return m_problem->evaluate(x, residuals, jacobian);
  }

  const piazzibench::LeastSquaresProblem* m_problem;
};

}  // namespace

TEST_CASE("Ipopt takes no bounds on a problem with residual blocks") {
  if (!std::ranges::contains(piazzibench::available_solvers(),
                             "ipopt.lbfgs")) {
    return;
  }
  const auto tiny = tiny_problem();  // outlives the problem that views it
  const BoundedBlocks problem(*tiny);
  const auto report = piazzibench::solve(problem, "ipopt.lbfgs");
  CHECK_FALSE(report.converged);
  CHECK(report.message.find("no bounds") != std::string::npos);
  CHECK_FALSE(report.final_cost.has_value());
}

TEST_CASE("Ipopt solves a bundle adjustment in a chart around the start") {
  if (!std::ranges::contains(piazzibench::available_solvers(),
                             "ipopt.lbfgs")) {
    return;
  }
  const auto problem = tiny_problem();
  CHECK(piazzibench::supports_blocks("ipopt.lbfgs"));
  const auto report = piazzibench::solve(*problem, "ipopt.lbfgs");
  INFO(report.iterations, " iterations: ", report.message);
  REQUIRE(report.final_cost.has_value());
  REQUIRE(report.initial_cost.has_value());
  const double initial = report.initial_cost.value_or(0.0);
  CHECK(report.final_cost.value_or(initial) < 0.5 * initial);
  CHECK(report.n_jac > 0);
  // The reported point is the problem's own parameters, not Ipopt's
  // tangent coordinates: its cost is the reported cost, and the poses stay
  // rigid transforms.
  REQUIRE(report.x.size() == problem->x0().size());
  std::vector<double> r(static_cast<std::size_t>(problem->n_residuals()));
  REQUIRE(problem->evaluate(report.x, r));
  double cost = 0.0;
  for (const double ri : r) {
    cost += ri * ri;
  }
  CHECK(0.5 * cost ==
        doctest::Approx(report.final_cost.value_or(0.0)).epsilon(1e-9));
  bool last_rows = false;
  CHECK(orthogonality_error(report.x, 2, last_rows) < 1e-12);
  CHECK(last_rows);
}

TEST_CASE("CountingEvaluator takes the gradient of a bundle adjustment") {
  // No dense Jacobian: the gradient is accumulated block by block, and is
  // torch-piazzi's J^T r.
  const auto problem = tiny_problem();
  piazzibench::CountingEvaluator evaluator(*problem);
  std::vector<double> gradient(
      static_cast<std::size_t>(problem->n_parameters()));
  const std::vector<double> x0(problem->x0().begin(), problem->x0().end());
  REQUIRE(evaluator.cost(x0).has_value());
  REQUIRE(evaluator.gradient(x0, gradient));
  CHECK(evaluator.n_fun() == 1);
  CHECK(evaluator.n_jac() == 1);
  CHECK(evaluator.jacobian().empty());
  REQUIRE(gradient.size() == ref::tiny_gradient.size());
  for (std::size_t j = 0; j < gradient.size(); ++j) {
    CHECK(gradient[j] ==
          doctest::Approx(ref::tiny_gradient[j]).epsilon(1e-10).scale(1e-6));
  }
}

TEST_CASE("a row leaves out x0 and x when asked, and has them otherwise") {
  const auto problem = tiny_problem();
  const std::vector<double> x0(problem->x0().begin(), problem->x0().end());
  const piazzibench::BenchmarkProblem benchmark{
      .problem = problem, .starts = {x0},
  };
  auto run = piazzibench::run_benchmark("bal.tiny", benchmark, 0, "ceres.lm",
                                        {.max_iterations = 2});
  nlohmann::json row = run;
  CHECK(row.at("x0").size() == x0.size());
  CHECK(row.at("x").size() == x0.size());
  run.keep_x = false;
  row = run;
  CHECK_FALSE(row.contains("x0"));
  CHECK_FALSE(row.contains("x"));
  CHECK(row.contains("objective"));  // the rest of the row stays
}

TEST_CASE("a BAL report leaves out x0 and x unless kept (needs the files)") {
  // Without it, the report of a full BAL run is hundreds of megabytes.
  const piazzibench::BenchmarkSelection selection{
      .problems = {"bal.ladybug_49", "mgh.pb4"},
      .solvers = {"ceres.lm"},
      .starts = {0},
      .max_iterations = 1,
  };
  nlohmann::json report;
  try {
    report = piazzibench::run_benchmarks(selection);
  } catch (const std::runtime_error& error) {
    MESSAGE("BAL data not available: " << error.what());
    return;
  }
  if (!report.at("failures").empty()) {
    MESSAGE("BAL data not available: " << report.at("failures").dump());
    return;
  }
  const auto& runs = report.at("runs");
  REQUIRE(runs.size() == 2);
  CHECK(runs[0].at("problem") == "bal.ladybug_49");
  CHECK_FALSE(runs[0].contains("x0"));
  CHECK_FALSE(runs[0].contains("x"));
  CHECK(runs[0].at("objective").is_number());
  // MGH rows keep them: they cost almost nothing there
  CHECK(runs[1].at("x0").size() == 2);
  CHECK(runs[1].at("x").size() == 2);

  auto kept = selection;
  kept.keep_x = true;
  const auto with_x = piazzibench::run_benchmarks(kept);
  CHECK(with_x.at("runs")[0].at("x").size() > 1000);
}

TEST_CASE("a Jacobian of a bundle adjustment costs 1 + 12 residuals") {
  // A residual block sees a pose (6 degrees of freedom on SE(3)), the
  // intrinsics (3) and a point (3): torch-piazzi's observation_tangent_size.
  CHECK(piazzibench::system_cost(*tiny_problem()) == 13.0);
}

TEST_CASE("a dense problem has no blocks and no manifold") {
  const auto pb = piazzibench::get_problem("mgh.pb12");
  CHECK(pb.problem->blocks() == nullptr);
  CHECK_FALSE(pb.problem->has_manifold());
  CHECK(pb.problem->tangent_size() == pb.problem->n_parameters());
}

TEST_CASE("BAL runs are scored against the best known cost") {
  const piazzibench::BenchmarkProblem problem{
      .problem = tiny_problem(), .best_known_cost = 100.0,
  };
  using piazzibench::best_known_digits;
  CHECK(best_known_digits(problem, 100.0) == 12.0);
  CHECK(best_known_digits(problem, 99.0) == 12.0);  // a better minimum
  CHECK(best_known_digits(problem, 100.0 * (1 + 1e-5)) ==
        doctest::Approx(5.0));
  CHECK(best_known_digits(problem, 1e6) == 0.0);
  CHECK(best_known_digits(problem, std::nan("")) == 0.0);
  CHECK(best_known_digits(problem, 100.0 * (1 + 1e-15)) == 12.0);
  const piazzibench::BenchmarkProblem unknown{.problem = tiny_problem()};
  CHECK_THROWS_AS((void)best_known_digits(unknown, 1.0), std::logic_error);
}

TEST_CASE("the BAL problems are listed without their files") {
  const auto listing = piazzibench::list_problems("bal");
  REQUIRE(listing.size() == ref::bal_reference.size());
  for (std::size_t k = 0; k < listing.size(); ++k) {
    CHECK(listing[k].name == ref::bal_reference[k].name);
  }
}

TEST_CASE("a missing BAL file says how to download it") {
  const TemporaryFile empty("missing", as_chars(std::string_view()));
  const ScopedEnvironment data_dir("PIAZZIBENCH_DATA_DIR",
                                   empty.dir().string());
  CHECK(piazzibench::detail::data_dir() == empty.dir());
  CHECK_THROWS_WITH_AS((void)piazzibench::get_problem("bal.ladybug_49"),
                       doctest::Contains("scripts/download_bal.cmake"),
                       std::runtime_error);
  CHECK_THROWS_AS(
      (void)piazzibench::get_problem("bal.ladybug_49", {{"n", 2}}),
      std::invalid_argument);
  // The run goes on and reports the problem as a failure.
  const auto report = piazzibench::run_benchmarks(
      {.problems = {"bal.ladybug_49", "mgh.pb4"}, .solvers = {"ceres.lm"}});
  REQUIRE(report["failures"].size() == 1);
  CHECK(report["failures"][0]["problem"] == "bal.ladybug_49");
  CHECK(report["problems"].size() == 1);
}

TEST_CASE("the tests give environment variables back") {
  const ScopedEnvironment outer("PIAZZIBENCH_DATA_DIR", "outer");
  {
    const ScopedEnvironment inner("PIAZZIBENCH_DATA_DIR", "inner");
    CHECK(piazzibench::detail::data_dir() == "inner");
  }
  CHECK(piazzibench::detail::data_dir() == "outer");
}

TEST_CASE("BAL's problems are torch-piazzi's (needs the BAL files)") {
  int found = 0;
  for (const auto& expected : ref::bal_reference) {
    CAPTURE(expected.name);
    std::optional<piazzibench::BenchmarkProblem> pb;
    try {
      pb = piazzibench::get_problem(expected.name);
    } catch (const std::runtime_error& error) {
      MESSAGE(error.what());
      continue;
    }
    ++found;
    CHECK(pb->title == expected.title);
    CHECK(pb->best_known_cost == expected.best_known_cost);
    CHECK_FALSE(pb->optimal_cost);
    CHECK(pb->starts.size() == 1);
    const auto& problem = *pb->problem;
    CHECK(problem.n_parameters() ==
          (19 * expected.n_cameras) + (3 * expected.n_points));
    CHECK(problem.tangent_size() == expected.nvar);
    CHECK(problem.n_residuals() == expected.m);
    CHECK(problem.blocks()->n_blocks() == expected.n_observations);
    std::vector<double> r(static_cast<std::size_t>(problem.n_residuals()));
    REQUIRE(problem.evaluate(problem.x0(), r));
    double sum = 0.0;
    for (const double value : r) {
      sum += value * value;
    }
    CHECK(0.5 * sum ==
          doctest::Approx(expected.initial_cost).epsilon(1e-12));
    for (std::size_t i = 0; i < expected.first_residuals.size(); ++i) {
      CHECK(r[i] ==
            doctest::Approx(expected.first_residuals[i]).epsilon(1e-12));
    }
  }
  if (found == 0) {
    MESSAGE("BAL data not available: skipped");
  }
}
