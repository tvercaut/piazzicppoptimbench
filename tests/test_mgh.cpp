// The Moré-Garbow-Hillstrom problems against torch-piazzi: the values in
// mgh_reference.hpp come from torch-piazzi itself (scripts/mgh_reference.py),
// and the other tests are those of its tests/test_mgh.py (commit 5d4c03f).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "mgh_reference.hpp"  // NOLINT(build/include_subdir): generated
#include "piazzibench/benchmark.hpp"
#include "piazzibench/runner.hpp"
#include "piazzibench/solver.hpp"

namespace {

using piazzibench::get_problem;
using piazzibench::LeastSquaresProblem;
using piazzibench::ProblemParameters;

constexpr std::array bounded_numbers{3, 4, 5, 7, 9, 11, 12, 14, 16, 18};

bool is_bounded(int k) {
  return std::ranges::find(bounded_numbers, k) != bounded_numbers.end();
}

std::string mgh(int k) { return "mgh.pb" + std::to_string(k); }

std::vector<double> residuals(const LeastSquaresProblem& problem,
                              const std::vector<double>& x) {
  std::vector<double> r(static_cast<std::size_t>(problem.n_residuals()));
  REQUIRE(problem.evaluate(x, r));
  return r;
}

// |r(x)|^2, the paper's f
double f(const LeastSquaresProblem& problem, const std::vector<double>& x) {
  double sum = 0.0;
  for (const double ri : residuals(problem, x)) {
    sum += ri * ri;
  }
  return sum;
}

// |r|^2 as torch-piazzi computes it: equal to rounding, or both infinite
// (100 x0 overflows the exponentials of some problems).
void check_same_f(double actual, double expected) {
  if (std::isinf(expected)) {
    CHECK(actual == expected);
  } else {
    CHECK(actual == doctest::Approx(expected).epsilon(1e-9));
  }
}

}  // namespace

TEST_CASE("the MGH set is complete, with problem 1 under scipy.rosen") {
  std::vector<std::string> expected{"scipy.rosen"};
  for (int k = 2; k <= 35; ++k) {
    expected.push_back(mgh(k));
    if (is_bounded(k)) {
      expected.push_back(mgh(k) + ":bounded");
    }
  }
  std::vector<std::string> names;
  for (const auto& listing : piazzibench::list_problems("mgh")) {
    names.push_back(listing.name);
    CHECK(listing.aliases ==
          (listing.name == "scipy.rosen" ? std::vector<std::string>{"mgh.pb1"}
                                         : std::vector<std::string>{}));
  }
  CHECK(names == expected);
  CHECK(get_problem("mgh.pb1").name() == "scipy.rosen");
  CHECK(get_problem("mgh.pb1").parameters == ProblemParameters{{"n", 2}});
  CHECK(piazzibench::list_problems("scipy").size() == 1);
  // every family: MGH (with scipy.rosen) and BAL
  CHECK(piazzibench::list_problems().size() ==
        expected.size() + piazzibench::list_problems("bal").size());
}

TEST_CASE("every problem is torch-piazzi's") {
  // Sizes, starts, bounds, optimum, title, and |r|^2 and its gradient
  // 2 J^T r at the starts and off them.
  for (const MghReference& reference : mgh_reference) {
    CAPTURE(reference.label);
    CAPTURE(reference.title);
    const auto pb = get_problem(reference.label, reference.parameters);
    const LeastSquaresProblem& problem = *pb.problem;
    CHECK(pb.name() == reference.label);
    CHECK(pb.title == reference.title);
    CHECK_FALSE(pb.reference.empty());
    CHECK(problem.n_residuals() == reference.n_residuals);
    CHECK(pb.starts == reference.starts);
    REQUIRE_FALSE(pb.starts.empty());
    CHECK(std::ranges::equal(problem.x0(), pb.starts.front()));
    CHECK(problem.has_bounds() == !reference.lower.empty());
    if (!reference.lower.empty()) {
      CHECK(std::ranges::equal(problem.lower(), reference.lower));
      CHECK(std::ranges::equal(problem.upper(), reference.upper));
    }
    CHECK(pb.optimal_cost.has_value() == reference.optimal_cost.has_value());
    if (pb.optimal_cost && reference.optimal_cost) {
      CHECK(*pb.optimal_cost ==
            doctest::Approx(*reference.optimal_cost).epsilon(1e-15));
    }
    CHECK(pb.x_star == reference.x_star);

    REQUIRE(pb.starts.size() == reference.f_at_starts.size());
    for (std::size_t s = 0; s < pb.starts.size(); ++s) {
      CAPTURE(s);
      check_same_f(f(problem, pb.starts[s]), reference.f_at_starts[s]);
    }

    // Off the starts: the residuals, then the Jacobian (with Jets, in
    // passes of 8 parameters), which must give the same residuals.
    std::vector<double> x = pb.starts.front();
    for (std::size_t j = 0; j < x.size(); ++j) {
      x[j] += 0.1 * std::sin(static_cast<double>(j + 1));
    }
    const std::vector<double> r = residuals(problem, x);
    check_same_f(f(problem, x), reference.f_off_start);
    const std::size_t m = r.size();
    const std::size_t n = x.size();
    std::vector<double> r_again(m);
    std::vector<double> jacobian(m * n);
    REQUIRE(problem.evaluate(x, r_again, jacobian));
    // equal to rounding: with Jets, the compiler may contract other
    // products and sums into fused multiply-adds
    for (std::size_t i = 0; i < m; ++i) {
      CHECK(r_again[i] == doctest::Approx(r[i]).epsilon(1e-14));
    }
    double scale = 0.0;
    for (const double g : reference.gradient_off_start) {
      scale = std::max(scale, std::abs(g));
    }
    for (std::size_t j = 0; j < n; ++j) {
      CAPTURE(j);
      double gradient = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        gradient += 2.0 * jacobian[(i * n) + j] * r[i];
      }
      CHECK(gradient == doctest::Approx(reference.gradient_off_start[j])
                            .epsilon(1e-9)
                            .scale(scale));
    }
  }
}

TEST_CASE("the known minimiser gives the minimum of the paper") {
  for (int k = 2; k <= 35; ++k) {
    CAPTURE(k);
    const auto pb = get_problem(mgh(k));
    if (!pb.x_star) {
      continue;  // the paper gives no unique minimiser
    }
    REQUIRE(pb.optimal_cost);
    CHECK(0.5 * f(*pb.problem, *pb.x_star) ==
          doctest::Approx(pb.optimal_cost.value_or(-1.0))
              .epsilon(1e-6)
              .scale(1e-3));
  }
}

TEST_CASE("Ceres reaches the minimum of the paper from x0") {
  // End to end, with the settings of Ceres' MGH example (tolerances at
  // 1e-18): a typo in the minimum would show, as in torch-piazzi's test
  // with its own solvers. Left out:
  //   2: solvers stop at its other minimum (below);
  //   16, 23: Levenberg-Marquardt crawls and is still far after 1000
  //     iterations;
  //   26: from x0 it stops in a local minimum above 0 (see the next test,
  //     from 100 x0).
  constexpr std::array left_out{2, 16, 23, 26};
  for (int k = 3; k <= 35; ++k) {
    if (std::ranges::find(left_out, k) != left_out.end()) {
      continue;
    }
    CAPTURE(k);
    const auto pb = get_problem(mgh(k));
    const auto report = piazzibench::solve(
        *pb.problem, "ceres.lm", piazzibench::mgh_settings("ceres.lm"));
    REQUIRE(report.final_cost);
    CHECK(pb.log_relative_error(report.final_cost.value_or(1e300)) >= 4.0);
  }
}

TEST_CASE("Ceres runs from the other starts of the paper") {
  // From x0 = 1/n the trigonometric function stops in a local minimum above
  // 0; from 100 x0 Ceres reaches the paper's minimum, as torch-piazzi's
  // solvers do.
  const auto pb = get_problem("mgh.pb26");
  REQUIRE(pb.starts.size() == 3);
  const auto report = piazzibench::solve(*pb.problem, "ceres.lm",
                                         {.max_iterations = 2000},
                                         pb.starts[2]);
  CHECK(report.x0 == pb.starts[2]);
  CHECK(report.initial_cost.value_or(-1.0) ==
        doctest::Approx(0.5 * f(*pb.problem, pb.starts[2])));
  REQUIRE(report.final_cost);
  CHECK(pb.log_relative_error(report.final_cost.value_or(1e300)) >= 4.0);
}

TEST_CASE("Freudenstein and Roth has two minima") {
  const auto pb = get_problem("mgh.pb2");
  CHECK(pb.x_star == std::vector{5.0, 4.0});
  // the paper's local minimum, f = 48.9842...
  CHECK(f(*pb.problem, {11.41, -0.8968}) ==
        doctest::Approx(48.9842).epsilon(1e-4));
}

TEST_CASE("Gulf has its zero at the paper's point, not in Ceres' form") {
  const auto pb = get_problem("mgh.pb11");
  CHECK(pb.x_star == std::vector{50.0, 25.0, 1.5});
  CHECK(f(*pb.problem, {50.0, 25.0, 1.5}) < 1e-28);
  CHECK(f(*get_problem("mgh.pb11", {{"m", 100}}).problem, {50.0, 25.0, 1.5}) <
        1e-28);
}

TEST_CASE("the parameters and their defaults") {
  CHECK(get_problem("mgh.pb20").parameters == ProblemParameters{{"n", 6}});
  CHECK(get_problem("mgh.pb20", {{"n", 9}}).problem->n_parameters() == 9);
  const auto chebyquad = get_problem("mgh.pb35", {{"n", 4}, {"m", 6}});
  CHECK(chebyquad.parameters == ProblemParameters{{"m", 6}, {"n", 4}});
  CHECK(chebyquad.problem->n_residuals() == 6);
  CHECK(get_problem("mgh.pb32").problem->n_residuals() == 10);
  CHECK(get_problem("mgh.pb6", {{"m", 4}}).title.ends_with("(m=4)"));
  CHECK(get_problem("mgh.pb3").parameters.empty());
  CHECK_THROWS_WITH_AS(
      (void)get_problem("mgh.pb3", {{"n", 2}}),
      "mgh.pb3 has no parameter n (its parameters: none)",
      std::invalid_argument);
  CHECK_THROWS_WITH_AS((void)get_problem("mgh.pb20", {{"m", 3}}),
                       "mgh.pb20 has no parameter m (its parameters: n)",
                       std::invalid_argument);
}

TEST_CASE("sizes that a problem does not allow are rejected") {
  const std::vector<std::pair<std::string, ProblemParameters>> cases{
      {"mgh.pb21", {{"n", 3}}},           {"mgh.pb22", {{"n", 6}}},
      {"mgh.pb20", {{"n", 40}}},          {"mgh.pb11", {{"m", 2}}},
      {"mgh.pb18", {{"m", 5}}},           {"mgh.pb32", {{"n", 5}, {"m", 4}}},
      {"mgh.pb34", {{"n", 2}, {"m", 4}}}, {"mgh.pb35", {{"n", 6}, {"m", 5}}},
      {"mgh.pb24", {{"n", 1}}},           {"scipy.rosen", {{"n", 1}}},
  };
  const std::vector<std::string> messages{
      "mgh.pb21: n must be a positive multiple of 2, not 3",
      "mgh.pb22: n must be a positive multiple of 4, not 6",
      "mgh.pb20: n must be between 2 and 31, not 40",
      "mgh.pb11: m must be between 3 and 100, not 2",
      "mgh.pb18: m must be at least 6, not 5",
      "mgh.pb32: need 1 <= n <= m, not n=5, m=4",
      "mgh.pb34: need 3 <= n <= m, not n=2, m=4",
      "mgh.pb35: need 1 <= n <= m, not n=6, m=5",
      "mgh.pb24: n must be at least 2, not 1",
      "the Rosenbrock function needs n >= 2 parameters, not 1",
  };
  for (std::size_t c = 0; c < cases.size(); ++c) {
    CAPTURE(cases[c].first);
    CHECK_THROWS_WITH_AS((void)get_problem(cases[c].first, cases[c].second),
                         messages[c].c_str(), std::invalid_argument);
  }
}

TEST_CASE("Watson starts from zero and scales to the factor") {
  const auto pb = get_problem("mgh.pb20", {{"n", 4}});
  CHECK(pb.starts[0] == std::vector<double>(4, 0.0));
  CHECK(pb.starts[1] == std::vector<double>(4, 10.0));
  CHECK(pb.starts[2] == std::vector<double>(4, 100.0));
}

TEST_CASE("the bounded variants have bounds, feasible starts and an optimum") {
  for (const int k : bounded_numbers) {
    CAPTURE(k);
    const auto pb = get_problem(mgh(k) + ":bounded");
    const LeastSquaresProblem& problem = *pb.problem;
    CHECK(problem.has_bounds());
    for (std::size_t j = 0; j < problem.lower().size(); ++j) {
      CHECK(problem.lower()[j] < problem.upper()[j]);
    }
    for (const auto& start : pb.starts) {
      for (std::size_t j = 0; j < start.size(); ++j) {
        CHECK(start[j] >= problem.lower()[j]);
        CHECK(start[j] <= problem.upper()[j]);
      }
    }
    CHECK_FALSE(pb.x_star);  // the unbounded minimiser is not allowed
    CHECK(pb.optimal_cost);
    CHECK(pb.title.ends_with("bounded=True)"));
    CHECK_FALSE(get_problem(mgh(k)).problem->has_bounds());
  }
  for (int k = 2; k <= 35; ++k) {
    if (!is_bounded(k)) {
      CAPTURE(k);
      CHECK_THROWS_AS((void)get_problem(mgh(k) + ":bounded"),
                      std::invalid_argument);
    }
  }
}

TEST_CASE("the constrained optima are those of the sizes of Ceres and Gay") {
  // Constrained minimisers within Gay's bounds, found by a multi-start
  // search in torch-piazzi: Ceres' sizes (m = 3) and Gay's own.
  struct Case {
    std::string name;
    int m;
    std::vector<double> x;
    double optimum;  // of |r|^2
  };
  const std::vector<Case> cases{
      {"mgh.pb12:bounded", 3, {1.154172593, 9.5, 0.9408023751}, 0.30998153e-5},
      {"mgh.pb12:bounded", 10, {1.037944132, 9.5, 0.9722275856}, 1.14348e-4},
      {"mgh.pb11:bounded", 3, {10.0, 10.0, 0.9406027057}, 0.58281431e-4},
      {"mgh.pb11:bounded", 99, {10.0, 10.0, 0.6169611479}, 5.12169},
  };
  for (const auto& c : cases) {
    CAPTURE(c.name);
    CAPTURE(c.m);
    const auto pb = get_problem(c.name, {{"m", c.m}});
    for (std::size_t j = 0; j < c.x.size(); ++j) {
      CHECK(c.x[j] >= pb.problem->lower()[j]);
      CHECK(c.x[j] <= pb.problem->upper()[j]);
    }
    CHECK(pb.optimal_cost.value_or(-1.0) ==
          doctest::Approx(c.optimum / 2.0).epsilon(1e-12));
    CHECK(f(*pb.problem, c.x) == doctest::Approx(c.optimum).epsilon(1e-5));
    // no optimum for the other sizes
    CHECK_FALSE(get_problem(c.name, {{"m", c.m + 1}}).optimal_cost);
  }
  CHECK(get_problem("mgh.pb16:bounded", {{"m", 20}}).optimal_cost);
}

TEST_CASE("the helical valley is defined on the axis x1 = 0") {
  // The paper leaves theta undefined at x1 = 0: there it is the limit from
  // x1 > 0, 1/4 times the sign of x2, so that the residuals are finite, and
  // so is the Jacobian (away from the origin, the cone point of
  // sqrt(x1^2 + x2^2)).
  const auto pb = get_problem("mgh.pb7");
  const LeastSquaresProblem& problem = *pb.problem;
  CHECK(residuals(problem, {0.0, 0.0, 0.0}) == std::vector{-25.0, -10.0, 0.0});
  CHECK(residuals(problem, {0.0, -1.0, 0.0}) == std::vector{25.0, 0.0, 0.0});
  for (const double x2 : {1.0, -1.0}) {
    CAPTURE(x2);
    std::vector<double> r(3);
    std::vector<double> jacobian(9);
    REQUIRE(problem.evaluate(std::vector{0.0, x2, 0.5}, r, jacobian));
    CHECK(std::ranges::all_of(jacobian,
                              [](double v) { return std::isfinite(v); }));
  }
  // Elsewhere it is the paper's: continuous across x1 = 0 for x2 > 0
  const auto near = residuals(problem, {1e-9, 1.0, 0.0});
  const auto on = residuals(problem, {0.0, 1.0, 0.0});
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(near[i] == doctest::Approx(on[i]).epsilon(1e-6).scale(1.0));
  }
}

TEST_CASE("log_relative_error counts digits as Ceres does") {
  const auto zero = get_problem("mgh.pb2");  // optimum 0: absolute error
  CHECK(zero.log_relative_error(0.5e-6) == doctest::Approx(6.0));
  CHECK(zero.log_relative_error(0.0) == doctest::Approx(300.0));
  const auto bard = get_problem("mgh.pb8");  // 8.21487e-3 / 2
  CHECK(bard.log_relative_error(8.21487e-3 / 2 * (1 + 1e-5)) ==
        doctest::Approx(5.0));
  CHECK(std::isnan(
      bard.log_relative_error(std::numeric_limits<double>::quiet_NaN())));
  const auto unknown = get_problem("mgh.pb6", {{"m", 4}});  // only m = 10
  CHECK_THROWS_AS((void)unknown.log_relative_error(1.0), std::logic_error);
}

TEST_CASE("names: aliases take no parameters, unknown names are rejected") {
  CHECK_THROWS_WITH_AS(
      (void)get_problem("mgh.pb1", {{"n", 3}}),
      "'mgh.pb1' is an alias of 'scipy.rosen' with n=2: it takes no "
      "parameters (get 'scipy.rosen' for another one)",
      std::invalid_argument);
  CHECK(get_problem("scipy.rosen", {{"n", 10}}).parameters ==
        ProblemParameters{{"n", 10}});
  CHECK_THROWS_WITH_AS((void)get_problem("mgh.pb36"),
                       "unknown benchmark problem 'mgh.pb36' (see "
                       "list_problems())",
                       std::invalid_argument);
  CHECK(piazzibench::list_problems("mg").empty());
}

TEST_CASE("a BenchmarkProblem without a problem has no name") {
  const piazzibench::BenchmarkProblem empty;
  CHECK_THROWS_AS((void)empty.name(), std::logic_error);
  CHECK_THROWS_AS((void)empty.log_relative_error(1.0), std::logic_error);
}
