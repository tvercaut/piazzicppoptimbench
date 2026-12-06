// The Moré-Garbow-Hillstrom test problems, ported from torch-piazzi's
// src/piazzi/benchmark/_mgh.py (commit 5d4c03f), which has the details.
//
// The 35 least-squares problems of Moré, Garbow and Hillstrom, "Testing
// unconstrained optimization software" (ACM Transactions on Mathematical
// Software 7, 1981), as "mgh.pb<number>" with the numbering of the paper,
// with the paper's residuals, starting points (x0, 10 x0 and 100 x0) and
// minima. Problem 1, Rosenbrock, is an alias of "scipy.rosen". A problem
// with a variable size has parameters, as in the paper: "m" (the number of
// residuals) and "n" (the number of parameters), with the defaults of its
// tables.
//
// Ten of the problems also have the bounds that D. M. Gay added in "A Trust
// Region Approach to Linearly Constrained Optimization" (Lecture Notes in
// Mathematics 1066, Springer, 1984), as "mgh.pb<number>:bounded": 3, 4, 5, 7,
// 9, 11, 12, 14, 16 and 18. The constrained optima are those of Ceres
// Solver's examples/more_garbow_hillstrom.cc (from
// http://www.mat.univie.ac.at/~neum/glopt/bounds.html), for the sizes that
// are the defaults here, and those of Gay's table A.II for his own sizes of
// Box three-dimensional (m = 10) and Gulf (m = 99).
//
// The paper's f is |r|^2; optimal_cost is half of it, like the cost of the
// solvers. Where this differs from Ceres' example (problems 1 to 19 only):
// Jennrich and Sampson starts from the paper's (0.3, 0.4), not (1, 1); the
// Gulf function is |y_i - x_2|^x_3 (see the problem), with 3 residuals by
// default, not Ceres' 100; and theta of the helical valley is defined on the
// axis x1 = 0.
//
// The bounds and constrained optima come from Ceres Solver, under this
// licence:
//
// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2015 Google Inc. All rights reserved.
// http://ceres-solver.org/
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of Google Inc. nor the names of its contributors may be
//   used to endorse or promote products derived from this software without
//   specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "piazzibench/autodiff_detail.hpp"
#include "piazzibench/benchmark.hpp"
#include "piazzibench/benchmark_detail.hpp"

namespace piazzibench::detail {

namespace {

// The residuals call these unqualified: std's for double, and Ceres' for
// ceres::Jet, found by argument-dependent lookup.
using std::abs;
using std::atan;
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;

constexpr std::string_view mgh_reference =
    "Moré, Garbow and Hillstrom, Testing unconstrained optimization "
    "software, ACM Trans. Math. Softw. 7 (1981)";
constexpr std::string_view bounds_reference =
    "the bounds are Gay's (1984); the constrained optimum is that of Ceres "
    "Solver's examples/more_garbow_hillstrom.cc (3 residuals for Box "
    "three-dimensional and Gulf), and of Gay's table A.II for his own sizes";

// ---- How a problem is described ------------------------------------------

using Sizes = ProblemParameters;
template <typename R>
using OfSizes = std::function<R(const Sizes&)>;

// The minimum of |r|^2 and the minimiser, each when the paper has one.
struct Optimum {
  std::optional<double> f;
  std::optional<std::vector<double>> x;
};

// The bounds of Gay (1984) and the constrained minimum of |r|^2: `optimal`
// is the one that Ceres Solver lists, for its sizes (the defaults), and
// `by_m` those of Gay's own table for the sizes m where they differ.
struct Gay {
  std::vector<double> lower;
  std::vector<double> upper;
  double optimal = 0.0;
  std::map<int, double> by_m{};
};

// Makes the LeastSquaresProblem: (name, m, x0, lower, upper).
using MakeProblem = std::function<std::shared_ptr<const LeastSquaresProblem>(
    std::string, int, std::vector<double>, std::vector<double>,
    std::vector<double>)>;

// One problem of the paper, as torch-piazzi's _Spec.
struct Spec {
  int number = 0;
  std::string_view title;
  Sizes defaults{};  // the parameters, "m" or "n", and their defaults
  // Throws std::invalid_argument for sizes the problem does not allow.
  std::function<void(std::string_view name, const Sizes&)> check =
      [](std::string_view, const Sizes&) {};
  OfSizes<int> m;                    // the number of residuals
  OfSizes<std::vector<double>> x0;   // the standard starting point
  MakeProblem residuals;             // from `residuals(...)` below
  OfSizes<Optimum> optimum = [](const Sizes&) { return Optimum{}; };
  std::optional<Gay> gay{};
};

// The residuals as a functor (usually a template lambda) of
// (std::span<const T> x, std::span<T> r): see AutoDiffProblem.
template <typename Residuals>
MakeProblem residuals(Residuals functor) {
  return [functor](std::string name, int m, std::vector<double> x0,
                   std::vector<double> lower, std::vector<double> upper) {
    return std::make_shared<const AutoDiffProblem<Residuals>>(
        std::move(name), m, std::move(x0), functor, std::move(lower),
        std::move(upper));
  };
}

OfSizes<int> rows(int m) {
  return [m](const Sizes&) { return m; };
}

// A parameter, plus a constant: rows("n", 2) is n + 2.
OfSizes<int> rows(const char* key, int plus = 0) {
  return [key, plus](const Sizes& p) { return p.at(key) + plus; };
}

OfSizes<std::vector<double>> constant(std::vector<double> x0) {
  return [x0 = std::move(x0)](const Sizes&) { return x0; };
}

// x0_j = value(j, n) for j = 1, ..., n, numbered as in the paper.
OfSizes<std::vector<double>> each(std::function<double(int j, int n)> value) {
  return [value = std::move(value)](const Sizes& p) {
    const int n = p.at("n");
    std::vector<double> x0;
    for (int j = 1; j <= n; ++j) {
      x0.push_back(value(j, n));
    }
    return x0;
  };
}

OfSizes<Optimum> zero(std::optional<std::vector<double>> x_star = {}) {
  return [x_star = std::move(x_star)](const Sizes&) {
    return Optimum{.f = 0.0, .x = x_star};
  };
}

// A minimum of 0 at (value, ..., value).
OfSizes<Optimum> zero_at_all(double value) {
  return [value](const Sizes& p) {
    return Optimum{
        .f = 0.0,
        .x = std::vector<double>(static_cast<std::size_t>(p.at("n")), value),
    };
  };
}

OfSizes<Optimum> minimum(double f) {
  return [f](const Sizes&) { return Optimum{.f = f, .x = {}}; };
}

// The minimum is known for some values of the parameter `key` only.
OfSizes<Optimum> by(const char* key, std::map<int, double> table) {
  return [key, table = std::move(table)](const Sizes& p) {
    const auto found = table.find(p.at(key));
    return found == table.end() ? Optimum{}
                                : Optimum{.f = found->second, .x = {}};
  };
}

[[noreturn]] void fail(std::string_view name, const std::string& message) {
  throw std::invalid_argument(std::string(name) + ": " + message);
}

auto at_least(const char* key, int low) {
  return [key, low](std::string_view name, const Sizes& p) {
    if (p.at(key) < low) {
      fail(name, std::string(key) + " must be at least " +
                     std::to_string(low) + ", not " +
                     std::to_string(p.at(key)));
    }
  };
}

auto between(const char* key, int low, int high) {
  return [key, low, high](std::string_view name, const Sizes& p) {
    if (p.at(key) < low || p.at(key) > high) {
      fail(name, std::string(key) + " must be between " +
                     std::to_string(low) + " and " + std::to_string(high) +
                     ", not " + std::to_string(p.at(key)));
    }
  };
}

auto multiple_of(const char* key, int divisor) {
  return [key, divisor](std::string_view name, const Sizes& p) {
    if (p.at(key) < divisor || p.at(key) % divisor != 0) {
      fail(name, std::string(key) + " must be a positive multiple of " +
                     std::to_string(divisor) + ", not " +
                     std::to_string(p.at(key)));
    }
  };
}

// low <= n <= m
auto rows_at_least_columns(int low) {
  return [low](std::string_view name, const Sizes& p) {
    const int n = p.at("n");
    const int m = p.at("m");
    if (n < low || m < n) {
      fail(name, "need " + std::to_string(low) + " <= n <= m, not n=" +
                     std::to_string(n) + ", m=" + std::to_string(m));
    }
  };
}

// i = 1, 2, ... for the residual or parameter at 0-based index k, as a
// double: the paper numbers everything from 1.
double one_based(std::size_t k) { return static_cast<double>(k + 1); }

// x0_j = t_j (t_j - 1) with t_j = j h, h = 1 / (n + 1): problems 28 and 29.
double t_integral(int j, int n) {
  const double h = 1.0 / static_cast<double>(n + 1);
  const double t = j * h;
  return t * (t - 1.0);
}

// ---- The data of the paper ------------------------------------------------

constexpr std::array bard_y{
    0.14, 0.18, 0.22, 0.25, 0.29, 0.32, 0.35, 0.39, 0.37, 0.58, 0.73, 0.96,
    1.34, 2.10, 4.39,
};

// i = 1, ..., 8; then symmetric
constexpr std::array gaussian_y{
    0.0009, 0.0044, 0.0175, 0.0540, 0.1295, 0.2420, 0.3521, 0.3989,
};

constexpr std::array meyer_y{
    34780.0, 28610.0, 23650.0, 19630.0, 16370.0, 13720.0, 11540.0, 9744.0,
    8261.0, 7030.0, 6005.0, 5147.0, 4427.0, 3820.0, 3307.0, 2872.0,
};

constexpr std::array kowalik_y{
    0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323,
    0.0235, 0.0246,
};
constexpr std::array kowalik_u{
    4.0, 2.0, 1.0, 0.5, 0.25, 0.1670, 0.1250, 0.1000, 0.0833, 0.0714, 0.0625,
};

constexpr std::array osborne1_y{
    0.844, 0.908, 0.932, 0.936, 0.925, 0.908, 0.881, 0.850, 0.818, 0.784, 0.751,
    0.718, 0.685, 0.658, 0.628, 0.603, 0.580, 0.558, 0.538, 0.522, 0.506, 0.490,
    0.478, 0.467, 0.457, 0.448, 0.438, 0.431, 0.424, 0.420, 0.414, 0.411, 0.406,
};

constexpr std::array osborne2_y{
    1.366, 1.191, 1.112, 1.013, 0.991, 0.885, 0.831, 0.847, 0.786, 0.725, 0.746,
    0.679, 0.608, 0.655, 0.616, 0.606, 0.602, 0.626, 0.651, 0.724, 0.649, 0.649,
    0.694, 0.644, 0.624, 0.661, 0.612, 0.558, 0.533, 0.495, 0.500, 0.423, 0.395,
    0.375, 0.372, 0.391, 0.396, 0.405, 0.428, 0.429, 0.523, 0.562, 0.607, 0.653,
    0.672, 0.708, 0.633, 0.668, 0.645, 0.632, 0.591, 0.559, 0.597, 0.625, 0.739,
    0.710, 0.729, 0.720, 0.636, 0.581, 0.428, 0.292, 0.162, 0.098, 0.054,
};

constexpr double penalty_a = 1e-5;

// ---- The problems ----------------------------------------------------------
//
// Each residual is written as in the paper, with x_j at x[j - 1] and f_i at
// r[i - 1]. The sizes are those of the spans: x.size() is n, r.size() is m.

std::vector<Spec> make_specs() {
  std::vector<Spec> specs;

  specs.push_back({
      .number = 2,
      .title = "Freudenstein and Roth",
      .m = rows(2),
      .x0 = constant({0.5, -2.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            r[0] = -13.0 + x[0] + ((((5.0 - x[1]) * x[1]) - 2.0) * x[1]);
            r[1] = -29.0 + x[0] + ((((x[1] + 1.0) * x[1]) - 14.0) * x[1]);
          }),
      .optimum = zero(std::vector{5.0, 4.0}),
  });

  specs.push_back({
      .number = 3,
      .title = "Powell badly scaled",
      .m = rows(2),
      .x0 = constant({0.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            r[0] = (10000.0 * x[0] * x[1]) - 1.0;
            r[1] = exp(-x[0]) + exp(-x[1]) - 1.0001;
          }),
      .optimum = zero(),
      .gay = Gay{
          .lower = {0.0, 1.0},
          .upper = {1.0, 9.0},
          .optimal = 0.15125900e-9,
      },
  });

  specs.push_back({
      .number = 4,
      .title = "Brown badly scaled",
      .m = rows(3),
      .x0 = constant({1.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            r[0] = x[0] - 1000000.0;
            r[1] = x[1] - 0.000002;
            r[2] = (x[0] * x[1]) - 2.0;
          }),
      .optimum = zero(std::vector{1e6, 2e-6}),
      .gay = Gay{
          .lower = {0.0, 0.00003},
          .upper = {1000000.0, 100.0},
          .optimal = 0.78400000e3,
      },
  });

  specs.push_back({
      .number = 5,
      .title = "Beale",
      .m = rows(3),
      .x0 = constant({1.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            constexpr std::array y{1.5, 2.25, 2.625};
            T power = x[1];  // x2^i
            for (std::size_t k = 0; k < r.size(); ++k) {
              r[k] = y[k] - (x[0] * (1.0 - power));
              power *= x[1];
            }
          }),
      .optimum = zero(std::vector{3.0, 0.5}),
      .gay = Gay{
          .lower = {0.6, 0.5},
          .upper = {10.0, 100.0},
          .optimal = 0.0,
      },
  });

  specs.push_back({
      .number = 6,
      .title = "Jennrich and Sampson",
      .defaults = {{"m", 10}},
      .check = at_least("m", 2),
      .m = rows("m"),
      .x0 = constant({0.3, 0.4}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double i = one_based(k);
              r[k] = 2.0 + (2.0 * i) - (exp(i * x[0]) + exp(i * x[1]));
            }
          }),
      .optimum = by("m", {{10, 124.362}}),
  });

  specs.push_back({
      .number = 7,
      .title = "Helical valley",
      .m = rows(3),
      .x0 = constant({-1.0, 0.0, 0.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            // theta = arctan(x2 / x1) / (2 pi), plus 1/2 where x1 < 0, as in
            // the paper. On x1 = 0 the paper does not define it: it is the
            // limit from x1 > 0, 1/4 times the sign of x2.
            T theta(0.0);
            if (x[0] == 0.0) {
              theta = T(x[1] >= 0.0 ? 0.25 : -0.25);
            } else {
              theta = (atan(x[1] / x[0]) / (2.0 * std::numbers::pi)) +
                      (x[0] < 0.0 ? 0.5 : 0.0);
            }
            r[0] = 10.0 * (x[2] - (10.0 * theta));
            r[1] = 10.0 * (sqrt((x[0] * x[0]) + (x[1] * x[1])) - 1.0);
            r[2] = x[2];
          }),
      .optimum = zero(std::vector{1.0, 0.0, 0.0}),
      .gay = Gay{
          .lower = {-100.0, -1.0, -1.0},
          .upper = {0.8, 1.0, 1.0},
          .optimal = 0.99042212,
      },
  });

  specs.push_back({
      .number = 8,
      .title = "Bard",
      .m = rows(15),
      .x0 = constant({1.0, 1.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double u = one_based(k);
              const double v = 16.0 - u;
              const double w = std::min(u, v);
              r[k] = bard_y.at(k) - (x[0] + (u / ((v * x[1]) + (w * x[2]))));
            }
          }),
      .optimum = minimum(8.21487e-3),
  });

  specs.push_back({
      .number = 9,
      .title = "Gaussian",
      .m = rows(15),
      .x0 = constant({0.4, 1.0, 0.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = (8.0 - one_based(k)) / 2.0;
              const double y = gaussian_y.at(std::min(k, 14 - k));
              const T d = t - x[2];
              r[k] = (x[0] * exp(-x[1] * d * d / 2.0)) - y;
            }
          }),
      .optimum = minimum(1.12793e-8),
      .gay = Gay{
          .lower = {0.398, 1.0, -0.5},
          .upper = {4.2, 2.0, 0.1},
          .optimal = 0.11279300e-7,
      },
  });

  specs.push_back({
      .number = 10,
      .title = "Meyer",
      .m = rows(16),
      .x0 = constant({0.02, 4000.0, 250.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = 45.0 + (5.0 * one_based(k));
              r[k] = (x[0] * exp(x[1] / (t + x[2]))) - meyer_y.at(k);
            }
          }),
      .optimum = minimum(87.9458),
  });

  // The paper prints the numerator of the exponent as |y_i m i x_2|^x_3,
  // where the minus sign between y_i and the rest is garbled. Ceres Solver
  // reads it as a product, |y_i * m * i * x_2|^x_3 (with m = 100), which has
  // no zero. Here it is |y_i - x_2|^x_3, as in torch-piazzi: the paper says
  // that f = 0 at (50, 25, 1.5), and only this form does that. The
  // constrained optima of Gay and Ceres are those of this form.
  specs.push_back({
      .number = 11,
      .title = "Gulf research and development",
      // the size of Ceres' optimum (Gay's is m=99; the paper's tables use 10)
      .defaults = {{"m", 3}},
      .check = between("m", 3, 100),
      .m = rows("m"),
      .x0 = constant({5.0, 2.5, 0.15}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = one_based(k) / 100.0;
              const double y = 25.0 + pow(-50.0 * log(t), 2.0 / 3.0);
              r[k] = exp(-pow(abs(y - x[1]), x[2]) / x[0]) - t;
            }
          }),
      .optimum = zero(std::vector{50.0, 25.0, 1.5}),
      .gay = Gay{
          .lower = {1e-16, 0.0, 0.0},
          .upper = {10.0, 10.0, 10.0},
          .optimal = 0.58281431e-4,
          .by_m = {{99, 5.12169}},
      },
  });

  specs.push_back({
      .number = 12,
      .title = "Box three-dimensional",
      .defaults = {{"m", 3}},
      .check = at_least("m", 3),
      .m = rows("m"),
      .x0 = constant({0.0, 10.0, 20.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = 0.1 * one_based(k);
              r[k] = exp(-t * x[0]) - exp(-t * x[1]) -
                     (x[2] * (std::exp(-t) - std::exp(-10.0 * t)));
            }
          }),
      // also (10, 1, -1), and wherever x1 = x2 and x3 = 0
      .optimum = zero(),
      .gay = Gay{
          .lower = {0.0, 5.0, 0.0},
          .upper = {2.0, 9.5, 20.0},
          .optimal = 0.30998153e-5,
          .by_m = {{10, 1.14348e-4}},
      },
  });

  specs.push_back({
      .number = 13,
      .title = "Powell singular",
      .m = rows(4),
      .x0 = constant({3.0, -1.0, 0.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const T a = x[1] - (2.0 * x[2]);
            const T b = x[0] - x[3];
            r[0] = x[0] + (10.0 * x[1]);
            r[1] = std::sqrt(5.0) * (x[2] - x[3]);
            r[2] = a * a;
            r[3] = std::sqrt(10.0) * b * b;
          }),
      .optimum = zero(std::vector{0.0, 0.0, 0.0, 0.0}),
  });

  specs.push_back({
      .number = 14,
      .title = "Wood",
      .m = rows(6),
      .x0 = constant({-3.0, -1.0, -3.0, -1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            r[0] = 10.0 * (x[1] - (x[0] * x[0]));
            r[1] = 1.0 - x[0];
            r[2] = std::sqrt(90.0) * (x[3] - (x[2] * x[2]));
            r[3] = 1.0 - x[2];
            r[4] = std::sqrt(10.0) * (x[1] + x[3] - 2.0);
            r[5] = (x[1] - x[3]) / std::sqrt(10.0);
          }),
      .optimum = zero(std::vector{1.0, 1.0, 1.0, 1.0}),
      .gay = Gay{
          .lower = {-100.0, -100.0, -100.0, -100.0},
          .upper = {0.0, 10.0, 100.0, 100.0},
          .optimal = 0.15567008e1,
      },
  });

  specs.push_back({
      .number = 15,
      .title = "Kowalik and Osborne",
      .m = rows(11),
      .x0 = constant({0.25, 0.39, 0.415, 0.39}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double u = kowalik_u.at(k);
              r[k] = kowalik_y.at(k) - (x[0] * ((u * u) + (u * x[1])) /
                                        ((u * u) + (u * x[2]) + x[3]));
            }
          }),
      .optimum = minimum(3.07505e-4),
  });

  specs.push_back({
      .number = 16,
      .title = "Brown and Dennis",
      .defaults = {{"m", 20}},
      .check = at_least("m", 4),
      .m = rows("m"),
      .x0 = constant({25.0, 5.0, -5.0, -1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = one_based(k) / 5.0;
              const T a = x[0] + (t * x[1]) - std::exp(t);
              const T b = x[2] + (x[3] * std::sin(t)) - std::cos(t);
              r[k] = (a * a) + (b * b);
            }
          }),
      .optimum = by("m", {{20, 85822.2}}),
      .gay = Gay{
          .lower = {-10.0, 0.0, -100.0, -20.0},
          .upper = {100.0, 15.0, 0.0, 0.2},
          .optimal = 0.88860479e5,
      },
  });

  specs.push_back({
      .number = 17,
      .title = "Osborne 1",
      .m = rows(33),
      .x0 = constant({0.5, 1.5, -1.0, 0.01, 0.02}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = 10.0 * static_cast<double>(k);
              r[k] = osborne1_y.at(k) - (x[0] + (x[1] * exp(-t * x[3])) +
                                         (x[2] * exp(-t * x[4])));
            }
          }),
      .optimum = minimum(5.46489e-5),
  });

  specs.push_back({
      .number = 18,
      .title = "Biggs EXP6",
      .defaults = {{"m", 13}},
      .check = at_least("m", 6),
      .m = rows("m"),
      .x0 = constant({1.0, 2.0, 1.0, 1.0, 1.0, 1.0}),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = 0.1 * one_based(k);
              const double y = std::exp(-t) - (5.0 * std::exp(-10.0 * t)) +
                               (3.0 * std::exp(-4.0 * t));
              r[k] = (x[2] * exp(-t * x[0])) - (x[3] * exp(-t * x[1])) +
                     (x[5] * exp(-t * x[4])) - y;
            }
          }),
      // and a local minimum, 5.65565e-3 for m = 13
      .optimum = zero(std::vector{1.0, 10.0, 1.0, 5.0, 4.0, 3.0}),
      .gay = Gay{
          .lower = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0},
          .upper = {2.0, 8.0, 1.0, 7.0, 5.0, 5.0},
          .optimal = 0.53209865e-3,
      },
  });

  specs.push_back({
      .number = 19,
      .title = "Osborne 2",
      .m = rows(65),
      .x0 = constant({1.3, 0.65, 0.65, 0.7, 0.6, 3.0, 5.0, 7.0, 2.0, 4.5,
                      5.5,
      }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < r.size(); ++k) {
              const double t = static_cast<double>(k) / 10.0;
              const T a = t - x[8];
              const T b = t - x[9];
              const T c = t - x[10];
              const T model = (x[0] * exp(-t * x[4])) +
                              (x[1] * exp(-a * a * x[5])) +
                              (x[2] * exp(-b * b * x[6])) +
                              (x[3] * exp(-c * c * x[7]));
              r[k] = osborne2_y.at(k) - model;
            }
          }),
      .optimum = minimum(4.01377e-2),
  });

  specs.push_back({
      .number = 20,
      .title = "Watson",
      .defaults = {{"n", 6}},
      .check = between("n", 2, 31),
      .m = rows(31),
      .x0 = each([](int, int) { return 0.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < 29; ++k) {
              const double t = one_based(k) / 29.0;
              T derivative(0.0);  // sum of (j - 1) x_j t^(j-2), j = 2, ..., n
              T value(0.0);       // sum of x_j t^(j-1), j = 1, ..., n
              double power = 1.0;     // t^(j-1)
              double previous = 0.0;  // t^(j-2)
              for (std::size_t j = 0; j < x.size(); ++j) {
                derivative += static_cast<double>(j) * x[j] * previous;
                value += x[j] * power;
                previous = power;
                power *= t;
              }
              r[k] = derivative - (value * value) - 1.0;
            }
            r[29] = x[0];
            r[30] = x[1] - (x[0] * x[0]) - 1.0;
          }),
      .optimum = by("n", {{6, 2.28767e-3}, {9, 1.39976e-6}, {12, 4.72238e-10}}),
  });

  specs.push_back({
      .number = 21,
      .title = "Extended Rosenbrock",
      .defaults = {{"n", 10}},
      .check = multiple_of("n", 2),
      .m = rows("n"),
      .x0 = each([](int j, int) { return j % 2 == 1 ? -1.2 : 1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < x.size(); k += 2) {
              r[k] = 10.0 * (x[k + 1] - (x[k] * x[k]));
              r[k + 1] = 1.0 - x[k];
            }
          }),
      .optimum = zero_at_all(1.0),
  });

  specs.push_back({
      .number = 22,
      .title = "Extended Powell singular",
      .defaults = {{"n", 8}},
      .check = multiple_of("n", 4),
      .m = rows("n"),
      .x0 = each([](int j, int) {
        constexpr std::array block{3.0, -1.0, 0.0, 1.0};
        return block.at(static_cast<std::size_t>((j - 1) % 4));
      }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            for (std::size_t k = 0; k < x.size(); k += 4) {
              const T a = x[k + 1] - (2.0 * x[k + 2]);
              const T b = x[k] - x[k + 3];
              r[k] = x[k] + (10.0 * x[k + 1]);
              r[k + 1] = std::sqrt(5.0) * (x[k + 2] - x[k + 3]);
              r[k + 2] = a * a;
              r[k + 3] = std::sqrt(10.0) * b * b;
            }
          }),
      .optimum = zero_at_all(0.0),
  });

  specs.push_back({
      .number = 23,
      .title = "Penalty I",
      .defaults = {{"n", 4}},
      .check = at_least("n", 1),
      .m = rows("n", 1),
      .x0 = each([](int j, int) { return static_cast<double>(j); }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            T squares(0.0);
            for (std::size_t j = 0; j < x.size(); ++j) {
              r[j] = std::sqrt(penalty_a) * (x[j] - 1.0);
              squares += x[j] * x[j];
            }
            r[x.size()] = squares - 0.25;
          }),
      .optimum = by("n", {{4, 2.24997e-5}, {10, 7.08765e-5}}),
  });

  specs.push_back({
      .number = 24,
      .title = "Penalty II",
      .defaults = {{"n", 4}},
      .check = at_least("n", 2),
      .m = [](const Sizes& p) { return 2 * p.at("n"); },
      .x0 = each([](int, int) { return 0.5; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            const double a = std::sqrt(penalty_a);
            r[0] = x[0] - 0.2;
            for (std::size_t k = 1; k < n; ++k) {  // i = k + 1 = 2, ..., n
              const double i = one_based(k);
              const double y = std::exp(i / 10.0) + std::exp((i - 1.0) / 10.0);
              r[k] = a * (exp(x[k] / 10.0) + exp(x[k - 1] / 10.0) - y);
              r[n - 1 + k] = a * (exp(x[k] / 10.0) - std::exp(-0.1));
            }
            T last(-1.0);  // sum of (n - j + 1) x_j^2, minus 1
            for (std::size_t j = 0; j < n; ++j) {
              last += static_cast<double>(n - j) * x[j] * x[j];
            }
            r[(2 * n) - 1] = std::move(last);
          }),
      .optimum = by("n", {{4, 9.37629e-6}, {10, 2.93660e-4}}),
  });

  specs.push_back({
      .number = 25,
      .title = "Variably dimensioned",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n", 2),
      .x0 = each([](int j, int n) {
        return 1.0 - (j / static_cast<double>(n));
      }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            T s(0.0);  // sum of j (x_j - 1)
            for (std::size_t j = 0; j < n; ++j) {
              r[j] = x[j] - 1.0;
              s += one_based(j) * (x[j] - 1.0);
            }
            r[n] = s;
            r[n + 1] = s * s;
          }),
      .optimum = zero_at_all(1.0),
  });

  specs.push_back({
      .number = 26,
      .title = "Trigonometric",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n"),
      .x0 = each([](int, int n) { return 1.0 / n; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            T cosines(0.0);
            for (const T& xj : x) {
              cosines += cos(xj);
            }
            const double n = static_cast<double>(x.size());
            for (std::size_t k = 0; k < x.size(); ++k) {
              r[k] = n - cosines + (one_based(k) * (1.0 - cos(x[k]))) -
                     sin(x[k]);
            }
          }),
      .optimum = zero(),
  });

  specs.push_back({
      .number = 27,
      .title = "Brown almost-linear",
      .defaults = {{"n", 10}},
      .check = at_least("n", 2),
      .m = rows("n"),
      .x0 = each([](int, int) { return 0.5; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            T sum(0.0);
            T product(1.0);
            for (const T& xj : x) {
              sum += xj;
              product *= xj;
            }
            for (std::size_t k = 0; k + 1 < n; ++k) {
              r[k] = x[k] + sum - static_cast<double>(n + 1);
            }
            r[n - 1] = product - 1.0;
          }),
      // also f = 1 at (0, ..., 0, n + 1)
      .optimum = zero_at_all(1.0),
  });

  specs.push_back({
      .number = 28,
      .title = "Discrete boundary value",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n"),
      .x0 = each(t_integral),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            const double h = 1.0 / static_cast<double>(n + 1);
            for (std::size_t k = 0; k < n; ++k) {
              const double t = h * one_based(k);
              const T u = x[k] + t + 1.0;
              const T below = k > 0 ? x[k - 1] : T(0.0);    // x_0 = 0
              const T above = k + 1 < n ? x[k + 1] : T(0.0);  // x_{n+1} = 0
              r[k] = (2.0 * x[k]) - below - above + (h * h * u * u * u / 2.0);
            }
          }),
      .optimum = zero(),
  });

  specs.push_back({
      .number = 29,
      .title = "Discrete integral equation",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n"),
      .x0 = each(t_integral),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            const double h = 1.0 / static_cast<double>(n + 1);
            std::vector<T> cube(n);
            T above(0.0);  // sum over j > i of (1 - t_j) (x_j + t_j + 1)^3
            for (std::size_t j = 0; j < n; ++j) {
              const double t = h * one_based(j);
              const T u = x[j] + t + 1.0;
              cube[j] = u * u * u;
              above += (1.0 - t) * cube[j];
            }
            T below(0.0);  // sum over j <= i of t_j (x_j + t_j + 1)^3
            for (std::size_t k = 0; k < n; ++k) {
              const double t = h * one_based(k);
              below += t * cube[k];
              above -= (1.0 - t) * cube[k];
              r[k] = x[k] + (h * (((1.0 - t) * below) + (t * above)) / 2.0);
            }
          }),
      .optimum = zero(),
  });

  specs.push_back({
      .number = 30,
      .title = "Broyden tridiagonal",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n"),
      .x0 = each([](int, int) { return -1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            for (std::size_t k = 0; k < n; ++k) {
              const T below = k > 0 ? x[k - 1] : T(0.0);    // x_0 = 0
              const T above = k + 1 < n ? x[k + 1] : T(0.0);  // x_{n+1} = 0
              r[k] = ((3.0 - (2.0 * x[k])) * x[k]) - below - (2.0 * above) +
                     1.0;
            }
          }),
      .optimum = zero(),
  });

  specs.push_back({
      .number = 31,
      .title = "Broyden banded",
      .defaults = {{"n", 10}},
      .check = at_least("n", 1),
      .m = rows("n"),
      .x0 = each([](int, int) { return -1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            const std::size_t n = x.size();
            for (std::size_t k = 0; k < n; ++k) {
              // J_i = {j != i : max(1, i - 5) <= j <= min(n, i + 1)}, from 0
              const std::size_t low = k >= 5 ? k - 5 : 0;
              const std::size_t high = std::min(n - 1, k + 1);
              T window(0.0);
              for (std::size_t j = low; j <= high; ++j) {
                if (j != k) {
                  window += x[j] * (1.0 + x[j]);
                }
              }
              r[k] = (x[k] * (2.0 + (5.0 * x[k] * x[k]))) + 1.0 - window;
            }
          }),
      .optimum = zero(),
  });

  specs.push_back({
      .number = 32,
      .title = "Linear function, full rank",
      .defaults = {{"m", 10}, {"n", 5}},
      .check = rows_at_least_columns(1),
      .m = rows("m"),
      .x0 = each([](int, int) { return 1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            T sum(0.0);
            for (const T& xj : x) {
              sum += xj;
            }
            const T s = 2.0 * sum / static_cast<double>(r.size());
            for (std::size_t k = 0; k < r.size(); ++k) {
              r[k] = (k < x.size() ? x[k] : T(0.0)) - s - 1.0;
            }
          }),
      .optimum =
          [](const Sizes& p) {
            return Optimum{
                .f = static_cast<double>(p.at("m") - p.at("n")),
                .x = std::vector<double>(static_cast<std::size_t>(p.at("n")),
                                         -1.0),
            };
          },
  });

  specs.push_back({
      .number = 33,
      .title = "Linear function, rank 1",
      .defaults = {{"m", 10}, {"n", 5}},
      .check = rows_at_least_columns(1),
      .m = rows("m"),
      .x0 = each([](int, int) { return 1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            T s(0.0);  // sum of j x_j
            for (std::size_t j = 0; j < x.size(); ++j) {
              s += one_based(j) * x[j];
            }
            for (std::size_t k = 0; k < r.size(); ++k) {
              r[k] = (one_based(k) * s) - 1.0;
            }
          }),
      // at any x with sum of j x_j = 3 / (2 m + 1)
      .optimum =
          [](const Sizes& p) {
            const double m = p.at("m");
            return Optimum{.f = m * (m - 1.0) / (2.0 * ((2.0 * m) + 1.0)),
                           .x = {},
            };
          },
  });

  specs.push_back({
      .number = 34,
      .title = "Linear function, rank 1 with zero columns and rows",
      .defaults = {{"m", 10}, {"n", 5}},
      .check = rows_at_least_columns(3),
      .m = rows("m"),
      .x0 = each([](int, int) { return 1.0; }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            T s(0.0);  // sum of j x_j for j = 2, ..., n - 1
            for (std::size_t j = 1; j + 1 < x.size(); ++j) {
              s += one_based(j) * x[j];
            }
            const std::size_t m = r.size();
            r[0] = T(-1.0);
            for (std::size_t k = 1; k + 1 < m; ++k) {  // (i - 1) s - 1
              r[k] = (static_cast<double>(k) * s) - 1.0;
            }
            r[m - 1] = T(-1.0);
          }),
      // at any x with sum of j x_j = 3 / (2 m - 3)
      .optimum =
          [](const Sizes& p) {
            const double m = p.at("m");
            return Optimum{
                .f = ((m * m) + (3.0 * m) - 6.0) / (2.0 * ((2.0 * m) - 3.0)),
                .x = {},
            };
          },
  });

  specs.push_back({
      .number = 35,
      .title = "Chebyquad",
      .defaults = {{"m", 5}, {"n", 5}},
      .check = rows_at_least_columns(1),
      .m = rows("m"),
      .x0 = each([](int j, int n) { return j / static_cast<double>(n + 1); }),
      .residuals = residuals(
          []<typename T>(std::span<const T> x, std::span<T> r) {
            // T_i, the Chebyshev polynomials shifted to [0, 1], at each x_j
            const std::size_t n = x.size();
            std::vector<T> z(n);
            std::vector<T> previous(n, T(1.0));
            std::vector<T> current(n);
            for (std::size_t j = 0; j < n; ++j) {
              z[j] = (2.0 * x[j]) - 1.0;
              current[j] = z[j];
            }
            for (std::size_t k = 0; k < r.size(); ++k) {
              if (k > 0) {
                for (std::size_t j = 0; j < n; ++j) {
                  const T next = (2.0 * z[j] * current[j]) - previous[j];
                  previous[j] = current[j];
                  current[j] = next;
                }
              }
              T mean(0.0);
              for (const T& value : current) {
                mean += value;
              }
              mean /= static_cast<double>(n);
              const double i = one_based(k);
              // the integral of T_i over [0, 1]
              const double integral =
                  (k % 2 == 1) ? -1.0 / ((i * i) - 1.0) : 0.0;
              r[k] = mean - integral;
            }
          }),
      .optimum =
          [](const Sizes& p) {
            const int n = p.at("n");
            if (p.at("m") != n) {
              return Optimum{};
            }
            if (n == 8) {
              return Optimum{.f = 3.51687e-3, .x = {}};
            }
            if (n == 10) {
              return Optimum{.f = 6.50395e-3, .x = {}};
            }
            return n <= 7 || n == 9 ? Optimum{.f = 0.0, .x = {}} : Optimum{};
          },
  });

  return specs;
  // clang-analyzer reports a leak inside libc++'s std::function (`__f_`)
  // here: a false positive of the analyzer, which apps/CMakeLists.txt also
  // silences for CLI11.
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.NewDeleteLeaks)
}

// ---- From a description to a problem ----------------------------------------


// NIST StRD's problems that are these ones
struct NistProblem {
  int number;
  std::string_view name;
};
constexpr std::array nist_problems{
    NistProblem{.number = 10, .name = "nist.strd.MGH10"},
    NistProblem{.number = 15, .name = "nist.strd.MGH09"},
    NistProblem{.number = 17, .name = "nist.strd.MGH17"},
};

// The three starts of the paper: x0, 10 x0 and 100 x0; from a zero x0, every
// entry is the factor. With bounds (Ceres Solver does the same) a start
// outside them is projected onto them.
std::vector<std::vector<double>> scaled_starts(
    const std::vector<double>& x0, const std::vector<double>& lower,
    const std::vector<double>& upper) {
  const bool zero = std::ranges::all_of(x0, [](double v) { return v == 0.0; });
  std::vector<std::vector<double>> starts;
  for (const double factor : {1.0, 10.0, 100.0}) {
    std::vector<double> start = x0;
    for (std::size_t j = 0; j < start.size(); ++j) {
      start[j] = zero && factor != 1.0 ? factor : x0[j] * factor;
      if (!lower.empty()) {
        start[j] = std::clamp(start[j], lower[j], upper[j]);
      }
    }
    starts.push_back(std::move(start));
  }
  return starts;
}

// The problem of `spec` with the given sizes; within Gay's bounds unless
// `bounds` is null.
BenchmarkProblem build(const Spec& spec, const Gay* bounds,
                       const Sizes& given) {
  std::string name = "mgh.pb" + std::to_string(spec.number);
  const Sizes parameters = with_defaults(name, spec.defaults, given);
  spec.check(name, parameters);

  const std::vector<double> x0 = spec.x0(parameters);
  std::vector<double> lower;
  std::vector<double> upper;
  Optimum optimum = spec.optimum(parameters);
  std::string reference(mgh_reference);
  for (const auto& nist : nist_problems) {
    if (nist.number == spec.number) {
      reference += "; NIST StRD's " + std::string(nist.name) +
                   ", with NIST's data and starts";
    }
  }
  std::string details;
  for (const char* key : {"n", "m"}) {  // in the order of torch-piazzi
    if (parameters.contains(key)) {
      details += (details.empty() ? "" : ", ") + std::string(key) + "=" +
                 std::to_string(parameters.at(key));
    }
  }
  if (bounds != nullptr) {
    // The constrained optimum is known for Ceres Solver's sizes (the
    // defaults) and Gay's m, and the unbounded minimiser is not feasible.
    lower = bounds->lower;
    upper = bounds->upper;
    optimum = {};
    if (parameters == spec.defaults) {
      optimum.f = bounds->optimal;
    } else if (parameters.contains("m") &&
               bounds->by_m.contains(parameters.at("m"))) {
      optimum.f = bounds->by_m.at(parameters.at("m"));
    }
    reference += "; " + std::string(bounds_reference);
    name += ":bounded";
    details += details.empty() ? "bounded=True" : ", bounded=True";
  }

  auto starts = scaled_starts(x0, lower, upper);
  std::optional<double> optimal_cost;
  if (optimum.f) {
    optimal_cost = *optimum.f / 2.0;  // the paper's f is |r|^2
  }
  return {
      .problem = spec.residuals(name, spec.m(parameters), starts.front(),
                                std::move(lower), std::move(upper)),
      .title = std::string(spec.title) +
               (details.empty() ? "" : " (" + details + ")"),
      .starts = std::move(starts),
      .x_star = std::move(optimum.x),
      .optimal_cost = optimal_cost,
      .parameters = parameters,
      .reference = std::move(reference),
  };
}

}  // namespace

std::vector<RegisteredProblem> mgh_problems() {
  static const std::vector<Spec> specs = make_specs();
  std::vector<RegisteredProblem> problems;
  for (const Spec& spec : specs) {
    const std::string name = "mgh.pb" + std::to_string(spec.number);
    problems.push_back({
        .name = name,
        .build = [&spec](const Sizes& given) {
          return build(spec, nullptr, given);
        },
    });
    if (spec.gay) {
      problems.push_back({
          .name = name + ":bounded",
          .build = [&spec, &gay = *spec.gay](const Sizes& given) {
            return build(spec, &gay, given);
          },
      });
    }
  }
  return problems;
}

}  // namespace piazzibench::detail
