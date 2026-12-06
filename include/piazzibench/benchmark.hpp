#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "piazzibench/problem.hpp"

namespace piazzibench {

// The parameters of a problem whose size is chosen at run time, by name: "m"
// (the number of residuals) and "n" (the number of parameters) for the
// Moré-Garbow-Hillstrom problems, as in torch-piazzi.
using ProblemParameters = std::map<std::string, int, std::less<>>;

// A benchmark problem with its starting points and what is known of its
// solution, as torch-piazzi's `piazzi.benchmark.BenchmarkProblem`. Get one
// with `get_problem`.
struct BenchmarkProblem {
  // The residuals and the bounds, under the canonical name of the problem;
  // its x0 is starts[0].
  std::shared_ptr<const LeastSquaresProblem> problem;
  // A human-readable title, such as "Box three-dimensional (m=3)".
  std::string title{};
  // The starting points, the first being the standard one: x0, 10 x0 and
  // 100 x0 for the Moré-Garbow-Hillstrom problems (projected onto the bounds).
  std::vector<std::vector<double>> starts{};
  // The known minimiser, if there is a unique one.
  std::optional<std::vector<double>> x_star{};
  // The known minimum of the cost 0.5 * |r|^2 within the bounds.
  std::optional<double> optimal_cost{};
  // For a problem without a certified minimum (a bundle adjustment), the
  // lowest cost known from its start, as torch-piazzi's
  // metadata["best_known_cost"]: runs are scored against it.
  std::optional<double> best_known_cost{};
  // The parameters the problem was built with, defaults included.
  ProblemParameters parameters{};
  // Where the problem, its bounds and its optimum come from.
  std::string reference{};
  // Whether x has so many values (tens of thousands or more: a bundle
  // adjustment) that a report leaves the start and the point reached out of
  // its rows unless asked to keep them (BenchmarkSelection::keep_x).
  bool large_parameters = false;

  // Throws std::logic_error when there is no `problem` (a BenchmarkProblem
  // that get_problem did not make).
  [[nodiscard]] const std::string& name() const;

  // The number of correct digits of a cost, as Ceres Solver counts them:
  // -log10(|2 cost - 2 optimal_cost| / (2 optimal_cost)), with a divisor of 1
  // for an optimum of 0, at most 300. A problem counts as solved at 4 digits.
  // Throws std::logic_error if the optimum is not known.
  [[nodiscard]] double log_relative_error(double cost) const;
};

// The problem with this canonical name or alias, such as "mgh.pb12",
// "mgh.pb12:bounded" (Gay's bounded variant), "mgh.pb1" (an alias of
// "scipy.rosen" with n = 2) or "bal.ladybug_49", with the given parameters
// and the defaults of the problem for the others. Throws
// std::invalid_argument for an unknown name, a parameter that the problem
// does not have or a value it does not allow, or parameters given to an
// alias that fixes them; std::runtime_error when the data file of the
// problem (BAL) is missing or cannot be read.
[[nodiscard]] BenchmarkProblem get_problem(
    std::string_view name, const ProblemParameters& parameters = {});

// A problem as `list_problems` lists it: its canonical name and its aliases.
struct ProblemListing {
  std::string name;
  std::vector<std::string> aliases;
};

// The problems of a family ("mgh", "scipy", "bal"), or all of them for an empty
// family, in order. A problem is in a family when its canonical name or one
// of its aliases is: "scipy.rosen" is in "mgh" through "mgh.pb1". The
// bounded variants are listed under their own names ("mgh.pb3:bounded").
[[nodiscard]] std::vector<ProblemListing> list_problems(
    std::string_view family = {});

}  // namespace piazzibench
