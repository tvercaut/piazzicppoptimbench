// The registry of benchmark problems: canonical names, aliases and
// construction, as torch-piazzi's src/piazzi/benchmark/_registry.py (commit
// 5d4c03f).

#include "piazzibench/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "piazzibench/benchmark_detail.hpp"

namespace piazzibench {

namespace {

// An alias is another name for the same problem, never a second problem: one
// that fixes parameters does not accept any, so that it cannot turn into
// another problem.
struct Alias {
  std::string_view name;
  std::string_view target;
  ProblemParameters parameters;
};

const std::vector<Alias>& aliases() {
  static const std::vector<Alias> list{
      // Rosenbrock from (-1.2, 1) is problem 1 of Moré, Garbow and Hillstrom
      {.name = "mgh.pb1", .target = "scipy.rosen", .parameters = {{"n", 2}}},
  };
  return list;
}

const std::vector<detail::RegisteredProblem>& registry() {
  static const std::vector<detail::RegisteredProblem> list = [] {
    auto problems = detail::scipy_problems();
    std::ranges::move(detail::mgh_problems(), std::back_inserter(problems));
    std::ranges::move(detail::bal_problems(), std::back_inserter(problems));
    return problems;
  }();
  return list;
}

bool in_family(std::string_view name, std::string_view family) {
  return name == family ||
         (name.starts_with(family) && name.size() > family.size() &&
          name[family.size()] == '.');
}

std::string format_parameters(const ProblemParameters& parameters) {
  std::string text;
  for (const auto& [key, value] : parameters) {
    text += (text.empty() ? "" : ", ") + key + "=" + std::to_string(value);
  }
  return text;
}

}  // namespace

const std::string& BenchmarkProblem::name() const {
  if (!problem) {
    throw std::logic_error("a BenchmarkProblem without a problem");
  }
  return problem->name();
}

double BenchmarkProblem::log_relative_error(double cost) const {
  if (!optimal_cost) {
    throw std::logic_error("the optimum of " + name() + " is not known");
  }
  const double optimum = 2.0 * *optimal_cost;
  const double error =
      std::abs((2.0 * cost) - optimum) / (optimum > 0.0 ? optimum : 1.0);
  // A NaN cost gives NaN digits, as in torch-piazzi: never >= 4.
  return -std::log10(std::max(error, 1e-300));
}

BenchmarkProblem get_problem(std::string_view name,
                             const ProblemParameters& parameters) {
  std::string_view canonical = name;
  const ProblemParameters* fixed = nullptr;
  for (const auto& alias : aliases()) {
    if (alias.name == name) {
      canonical = alias.target;
      fixed = &alias.parameters;
    }
  }
  if (fixed != nullptr && !fixed->empty() && !parameters.empty()) {
    throw std::invalid_argument(
        "'" + std::string(name) + "' is an alias of '" +
        std::string(canonical) + "' with " + format_parameters(*fixed) +
        ": it takes no parameters (get '" + std::string(canonical) +
        "' for another one)");
  }
  // An alias stands for its target with the parameters it fixes, and those
  // of the caller: they cannot overlap, since an alias that fixes some
  // refuses the caller's (above).
  ProblemParameters merged = parameters;
  if (fixed != nullptr) {
    merged.insert(fixed->begin(), fixed->end());
  }
  for (const auto& entry : registry()) {
    if (entry.name == canonical) {
      return entry.build(merged);
    }
  }
  throw std::invalid_argument("unknown benchmark problem '" +
                              std::string(name) + "' (see list_problems())");
}

std::vector<ProblemListing> list_problems(std::string_view family) {
  std::vector<ProblemListing> listing;
  for (const auto& entry : registry()) {
    ProblemListing item{.name = entry.name, .aliases = {}};
    for (const auto& alias : aliases()) {
      if (alias.target == entry.name) {
        item.aliases.emplace_back(alias.name);
      }
    }
    const bool listed =
        family.empty() || in_family(item.name, family) ||
        std::ranges::any_of(item.aliases, [family](const std::string& alias) {
          return in_family(alias, family);
        });
    if (listed) {
      listing.push_back(std::move(item));
    }
  }
  return listing;
}

namespace detail {

ProblemParameters with_defaults(std::string_view name,
                                const ProblemParameters& defaults,
                                const ProblemParameters& given) {
  std::string unknown;
  for (const auto& [key, value] : given) {
    if (!defaults.contains(key)) {
      unknown += (unknown.empty() ? "" : ", ") + key;
    }
  }
  if (!unknown.empty()) {
    std::string known;
    for (const auto& [key, value] : defaults) {
      known += (known.empty() ? "" : ", ") + key;
    }
    throw std::invalid_argument(
        std::string(name) + " has no parameter " + unknown +
        " (its parameters: " + (known.empty() ? "none" : known) + ")");
  }
  ProblemParameters merged = given;
  merged.insert(defaults.begin(), defaults.end());  // keeps the given ones
  return merged;
}

}  // namespace detail

}  // namespace piazzibench
