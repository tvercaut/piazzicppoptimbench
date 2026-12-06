#include "piazzibench/solver.hpp"

#include <array>
#include <cstddef>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "piazzibench/solvers_detail.hpp"

namespace piazzibench {

namespace {

// An adapter, called with the name the solver is registered under.
using Adapter = SolveReport (*)(std::string_view, const LeastSquaresProblem&,
                                std::span<const double>,
                                const SolverOptions&);

struct SolverEntry {
  std::string_view name;
  Adapter adapter;  // null when this build lacks the back end
  bool bounds;      // whether it takes bounds
  bool blocks;      // whether it takes residual blocks and manifolds
  std::string_view option;  // CMake option that enables it, if optional
};

template <detail::CeresMethod method>
SolveReport ceres(std::string_view name, const LeastSquaresProblem& problem,
                  std::span<const double> x0, const SolverOptions& options) {
  return detail::solve_ceres(method, name, problem, x0, options);
}

#if PIAZZIBENCH_HAS_IPOPT
SolveReport ipopt_lbfgs(std::string_view /*name*/,
                        const LeastSquaresProblem& problem,
                        std::span<const double> x0,
                        const SolverOptions& options) {
  return detail::solve_ipopt_lbfgs(problem, x0, options);
}
#endif

constexpr std::string_view with_ipopt = "PIAZZIBENCH_WITH_IPOPT";

using M = detail::CeresMethod;

// Every solver, compiled in or not, so that asking for a missing one says
// how to get it rather than that it does not exist.
constexpr std::array solvers{
    // name, adapter, bounds, residual blocks, CMake option
    SolverEntry{"ceres.lm", &ceres<M::levenberg_marquardt>, true, true, ""},
    SolverEntry{"ceres.dogleg", &ceres<M::dogleg>, true, true, ""},
    SolverEntry{
        "ceres.dogleg-subspace", &ceres<M::subspace_dogleg>, true, true, "",
    },
    SolverEntry{"ceres.lbfgs", &ceres<M::lbfgs>, false, true, ""},
    // BFGS keeps a dense n x n approximation of the inverse Hessian: 4.7 GB
    // for the smallest BAL problem.
    SolverEntry{"ceres.bfgs", &ceres<M::bfgs>, false, false, ""},
    SolverEntry{"ceres.ncg", &ceres<M::nonlinear_cg>, false, true, ""},
#if PIAZZIBENCH_HAS_IPOPT
    SolverEntry{"ipopt.lbfgs", &ipopt_lbfgs, true, false, with_ipopt},
#else
    SolverEntry{"ipopt.lbfgs", nullptr, true, false, with_ipopt},
#endif
};

// The entry of a solver this build has. Throws std::invalid_argument
// otherwise.
const SolverEntry& find(std::string_view solver) {
  // A loop rather than std::ranges::find: std::array's iterator is a pointer
  // with libc++ and a class with MSVC, and no one spelling of its type
  // satisfies both MSVC and clang-tidy's readability-qualified-auto.
  for (const auto& entry : solvers) {
    if (entry.name != solver) {
      continue;
    }
    if (entry.adapter == nullptr) {
      throw std::invalid_argument(
          "Solver " + std::string(solver) + " is not available: " +
          "piazzibench was built without it (" + std::string(entry.option) +
          ")");
    }
    return entry;
  }
  throw std::invalid_argument("Unknown solver: " + std::string(solver));
}

}  // namespace

std::vector<std::string> available_solvers() {
  std::vector<std::string> names;
  for (const auto& entry : solvers) {
    if (entry.adapter != nullptr) {
      names.emplace_back(entry.name);
    }
  }
  return names;
}

bool supports_bounds(std::string_view solver) { return find(solver).bounds; }

bool supports_blocks(std::string_view solver) { return find(solver).blocks; }

std::map<std::string, std::string> solver_versions() {
  std::map<std::string, std::string> versions;
  versions.emplace("ceres", detail::ceres_version());
#if PIAZZIBENCH_HAS_IPOPT
  versions.emplace("ipopt", detail::ipopt_version());
#endif
  return versions;
}

SolveReport solve(const LeastSquaresProblem& problem, std::string_view solver,
                  const SolverOptions& options, std::span<const double> x0) {
  const SolverEntry& entry = find(solver);
  if (problem.has_bounds() && !entry.bounds) {
    throw std::invalid_argument(std::string(solver) +
                                " does not take bounds, which " +
                                problem.name() + " has");
  }
  if (problem.blocks() != nullptr && !entry.blocks) {
    throw std::invalid_argument(
        std::string(solver) + " does not take residual blocks or manifolds, " +
        "which " + problem.name() + " has");
  }
  if (x0.empty()) {
    x0 = problem.x0();
  } else if (x0.size() != problem.x0().size()) {
    throw std::invalid_argument(
        problem.name() + ": a start of " + std::to_string(x0.size()) +
        " values for " + std::to_string(problem.n_parameters()) +
        " parameters");
  }
  for (std::size_t j = 0; j < x0.size(); ++j) {
    // false for NaN too
    const bool inside =
        x0[j] >= problem.lower()[j] && x0[j] <= problem.upper()[j];
    if (!inside) {
      throw std::invalid_argument(problem.name() + ": x0[" +
                                  std::to_string(j) +
                                  "] is outside the bounds");
    }
  }
  return entry.adapter(entry.name, problem, x0, options);
}

}  // namespace piazzibench
