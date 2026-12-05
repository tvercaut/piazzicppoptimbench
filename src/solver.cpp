#include "piazzibench/solver.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "piazzibench/solvers_detail.hpp"

namespace piazzibench {

namespace {

using Adapter = SolveReport (*)(const LeastSquaresProblem&,
                                const SolverOptions&);

struct SolverEntry {
  std::string_view name;
  Adapter adapter;  // null when this build lacks the back end
  std::string_view option;  // CMake option that enables it, if optional
};

constexpr std::string_view with_ipopt = "PIAZZIBENCH_WITH_IPOPT";

// Every solver, compiled in or not, so that asking for a missing one says
// how to get it rather than that it does not exist.
constexpr std::array solvers{
    SolverEntry{"ceres.lm", &detail::solve_ceres_lm, ""},
#if PIAZZIBENCH_HAS_IPOPT
    SolverEntry{"ipopt.lbfgs", &detail::solve_ipopt_lbfgs, with_ipopt},
#else
    SolverEntry{"ipopt.lbfgs", nullptr, with_ipopt},
#endif
};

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

SolveReport solve(const LeastSquaresProblem& problem, std::string_view solver,
                  const SolverOptions& options) {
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
    return entry.adapter(problem, options);
  }
  throw std::invalid_argument("Unknown solver: " + std::string(solver));
}

}  // namespace piazzibench
