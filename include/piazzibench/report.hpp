#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

// std::optional as null when empty. nlohmann/json 3.11 has no conversion for
// std::optional, and 3.12 reads it only when its implicit conversions are
// turned off (JSON_USE_IMPLICIT_CONVERSIONS=0), so it is given here, as a
// specialisation that takes precedence in every version.
NLOHMANN_JSON_NAMESPACE_BEGIN
template <typename T>
struct adl_serializer<std::optional<T>> {
  static void to_json(json& j, const std::optional<T>& value) {
    if (value) {
      j = *value;
    } else {
      j = nullptr;
    }
  }
  static void from_json(const json& j, std::optional<T>& value) {
    if (j.is_null()) {
      value.reset();
    } else {
      value = j.get<T>();
    }
  }
};
NLOHMANN_JSON_NAMESPACE_END

namespace piazzibench {

// Outcome of one solver run on one problem, in a solver-independent form.
//
// The fields mirror the run records of torch-piazzi's benchmark
// (`python -m piazzi.benchmark run`) so that reports from both projects can
// be compared: every evaluation is counted by kind, and `converged` is only
// true when the solver itself reports convergence (not merely a usable
// point).
struct SolveReport {
  std::string problem;  // canonical problem name, e.g. "toy.hello"
  std::string solver;   // e.g. "ceres.lm"
  std::vector<double> x0;
  std::vector<double> x;
  // 0.5 * ||r(x0)||^2 and 0.5 * ||r(x)||^2; empty (null in JSON) when there
  // is no such value: r cannot be evaluated at x0, or the solver returned no
  // point.
  std::optional<double> initial_cost;
  std::optional<double> final_cost;
  int iterations = 0;
  int n_fun = 0;  // residual-only evaluations
  int n_jac = 0;  // residual and Jacobian evaluations
  bool converged = false;
  std::string message;  // why the run stopped, from the solver
  double wall_time_s = 0.0;
};

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(SolveReport, problem, solver, x0, x,
                                   initial_cost, final_cost, iterations,
                                   n_fun, n_jac, converged, message,
                                   wall_time_s)

}  // namespace piazzibench
