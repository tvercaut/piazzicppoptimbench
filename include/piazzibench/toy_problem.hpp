#pragma once

#include "piazzibench/report.hpp"

namespace piazzibench {

struct HelloWorldOptions {
  double x0 = 0.5;          // starting point
  int max_iterations = 50;  // Ceres max_num_iterations
  bool verbose = false;     // print Ceres' per-iteration progress to stdout
};

// Minimise 0.5 * (10 - x)^2 with Ceres' Levenberg-Marquardt solver and
// automatic differentiation, as in Ceres' own helloworld.cc. The minimiser is
// x = 10 with a cost of 0.
SolveReport solve_hello_world(const HelloWorldOptions& options = {});

}  // namespace piazzibench
