#pragma once

// Helpers for problems with residual blocks (problem.hpp).

#include <span>

#include "piazzibench/problem.hpp"

namespace piazzibench::detail {

// The residuals of `blocks` at x into `residuals` (the blocks' residuals in
// order) and, unless `jacobian` is empty, the dense Jacobian, row-major
// (residuals.size() x x.size()): what LeastSquaresProblem::do_evaluate of a
// problem with residual blocks returns. False if a block cannot be
// evaluated.
[[nodiscard]] bool evaluate_blocks(const ResidualBlocks& blocks,
                                   std::span<const double> x,
                                   std::span<double> residuals,
                                   std::span<double> jacobian);

}  // namespace piazzibench::detail
