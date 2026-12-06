#include "piazzibench/problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "piazzibench/blocks_detail.hpp"

namespace piazzibench {

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

std::vector<double> bounds_or(std::vector<double> bounds, std::size_t n,
                              double unbounded, const char* which) {
  if (bounds.empty()) {
    return std::vector<double>(n, unbounded);
  }
  if (bounds.size() != n) {
    throw std::invalid_argument(std::string(which) +
                                " bounds: one per parameter expected");
  }
  return bounds;
}

}  // namespace

int tangent_size(Manifold manifold, int ambient_size) {
  switch (manifold) {
    case Manifold::euclidean:
      return ambient_size;
    case Manifold::se3_left:
      if (ambient_size != 16) {
        throw std::invalid_argument("an SE(3) block has 16 values, not " +
                                    std::to_string(ambient_size));
      }
      return 6;
  }
  throw std::invalid_argument("unknown manifold");
}

LeastSquaresProblem::LeastSquaresProblem(std::string name, int n_residuals,
                                         std::vector<double> x0,
                                         std::vector<double> lower,
                                         std::vector<double> upper)
    : m_name(std::move(name)),
      m_n_residuals(n_residuals),
      m_x0(std::move(x0)),
      m_lower(bounds_or(std::move(lower), m_x0.size(), -inf, "lower")),
      m_upper(bounds_or(std::move(upper), m_x0.size(), inf, "upper")) {
  if (m_n_residuals <= 0 || m_x0.empty()) {
    throw std::invalid_argument(m_name + ": no residuals or no parameters");
  }
}

bool LeastSquaresProblem::has_bounds() const {
  return std::ranges::any_of(m_lower, [](double l) { return l > -inf; }) ||
         std::ranges::any_of(m_upper, [](double u) { return u < inf; });
}

bool LeastSquaresProblem::has_manifold() const {
  const ResidualBlocks* structure = blocks();
  return structure != nullptr &&
         std::ranges::any_of(structure->parameter_blocks(),
                             [](const ParameterBlockLayout& block) {
                               return block.manifold != Manifold::euclidean;
                             });
}

int LeastSquaresProblem::tangent_size() const {
  const ResidualBlocks* structure = blocks();
  if (structure == nullptr) {
    return n_parameters();
  }
  int size = 0;
  for (const ParameterBlockLayout& block : structure->parameter_blocks()) {
    size += piazzibench::tangent_size(block.manifold, block.size);
  }
  return size;
}

bool LeastSquaresProblem::evaluate(std::span<const double> x,
                                   std::span<double> residuals,
                                   std::span<double> jacobian) const {
  const auto n = static_cast<std::size_t>(n_parameters());
  const auto m = static_cast<std::size_t>(m_n_residuals);
  if (x.size() != n || residuals.size() != m ||
      (!jacobian.empty() && jacobian.size() != m * n)) {
    throw std::invalid_argument(m_name + ": wrong size in evaluate");
  }
  return do_evaluate(x, residuals, jacobian);
}

namespace detail {

namespace {

// Evaluates every block of `blocks` at x into `residuals`, with the Jacobians
// when `with_jacobians`, and calls accumulate(row, m, r, indices, jacobians)
// for each: the block's first row in the residual vector, its m residuals,
// the indices of its parameter blocks and their row-major m x size
// Jacobians (unset without them). False if a block cannot be evaluated.
template <typename Accumulate>
bool for_each_block(const ResidualBlocks& blocks, std::span<const double> x,
                    std::span<double> residuals, bool with_jacobians,
                    Accumulate&& accumulate) {
  const std::span<const ParameterBlockLayout> parameter_blocks =
      blocks.parameter_blocks();
  std::vector<const double*> parameters;
  std::vector<double*> jacobians;
  std::vector<std::vector<double>> block_jacobians;
  std::size_t row = 0;
  for (int b = 0; b < blocks.n_blocks(); ++b) {
    const auto m = static_cast<std::size_t>(blocks.block_size(b));
    const std::span<const int> indices = blocks.block_parameters(b);
    parameters.clear();
    jacobians.clear();
    block_jacobians.resize(indices.size());
    for (std::size_t k = 0; k < indices.size(); ++k) {
      const ParameterBlockLayout& block =
          parameter_blocks[static_cast<std::size_t>(indices[k])];
      parameters.push_back(&x[static_cast<std::size_t>(block.offset)]);
      block_jacobians[k].resize(m * static_cast<std::size_t>(block.size));
      jacobians.push_back(block_jacobians[k].data());
    }
    if (row + m > residuals.size()) {
      throw std::invalid_argument("residual blocks: too many residuals");
    }
    const std::span<double> r = residuals.subspan(row, m);
    if (!blocks.evaluate(b, parameters, r,
                         with_jacobians ? std::span<double* const>(jacobians)
                                        : std::span<double* const>())) {
      return false;
    }
    if (with_jacobians) {
      accumulate(row, m, r, indices, block_jacobians);
    }
    row += m;
  }
  if (row != residuals.size()) {
    throw std::invalid_argument("residual blocks: too few residuals");
  }
  return true;
}

}  // namespace

bool evaluate_blocks(const ResidualBlocks& blocks, std::span<const double> x,
                     std::span<double> residuals, std::span<double> jacobian) {
  const std::span<const ParameterBlockLayout> parameter_blocks =
      blocks.parameter_blocks();
  const std::size_t n = x.size();
  std::ranges::fill(jacobian, 0.0);
  return for_each_block(
      blocks, x, residuals, !jacobian.empty(),
      [&](std::size_t row, std::size_t m, std::span<double> /*r*/,
          std::span<const int> indices,
          const std::vector<std::vector<double>>& block_jacobians) {
        for (std::size_t k = 0; k < indices.size(); ++k) {
          const ParameterBlockLayout& block =
              parameter_blocks[static_cast<std::size_t>(indices[k])];
          const auto size = static_cast<std::size_t>(block.size);
          const auto offset = static_cast<std::size_t>(block.offset);
          for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < size; ++j) {
              // += : a block may see the same parameter block twice
              jacobian[((row + i) * n) + offset + j] +=
                  block_jacobians[k][(i * size) + j];
            }
          }
        }
      });
}

bool evaluate_blocks_gradient(const ResidualBlocks& blocks,
                              std::span<const double> x,
                              std::span<double> residuals,
                              std::span<double> gradient) {
  const std::span<const ParameterBlockLayout> parameter_blocks =
      blocks.parameter_blocks();
  if (gradient.size() != x.size()) {
    throw std::invalid_argument("residual blocks: wrong size of gradient");
  }
  std::ranges::fill(gradient, 0.0);
  return for_each_block(
      blocks, x, residuals, true,
      [&](std::size_t /*row*/, std::size_t m, std::span<double> r,
          std::span<const int> indices,
          const std::vector<std::vector<double>>& block_jacobians) {
        for (std::size_t k = 0; k < indices.size(); ++k) {
          const ParameterBlockLayout& block =
              parameter_blocks[static_cast<std::size_t>(indices[k])];
          const auto size = static_cast<std::size_t>(block.size);
          const auto offset = static_cast<std::size_t>(block.offset);
          for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < size; ++j) {
              gradient[offset + j] +=
                  block_jacobians[k][(i * size) + j] * r[i];
            }
          }
        }
      });
}

}  // namespace detail

}  // namespace piazzibench
