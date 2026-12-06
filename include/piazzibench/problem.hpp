#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace piazzibench {

// How a block of parameters moves: the parameters of a problem on a
// manifold are its ambient coordinates, and a solver steps in the tangent
// space, as torch-piazzi's piazzi.Manifold.
enum class Manifold : std::uint8_t {
  euclidean,
  // A rigid transform, 16 values: the row-major 4 x 4 matrix
  // [[R, t], [0, 1]], with 6 degrees of freedom. A step (rho, omega)
  // composes on the left, in the world frame, as torch-piazzi's
  // SE3(side="left"): R <- so3_exp(omega) R, t <- so3_exp(omega) t + rho.
  se3_left,
};

// The degrees of freedom of a block of `ambient_size` values on `manifold`.
// Throws std::invalid_argument for a size that the manifold does not have.
[[nodiscard]] int tangent_size(Manifold manifold, int ambient_size);

// A block of parameters: x[offset], ..., x[offset + size - 1], on a
// manifold.
struct ParameterBlockLayout {
  int offset = 0;
  int size = 0;  // ambient size
  Manifold manifold = Manifold::euclidean;
  // Eliminated first by a Schur-complement solver: the points of a bundle
  // adjustment, which no residual block sees two of.
  bool eliminate = false;
};

// The residuals of a sparse problem as blocks, each a function of a few
// blocks of parameters, which lets a solver build sparse normal equations
// (Ceres: one residual block each, and a sparse Schur complement). The
// parameter blocks partition x, in order, and the residuals of the blocks
// follow each other, in order, in the residual vector of the problem.
class ResidualBlocks {
 public:
  ResidualBlocks() = default;
  virtual ~ResidualBlocks() = default;
  ResidualBlocks(const ResidualBlocks&) = delete;
  ResidualBlocks(ResidualBlocks&&) = delete;
  ResidualBlocks& operator=(const ResidualBlocks&) = delete;
  ResidualBlocks& operator=(ResidualBlocks&&) = delete;

  [[nodiscard]] virtual std::span<const ParameterBlockLayout> parameter_blocks()
      const = 0;
  [[nodiscard]] virtual int n_blocks() const = 0;
  // The number of residuals of block `block`.
  [[nodiscard]] virtual int block_size(int block) const = 0;
  // The parameter blocks that block `block` depends on, as indices into
  // parameter_blocks().
  [[nodiscard]] virtual std::span<const int> block_parameters(
      int block) const = 0;
  // The residuals of block `block` (block_size(block) values), where
  // parameters[k] points to the values of parameter block
  // block_parameters(block)[k]; unless `jacobians` is empty, jacobians[k]
  // is null or receives the derivatives with respect to those values,
  // row-major (block_size x size of the parameter block, ambient
  // coordinates). False when the residuals cannot be evaluated there.
  [[nodiscard]] virtual bool evaluate(
      int block, std::span<const double* const> parameters,
      std::span<double> residuals,
      std::span<double* const> jacobians) const = 0;
};

// A nonlinear least-squares problem: minimise 0.5 * ||r(x)||^2 over x in R^n,
// optionally subject to bounds lower <= x <= upper, with r: R^n -> R^m.
//
// This is the solver-independent form that every back end consumes: Ceres,
// Ipopt and the others only see `evaluate`, so a problem is defined once and
// run with any of them. Problems are defined in the library (see
// `autodiff_detail.hpp` for the usual way, from a residual functor templated
// on the scalar type), and looked up by their canonical name, as in
// torch-piazzi.
class LeastSquaresProblem {
 public:
  virtual ~LeastSquaresProblem() = default;

  [[nodiscard]] const std::string& name() const { return m_name; }
  [[nodiscard]] int n_residuals() const { return m_n_residuals; }
  [[nodiscard]] int n_parameters() const {
    return static_cast<int>(m_x0.size());
  }
  [[nodiscard]] std::span<const double> x0() const { return m_x0; }
  // Bounds on x, one per parameter, with -inf and +inf where there is none.
  [[nodiscard]] std::span<const double> lower() const { return m_lower; }
  [[nodiscard]] std::span<const double> upper() const { return m_upper; }
  [[nodiscard]] bool has_bounds() const;

  // The residual blocks of a sparse problem, null for a dense one: a solver
  // that can use them (Ceres) should, since the dense Jacobian of a large
  // sparse problem would not fit in memory.
  [[nodiscard]] virtual const ResidualBlocks* blocks() const {
    return nullptr;
  }
  // Whether a parameter block is on a manifold other than R^n.
  [[nodiscard]] bool has_manifold() const;
  // The degrees of freedom: n_parameters(), less for a problem on a
  // manifold (9 per camera and 3 per point for a bundle adjustment).
  [[nodiscard]] int tangent_size() const;

  // Residuals at x (n_parameters values) into `residuals` (n_residuals
  // values) and, unless `jacobian` is empty, the Jacobian dr/dx into
  // `jacobian`, row-major (n_residuals x n_parameters, as in Ceres).
  // Returns false when r cannot be evaluated at x. Throws
  // std::invalid_argument when a size does not match.
  //
  // Calls are not counted here: back ends go through a CountingEvaluator.
  // A problem with residual blocks gives its dense Jacobian too, but at the
  // cost of n_residuals x n_parameters values.
  [[nodiscard]] bool evaluate(std::span<const double> x,
                              std::span<double> residuals,
                              std::span<double> jacobian = {}) const;

 protected:
  // Empty bounds mean unbounded; otherwise one value per parameter.
  LeastSquaresProblem(std::string name, int n_residuals,
                      std::vector<double> x0, std::vector<double> lower = {},
                      std::vector<double> upper = {});

  LeastSquaresProblem(const LeastSquaresProblem&) = default;
  LeastSquaresProblem(LeastSquaresProblem&&) = default;
  LeastSquaresProblem& operator=(const LeastSquaresProblem&) = default;
  LeastSquaresProblem& operator=(LeastSquaresProblem&&) = default;

 private:
  // Called by `evaluate` once the sizes are checked; `jacobian` is either
  // empty or of size n_residuals * n_parameters.
  [[nodiscard]] virtual bool do_evaluate(std::span<const double> x,
                                         std::span<double> residuals,
                                         std::span<double> jacobian) const = 0;

  std::string m_name;
  int m_n_residuals;
  std::vector<double> m_x0;
  std::vector<double> m_lower;
  std::vector<double> m_upper;
};

}  // namespace piazzibench
