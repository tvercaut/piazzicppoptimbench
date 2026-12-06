#pragma once

// Bundle adjustment in the large (src/bal.cpp): reading a BAL file and the
// problem it defines, for the registry and the tests.

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "piazzibench/problem.hpp"

namespace piazzibench::detail {

// The contents of a BAL file: per camera BAL's 9 parameters (a rotation
// vector, a translation, the focal length and two radial distortion
// coefficients), per point its 3 coordinates, and per observation the
// camera, the point and the 2 coordinates of its pixel.
struct BalData {
  int n_cameras = 0;
  int n_points = 0;
  std::vector<double> cameras;       // 9 per camera
  std::vector<double> points;        // 3 per point
  std::vector<int> camera_indices;   // one per observation
  std::vector<int> point_indices;    // one per observation
  std::vector<double> observations;  // 2 per observation

  [[nodiscard]] int n_observations() const {
    return static_cast<int>(camera_indices.size());
  }
};

// Reads a BAL file, compressed with bzip2 (as BAL distributes them) or
// plain text. Throws std::runtime_error when it cannot be read or is not a
// valid BAL file.
[[nodiscard]] BalData read_bal(const std::filesystem::path& path);

// The bundle adjustment of `data`, under `name`, as torch-piazzi defines it:
// per camera a pose on SE(3) (16 values, Manifold::se3_left) and its three
// intrinsics, then the points (eliminated first by a Schur solver), with
// one residual block of 2 residuals per observation.
[[nodiscard]] std::shared_ptr<const LeastSquaresProblem> make_bal_problem(
    std::string name, const BalData& data);

// The folder of the downloaded datasets: PIAZZIBENCH_DATA_DIR if it is set,
// otherwise data/downloads/ of the source tree this library was built from.
[[nodiscard]] std::filesystem::path data_dir();

}  // namespace piazzibench::detail
