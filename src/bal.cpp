// Bundle adjustment problems from the Bundle Adjustment in the Large (BAL)
// datasets: "bal.ladybug_49", ..., as torch-piazzi's
// src/piazzi/benchmark/_bal.py (commit 235c2c0).
//
// Agarwal, Snavely, Seitz and Szeliski, Bundle Adjustment in the Large, ECCV
// 2010 (https://grail.cs.washington.edu/projects/bal/). The files are read
// from data_dir()/bal/, under BAL's (and torch-piazzi's) names; they are
// not downloaded here: scripts/download_bal.cmake does it (data/README.md).
//
// The parameters are those of torch-piazzi: per camera its pose in SE(3),
// stored as the 4 x 4 rigid transform that maps world coordinates to camera
// coordinates (16 values, row-major), and its three intrinsics (focal
// length and two radial distortion coefficients), then the 3D points: 19
// values per camera, then 3 per point. A bundle adjustment has no certified
// minimum: runs are scored against the lowest cost known.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <bzlib.h>
#include <ceres/jet.h>

#include "piazzibench/bal_detail.hpp"
#include "piazzibench/benchmark.hpp"
#include "piazzibench/benchmark_detail.hpp"
#include "piazzibench/blocks_detail.hpp"
#include "piazzibench/manifold_detail.hpp"

namespace piazzibench::detail {

namespace {

constexpr std::string_view reference =
    "Agarwal, Snavely, Seitz and Szeliski, Bundle Adjustment in the Large, "
    "ECCV 2010";

struct BalEntry {
  std::string_view name;    // without "bal."
  std::string_view family;  // BAL's folder
  int cameras;
  int points;
  // The lowest cost known from BAL's initial guess, 0.5 |r|^2 without a
  // robust loss, from torch-piazzi's BEST_KNOWN_COSTS (see the comments
  // there for how each was found).
  double best_known_cost;
};

// torch-piazzi's PROBLEMS, in its order: the five of its slow tier, then
// the three large ones.
constexpr std::array bal_entries{
    BalEntry{"ladybug_49", "ladybug", 49, 7776, 13344.30081},
    BalEntry{"ladybug_73", "ladybug", 73, 11032, 17099.47197},
    BalEntry{"trafalgar_21", "trafalgar", 21, 11315, 30378.63580},
    BalEntry{"trafalgar_50", "trafalgar", 50, 20431, 51609.14105},
    BalEntry{"dubrovnik_16", "dubrovnik", 16, 22106, 18033.90348},
    BalEntry{"dubrovnik_88", "dubrovnik", 88, 64298, 288345.8975},
    BalEntry{"ladybug_138", "ladybug", 138, 19878, 59386.90873},
    BalEntry{"venice_52", "venice", 52, 64053, 247060.1309},
};

constexpr int camera_size = 19;  // 16 for the pose, 3 intrinsics
constexpr int pose_size = 16;
constexpr int intrinsics_size = 3;
constexpr int point_size = 3;
constexpr int bal_camera_size = 9;  // a camera in a BAL file

// The residual of one observation, as torch-piazzi's observation_residual:
// the point X seen by the camera with pose T and intrinsics (f, k1, k2) is
// projected to p = -P[:2] / P[2] with P = R X + t, and then to
// f (1 + k1 |p|^2 + k2 |p|^4) p, less the observed pixel.
template <typename T>
void reprojection_residual(const T* pose, const T* intrinsics, const T* point,
                           const double* pixel, T* residual) {
  std::array<T, 3> p;
  for (std::size_t i = 0; i < 3; ++i) {
    p[i] = (pose[4 * i] * point[0]) + (pose[(4 * i) + 1] * point[1]) +
           (pose[(4 * i) + 2] * point[2]) + pose[(4 * i) + 3];
  }
  const T px = -p[0] / p[2];
  const T py = -p[1] / p[2];
  const T n = (px * px) + (py * py);
  const T scale =
      intrinsics[0] * (1.0 + (intrinsics[1] * n) + (intrinsics[2] * n * n));
  residual[0] = (scale * px) - pixel[0];
  residual[1] = (scale * py) - pixel[1];
}

class BalProblem final : public LeastSquaresProblem, public ResidualBlocks {
 public:
  BalProblem(std::string name, const BalData& data)
      : LeastSquaresProblem(std::move(name), 2 * data.n_observations(),
                            initial_vector(data)),
        m_n_cameras(data.n_cameras),
        m_observations(data.observations) {
    for (int c = 0; c < data.n_cameras; ++c) {
      m_parameter_blocks.push_back({
          .offset = camera_size * c,
          .size = pose_size,
          .manifold = Manifold::se3_left,
      });
      m_parameter_blocks.push_back({
          .offset = (camera_size * c) + pose_size,
          .size = intrinsics_size,
      });
    }
    for (int p = 0; p < data.n_points; ++p) {
      m_parameter_blocks.push_back({
          .offset = (camera_size * data.n_cameras) + (point_size * p),
          .size = point_size,
          .eliminate = true,
      });
    }
    m_block_parameters.reserve(3 * data.camera_indices.size());
    for (std::size_t i = 0; i < data.camera_indices.size(); ++i) {
      const int camera = data.camera_indices[i];
      m_block_parameters.push_back(2 * camera);
      m_block_parameters.push_back((2 * camera) + 1);
      m_block_parameters.push_back((2 * m_n_cameras) + data.point_indices[i]);
    }
  }

  [[nodiscard]] const ResidualBlocks* blocks() const override { return this; }

  [[nodiscard]] std::span<const ParameterBlockLayout> parameter_blocks()
      const override {
    return m_parameter_blocks;
  }
  [[nodiscard]] int n_blocks() const override {
    return static_cast<int>(m_observations.size() / 2);
  }
  [[nodiscard]] int block_size(int /*block*/) const override { return 2; }
  [[nodiscard]] std::span<const int> block_parameters(
      int block) const override {
    return std::span(m_block_parameters)
        .subspan(3 * static_cast<std::size_t>(block), 3);
  }

  [[nodiscard]] bool evaluate(
      int block, std::span<const double* const> parameters,
      std::span<double> residuals,
      std::span<double* const> jacobians) const override {
    const double* pixel = &m_observations[2 * static_cast<std::size_t>(block)];
    if (jacobians.empty() || (jacobians[0] == nullptr &&
                              jacobians[1] == nullptr &&
                              jacobians[2] == nullptr)) {
      reprojection_residual(parameters[0], parameters[1], parameters[2],
                            pixel, residuals.data());
      return true;
    }
    // Forward-mode differentiation in one pass: 16 + 3 + 3 derivatives.
    constexpr int n = pose_size + intrinsics_size + point_size;
    using Jet = ceres::Jet<double, n>;
    std::array<Jet, n> x;
    const std::array sizes{pose_size, intrinsics_size, point_size};
    int seed = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      for (int j = 0; j < sizes[k]; ++j, ++seed) {
        x[static_cast<std::size_t>(seed)] = Jet(parameters[k][j], seed);
      }
    }
    std::array<Jet, 2> r;
    reprojection_residual(x.data(), &x[pose_size],
                          &x[pose_size + intrinsics_size], pixel, r.data());
    seed = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      for (int j = 0; j < sizes[k]; ++j, ++seed) {
        if (jacobians[k] == nullptr) {
          continue;
        }
        for (int i = 0; i < 2; ++i) {
          jacobians[k][(i * sizes[k]) + j] =
              r[static_cast<std::size_t>(i)].v[seed];
        }
      }
    }
    residuals[0] = r[0].a;
    residuals[1] = r[1].a;
    return true;
  }

 private:
  [[nodiscard]] bool do_evaluate(std::span<const double> x,
                                 std::span<double> residuals,
                                 std::span<double> jacobian) const override {
    return evaluate_blocks(*this, x, residuals, jacobian);
  }

  // The ambient vector of BAL's initial guess, as torch-piazzi's
  // initial_vector: per camera its pose (the rotation from BAL's rotation
  // vector, the translation) and intrinsics, then the points.
  static std::vector<double> initial_vector(const BalData& data) {
    std::vector<double> x;
    x.reserve((camera_size * static_cast<std::size_t>(data.n_cameras)) +
              data.points.size());
    for (int c = 0; c < data.n_cameras; ++c) {
      const double* camera =
          &data.cameras[bal_camera_size * static_cast<std::size_t>(c)];
      const Matrix3<double> r = so3_exp(camera);
      for (std::size_t i = 0; i < 3; ++i) {
        x.insert(x.end(),
                 {r[3 * i], r[(3 * i) + 1], r[(3 * i) + 2], camera[3 + i]});
      }
      x.insert(x.end(), {0.0, 0.0, 0.0, 1.0, camera[6], camera[7], camera[8]});
    }
    std::ranges::copy(data.points, std::back_inserter(x));
    return x;
  }

  int m_n_cameras;
  std::vector<double> m_observations;
  std::vector<ParameterBlockLayout> m_parameter_blocks;
  std::vector<int> m_block_parameters;  // 3 per observation
};

// The whole content of a file.
std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + path.string());
  }
  return {std::istreambuf_iterator<char>(in),
          std::istreambuf_iterator<char>()};
}

// The decompressed content of bzip2 data, of one stream or several
// concatenated ones (as pbzip2 writes).
std::string bunzip2(std::string_view compressed, const std::string& what) {
  std::string out;
  std::array<char, std::size_t{1} << 16U> chunk{};
  std::size_t used = 0;
  while (used < compressed.size()) {
    bz_stream stream{};
    if (BZ2_bzDecompressInit(&stream, 0, 0) != BZ_OK) {
      throw std::runtime_error("cannot decompress " + what);
    }
    // bzip2 takes non-const pointers but does not write through next_in.
    const std::string_view rest = compressed.substr(used);
    stream.next_in = const_cast<char*>(rest.data());  // NOLINT
    stream.avail_in = static_cast<unsigned>(rest.size());
    int status = BZ_OK;
    while (status == BZ_OK) {
      stream.next_out = chunk.data();
      stream.avail_out = static_cast<unsigned>(chunk.size());
      status = BZ2_bzDecompress(&stream);
      out.append(chunk.data(), chunk.size() - stream.avail_out);
      if (status == BZ_OK && stream.avail_in == 0 && stream.avail_out != 0) {
        status = BZ_UNEXPECTED_EOF;  // the data ends inside a stream
      }
    }
    used += rest.size() - stream.avail_in;
    BZ2_bzDecompressEnd(&stream);
    if (status != BZ_STREAM_END) {
      throw std::runtime_error(what + " is not valid bzip2 data (error " +
                               std::to_string(status) + ")");
    }
  }
  return out;
}

// Reads numbers from the text of a BAL file, in order.
class Tokens {
 public:
  Tokens(const std::string& text, std::string what)
      : m_next(text.c_str()),
        m_end(text.c_str() + text.size()),
        m_what(std::move(what)) {}

  // A finite number. strtod also reads "nan" and "inf", which no BAL file
  // has; an underflow to a subnormal number or 0 is a valid value.
  double number() {
    char* end = nullptr;
    const double value = std::strtod(m_next, &end);
    if (end == m_next || !std::isfinite(value)) {
      throw invalid();
    }
    m_next = end;
    return value;
  }

  // An integer in [0, limit), checked before the conversion to int, which
  // is undefined for a double out of its range.
  int index(int limit) {
    const double value = number();
    if (value < 0.0 || value >= static_cast<double>(limit) ||
        std::floor(value) != value) {
      throw invalid();
    }
    return static_cast<int>(value);
  }

  // Whether only white space is left (up to the real end of the text, not
  // to a NUL inside it).
  [[nodiscard]] bool at_end() const {
    return std::string_view(m_next, static_cast<std::size_t>(m_end - m_next))
               .find_first_not_of(" \t\r\n") == std::string_view::npos;
  }

  // The number of characters left to read.
  [[nodiscard]] std::size_t left() const {
    return static_cast<std::size_t>(m_end - m_next);
  }

  [[nodiscard]] std::runtime_error invalid() const {
    return std::runtime_error(m_what + " is not a valid BAL file");
  }

 private:
  const char* m_next;
  const char* m_end;
  std::string m_what;
};

// The value of an environment variable, empty when it is not set.
std::string environment(const char* name) {
#ifdef _MSC_VER
  char* value = nullptr;
  std::size_t size = 0;
  if (_dupenv_s(&value, &size, name) != 0 || value == nullptr) {
    return {};
  }
  std::string copy(value);
  std::free(value);  // NOLINT(cppcoreguidelines-no-malloc): _dupenv_s's
  return copy;
#else
  const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return value == nullptr ? std::string() : std::string(value);
#endif
}

BenchmarkProblem build_bal(const BalEntry& entry,
                           const ProblemParameters& given) {
  const std::string name = "bal." + std::string(entry.name);
  const ProblemParameters parameters = with_defaults(name, {}, given);
  const std::string file = "problem-" + std::to_string(entry.cameras) + "-" +
                           std::to_string(entry.points) + "-pre.txt.bz2";
  const std::filesystem::path path = data_dir() / "bal" / file;
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error(
        name + ": " + path.string() +
        " not found; download it with cmake -DPROBLEMS=" +
        std::string(entry.name) + " -P scripts/download_bal.cmake " +
        "(see data/README.md)");
  }
  const BalData data = read_bal(path);
  if (data.n_cameras != entry.cameras || data.n_points != entry.points) {
    throw std::runtime_error("BAL dimensions in " + file +
                             " do not match " + name);
  }
  std::string family(entry.family);
  family[0] = static_cast<char>(family[0] - 'a' + 'A');
  BenchmarkProblem problem{
      .problem = make_bal_problem(name, data),
      .title = "Bundle adjustment in the large, " + family + " " +
               std::to_string(entry.cameras) + ": " +
               std::to_string(entry.points) + " points",
      .starts = {},
      .x_star = std::nullopt,
      .optimal_cost = std::nullopt,
      .best_known_cost = entry.best_known_cost,
      .parameters = parameters,
      .reference = std::string(reference),
      .large_parameters = true,
  };
  const std::span<const double> x0 = problem.problem->x0();
  problem.starts.emplace_back(x0.begin(), x0.end());
  return problem;
}

}  // namespace

BalData read_bal(const std::filesystem::path& path) {
  const std::string what = path.string();
  std::string text = read_file(path);
  if (text.starts_with("BZh")) {
    text = bunzip2(text, what);
  }
  Tokens tokens(text, what);
  BalData data;
  constexpr int limit = std::numeric_limits<int>::max();
  data.n_cameras = tokens.index(limit);
  data.n_points = tokens.index(limit);
  const int n_observations = tokens.index(limit);
  if (data.n_cameras == 0 || data.n_points == 0 || n_observations == 0) {
    throw std::runtime_error(what + " is an empty BAL problem");
  }
  // The header is checked before anything is allocated from it: the sizes
  // of the problem (19 values per camera and 3 per point, 2 residuals per
  // observation) must fit an int, and the text must be long enough for the
  // values it announces, each at least a digit and a separator.
  const auto cameras = static_cast<std::int64_t>(data.n_cameras);
  const auto points = static_cast<std::int64_t>(data.n_points);
  const auto observations64 = static_cast<std::int64_t>(n_observations);
  const std::int64_t values =
      (4 * observations64) + (bal_camera_size * cameras) +
      (point_size * points);
  if ((camera_size * cameras) + (point_size * points) > limit ||
      2 * observations64 > limit ||
      2 * values > static_cast<std::int64_t>(tokens.left()) + 1) {
    throw std::runtime_error(what + " is not a valid BAL file: its header" +
                             " announces more than it holds");
  }
  const auto observations = static_cast<std::size_t>(n_observations);
  data.camera_indices.reserve(observations);
  data.point_indices.reserve(observations);
  data.observations.reserve(2 * observations);
  for (std::size_t i = 0; i < observations; ++i) {
    data.camera_indices.push_back(tokens.index(data.n_cameras));
    data.point_indices.push_back(tokens.index(data.n_points));
    data.observations.push_back(tokens.number());
    data.observations.push_back(tokens.number());
  }
  data.cameras.resize(bal_camera_size *
                      static_cast<std::size_t>(data.n_cameras));
  for (double& value : data.cameras) {
    value = tokens.number();
  }
  data.points.resize(point_size * static_cast<std::size_t>(data.n_points));
  for (double& value : data.points) {
    value = tokens.number();
  }
  if (!tokens.at_end()) {
    throw std::runtime_error(what + " has more values than its header says");
  }
  return data;
}

std::shared_ptr<const LeastSquaresProblem> make_bal_problem(
    std::string name, const BalData& data) {
  return std::make_shared<BalProblem>(std::move(name), data);
}

std::filesystem::path data_dir() {
  const std::string dir = environment("PIAZZIBENCH_DATA_DIR");
  return dir.empty() ? std::filesystem::path(PIAZZIBENCH_DEFAULT_DATA_DIR)
                     : std::filesystem::path(dir);
}

std::vector<RegisteredProblem> bal_problems() {
  std::vector<RegisteredProblem> problems;
  problems.reserve(bal_entries.size());
  for (const BalEntry& entry : bal_entries) {
    problems.push_back({
        .name = "bal." + std::string(entry.name),
        .build = [&entry](const ProblemParameters& given) {
          return build_bal(entry, given);
        },
    });
  }
  return problems;
}

}  // namespace piazzibench::detail
