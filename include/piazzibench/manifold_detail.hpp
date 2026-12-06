#pragma once

// The manifolds of `Manifold` (problem.hpp) as templated functions, called
// with doubles and with Ceres' Jets (for the Jacobians of Ceres' manifolds),
// as torch-piazzi's src/piazzi/_manifolds.py (commit 235c2c0) defines them.

#include <array>
#include <cmath>
#include <cstddef>

namespace piazzibench::detail {

// Below this theta^2 the exponential uses its series, as torch-piazzi's
// _SMALL_THETA2: their truncation error is below double rounding.
inline constexpr double small_theta2 = 1e-2;
// Below this sin^2 (and for cos > 0) the logarithm uses its series, as
// torch-piazzi's _SMALL_SIN2.
inline constexpr double small_sin2 = 1e-3;

// Taylor coefficients, in powers of theta^2, of A = sin(t) / t and
// B = (1 - cos(t)) / t^2 in so3_exp, and of asin(s) / s in powers of s^2 in
// the logarithm, as torch-piazzi's _SERIES and _ASIN_SERIES.
inline constexpr std::array exp_a_series{
    1.0, -1.0 / 6, 1.0 / 120, -1.0 / 5040, 1.0 / 362880,
};
inline constexpr std::array exp_b_series{
    1.0 / 2, -1.0 / 24, 1.0 / 720, -1.0 / 40320, 1.0 / 3628800,
};
inline constexpr std::array asin_series{
    1.0, 1.0 / 6, 3.0 / 40, 5.0 / 112, 35.0 / 1152, 63.0 / 2816,
};

// A row-major 3 x 3 matrix.
template <typename T>
using Matrix3 = std::array<T, 9>;

// The polynomial sum_k coefficients[k] z^k.
template <typename T, std::size_t N>
T horner(const std::array<double, N>& coefficients, const T& z) {
  T out = T(coefficients[N - 1]);
  for (std::size_t k = N - 1; k-- > 0;) {
    out = (out * z) + coefficients[k];
  }
  return out;
}

// so3_exp(omega) = I + A K + B K^2, with K = hat(omega), A = sin(t) / t and
// B = (1 - cos(t)) / t^2, as torch-piazzi's so3_exp (Rodrigues' formula).
template <typename T>
Matrix3<T> so3_exp(const T* omega) {
  using std::sin;
  using std::sqrt;
  const T theta2 =
      (omega[0] * omega[0]) + (omega[1] * omega[1]) + (omega[2] * omega[2]);
  T a;
  T b;
  if (theta2 < small_theta2) {
    a = horner(exp_a_series, theta2);
    b = horner(exp_b_series, theta2);
  } else {
    const T theta = sqrt(theta2);
    const T half = sin(0.5 * theta);
    a = sin(theta) / theta;
    b = 2.0 * half * half / theta2;
  }
  const Matrix3<T> k{
      T(0.0), -omega[2], omega[1],   //
      omega[2], T(0.0), -omega[0],   //
      -omega[1], omega[0], T(0.0),
  };
  Matrix3<T> r;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      T k2 = T(0.0);
      for (std::size_t l = 0; l < 3; ++l) {
        k2 += k[(3 * i) + l] * k[(3 * l) + j];
      }
      r[(3 * i) + j] = (a * k[(3 * i) + j]) + (b * k2) + (i == j ? 1.0 : 0.0);
    }
  }
  return r;
}

// a b
template <typename T>
Matrix3<T> multiply(const Matrix3<T>& a, const Matrix3<T>& b) {
  Matrix3<T> c;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      c[(3 * i) + j] = (a[(3 * i)] * b[j]) + (a[(3 * i) + 1] * b[3 + j]) +
                       (a[(3 * i) + 2] * b[6 + j]);
    }
  }
  return c;
}

// a^T b
template <typename T>
Matrix3<T> multiply_transposed(const Matrix3<T>& a, const Matrix3<T>& b) {
  Matrix3<T> c;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      c[(3 * i) + j] = (a[i] * b[j]) + (a[3 + i] * b[3 + j]) +
                       (a[6 + i] * b[6 + j]);
    }
  }
  return c;
}

// One Newton-Schulz step of the polar decomposition, m - 0.5 m (m^T m - I),
// which keeps a rotation orthogonal to working precision over the updates
// without changing the derivative of plus at delta = 0; m unchanged when it
// equals r, the rotation it was composed from, so that plus(x, 0) is x
// exactly. As torch-piazzi's _orthonormalise.
template <typename T>
Matrix3<T> orthonormalise(const Matrix3<T>& m, const Matrix3<T>& r) {
  bool unchanged = true;
  for (std::size_t k = 0; k < 9; ++k) {
    unchanged = unchanged && m[k] == r[k];
  }
  if (unchanged) {
    return m;
  }
  Matrix3<T> e = multiply_transposed(m, m);
  for (std::size_t k = 0; k < 9; k += 4) {
    e[k] -= 1.0;
  }
  const Matrix3<T> correction = multiply(m, e);
  Matrix3<T> out;
  for (std::size_t k = 0; k < 9; ++k) {
    out[k] = m[k] - (0.5 * correction[k]);
  }
  return out;
}

// Manifold::se3_left: x (16 values, row-major [[R, t], [0, 1]]) plus
// delta = (rho, omega), as torch-piazzi's SE3(side="left") with its default
// "decoupled" retraction: R <- so3_exp(omega) R, t <- so3_exp(omega) t + rho,
// then one Newton-Schulz step on R.
template <typename T>
void se3_left_plus(const T* x, const T* delta, T* x_plus_delta) {
  const Matrix3<T> d = so3_exp(delta + 3);
  const Matrix3<T> r{x[0], x[1], x[2], x[4], x[5], x[6], x[8], x[9], x[10]};
  const Matrix3<T> rotated = orthonormalise(multiply(d, r), r);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      x_plus_delta[(4 * i) + j] = rotated[(3 * i) + j];
    }
    x_plus_delta[(4 * i) + 3] = (d[3 * i] * x[3]) + (d[(3 * i) + 1] * x[7]) +
                                (d[(3 * i) + 2] * x[11]) + delta[i];
  }
  for (std::size_t j = 12; j < 16; ++j) {
    x_plus_delta[j] = x[j];
  }
}

// The inverse of se3_left_plus near x: (rho, omega) such that y is x plus
// it, from the increment y x^-1 = [[dR, dt], [0, 1]]: rho = dt and omega =
// so3_log(dR), as torch-piazzi's SE3.minus (without its branch for angles
// near pi, which a solver's steps never reach).
template <typename T>
void se3_left_minus(const T* y, const T* x, T* y_minus_x) {
  using std::atan2;
  using std::sqrt;
  const Matrix3<T> rx{x[0], x[1], x[2], x[4], x[5], x[6], x[8], x[9], x[10]};
  const Matrix3<T> ry{y[0], y[1], y[2], y[4], y[5], y[6], y[8], y[9], y[10]};
  // dR = Ry Rx^T: entry (i, j) is row i of Ry dotted with row j of Rx.
  Matrix3<T> d;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      d[(3 * i) + j] = (ry[3 * i] * rx[3 * j]) +
                       (ry[(3 * i) + 1] * rx[(3 * j) + 1]) +
                       (ry[(3 * i) + 2] * rx[(3 * j) + 2]);
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    y_minus_x[i] = y[(4 * i) + 3] - ((d[3 * i] * x[3]) +
                                     (d[(3 * i) + 1] * x[7]) +
                                     (d[(3 * i) + 2] * x[11]));
  }
  // sin(theta) times the axis
  const std::array<T, 3> v{
      0.5 * (d[7] - d[5]), 0.5 * (d[2] - d[6]), 0.5 * (d[3] - d[1]),
  };
  const T cos = 0.5 * (d[0] + d[4] + d[8] - 1.0);
  const T s2 = (v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]);
  T factor;
  if (s2 < small_sin2 && cos > 0.0) {
    // asin(s) / s in powers of s^2
    factor = horner(asin_series, s2);
  } else {
    const T sin = sqrt(s2);
    factor = atan2(sin, cos) / sin;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    y_minus_x[3 + i] = factor * v[i];
  }
}

}  // namespace piazzibench::detail
