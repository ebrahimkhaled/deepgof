// smallmat.h -- linear algebra for matrices with a few dozen rows. Written out here so that it can run in any thread
// and gives the same answer whatever BLAS R was built with. Matrices are dense and stored by rows.
#ifndef DEEPGOF_SMALLMAT_H
#define DEEPGOF_SMALLMAT_H

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>
#include "simd.h"

namespace dg {

// LU with partial pivoting, the solve that goes with it, and the 1-norm condition estimate of LAPACK's dgecon (the
// estimator of Higham, 1988), because the fitting rules are stated in terms of rcond().
class LU {
 public:
  bool factor(const std::vector<double>& m, int size) {
    n = size; a = m; piv.assign(n, 0);
    anorm = 0.0;
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      for (int i = 0; i < n; ++i) s += std::fabs(a[i * n + j]);
      if (s > anorm || std::isnan(s)) anorm = s;      // a NaN stays, and fails below
    }
    if (!std::isfinite(anorm)) return false;
    for (int k = 0; k < n; ++k) {
      int r = k;
      double big = std::fabs(a[k * n + k]);
      for (int i = k + 1; i < n; ++i) {
        const double v = std::fabs(a[i * n + k]);
        if (v > big) { big = v; r = i; }
      }
      piv[k] = r;
      if (big == 0.0) return false;
      if (r != k) for (int j = 0; j < n; ++j) std::swap(a[k * n + j], a[r * n + j]);
      const double d = 1.0 / a[k * n + k];
      for (int i = k + 1; i < n; ++i) {
        const double l = (a[i * n + k] *= d);
        if (l != 0.0) for (int j = k + 1; j < n; ++j) a[i * n + j] -= l * a[k * n + j];
      }
    }
    return true;
  }

  void solve(std::vector<double>& b) const {
    for (int k = 0; k < n; ++k) if (piv[k] != k) std::swap(b[k], b[piv[k]]);
    lower(b);
    upper(b);
  }

  // estimate of 1 / (|A| |A^-1|) in the 1-norm
  double rcond() const {
    if (n == 0) return 1.0;
    if (anorm == 0.0) return 0.0;
    const double inv = inverse_norm();
    return inv > 0.0 && std::isfinite(inv) ? (1.0 / inv) / anorm : 0.0;
  }

 private:
  int n = 0;
  double anorm = 0.0;
  std::vector<double> a;
  std::vector<int> piv;

  void lower(std::vector<double>& x) const {
    for (int i = 1; i < n; ++i) { double s = x[i]; for (int j = 0; j < i; ++j) s -= a[i * n + j] * x[j]; x[i] = s; }
  }
  void upper(std::vector<double>& x) const {
    for (int i = n - 1; i >= 0; --i) {
      double s = x[i];
      for (int j = i + 1; j < n; ++j) s -= a[i * n + j] * x[j];
      x[i] = s / a[i * n + i];
    }
  }
  void upper_t(std::vector<double>& x) const {
    for (int i = 0; i < n; ++i) { double s = x[i]; for (int j = 0; j < i; ++j) s -= a[j * n + i] * x[j]; x[i] = s / a[i * n + i]; }
  }
  void lower_t(std::vector<double>& x) const {
    for (int i = n - 2; i >= 0; --i) { double s = x[i]; for (int j = i + 1; j < n; ++j) s -= a[j * n + i] * x[j]; x[i] = s; }
  }
  static double asum(const std::vector<double>& x) { double s = 0.0; for (double v : x) s += std::fabs(v); return s; }
  static int imax(const std::vector<double>& x) {
    int k = 0;
    for (int i = 1; i < (int)x.size(); ++i) if (std::fabs(x[i]) > std::fabs(x[k])) k = i;
    return k;
  }

  double inverse_norm() const {
    std::vector<double> x(n, 1.0 / n);
    std::vector<int> sgn(n);
    lower(x); upper(x);
    if (n == 1) return std::fabs(x[0]);
    double est = asum(x);
    for (int i = 0; i < n; ++i) { sgn[i] = x[i] >= 0.0 ? 1 : -1; x[i] = sgn[i]; }
    upper_t(x); lower_t(x);
    int j = imax(x);
    for (int iter = 2; iter <= 5; ++iter) {
      x.assign(n, 0.0); x[j] = 1.0;
      lower(x); upper(x);
      const double old = est;
      est = asum(x);
      bool same = true;
      for (int i = 0; i < n && same; ++i) same = (x[i] >= 0.0 ? 1 : -1) == sgn[i];
      if (same || est <= old) break;
      for (int i = 0; i < n; ++i) { sgn[i] = x[i] >= 0.0 ? 1 : -1; x[i] = sgn[i]; }
      upper_t(x); lower_t(x);
      const int last = j;
      j = imax(x);
      if (x[last] == std::fabs(x[j])) break;
    }
    double s = 1.0;
    for (int i = 0; i < n; ++i) { x[i] = s * (1.0 + (double)i / (n - 1)); s = -s; }
    lower(x); upper(x);
    const double alt = 2.0 * asum(x) / (3.0 * n);
    return alt > est ? alt : est;
  }
};

// Cholesky factor of a symmetric matrix, in place, lower triangle. False if a pivot is not positive.
inline bool cholesky(double* a, int n) {
  for (int i = 0; i < n; ++i) {
    double* ri = a + (std::size_t)i * n;
    for (int j = 0; j < i; ++j) {
      const double* rj = a + (std::size_t)j * n;
      ri[j] = (ri[j] - dot(ri, rj, j)) / rj[j];
    }
    const double d = ri[i] - dot(ri, ri, i);
    if (!(d > 0.0) || !std::isfinite(d)) return false;
    ri[i] = std::sqrt(d);
  }
  return true;
}

// x <- L^-1 x
inline void forward_solve(const double* l, int n, double* x) {
  for (int i = 0; i < n; ++i) x[i] = (x[i] - dot(l + (std::size_t)i * n, x, i)) / l[(std::size_t)i * n + i];
}

// x <- L'^-1 x
inline void backward_solve(const double* l, int n, double* x) {
  for (int i = n - 1; i >= 0; --i) {
    x[i] /= l[(std::size_t)i * n + i];
    for (int j = 0; j < i; ++j) x[j] -= l[(std::size_t)i * n + j] * x[i];
  }
}

// The same for four vectors at once; x has n rows of four numbers.
inline void forward_solve4(const double* l, int n, double* x) {
  for (int i = 0; i < n; ++i) {
    vd a = vload(x + 4 * i), b = vload(x + 4 * i + 2);
    const double* r = l + (std::size_t)i * n;
    for (int j = 0; j < i; ++j) { const vd t = splat(-r[j]); a += t * vload(x + 4 * j); b += t * vload(x + 4 * j + 2); }
    const vd d = splat(1.0 / r[i]);
    vstore(x + 4 * i, a * d); vstore(x + 4 * i + 2, b * d);
  }
}

inline void backward_solve4(const double* l, int n, double* x) {
  for (int i = n - 1; i >= 0; --i) {
    const double* r = l + (std::size_t)i * n;
    const vd d = splat(1.0 / r[i]), a = vload(x + 4 * i) * d, b = vload(x + 4 * i + 2) * d;
    vstore(x + 4 * i, a); vstore(x + 4 * i + 2, b);
    for (int j = 0; j < i; ++j) {
      const vd t = splat(-r[j]);
      vstore(x + 4 * j, vload(x + 4 * j) + t * a); vstore(x + 4 * j + 2, vload(x + 4 * j + 2) + t * b);
    }
  }
}

}  // namespace dg

#endif
