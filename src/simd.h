// simd.h -- four floats or two doubles at a time.
//
// GCC and clang vector types become SSE2, NEON and so on under the default compiler flags, so no machine-specific flag
// is needed. Other compilers get a plain struct with the same operations.
#ifndef DEEPGOF_SIMD_H
#define DEEPGOF_SIMD_H

#include <cmath>
#include <cstddef>
#include <cstring>

namespace dg {

#if (defined(__GNUC__) || defined(__clang__)) && !defined(DEEPGOF_NO_VECTOR)

typedef float vf __attribute__((vector_size(16)));
typedef double vd __attribute__((vector_size(16)));
typedef int vi __attribute__((vector_size(16)));
typedef long long vl __attribute__((vector_size(16)));
typedef unsigned long long vu __attribute__((vector_size(16)));

inline vf splat(float a) { vf v = {a, a, a, a}; return v; }
inline vd splat(double a) { vd v = {a, a}; return v; }
inline vf relu(vf a) {
  const vf zero = {0.0f, 0.0f, 0.0f, 0.0f};
  const vi mask = (vi)(a > zero);
  return (vf)((vi)a & mask);
}
inline vd relu(vd a) {
  const vd zero = {0.0, 0.0};
  const vl mask = (vl)(a > zero);
  return (vd)((vl)a & mask);
}
inline double hsum(vd a) { return a[0] + a[1]; }

// exp(x) for x <= 0. x = k log 2 + r with |r| <= log(2) / 2, a Taylor polynomial for exp(r), and 2^k by its exponent bits.
inline vd exp_negative(vd x) {
  const vd least = splat(-700.0), shift = splat(6755399441055744.0);          // 1.5 * 2^52: the last bits of the sum hold k
  const vl low = (vl)(x < least);
  x = (vd)(((vl)x & ~low) | ((vl)least & low));
  const vd t = x * splat(1.4426950408889634) + shift, k = t - shift;
  const vd r = (x - k * splat(6.93145751953125e-1)) - k * splat(1.42860682030941723212e-6);
  vd p = splat(1.0 / 6227020800.0);
  const double c[13] = {1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0,
                        1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0};
  for (int i = 0; i < 13; ++i) p = p * r + splat(c[i]);
  const vu bias = {1023, 1023};
  return p * (vd)(((vu)t + bias) << 52);
}

// One more term x in a sum of exponentials that is kept as exp(top) * sum
inline void add_exp(vd x, vd& top, vd& sum) {
  const vd one = splat(1.0), zero = splat(0.0), d = x - top;
  const vl up = (vl)(d > zero);
  const vd e = exp_negative((vd)((vl)d ^ ((vl)splat(-0.0) & up)));             // exp(-|d|)
  const vd above = sum * e + one, below = sum + e;
  sum = (vd)(((vl)above & up) | ((vl)below & ~up));
  top = (vd)(((vl)x & up) | ((vl)top & ~up));
}
inline vd larger(vd a, vd b) { const vl m = (vl)(a > b); return (vd)(((vl)a & m) | ((vl)b & ~m)); }

#else

struct vf {
  float v[4];
  vf& operator+=(const vf& b) { for (int i = 0; i < 4; ++i) v[i] += b.v[i]; return *this; }
};
struct vd {
  double v[2];
  vd& operator+=(const vd& b) { v[0] += b.v[0]; v[1] += b.v[1]; return *this; }
};
inline vf operator+(vf a, const vf& b) { a += b; return a; }
inline vd operator+(vd a, const vd& b) { a += b; return a; }
inline vf operator*(vf a, const vf& b) { for (int i = 0; i < 4; ++i) a.v[i] *= b.v[i]; return a; }
inline vd operator*(vd a, const vd& b) { a.v[0] *= b.v[0]; a.v[1] *= b.v[1]; return a; }
inline vf splat(float a) { vf r; for (int i = 0; i < 4; ++i) r.v[i] = a; return r; }
inline vd splat(double a) { vd r; r.v[0] = r.v[1] = a; return r; }
inline vf relu(vf a) { for (int i = 0; i < 4; ++i) if (!(a.v[i] > 0.0f)) a.v[i] = 0.0f; return a; }
inline vd relu(vd a) { for (int i = 0; i < 2; ++i) if (!(a.v[i] > 0.0)) a.v[i] = 0.0; return a; }
inline double hsum(const vd& a) { return a.v[0] + a.v[1]; }
inline void add_exp(const vd& x, vd& top, vd& sum) {
  for (int i = 0; i < 2; ++i) {
    const double d = x.v[i] - top.v[i];
    if (d > 0.0) { sum.v[i] = sum.v[i] * std::exp(-d) + 1.0; top.v[i] = x.v[i]; }
    else sum.v[i] += std::exp(d);
  }
}
inline vd larger(vd a, const vd& b) { for (int i = 0; i < 2; ++i) if (!(a.v[i] > b.v[i])) a.v[i] = b.v[i]; return a; }

#endif

inline vf vload(const float* p) { vf v; std::memcpy(&v, p, sizeof(v)); return v; }
inline vd vload(const double* p) { vd v; std::memcpy(&v, p, sizeof(v)); return v; }
inline void vstore(float* p, const vf& v) { std::memcpy(p, &v, sizeof(v)); }
inline void vstore(double* p, const vd& v) { std::memcpy(p, &v, sizeof(v)); }

// sum_i a_i b_i
inline double dot(const double* a, const double* b, std::size_t n) {
  vd s0 = splat(0.0), s1 = s0, s2 = s0, s3 = s0;
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 += vload(a + i) * vload(b + i);
    s1 += vload(a + i + 2) * vload(b + i + 2);
    s2 += vload(a + i + 4) * vload(b + i + 4);
    s3 += vload(a + i + 6) * vload(b + i + 6);
  }
  double s = hsum((s0 + s1) + (s2 + s3));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// y += a x
inline void axpy(double a, const double* x, double* y, std::size_t n) {
  const vd va = splat(a);
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    vstore(y + i, vload(y + i) + va * vload(x + i));
    vstore(y + i + 2, vload(y + i + 2) + va * vload(x + i + 2));
  }
  for (; i < n; ++i) y[i] += a * x[i];
}

// Products of matrices are made of panels: four columns side by side, row after row. The last panel of a matrix is filled
// up with columns that nobody reads. This adds A'B to out (4 x 4, rows `stride` apart) for two panels of len rows. All
// columns of B go through the same steps, so that equal columns give equal results to the last digit.
inline void cross4(const double* a, const double* b, std::size_t len, double* out, std::size_t stride) {
  const vd z = splat(0.0);
  vd p0 = z, p1 = z, p2 = z, p3 = z, q0 = z, q1 = z, q2 = z, q3 = z;
  for (std::size_t l = 0; l < len; ++l, a += 4, b += 4) {
    const vd x = vload(b), y = vload(b + 2);
    vd s = splat(a[0]); p0 += s * x; q0 += s * y;
    s = splat(a[1]); p1 += s * x; q1 += s * y;
    s = splat(a[2]); p2 += s * x; q2 += s * y;
    s = splat(a[3]); p3 += s * x; q3 += s * y;
  }
  vstore(out, vload(out) + p0); vstore(out + 2, vload(out + 2) + q0); out += stride;
  vstore(out, vload(out) + p1); vstore(out + 2, vload(out + 2) + q1); out += stride;
  vstore(out, vload(out) + p2); vstore(out + 2, vload(out + 2) + q2); out += stride;
  vstore(out, vload(out) + p3); vstore(out + 2, vload(out + 2) + q3);
}

// Sums over a table. For each of len rows t holds K times four numbers, one set of four for each category, and y the
// categories of four outcome vectors. Adds to out (4 x 4, number by outcome vector) the sums of the numbers that the
// categories pick. Again all outcome vectors go through the same steps.
inline void pick4(const double* t, int K, const unsigned char* y, std::size_t len, double* out) {
  const vd z = splat(0.0);
  vd a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z;
  for (std::size_t l = 0; l < len; ++l, t += 4 * K, y += 4) {
    const double* p = t + 4 * y[0]; a0 += vload(p); b0 += vload(p + 2);
    p = t + 4 * y[1]; a1 += vload(p); b1 += vload(p + 2);
    p = t + 4 * y[2]; a2 += vload(p); b2 += vload(p + 2);
    p = t + 4 * y[3]; a3 += vload(p); b3 += vload(p + 2);
  }
  double s[16];
  vstore(s, a0); vstore(s + 2, b0); vstore(s + 4, a1); vstore(s + 6, b1);
  vstore(s + 8, a2); vstore(s + 10, b2); vstore(s + 12, a3); vstore(s + 14, b3);
  for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) out[4 * r + c] += s[4 * c + r];
}

// The same for many outcome vectors. A few rows have only K^rows combinations of categories. The sums for all of them are
// worked out first, and then every outcome vector needs a single addition. code[v] is the number of the combination in
// outcome vector v, with the first row as the last digit. Adds to out, four numbers for each outcome vector; `sums` is working
// memory.
inline void pick_runs(const double* t, int K, int rows, const unsigned short* code, std::size_t vectors, double* sums, double* out) {
  std::memcpy(sums, t, 4 * K * sizeof(double));
  for (std::size_t size = K; --rows > 0; size *= K) {
    t += 4 * K;
    for (int k = K - 1; k >= 0; --k) {                           // category 0 last, because it overwrites the old sums
      const vd a = vload(t + 4 * k), b = vload(t + 4 * k + 2);
      double* to = sums + 4 * k * size;
      for (std::size_t c = 0; c < 4 * size; c += 4) { vstore(to + c, vload(sums + c) + a); vstore(to + c + 2, vload(sums + c + 2) + b); }
    }
  }
  for (std::size_t v = 0; v < vectors; ++v, out += 4) {
    const double* s = sums + 4 * (std::size_t)code[v];
    vstore(out, vload(out) + vload(s)); vstore(out + 2, vload(out + 2) + vload(s + 2));
  }
}

}  // namespace dg

#endif
