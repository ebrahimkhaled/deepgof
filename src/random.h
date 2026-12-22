// random.h -- the uniform numbers of the test, and the normal quantile function.
//
// Every number is a function of (seed, kind, number of the simulated outcome, attempt, row) through the counter-based generator
// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, 2011). Outcomes can then be simulated in any order and on any number of threads
// with the same result, and the first 199 of a run with 999 are those of a run with 199.
#ifndef DEEPGOF_RANDOM_H
#define DEEPGOF_RANDOM_H

#include <cmath>
#include <cstdint>

namespace dg {

enum DrawKind { DRAW_RESPONSE = 0, DRAW_RESIDUAL = 1 };

inline void philox4x32(const std::uint32_t ctr[4], const std::uint32_t key[2], std::uint32_t out[4]) {
  std::uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3], k0 = key[0], k1 = key[1];
  for (int r = 0; r < 10; ++r) {
    const std::uint64_t a = (std::uint64_t)0xD2511F53u * c0, b = (std::uint64_t)0xCD9E8D57u * c2;
    const std::uint32_t n0 = (std::uint32_t)(b >> 32) ^ c1 ^ k0, n2 = (std::uint32_t)(a >> 32) ^ c3 ^ k1;
    c1 = (std::uint32_t)b; c3 = (std::uint32_t)a; c0 = n0; c2 = n2;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// n uniforms on [0, 1) with 53 bits each
inline void uniforms(std::uint32_t seed, DrawKind kind, int number, int attempt, int n, double* u) {
  const std::uint32_t key[2] = {seed, 0x64676F66u};
  std::uint32_t ctr[4] = {0u, (std::uint32_t)number, (std::uint32_t)attempt, (std::uint32_t)kind}, x[4];
  for (int i = 0; i < n; i += 2) {
    ctr[0] = (std::uint32_t)(i / 2);
    philox4x32(ctr, key, x);
    u[i] = ((x[0] >> 5) * 67108864.0 + (x[1] >> 6)) / 9007199254740992.0;
    if (i + 1 < n) u[i + 1] = ((x[2] >> 5) * 67108864.0 + (x[3] >> 6)) / 9007199254740992.0;
  }
}

// standard normal quantile, algorithm AS 241 of Wichura (1988)
inline double normal_quantile(double p) {
  const double q = p - 0.5;
  if (std::fabs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r
                    + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r
                 + 133.14166789178437745) * r + 3.387132872796366608)
             / (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r
                    + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                 + 42.313330701600911252) * r + 1.0);
  }
  double r = std::sqrt(-std::log(q < 0.0 ? p : 1.0 - p)), v;
  if (r <= 5.0) {
    r -= 1.6;
    v = (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
             + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r
          + 4.6303378461565452959) * r + 1.42343711074968357734)
      / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
             + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r
          + 2.05319162663775882187) * r + 1.0);
  } else {
    r -= 5.0;
    v = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
             + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r
          + 5.4637849111641143699) * r + 6.6579046435011037772)
      / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
             + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
          + 0.59983220655588793769) * r + 1.0);
  }
  return q < 0.0 ? -v : v;
}

}  // namespace dg

#endif
