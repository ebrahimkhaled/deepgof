// inputs.cpp -- see inputs.h. The inputs repeat the training code step by step; the parity tests compare the scores that
// come out of them with PyTorch.
#include "inputs.h"

#include <algorithm>
#include <cmath>
#include "random.h"
#include "simd.h"
#include "smallmat.h"

namespace dg {

namespace {

const double PI = 3.14159265358979323846;

inline double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline double logistic(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double normal_density(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * PI); }

}  // namespace

Design::Design(const double* X, int p_, const double* basis_, int r_, const double* offset_, int n_, int K_, const Config& cfg)
    : basis(basis_), offset(offset_), n(n_), p(p_), r(r_), K(K_), J(K_ - 1) {
  const std::size_t N = n;
  Z.resize(N * p);
  if (cfg.reads_outcome()) tok.resize(N * p * D_TOK);
  if (cfg.bayes()) wave.resize(N * p * D_WAVE);
  std::vector<double> v(N);
  for (int j = 0; j < p; ++j) {
    const double* x = X + j * N;
    double* zj = &Z[j * N];
    double m = 0.0, ss = 0.0;
    for (std::size_t i = 0; i < N; ++i) m += x[i];
    m /= n;
    for (std::size_t i = 0; i < N; ++i) ss += (x[i] - m) * (x[i] - m);
    double sd = n > 1 ? std::sqrt(ss / (n - 1)) : 0.0;
    if (!(sd > 0.0)) sd = 1.0;
    for (std::size_t i = 0; i < N; ++i) zj[i] = (x[i] - m) / sd;
    v.assign(x, x + N);
    std::sort(v.begin(), v.end());
    const float two = std::upper_bound(v.begin(), v.end(), v.front()) == std::lower_bound(v.begin(), v.end(), v.back())
                      || v.front() == v.back() ? 1.0f : 0.0f;
    for (std::size_t i = 0; i < N; ++i) {
      if (cfg.reads_outcome()) { float* t = &tok[(i * p + j) * D_TOK]; t[0] = (float)zj[i]; t[1] = two; }
      if (!cfg.bayes()) continue;
      const double lo = std::lower_bound(v.begin(), v.end(), x[i]) - v.begin();
      const double hi = std::upper_bound(v.begin(), v.end(), x[i]) - v.begin();
      const double rank = (lo + hi) / n - 1.0, h = 0.5 * PI * (rank + 1.0);
      float* t = &wave[(i * p + j) * D_WAVE];
      t[0] = (float)zj[i]; t[1] = (float)rank; t[2] = two; t[3] = 0.0f;
      for (int k = 1; k <= 4; ++k) t[3 + k] = (float)std::cos(k * h);
      for (int k = 2; k <= 3; ++k) { t[4 + 2 * k] = (float)std::sin(k * zj[i]); t[5 + 2 * k] = (float)std::cos(k * zj[i]); }
    }
  }
  if (cfg.bayes()) {
    panels.assign((std::size_t)(r + 3) / 4 * 4 * N, 0.0);
    for (int j = 0; j < r; ++j) for (std::size_t i = 0; i < N; ++i) panels[((std::size_t)(j / 4) * N + i) * 4 + j % 4] = basis[j * N + i];
  }
  sets.push_back(std::log(clamp(n, cfg.least_rows, cfg.most_rows)) / std::log(800.0));
  for (int k = 2; k <= MAX_K; ++k) sets.push_back(K == k ? 1.0 : 0.0);
  sets.push_back(std::min(p, cfg.most_columns) / 15.0);
}

Fitted::Fitted(const Design& design, const Config& config, bool leverage, double ridge)
    : wave(design.wave), d(design), cfg(config), leverage_(leverage), ridge_(ridge) {
  const std::size_t n = d.n;
  eta.resize(n); G.resize(n * d.J); P.resize(n * d.K); inv.resize(n * d.K);
  if (cfg.reads_outcome()) rowf.assign(n * D_ROW, 0.0f);
  if (cfg.bayes()) {
    drow.assign(n * D_DROW, 0.0f);
    for (std::vector<double>* x : {&l0, &l1, &v, &below, &at, &e}) x->assign(n * d.J, 0.0);
    if (cfg.hv) bend.assign(n * d.J, 0.0);
  }
}

void Fitted::read(const double* psi) {
  const std::size_t n = d.n;
  const int K = d.K, J = d.J, p = d.p;
  if (d.offset) std::copy(d.offset, d.offset + n, eta.begin()); else std::fill(eta.begin(), eta.end(), 0.0);
  for (int j = 0; j < d.r; ++j) axpy(psi[J + j], d.basis + j * n, eta.data(), n);
  double m = 0.0, ss = 0.0;
  for (double x : eta) m += x;
  m /= n;
  for (double& x : eta) { x -= m; ss += x * x; }
  theta.resize(J);
  for (int k = 0; k < J; ++k) theta[k] = psi[k] - m;
  for (int k = 0; k < J; ++k) for (std::size_t i = 0; i < n; ++i) G[k * n + i] = logistic(theta[k] - eta[i]);
  for (int k = 0; k < K; ++k) for (std::size_t i = 0; i < n; ++i) {
    const double x = (k < J ? G[k * n + i] : 1.0) - (k > 0 ? G[(k - 1) * n + i] : 0.0);
    P[k * n + i] = clamp(x, 1e-12, 1.0);
    inv[k * n + i] = 1.0 / P[k * n + i];
  }
  // the linear predictor is divided by its standard deviation, or by a version of it that stays away from zero
  const double sd = std::sqrt(ss / (d.n - 1)), bounded = std::sqrt(1.0 + ss / d.n);
  spread_ = !cfg.randomised ? bounded : (sd > 0.0 ? sd : 1.0);
  if (!cfg.bayes()) return;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = eta[i] / bounded;
    float* f = &drow[i * D_DROW];
    f[0] = (float)x;
    for (int k = 0; k < K; ++k) { f[1 + k] = (float)P[k * n + i]; f[6 + k] = 1.0f; }
    for (int j = 0; j < p; ++j) wave[(i * p + j) * D_WAVE + 3] = (float)(d.Z[j * n + i] * x);
  }
  for (int k = 0; k < J; ++k) for (std::size_t i = 0; i < n; ++i)
    e[k * n + i] = clamp((theta[k] - eta[i]) / bounded, -4.0, 4.0);
  if (cfg.nodes || cfg.nodes2) {
    log_prob.resize(n * K);
    for (std::size_t i = 0; i < log_prob.size(); ++i) log_prob[i] = std::log(P[i]);
  }
  information();
}

// EqNet's row features: linear predictor, fitted probabilities, outcome, Pearson residuals, quantile residual, and which
// of the five categories exist
void Fitted::respond(const int* y, const double* u) {
  const std::size_t n = d.n;
  const double least = 1e-10, most = 1.0 - 1e-10;
  for (std::size_t i = 0; i < n; ++i) {
    float* f = &rowf[i * D_ROW];
    f[0] = (float)(eta[i] / spread_);
    double lo = 0.0, hi = 0.0;
    for (int k = 0; k < d.K; ++k) {
      const double pk = P[k * n + i], yk = y[i] == k + 1 ? 1.0 : 0.0;
      if (k + 1 < y[i]) lo += pk;
      if (k + 1 == y[i]) hi = lo + pk;
      f[1 + k] = (float)pk;
      f[6 + k] = (float)yk;
      f[11 + k] = (float)((yk - pk) / std::sqrt(pk));
      f[17 + k] = 1.0f;
    }
    if (cfg.randomised) {
      f[16] = (float)normal_quantile(clamp(lo + u[i] * (hi - lo), least, most));
    } else {                                 // its mean over u
      const double a = normal_density(normal_quantile(clamp(lo, least, most)));
      const double b = normal_density(normal_quantile(clamp(hi, least, most)));
      f[16] = (float)((a - b) / std::max(hi - lo, least));
    }
  }
}

void Outcomes::make_runs(int K) {
  // the number of additions for one row and one direction: a run of b rows takes K^2 + ... + K^b for its sums, and one for each vector
  const int vectors = 4 * panels();
  double least = vectors, sums = 0.0;
  run = 1;
  for (int b = 2, size = K * K; size <= MOST_SUMS; ++b, size *= K) {
    sums += size;
    if ((sums + vectors) / b < least) { least = (sums + vectors) / b; run = b; }
  }
  if (run == 1) return;
  codes_.clear();
  for (int row = 0; row < n; row += BLOCK) for (int first = row; first < row + BLOCK; first += run) {
    const std::size_t at = codes_.size();
    codes_.resize(at + vectors, 0);
    for (int i = std::min(std::min(first + run, row + BLOCK), n) - 1; i >= first; --i) for (int v = 0; v < vectors; ++v)
      codes_[at + v] = (unsigned short)(K * codes_[at + v] + panel(v / 4, i)[v % 4]);
  }
}

void Fitted::approach(Outcomes& y, int steps) const {
  const std::size_t n = d.n;
  const int J = d.J, q = J + d.r;
  std::vector<double> r(n * J), s(n), x(n), z(n), a(q), way(J);
  y.residuals.assign((std::size_t)y.panels() * n * 4 * J, 0.0);
  for (int b = 0; b < y.count; ++b) {
    const unsigned char* own = y.panel(b / 4, 0) + b % 4;                      // the category of row i is own[4 * i]
    for (int k = 0; k < J; ++k) for (std::size_t i = 0; i < n; ++i) {
      const int c = own[4 * i];
      r[k * n + i] = c <= k ? below[k * n + i] : (c == k + 1 ? -at[k * n + i] : 0.0);
      if (b < y.observed && !shrink.empty()) r[k * n + i] *= shrink[i];
    }
    std::fill(z.begin(), z.end(), 0.0); std::fill(way.begin(), way.end(), 0.0);
    for (int step = 0; b >= y.observed && step < steps; ++step) {
      std::fill(s.begin(), s.end(), 0.0); std::fill(x.begin(), x.end(), 0.0);
      for (int k = 0; k < J; ++k) {
        a[k] = dot(&l0[k * n], &r[k * n], n) + (k ? dot(&l1[(k - 1) * n], &r[(k - 1) * n], n) : 0.0);
        for (std::size_t i = 0; i < n; ++i) s[i] += v[k * n + i] * r[k * n + i];
      }
      for (int j = 0; j < d.r; ++j) a[J + j] = -dot(d.basis + j * n, s.data(), n);
      forward_solve(L.data(), q, a.data());
      backward_solve(L.data(), q, a.data());
      for (int j = 0; j < d.r; ++j) axpy(a[J + j], d.basis + j * n, x.data(), n);
      // a shorter step if it moved a linear predictor by more than 3, or took more than nine tenths of the distance
      // between two cut points
      double t = 1.0, most = 1e-12;
      for (int k = 0; k < J; ++k) for (std::size_t i = 0; i < n; ++i) most = std::max(most, std::fabs(a[k] - x[i]));
      t = std::min(t, 3.0 / most);
      for (int k = 0; k + 1 < J; ++k) {
        const double gap = theta[k + 1] + way[k + 1] - theta[k] - way[k], loss = a[k] - a[k + 1];
        if (loss > 0.0) t = std::min(t, clamp(0.9 * gap / std::max(loss, 1e-12), 0.0, 1.0));
      }
      for (int k = 0; k < J; ++k) way[k] += t * a[k];
      for (std::size_t i = 0; i < n; ++i) {
        z[i] += t * x[i];
        const int c = own[4 * i];
        const double hi = c < J ? logistic(theta[c] + way[c] - eta[i] - z[i]) : 1.0;
        const double lo = c > 0 ? logistic(theta[c - 1] + way[c - 1] - eta[i] - z[i]) : 0.0, p = std::max(hi - lo, 1e-12);
        double last = 0.0;                   // the residuals are L_i^-1 times the score of the row
        for (int k = 0; k < J; ++k) {
          const std::size_t u = k * n + i;
          const double score = k == c ? hi * (1.0 - hi) / p : (k == c - 1 ? -lo * (1.0 - lo) / p : 0.0);
          last = l0[u] > 0.0 ? (score - (k ? l1[u - n] * last : 0.0)) / std::max(l0[u], 1e-30) : 0.0;
          r[u] = last;
        }
      }
    }
    double* to = &y.residuals[(std::size_t)(b / 4) * n * 4 * J + b % 4];
    for (std::size_t row = 0; row < n; row += BLOCK) for (int k = 0; k < J; ++k)
      for (std::size_t i = row; i < std::min(n, row + BLOCK); ++i, to += 4) *to = r[k * n + i];
  }
}

// All in double precision: with covariates of few values hardly any digit of what is left for a direction, once the model
// has been estimated, would survive in single precision.
void Fitted::information() {
  const std::size_t n = d.n;
  const int J = d.J, r = d.r, q = J + r;
  std::vector<double> M((std::size_t)q * q, 0.0), w(n, 0.0), c(n), cum(n, 0.0);
  for (int k = 0; k < J; ++k) {
    const bool last = k + 1 == J;
    double own = 0.0, next = 0.0;            // sums of l0^2, with l1^2 of the cut point before, and of l0 l1
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t t = k * n + i;
      const double Gk = cum[i] + P[t], Gn = Gk + P[t + n], root = std::sqrt(Gk * inv[t + n] / Gn);
      cum[i] = Gk;
      at[t] = root;
      below[t] = P[t + n] / Gk * root;
      l0[t] = G[t] * (1.0 - G[t]) * Gn / Gk * root;
      l1[t] = last ? 0.0 : -G[t + n] * (1.0 - G[t + n]) * root;
      v[t] = l0[t] + l1[t];
      if (cfg.hv) bend[t] = l0[t] * (1.0 - 2.0 * G[t]) + (last ? 0.0 : l1[t] * (1.0 - 2.0 * G[t + n]));
      w[i] += v[t] * v[t];
      c[i] = l0[t] * v[t];
      own += l0[t] * l0[t];
      next += l0[t] * l1[t];
      if (k > 0) { c[i] += l1[t - n] * v[t - n]; own += l1[t - n] * l1[t - n]; }
    }
    M[(std::size_t)k * q + k] = own;
    if (!last) M[(std::size_t)(k + 1) * q + k] = next;
    for (int j = 0; j < r; ++j) M[(std::size_t)(J + j) * q + k] = -dot(c.data(), d.basis + j * n, n);
  }
  for (int j = 0; j < r; ++j) {
    for (std::size_t i = 0; i < n; ++i) c[i] = w[i] * d.basis[j * n + i];
    for (int l = 0; l <= j; ++l) M[(std::size_t)(J + j) * q + J + l] = dot(c.data(), d.basis + l * n, n);
  }
  for (int k = 0; k < q; ++k) { double& x = M[(std::size_t)k * q + k]; x += 1e-9 * x + 1e-10; }
  L = M;
  ok = cholesky(L.data(), q);
  if (!ok) {                                 // the design is numerically singular
    L = M;
    for (int k = 0; k < q; ++k) { double& x = L[(std::size_t)k * q + k]; x += 1e-5 * (x + 1e-6); }
    ok = cholesky(L.data(), q);
  }
  if (!leverage_ || !ok) return;
  if (ridge_ == 0.0) { leverage(L); return; }
  for (int k = J; k < q; ++k) M[(std::size_t)k * q + k] += ridge_;                  // a prior makes the fit less flexible
  cholesky(M.data(), q);
  leverage(M);
}

// The leverage of a row, for an information F F' of the parameters, is the mean over the cut points k of |F^-1 a_k|^2, where a_k
// is row k of L_i'D_i. Four rows of the data at a time.
void Fitted::leverage(const std::vector<double>& F) {
  const std::size_t n = d.n;
  const int J = d.J, q = J + d.r;
  std::vector<double> a((std::size_t)4 * q);
  shrink.assign(n, 0.0);
  for (int k = 0; k < J; ++k) for (std::size_t row = 0; row < n; row += 4) {
    const int rows = (int)std::min<std::size_t>(4, n - row);
    std::fill(a.begin(), a.end(), 0.0);
    for (int e = 0; e < rows; ++e) {
      const std::size_t i = row + e, t = k * n + i;
      a[4 * k + e] = l0[t];
      if (k + 1 < J) a[4 * k + 4 + e] = l1[t];
      for (int j = 0; j < d.r; ++j) a[4 * (J + j) + e] = -v[t] * d.basis[j * n + i];
    }
    forward_solve4(F.data(), q, a.data());
    for (int c = 0; c < q; ++c) for (int e = 0; e < rows; ++e) shrink[row + e] += a[4 * c + e] * a[4 * c + e];
  }
  for (double& h : shrink) h = std::sqrt(std::max(1.0 - h / J, 0.01));
}

}  // namespace dg
