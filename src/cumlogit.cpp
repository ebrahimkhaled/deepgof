// cumlogit.cpp -- see cumlogit.h. The rules for accepting a fit are part of the test: the networks were trained on
// refits that passed them, so they must not be changed on their own.
#include "cumlogit.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include "simd.h"

namespace dg {

namespace {
const double MAX_COEF = 25.0;         // larger means the estimates run off to infinity
const double MIN_RCOND = 1e-12;       // of the information at the end
const double MAX_SCORE = 1e-4;        // largest score component allowed at the end
}

CumLogit::CumLogit(const double* X, const double* offset, int n, int p, int K, double ridge)
    : X_(X), offset_(offset), n_(n), p_(p), K_(K), J_(K - 1), q_(K - 1 + p), ridge_(ridge) {
  for (State* s : {&cur_, &try_}) {
    s->psi.resize(q_); s->P.resize((std::size_t)n * K); s->f.resize((std::size_t)n * J_);
    s->U.resize(q_); s->I.resize((std::size_t)q_ * q_);
  }
  eta_.resize(n); gam_.resize((std::size_t)n * J_); bar_.resize((std::size_t)n * J_);
  w_.resize(n); v_.resize((std::size_t)n * J_); wx_.resize(n);
}

double CumLogit::max_score() const {
  double m = 0.0;
  for (double u : cur_.U) m = std::max(m, std::fabs(u));
  return m;
}

void CumLogit::default_start(const int* y, std::vector<double>& psi) const {
  std::vector<double> cnt(K_, 0.0);
  for (int i = 0; i < n_; ++i) cnt[y[i] - 1] += 1.0;
  std::fill(psi.begin(), psi.end(), 0.0);
  double c = 0.0;
  for (int k = 0; k < J_; ++k) {
    c += cnt[k];
    const double p = std::min(std::max(c / n_, 1e-3), 1.0 - 1e-3);
    psi[k] = std::log(p / (1.0 - p));
  }
}

bool CumLogit::evaluate(const int* y, State& s) {
  const std::size_t n = n_;
  if (offset_) std::copy(offset_, offset_ + n, eta_.begin()); else std::fill(eta_.begin(), eta_.end(), 0.0);
  for (int j = 0; j < p_; ++j) axpy(s.psi[J_ + j], X_ + j * n, eta_.data(), n);
  // lower and upper tail of every cut point, and the logistic density
  for (int k = 0; k < J_; ++k) {
    const double th = s.psi[k];
    double* g = &gam_[k * n]; double* b = &bar_[k * n]; double* f = &s.f[k * n];
    for (std::size_t i = 0; i < n; ++i) {
      const double z = th - eta_[i];
      const double t = std::exp(-std::fabs(z)), d = 1.0 / (1.0 + t), td = t * d;
      const bool right = z >= 0.0;
      g[i] = right ? d : td;
      b[i] = right ? td : d;
      f[i] = td * d;
    }
  }
  // a probability comes from the upper tail when the lower one is past 1/2, so that nothing cancels
  bool ok = true;
  for (int k = 0; k < K_; ++k) {
    const double* g0 = k > 0 ? &gam_[(k - 1) * n] : 0; const double* b0 = k > 0 ? &bar_[(k - 1) * n] : 0;
    const double* g1 = k < J_ ? &gam_[k * n] : 0;      const double* b1 = k < J_ ? &bar_[k * n] : 0;
    double* P = &s.P[k * n];
    for (std::size_t i = 0; i < n; ++i) {
      const double lo = g0 ? g0[i] : 0.0;
      const double v = lo > 0.5 ? b0[i] - (b1 ? b1[i] : 0.0) : (g1 ? g1[i] : 1.0) - lo;
      ok = ok && v > 0.0;
      P[i] = v;
    }
    if (!ok) return false;
  }
  // compensated sum: the stopping rule looks at changes of 1e-12
  double sum = 0.0, c = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double v = std::log(s.P[(y[i] - 1) * n + i]), t = sum + v;
    c += std::fabs(sum) >= std::fabs(v) ? (sum - t) + v : (v - t) + sum;
    sum = t;
  }
  s.ll = sum + c;
  s.prior = -0.5 * ridge_ * dot(&s.psi[J_], &s.psi[J_], p_);
  return true;
}

void CumLogit::derivatives(const int* y, State& s) {
  const std::size_t n = n_;
  std::fill(s.U.begin(), s.U.end(), 0.0);
  std::fill(s.I.begin(), s.I.end(), 0.0);
  std::fill(w_.begin(), w_.end(), 0.0);
  std::vector<double>& r = wx_;                              // d log P(y_i) / d eta_i, first
  for (int k = 0; k < J_; ++k) {
    const double* f = &s.f[k * n];
    const double* fm = k > 0 ? &s.f[(k - 1) * n] : 0;
    const double* fp = k + 1 < J_ ? &s.f[(k + 1) * n] : 0;
    const double* P0 = &s.P[k * n]; const double* P1 = &s.P[(k + 1) * n];
    double* v = &v_[k * n];
    double u = 0.0, d = 0.0, o = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double i0 = 1.0 / P0[i], i1 = 1.0 / P1[i], fi = f[i];
      const double d0 = fi - (fm ? fm[i] : 0.0), d1 = (fp ? fp[i] : 0.0) - fi;
      if (y[i] == k + 1) u += fi * i0; else if (y[i] == k + 2) u -= fi * i1;
      d += fi * fi * (i0 + i1);
      if (fp) o -= fi * fp[i] * i1;
      v[i] = -fi * (d0 * i0 - d1 * i1);
      w_[i] += d0 * d0 * i0;
      if (!fp) w_[i] += d1 * d1 * i1;
    }
    s.U[k] = u;
    s.I[k * q_ + k] = d;
    if (k + 1 < J_) s.I[k * q_ + k + 1] = s.I[(k + 1) * q_ + k] = o;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const int k = y[i] - 1;
    const double d = (k < J_ ? s.f[k * n + i] : 0.0) - (k > 0 ? s.f[(k - 1) * n + i] : 0.0);
    r[i] = -d / s.P[k * n + i];
  }
  for (int j = 0; j < p_; ++j) s.U[J_ + j] = dot(r.data(), X_ + j * n, n) - ridge_ * s.psi[J_ + j];
  for (int j = 0; j < p_; ++j) {
    const double* xj = X_ + j * n;
    const int a = J_ + j;
    for (int k = 0; k < J_; ++k) s.I[k * q_ + a] = s.I[a * q_ + k] = dot(&v_[k * n], xj, n);
    for (std::size_t i = 0; i < n; ++i) wx_[i] = w_[i] * xj[i];
    for (int l = j; l < p_; ++l) s.I[a * q_ + J_ + l] = s.I[(J_ + l) * q_ + a] = dot(wx_.data(), X_ + l * n, n);
    s.I[a * q_ + a] += ridge_;
  }
}

FitStatus CumLogit::fit(const int* y, const double* start, int maxit) {
  iter_ = 0;
  std::vector<int> cnt(K_, 0);
  for (int i = 0; i < n_; ++i) ++cnt[y[i] - 1];
  for (int c : cnt) if (c == 0) return FIT_EMPTY_CATEGORY;

  bool ok = false;
  if (start) { cur_.psi.assign(start, start + q_); ok = evaluate(y, cur_); }
  if (!ok) { default_start(y, cur_.psi); ok = evaluate(y, cur_); }
  if (!ok) return FIT_BAD_START;
  derivatives(y, cur_);

  std::vector<double> st(q_);
  for (int it = 1; it <= maxit; ++it) {
    iter_ = it;
    st = cur_.U;
    if (!lu_.factor(cur_.I, q_) || lu_.rcond() < DBL_EPSILON) return FIT_SINGULAR;
    lu_.solve(st);
    double h = 1.0;
    bool up = false;
    for (int hh = 0; hh < 40; ++hh) {
      for (int a = 0; a < q_; ++a) try_.psi[a] = cur_.psi[a] + h * st[a];
      if (evaluate(y, try_) && try_.value() >= cur_.value() - 1e-10) { up = true; break; }
      h /= 2.0;
    }
    if (!up) return FIT_NO_ASCENT;
    derivatives(y, try_);
    const double dll = try_.value() - cur_.value();
    std::swap(cur_, try_);
    double step = 0.0;
    for (int a = 0; a < q_; ++a) step = std::max(step, std::fabs(h * st[a]));
    if (step < 1e-9 || (std::fabs(dll) < 1e-12 && max_score() < 1e-6)) break;
  }
  double big = 0.0;
  for (double v : cur_.psi) big = std::max(big, std::fabs(v));
  // a prior keeps the slopes finite, and then a large one says nothing about the fit
  if ((big > MAX_COEF && ridge_ == 0.0) || !lu_.factor(cur_.I, q_) || lu_.rcond() < MIN_RCOND) return FIT_DIVERGED;
  if (!(max_score() < MAX_SCORE)) return FIT_NO_CONVERGENCE;
  return FIT_OK;
}

}  // namespace dg
