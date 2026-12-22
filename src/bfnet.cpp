// bfnet.cpp -- see bfnet.h. The forward pass repeats the training code step by step; the parity tests compare it with
// PyTorch for every option of the network.
#include "bfnet.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "simd.h"
#include "smallmat.h"

namespace dg {

namespace {

const int CHUNK = 32;                       // panels of directions for pairs or triples that are worked on together
const double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();

inline int panels_of(int size) { return (size + 3) / 4; }
inline double asinh4(double x) { const double a = std::fabs(x), v = std::log(a + std::sqrt(a * a + 1.0)); return x < 0.0 ? -v : v; }

double log_sum_exp(const double* x, std::size_t n, std::size_t step = 1) {
  double top = x[0], s = 0.0;
  for (std::size_t i = 1; i < n; ++i) top = std::max(top, x[i * step]);
  for (std::size_t i = 0; i < n; ++i) s += std::exp(x[i * step] - top);
  return top + std::log(s);
}

// Sums of exponentials for four outcome vectors at a time, kept as exp(top) * sum
struct LogSum {
  std::vector<double> top, sum;
  void reset(std::size_t size) { top.assign(4 * size, -1e300); sum.assign(4 * size, 0.0); }
  void add(std::size_t at, const double* x, double w) {                        // adds exp(x + w)
    double* t = &top[4 * at]; double* s = &sum[4 * at];
    const vd v = splat(w);
    for (int e = 0; e < 4; e += 2) {
      vd a = vload(t + e), b = vload(s + e);
      add_exp(vload(x + e) + v, a, b);
      vstore(t + e, a); vstore(s + e, b);
    }
  }
  void log(std::size_t at, double* out) const { for (int e = 0; e < 4; ++e) out[e] = top[4 * at + e] + std::log(sum[4 * at + e]); }
};

// ---------------------------------------------------------------- one panel of directions in one block of rows
// Q holds the weighted directions: cut point by cut point, row by row, four numbers each.

// coef += (L'D)'Q, the products with the design of the model; s is working memory
void add_products(const Design& d, const Fitted& f, int row, int rows, const double* Q, double* coef, double* s) {
  const std::size_t n = d.n;
  std::fill(s, s + 4 * rows, 0.0);
  for (int k = 0; k < d.J; ++k, Q += 4 * rows) {
    const double *l0 = &f.l0[k * n + row], *l1 = &f.l1[k * n + row], *v = &f.v[k * n + row];
    vd a = splat(0.0), b = a, a1 = a, b1 = a;
    for (int i = 0; i < rows; ++i) {
      const vd x = vload(Q + 4 * i), y = vload(Q + 4 * i + 2), o = splat(l0[i]), u = splat(l1[i]), t = splat(v[i]);
      a += o * x; b += o * y; a1 += u * x; b1 += u * y;
      vstore(s + 4 * i, vload(s + 4 * i) + t * x); vstore(s + 4 * i + 2, vload(s + 4 * i + 2) + t * y);
    }
    double* q = coef + 4 * k;
    vstore(q, vload(q) + a); vstore(q + 2, vload(q + 2) + b);
    if (k + 1 < d.J) { vstore(q + 4, vload(q + 4) + a1); vstore(q + 6, vload(q + 6) + b1); }
  }
  for (int j = 0; j < d.r; j += 4) {
    double t[16] = {0.0};
    cross4(&d.panels[((std::size_t)(j / 4) * n + row) * 4], s, rows, t, 4);
    for (int e = 0; e < 16; ++e) coef[4 * (d.J + j) + e] -= t[e];
  }
}

// Q <- Q - L'D coef
void take_out(const Design& d, const Fitted& f, int row, int rows, const double* coef, double* Q, double* s) {
  const std::size_t n = d.n;
  std::fill(s, s + 4 * rows, 0.0);
  for (int j = 0; j < d.r; ++j) {
    const double* b = d.basis + j * n + row;
    const vd x = vload(coef + 4 * (d.J + j)), y = vload(coef + 4 * (d.J + j) + 2);
    for (int i = 0; i < rows; ++i) {
      const vd t = splat(b[i]);
      vstore(s + 4 * i, vload(s + 4 * i) + t * x); vstore(s + 4 * i + 2, vload(s + 4 * i + 2) + t * y);
    }
  }
  for (int k = 0; k < d.J; ++k, Q += 4 * rows) {
    const bool more = k + 1 < d.J;
    const double *l0 = &f.l0[k * n + row], *l1 = &f.l1[k * n + row], *v = &f.v[k * n + row];
    double own[4], next[4];
    for (int e = 0; e < 4; ++e) { own[e] = -coef[4 * k + e]; next[e] = more ? -coef[4 * k + 4 + e] : 0.0; }
    const vd a = vload(own), b = vload(own + 2), a1 = vload(next), b1 = vload(next + 2);
    for (int i = 0; i < rows; ++i) {
      const vd o = splat(l0[i]), u = splat(l1[i]), t = splat(v[i]);
      vstore(Q + 4 * i, vload(Q + 4 * i) + o * a + u * a1 + t * vload(s + 4 * i));
      vstore(Q + 4 * i + 2, vload(Q + 4 * i + 2) + o * b + u * b1 + t * vload(s + 4 * i + 2));
    }
  }
}

// For every row and every category of the outcome the sum over the cut points of residual times direction, see pick4()
void residual_table(const Design& d, const Fitted& f, int row, int rows, const double* R, double* T) {
  const std::size_t n = d.n;
  const int J = d.J;
  for (int i = 0; i < rows; ++i, T += 4 * (J + 1)) {
    vd a = splat(0.0), b = a;
    for (int k = J - 1; k >= 0; --k) {
      const double* q = R + ((std::size_t)k * rows + i) * 4;
      const vd x = vload(q), y = vload(q + 2), at = splat(-f.at[k * n + row + i]), below = splat(f.below[k * n + row + i]);
      vstore(T + 4 * (k + 1), a + at * x); vstore(T + 4 * (k + 1) + 2, b + at * y);
      a += below * x; b += below * y;
    }
    vstore(T, a); vstore(T + 2, b);
  }
}

// pick4() and pick_runs() take the residuals at the fit for all outcomes. Those of an observed outcome have to be multiplied by
// f.shrink, so this adds what is missing to its scores. T is the residual table of the panel.
void shrink_observed(const Fitted& f, const Outcomes& y, int K, int row, int rows, const double* T, bool runs, double* U) {
  for (int v = 0; v < y.observed; ++v) {
    const unsigned char* own = y.panel(v / 4, row) + v % 4;
    double s[4] = {0.0};
    for (int i = 0; i < rows; ++i) {
      const double* t = T + 4 * (i * K + own[4 * i]);
      for (int r = 0; r < 4; ++r) s[r] += (f.shrink[row + i] - 1.0) * t[r];
    }
    for (int r = 0; r < 4; ++r) U[16 * (v / 4) + (runs ? 4 * (v % 4) + r : 4 * r + v % 4)] += s[r];
  }
}

// the covariates of the next triple in the order (0, 1, 2), (0, 1, 3), ..., (P - 3, P - 2, P - 1)
inline void next_triple(int P, int& j, int& l, int& k) {
  if (++k < P) return;
  if (++l == P - 1) l = ++j + 1;
  k = l + 1;
}

// ---------------------------------------------------------------- Bayes factors
// the scores of the directions of b for four outcome vectors
inline void scores_of(const Work& w, const Factor& b, int ops, int op, double* x) {
  for (int r = 0; r < b.m; ++r) {
    const int t = b.first + r;
    const double* u = &w.U[(((std::size_t)b.panel + t / 4) * ops + op) * 16 + t % 4 * 4];
    vstore(x + 4 * r, vload(u)); vstore(x + 4 * r + 2, vload(u + 2));
  }
}

// log Bayes factor for four outcome vectors; x holds their scores and is overwritten
inline void log_bf(const Factor& b, double* x, double* out) {
  const int m = b.m;
  const bool mu = !b.mu.empty();
  if (!b.offset.empty()) {                  // a prior on points
    vd top[2] = {splat(-1e300), splat(-1e300)}, sum[2] = {splat(0.0), splat(0.0)};
    const double* c = b.value.data();
    for (double add : b.offset) {
      vd s = splat(add), t = s;
      for (int r = 0; r < m; ++r, ++c) { const vd v = splat(*c); s += v * vload(x + 4 * r); t += v * vload(x + 4 * r + 2); }
      add_exp(s, top[0], sum[0]); add_exp(t, top[1], sum[1]);
    }
    vstore(out, top[0]); vstore(out + 2, top[1]); vstore(x, sum[0]); vstore(x + 2, sum[1]);
    for (int e = 0; e < 4; ++e) out[e] += std::log(x[e]);
    return;
  }
  if (mu && !b.both) for (int r = 0; r < 4 * m; ++r) x[r] += b.mu[r / 4];
  forward_solve4(b.L.data(), m, x);
  vd s = splat(0.0), t = s;
  for (int r = 0; r < m; ++r) { const vd u = vload(x + 4 * r), v = vload(x + 4 * r + 2); s += u * u; t += v * v; }
  vstore(out, s); vstore(out + 2, t);
  for (int e = 0; e < 4; ++e) out[e] = 0.5 * out[e] + b.add;
  if (!mu || !b.both) return;
  for (int e = 0; e < 4; ++e) {
    double v = 0.0;
    for (int r = 0; r < m; ++r) v += x[4 * r + e] * b.w[r];
    v = std::fabs(v);
    out[e] += v + std::log1p(std::exp(-2.0 * v));
  }
}

// subtracts from every column of w (members x groups, by rows) the log of the sum of its exponentials
void normalise(std::vector<double>& w, int members, int groups) {
  if (!members) return;
  for (int g = 0; g < groups; ++g) {
    const double a = log_sum_exp(&w[g], members, groups);
    for (int s = 0; s < members; ++s) w[(std::size_t)s * groups + g] -= a;
  }
}

}  // namespace

// ---------------------------------------------------------------- the network
void Proposal::load(const Tensors& t, const std::string& name, int in, int M, int each, int keep) {
  const std::vector<float>& w = t.get(name + ".weight", M * each, in);
  const std::vector<float>& b = t.get(name + ".bias", M * each, 0);
  std::vector<float> part;
  width = pad8(M * keep);
  bias_.assign(width, 0.0f);
  for (int m = 0; m < M; ++m) for (int k = 0; k < keep; ++k) {
    const std::size_t row = (std::size_t)m * each + k;
    part.insert(part.end(), w.begin() + row * in, w.begin() + (row + 1) * in);
    bias_[m * keep + k] = b[row];
  }
  map_.set(part, M * keep, in);
}

void Proposal::apply(const float* x, int ldx, std::size_t count, std::vector<float>& y) const {
  y.resize(count * width);
  map_.apply(x, ldx, (int)count, y.data(), width);
  for (std::size_t t = 0; t < y.size(); t += width) for (int k = 0; k < width; k += 4) vstore(&y[t + k], vload(&y[t + k]) + vload(&bias_[k]));
}

BFNet::BFNet(const Tensors& t, const Config& cfg)
    : c(cfg), M1(cfg.h1 * cfg.r1), M0(cfg.h0 * cfg.r0), M2(cfg.h2 * cfg.r2), M3(cfg.h3 * cfg.r3) {
  if (c.h1 < 1 || c.r1 < 1 || c.h0 < 0 || c.r0 < 1 || c.h2 < 0 || c.r2 < 1 || c.h3 < 0 || c.r3 < 1 || c.hq < 0 || c.hv < 0 || c.emb < 1 || c.eq < 0
      || c.mean < 0 || c.mean > 2 || c.lev < 0 || c.lev > 1
      || c.nodes < 0 || c.nodes2 < 0 || (c.pure && c.eq) || ((c.nodes || c.nodes2) && c.mean)) throw std::runtime_error("weight file: bad options");
  dir_.load(t, "dir.", D_WAVE, D_DROW, c.hidden, c.layers);
  for (int J = 1; J < MAX_K; ++J) {
    g1_[J].load(t, "g1", c.hidden, M1, MAX_K - 1, J);
    if (c.h0) g0_[J].load(t, "g0", c.hidden, M0, MAX_K - 1, J);
  }
  if (c.psi) c1_.load(t, "c1", c.hidden, M1, 3, 3);
  if (c.psi && c.h0) c0_.load(t, "c0", c.hidden, M0, 3, 3);
  if (c.h2) a2_.load(t, "a2", c.hidden, M2, 1, 1);
  if (c.h3) { a3_.load(t, "a3", c.hidden, M3, 1, 1); scale3_.load(t, "scale3", {D_SET, M3}, true); }
  for (int k = 0; k < 2; ++k) if (const int groups = k ? c.hv : c.hq) {
    product_[k].load(t, k ? "av" : "aq", c.hidden, groups, 1, 1);
    const std::vector<float>& s = t.get(k ? "sv" : "sq", groups, 2);
    product_scale_[k].assign(s.begin(), s.end());
  }
  scale_.load(t, "scale", {D_SET, M1 + M0 + M2}, true);
  const int h[3] = {c.h1, c.h0, c.h2}, r[3] = {c.r1, c.r0, c.r2}, points[3] = {c.nodes, c.nodes, c.nodes2};
  for (int k = 0; k < 3; ++k) if (c.mean && h[k]) {
    const std::vector<float>& m = t.get("mu." + std::to_string(k), h[k], r[k]);
    prior_of_[k].mu.assign(m.begin(), m.end());
  }
  for (int k = 0; k < 3; ++k) if (points[k] && h[k]) {           // the points, and behind them their negatives
    const std::string number = std::to_string(k == 2 ? 2 : 1 - k);
    const int N = points[k];
    const std::vector<float>& at = t.get("C" + number, h[k] * N, r[k]);
    const std::vector<float>& q = t.get("q" + number, h[k], N);
    Prior& a = prior_of_[k];
    a.points = c.sym ? 2 * N : N;
    for (int g = 0; g < h[k]; ++g) {
      const std::vector<double> own(q.begin() + g * N, q.begin() + (g + 1) * N);
      const double all = log_sum_exp(own.data(), N) + std::log((double)a.points / N);
      for (int p = 0; p < a.points; ++p) {
        a.log_weight.push_back(own[p % N] - all);
        for (int e = 0; e < r[k]; ++e) a.value.push_back((p < N ? 1.0 : -1.0) * at[(std::size_t)(g * N + p % N) * r[k] + e]);
      }
    }
  }
  joint_at = c.h1;
  row_at = joint_at + (c.joint ? c.h1 : 0);
  pair_at = row_at + c.h0;
  triple_at = pair_at + c.h2;
  product_at = triple_at + c.h3;
  spread_at = product_at + c.hq;
  terms = spread_at + c.hv;
  prior_.load(t, "prior", {D_SET, terms}, true);
  if (c.pw) {
    w1_.load(t, "w1", {c.hidden, c.h1}, true);
    wg_.load(t, "wg", {c.hidden, terms}, true, false);
    if (c.h2) w2_.load(t, "w2", {c.hidden, 4 * c.h2}, true);
    if (c.h3) w3_.load(t, "w3", {c.hidden, 4 * c.h3}, true);
  }
  if (c.pure) return;
  phi1_.load(t, "phi1", {c.h1 + 2 * M1 + D_SET, c.emb, c.emb});
  if (c.h2) phi2_.load(t, "phi2", {c.h2 + 2 * M2 + D_SET, c.emb, c.emb});
  if (c.eq) eq_.load(t, "eq.", c.eq, 3);
  rho_.load(t, "rho", {(c.h2 ? 6 : 3) * c.emb + terms + 4 * c.eq + D_SET, c.head, c.head, 1});
}

// Everything that comes from the network itself: the values of the directions, their scales, and the weights of the places
void BFNet::propose(const Design& d, const Fitted& f, Work& w) const {
  const int P = d.p, J = d.J, D = dir_.width, H = c.hidden;
  const std::size_t n = d.n;
  dir_.forward(f.wave.data(), f.drow.data(), d.n, P, w.h, w.trunk);

  // With the option psi the value for cut point k gets learned multiples of e, e^2 - 1 and e^3 / 3 - e, where e is the
  // scaled linear predictor of this cut point. `each` is the number of hidden vectors of a row.
  const auto directions = [&](const Proposal& g, const Proposal& g2, const float* h, int each, int M, std::vector<float>& y) {
    g.apply(h, D, n * each, y);
    if (!c.psi) return;
    g2.apply(h, D, n * each, w.psi);
    for (std::size_t i = 0; i < n; ++i) for (int k = 0; k < J; ++k) {
      const double e = f.e[k * n + i];
      const float a = (float)e, b = (float)(e * e - 1.0), b3 = (float)(e * e * e / 3.0 - e);
      for (std::size_t t = i * each; t < (i + 1) * each; ++t) {
        float* u = &y[t * g.width + k]; const float* v = &w.psi[t * g2.width];
        for (int m = 0; m < M; ++m) u[m * J] += a * v[3 * m] + b * v[3 * m + 1] + b3 * v[3 * m + 2];
      }
    }
  };
  directions(g1_[J], c1_, w.h.data(), P, M1, w.one);
  if (c.h2) a2_.apply(w.h.data(), D, n * P, w.pair);
  if (c.h3) a3_.apply(w.h.data(), D, n * P, w.triple);
  if (c.hq) product_[0].apply(w.h.data(), D, n * P, w.product[0]);
  if (c.hv) product_[1].apply(w.h.data(), D, n * P, w.product[1]);
  if (c.h0) {
    w.mean.assign(n * D, 0.0f);
    const vf share = splat(1.0f / P);
    for (std::size_t i = 0; i < n; ++i) for (int k = 0; k < D; k += 4) {
      vf s = splat(0.0f);
      for (int j = 0; j < P; ++j) s += vload(&w.h[(i * P + j) * D + k]);
      vstore(&w.mean[i * D + k], s * share);
    }
    directions(g0_[J], c0_, w.mean.data(), 1, M0, w.row);
  }
  w.scale = scale_(d.sets);
  if (c.h3) w.triple_scale = scale3_(d.sets);
  for (std::vector<double>* s : {&w.scale, &w.triple_scale}) for (double& v : *s) v = std::exp(v) * 3.0 / std::sqrt((double)d.n);

  w.term = prior_(d.sets);
  w.one_weight.assign((std::size_t)P * c.h1, 0.0);
  w.pair_weight.assign((std::size_t)pairs(P) * c.h2, 0.0);
  w.triple_weight.assign((std::size_t)triples(P) * c.h3, 0.0);
  if (c.pw) {
    std::vector<double> x(H), mean(H, 0.0), v;
    std::vector<std::vector<double>> u, u3;
    for (int j = 0; j < P; ++j) {
      for (int k = 0; k < H; ++k) { x[k] = w.trunk.sum[(std::size_t)j * D + k] / d.n; mean[k] += x[k] / P; }
      v = w1_(x);
      std::copy(v.begin(), v.end(), w.one_weight.begin() + (std::size_t)j * c.h1);
      if (c.h2) u.push_back(w2_(x));
      if (c.h3) u3.push_back(w3_(x));
    }
    v = wg_(mean);
    for (int k = 0; k < terms; ++k) w.term[k] += v[k];
    std::size_t at = 0;
    for (int j = 0; c.h2 && j < P; ++j) for (int l = j + 1; l < P; ++l) for (int g = 0; g < c.h2; ++g, ++at)
      for (int t = 4 * g; t < 4 * g + 4; ++t) w.pair_weight[at] += u[j][t] * u[l][t];
    at = 0;
    for (int s = 0, j = 0, l = 1, k = 2; s < triples(P); ++s, next_triple(P, j, l, k)) for (int g = 0; g < c.h3; ++g, ++at)
      for (int t = 4 * g; t < 4 * g + 4; ++t) w.triple_weight[at] += u3[j][t] * u3[l][t] * u3[k][t];
  }
  // Training leaves the sum of the weights open. They add up to one here, so that the average is a Bayes factor again, and the sum
  // is kept for the comparison with other networks.
  w.total = log_sum_exp(w.term.data(), terms);
  normalise(w.term, terms, 1);
  normalise(w.one_weight, P, c.h1);
  normalise(w.pair_weight, pairs(P), c.h2);
  normalise(w.triple_weight, triples(P), c.h3);
}

// The weighted directions L_i'g_i of a set in one block of rows, see add_products(); panel after panel, the last one filled up
// with zeros
void BFNet::fill(const DirectionSet& s, const Design& d, const Fitted& f, const Work& w, int row, int rows, double* Q) const {
  const int J = d.J, P = d.p;
  const std::size_t n = d.n, panel = (std::size_t)4 * J * rows;
  std::fill(Q, Q + panels_of(s.size) * panel, 0.0);
  const bool single = s.kind == DirectionSet::COVARIATES || s.kind == DirectionSet::ROW;
  int j = 0, l = 0;                         // for products: the two covariates
  for (int t = 0; t < s.size; ++t) {
    double* q = Q + t / 4 * panel + t % 4;
    if (single) {                           // one value for every cut point
      const bool all = s.kind == DirectionSet::ROW;
      const int R = all ? c.r0 : c.r1, m = s.group * R + t % R, width = all ? g0_[J].width : g1_[J].width;
      const std::size_t step = all ? width : (std::size_t)P * width;
      const float* a = all ? &w.row[row * step + m * J] : &w.one[row * step + (std::size_t)(s.first + t / R) * width + m * J];
      const double scale = w.scale[(all ? M1 : 0) + m];
      for (int k = 0; k < J; ++k) {
        const double *l0 = &f.l0[k * n + row], *l1 = &f.l1[k * n + row];
        const int next = k + 1 < J ? k + 1 : k;                  // l1 is zero for the last cut point
        for (int i = 0; i < rows; ++i, q += 4) *q = scale * (l0[i] * a[i * step + k] + l1[i] * a[i * step + next]);
      }
    } else {                                // the product of two or three functions, the same for all cut points but for 1 - 2 F
      const bool pair = s.kind == DirectionSet::PAIR, triple = s.kind == DirectionSet::TRIPLE, spread = s.kind == DirectionSet::SPREAD;
      const std::vector<float>& y = pair ? w.pair : (triple ? w.triple : w.product[spread]);
      const int width = (pair ? a2_ : (triple ? a3_ : product_[spread])).width;
      const int m = pair ? s.group * c.r2 + t : (triple ? s.group * c.r3 + t : s.group);
      if (s.member()) { j = s.first; l = s.last; }
      const std::size_t step = (std::size_t)P * width;
      const float* at = &y[row * step + m];
      const float *a = at + (std::size_t)j * width, *b = at + (std::size_t)l * width, *b3 = triple ? at + (std::size_t)s.third * width : 0;
      const double scale = pair ? w.scale[M1 + M0 + m] : triple ? w.triple_scale[m]
                           : std::exp(product_scale_[spread][2 * s.group + (j != l)]) * 3.0 / std::sqrt((double)d.n);
      for (int k = 0; k < J; ++k) {
        const double* v = &(spread ? f.bend : f.v)[k * n + row];
        if (!triple) for (int i = 0; i < rows; ++i, q += 4) *q = scale * v[i] * a[i * step] * b[i * step];
        else for (int i = 0; i < rows; ++i, q += 4) *q = scale * v[i] * a[i * step] * b[i * step] * b3[i * step];
      }
      if (!s.member() && ++l == P) l = ++j;
    }
  }
}

// Adds the costs of the points of a prior in one block of rows. T holds the residual tables of all panels of the set, and every
// m directions of the set make a factor of their own.
void BFNet::add_costs(const DirectionSet& s, const Prior& a, int m, const Fitted& f, int n, int K, int row, int rows, const double* T,
                      double* cost) const {
  const std::size_t panel = (std::size_t)4 * K * rows;
  std::vector<double> c(2 * m);
  for (int first = 0; first < s.size; first += m) for (int p = 0; p < a.points; p += 2, cost += 2) {           // two points at a time
    const double* value = &a.value[(std::size_t)s.group_at(first, m) * a.points * m];
    const int q = std::min(p + 1, a.points - 1);
    for (int r = 0; r < m; ++r) { c[2 * r] = value[p * m + r]; c[2 * r + 1] = value[q * m + r]; }
    vd product = splat(1.0), total = splat(0.0);                 // the sums lie between 1 and K, so one log for a block will do
    for (int i = 0; i < rows; ++i) {
      vd top = splat(-1e300), sum = splat(0.0);
      for (int k = 0; k < K; ++k) {
        vd e = splat(f.log_prob[(std::size_t)k * n + row + i]);
        for (int r = 0; r < m; ++r) e += splat(T[(first + r) / 4 * panel + (std::size_t)4 * (i * K + k) + (first + r) % 4]) * vload(&c[2 * r]);
        add_exp(e, top, sum);
      }
      total += top;
      product = product * sum;
    }
    double a0[2], a1[2];
    vstore(a0, total); vstore(a1, product);
    for (int e = 0; e < 2; ++e) cost[e] += a0[e] + std::log(a1[e]);
  }
}

// U and V of some sets of directions, and the costs of the points if there are any. The first pass over the rows gives the
// regression of the directions on the design of the model, the second one takes it out and sums up.
void BFNet::collect(const std::vector<DirectionSet>& sets, const Design& d, const Fitted& f, const Outcomes& y, Work& w) const {
  const int J = d.J, K = d.K, ops = y.panels();
  const std::size_t q = (std::size_t)4 * (J + (d.r + 3) / 4 * 4);
  int panels = 0, most = 0;
  std::size_t v = 0, costs = 0;
  w.start.clear(); w.vstart.clear(); w.cstart.clear();
  const int each[4] = {c.r1, c.r0, c.r2, 1};                     // directions of one factor, by prior
  const auto prior_index = [](const DirectionSet& s) {
    return s.kind == DirectionSet::COVARIATES ? 0 : (s.kind == DirectionSet::ROW ? 1 : (s.kind == DirectionSet::PAIR ? 2 : 3));
  };
  for (const DirectionSet& s : sets) {
    const int k = panels_of(s.size), a = prior_index(s);
    w.start.push_back(panels); w.vstart.push_back(v); w.cstart.push_back(costs);
    panels += k; most = std::max(most, k); v += (std::size_t)16 * k * k;
    costs += (std::size_t)(s.size / each[a]) * ((prior_of_[a].points + 1) / 2 * 2);
  }
  w.coef.assign(panels * q, 0.0); w.V.assign(v, 0.0); w.U.assign((std::size_t)panels * ops * 16, 0.0); w.cost.assign(costs, 0.0);
  w.Q.resize((std::size_t)4 * most * J * BLOCK); w.T.resize((std::size_t)4 * most * K * BLOCK); w.s.resize(4 * BLOCK);
  w.sums.resize(4 * Outcomes::MOST_SUMS);
  const bool runs = y.run > 1 && y.residuals.empty(), shrink = y.observed && y.residuals.empty() && !f.shrink.empty();

  for (int pass = 1; pass <= 2; ++pass) {
    for (int row = 0; row < d.n; row += BLOCK) {
      const int rows = std::min(BLOCK, d.n - row);
      const std::size_t len = (std::size_t)J * rows;
      for (std::size_t s = 0; s < sets.size(); ++s) {
        const int k = panels_of(sets[s].size), at = w.start[s], prior = prior_index(sets[s]);
        const bool costly = prior_of_[prior].points > 0;
        fill(sets[s], d, f, w, row, rows, w.Q.data());
        for (int a = 0; a < k; ++a) {
          double* Q = &w.Q[4 * a * len]; double* coef = &w.coef[(at + a) * q];
          if (pass == 1) { add_products(d, f, row, rows, Q, coef, w.s.data()); continue; }
          take_out(d, f, row, rows, coef, Q, w.s.data());
          // the groups of a pair or a triple have factors of their own, and nobody reads the products of their directions
          const int own = sets[s].kind == DirectionSet::PAIR ? c.r2 : c.r3;
          int b = sets[s].member() ? 4 * a / own * own / 4 : 0;
          for (; b <= a; ++b) cross4(&w.Q[4 * b * len], Q, len, &w.V[w.vstart[s] + 16 * b * k + 4 * a], 4 * k);
          double* U = &w.U[(std::size_t)(at + a) * ops * 16]; double* T = &w.T[(std::size_t)4 * a * K * rows];
          if (y.residuals.empty() || costly) residual_table(d, f, row, rows, Q, T);
          if (!y.residuals.empty()) {
            for (int op = 0; op < ops; ++op) cross4(Q, y.residual_panel(op, row, J), len, U + 16 * op, 4);
          } else if (!runs) {               // the residual of a row depends on its category only
            for (int op = 0; op < ops; ++op) pick4(T, K, y.panel(op, row), rows, U + 16 * op);
          } else {
            const unsigned short* code = y.codes(row);
            for (int i = 0; i < rows; i += y.run, code += 4 * ops)
              pick_runs(T + (std::size_t)4 * K * i, K, std::min(y.run, rows - i), code, 4 * ops, w.sums.data(), U);
          }
          if (shrink) shrink_observed(f, y, K, row, rows, T, runs, U);
        }
        if (pass == 2 && costly)
          add_costs(sets[s], prior_of_[prior], each[prior], f, d.n, K, row, rows, w.T.data(), &w.cost[w.cstart[s]]);
      }
    }
    if (pass == 1) for (int a = 0; a < panels; ++a) {
      forward_solve4(f.L.data(), J + d.r, &w.coef[a * q]);
      backward_solve4(f.L.data(), J + d.r, &w.coef[a * q]);
    }
  }
  // pick_runs() gives direction by outcome vector, and the rest of the code wants it the other way round
  for (double* u = w.U.data(); runs && u < w.U.data() + w.U.size(); u += 16)
    for (int r = 0; r < 4; ++r) for (int e = 0; e < r; ++e) std::swap(u[4 * r + e], u[4 * e + r]);
}

// The factor of the directions first, ..., first + m - 1 of a set
Factor BFNet::factor(const Work& w, int set, const DirectionSet& s, int first, int m, const Prior& a) const {
  Factor b;
  b.panel = w.start[set]; b.first = first; b.m = m; b.both = c.mean == 2;
  const int W = 4 * panels_of(s.size);
  const double* V = &w.V[w.vstart[set]];
  const auto v = [&](int r, int t) { return V[(std::size_t)(first + std::min(r, t)) * W + first + std::max(r, t)]; };
  double trace = 0.0;
  for (int r = 0; r < m; ++r) { b.var.push_back(std::max(v(r, r), 0.0)); trace += b.var[r]; }
  const int group = s.group_at(first, m);
  if (a.points) {
    const std::size_t at = (std::size_t)group * a.points, each = (a.points + 1) / 2 * 2;
    b.value.assign(a.value.begin() + at * m, a.value.begin() + (at + a.points) * m);
    for (int p = 0; p < a.points; ++p) b.offset.push_back(a.log_weight[at + p] - w.cost[w.cstart[set] + first / m * each + p]);
    return b;
  }
  b.L.resize((std::size_t)m * m);
  const auto cholesky_with = [&](double diagonal) {
    for (int r = 0; r < m; ++r) for (int t = 0; t <= r; ++t) b.L[(std::size_t)r * m + t] = v(r, t) + (r == t ? diagonal : 0.0);
    return cholesky(b.L.data(), m);
  };
  // the second attempt is not expected, because V is a product R'R; it is the way out of the training code
  bool ok = cholesky_with(1.0) || cholesky_with(1.0 + 1e-3 * trace);
  b.add = ok ? 0.0 : NOT_A_NUMBER;
  for (int r = 0; r < m; ++r) b.add -= std::log(b.L[(std::size_t)r * m + r]);
  if (a.mu.empty()) return b;
  b.mu.assign(a.mu.begin() + group * m, a.mu.begin() + (group + 1) * m);
  b.w = b.mu;
  forward_solve(b.L.data(), m, b.w.data());
  for (int r = 0; r < m; ++r) b.add += 0.5 * ((b.both ? b.w[r] * b.w[r] : 0.0) - b.mu[r] * b.mu[r]);
  if (b.both) b.add -= std::log(2.0);
  return b;
}

// The places of one kind, covariates, pairs or triples. Each has one Bayes factor for every group.
struct BFNet::Family {
  int members, groups, size, emb, term;     // size = directions of one factor, term = first term of the average
  int from_place;
  const std::vector<double>& weight;        // log weights, members x groups
  Factors* keep;
  LogSum average;                           // of the factors of a group over the members: outcome panels x groups
  LogSum lme;                               // log-mean-exp, sum and maximum of what phi makes of a member:
  std::vector<double> sum, most;            //   outcome panels x emb x 4

  Family(int m, int g, int s, int e, int t, int place, const std::vector<double>& w, Factors* k, int ops)
      : members(m), groups(g), size(s), emb(e), term(t), from_place(place), weight(w), keep(k) {
    average.reset((std::size_t)ops * g);
    lme.reset((std::size_t)ops * e);
    sum.assign((std::size_t)ops * e * 4, 0.0); most.assign(sum.size(), -std::numeric_limits<double>::infinity());
  }
  void add(int op, const double* x) {
    const std::size_t at = (std::size_t)op * emb;
    for (int o = 0; o < emb; ++o, x += 4) {
      double* s = &sum[4 * (at + o)]; double* m = &most[4 * (at + o)];
      for (int e = 0; e < 4; e += 2) {
        const vd v = vload(x + e);
        vstore(s + e, vload(s + e) + v);
        vstore(m + e, larger(vload(m + e), v));
      }
      lme.add(at + o, x, 0.0);
    }
  }
  // mean, maximum and log-mean-exp, 3 emb x 4 numbers; zeros if there is no member
  void pooled(int op, double* x) const {
    const std::size_t at = (std::size_t)op * emb, d = 4 * emb;
    std::fill(x, x + 3 * d, 0.0);
    if (!members) return;
    for (std::size_t e = 0; e < d; ++e) { x[e] = sum[4 * at + e] / members; x[d + e] = most[4 * at + e]; }
    for (int o = 0; o < emb; ++o) lme.log(at + o, x + 2 * d + 4 * o);
    for (std::size_t e = 0; e < d; ++e) x[2 * d + e] -= std::log((double)members);
  }
};

// Goes through the members from, from + 1, ... of a family, whose factors are in b, member by member
void BFNet::visit(Family& a, int from, const std::vector<Factor>& b, const Mlp* phi, const Design& d, const Outcomes& y, Work& w,
                  Detail* detail) const {
  const int H = a.groups, R = a.size, ops = y.panels(), count = (int)b.size() / H;
  // phi reads asinh of the log factors, the standardised scores, the logs of their variances, and the numbers of the data set
  std::vector<double> x((std::size_t)4 * (H + 2 * H * R + D_SET)), U(4 * R), l(4 * H), work, root, logv, share(H), total(count);
  for (const Factor& f : b) for (double v : f.var) { root.push_back(1.0 / std::sqrt(v + 1e-2)); logv.push_back(std::log(v + 1e-2)); }
  for (int s = 0; s < count; ++s) {
    for (int g = 0; g < H; ++g) share[g] = w.term[a.term + g] + a.weight[(std::size_t)(from + s) * H + g];
    total[s] = log_sum_exp(share.data(), H);
    if (!detail) continue;
    for (int g = 0; g < H; ++g) a.keep->log_weight[(std::size_t)(from + s) * H + g] = share[g];
    detail->weight[a.from_place + from + s] = total[s];
  }
  LogSum place;
  for (int op = 0; op < ops; ++op) for (int s = 0; s < count; ++s) {
    if (detail) place.reset(1);
    double* t = &x[4 * H];
    for (int g = 0; g < H; ++g) {
      const Factor& f = b[(std::size_t)s * H + g];
      const double weight = a.weight[(std::size_t)(from + s) * H + g];
      scores_of(w, f, ops, op, U.data());
      if (phi) for (int r = 0; r < R; ++r, t += 4) {
        const vd v = splat(root[((std::size_t)s * H + g) * R + r]);
        vstore(t, vload(&U[4 * r]) * v); vstore(t + 2, vload(&U[4 * r + 2]) * v);
      }
      log_bf(f, U.data(), &l[4 * g]);
      a.average.add((std::size_t)op * H + g, &l[4 * g], weight);
      if (detail) place.add(0, &l[4 * g], w.term[a.term + g] + weight);
    }
    if (detail) {
      double v[4];
      place.log(0, v);
      for (int e = 0; e < 4 && 4 * op + e < y.count; ++e)
        detail->place[(std::size_t)(4 * op + e) * detail->places + a.from_place + from + s] = v[e] - total[s];
      if (op == 0) for (int g = 0; g < H; ++g) a.keep->log_bf[(std::size_t)(from + s) * H + g] = l[4 * g];
    }
    if (!phi) continue;
    for (int e = 0; e < 4 * H; ++e) x[e] = asinh4(l[e]);
    for (int r = 0; r < 4 * H * R; ++r) *t++ = logv[(std::size_t)s * H * R + r / 4];
    for (int k = 0; k < 4 * D_SET; ++k) *t++ = d.sets[k / 4];
    a.add(op, phi->four(x.data(), work));
  }
}

void BFNet::score(const Design& d, const Fitted& f, const Outcomes& y, Work& w, double* out, Detail* detail) const {
  if (c.eq && y.count != 1) throw std::logic_error("these networks read the outcome, so they take one outcome vector at a time");
  const int P = d.p, ops = y.panels(), all = pairs(P), all3 = triples(P);
  if (detail) {
    detail->covariate.size(P, c.h1); detail->pair.size(all, c.h2); detail->triple.size(all3, c.h3); detail->row.size(1, c.h0);
    detail->joint.size(1, c.joint ? c.h1 : 0); detail->products.size(1, c.hq); detail->spread.size(1, c.hv);
    detail->places = places(P);
    detail->place.assign((std::size_t)detail->places * y.count, NOT_A_NUMBER); detail->weight.assign(detail->places, NOT_A_NUMBER);
  }
  if (!f.ok) { std::fill(out, out + y.count, NOT_A_NUMBER); return; }
  propose(d, f, w);
  if (detail) detail->total = w.total;

  // the terms of the average, outcome panels x terms x 4; without pairs or triples their terms stay zero
  std::vector<double> z((std::size_t)4 * ops * terms, 0.0), x;
  std::vector<DirectionSet> sets;
  const int step = c.joint ? P : 1;
  for (int g = 0; g < c.h1; ++g) for (int j = 0; j < P; j += step) sets.push_back({DirectionSet::COVARIATES, g, j, j + step, 0, step * c.r1});
  const int row = (int)sets.size();
  for (int g = 0; g < c.h0; ++g) sets.push_back({DirectionSet::ROW, g, 0, 0, 0, c.r0});
  collect(sets, d, f, y, w);
  // a set that makes one factor, group g of the terms from `term` on
  const auto alone = [&](int set, int g, int term, const Prior& prior, Factors* keep) {
    const int m = sets[set].size;
    const Factor b = factor(w, set, sets[set], 0, m, prior);
    x.resize((std::size_t)4 * m);
    for (int op = 0; op < ops; ++op) { scores_of(w, b, ops, op, x.data()); log_bf(b, x.data(), &z[4 * ((std::size_t)op * terms + term + g)]); }
    if (keep) { keep->log_bf[g] = z[4 * (term + g)]; keep->log_weight[g] = w.term[term + g]; }
  };
  for (int g = 0; c.joint && g < c.h1; ++g) alone(g, g, joint_at, prior_of_[3], detail ? &detail->joint : 0);
  for (int g = 0; g < c.h0; ++g) alone(row + g, g, row_at, prior_of_[1], detail ? &detail->row : 0);

  Family one(P, c.h1, c.r1, c.pure ? 0 : c.emb, 0, 0, w.one_weight, detail ? &detail->covariate : 0, ops);
  Family two(all, c.h2, c.r2, c.pure ? 0 : c.emb, pair_at, P, w.pair_weight, detail ? &detail->pair : 0, ops);
  Family three(all3, c.h3, c.r3, 0, triple_at, P + all, w.triple_weight, detail ? &detail->triple : 0, ops);
  std::vector<Factor> b;
  for (int j = 0; j < P; ++j) for (int g = 0; g < c.h1; ++g) {
    const int set = c.joint ? g : g * P + j;
    b.push_back(factor(w, set, sets[set], c.joint ? j * c.r1 : 0, c.r1, prior_of_[0]));
  }
  visit(one, 0, b, c.pure ? 0 : &phi1_, d, y, w, detail);

  // all squares and products: one group at a time, because the matrices are large
  for (int g = 0; g < c.hq + c.hv; ++g) {
    if (w.pause) (*w.pause)();
    const bool spread = g >= c.hq;
    const int own = spread ? g - c.hq : g;
    sets.assign(1, {spread ? DirectionSet::SPREAD : DirectionSet::PRODUCTS, own, 0, 0, 0, P * (P + 1) / 2});
    collect(sets, d, f, y, w);
    alone(0, own, spread ? spread_at : product_at, prior_of_[3], detail ? (spread ? &detail->spread : &detail->products) : 0);
  }

  // the pairs, and then the triples, some of them at a time; the correction network does not read the triples
  for (Family* a : {&two, &three}) {
    const bool pair = a == &two;
    const int M = a->groups * a->size, chunk = M ? std::max(1, CHUNK / panels_of(M)) : 1;
    for (int j = 0, l = 1, k = 2, from = 0; from < a->members; from += chunk) {
      if (w.pause) (*w.pause)();
      const int count = std::min(chunk, a->members - from);
      sets.clear(); b.clear();
      for (int s = 0; s < count; ++s) {
        sets.push_back({pair ? DirectionSet::PAIR : DirectionSet::TRIPLE, 0, j, l, k, M});
        if (!pair) next_triple(P, j, l, k); else if (++l == P) l = ++j + 1;
      }
      collect(sets, d, f, y, w);
      for (int s = 0; s < count; ++s) for (int g = 0; g < a->groups; ++g)
        b.push_back(factor(w, s, sets[s], g * a->size, a->size, prior_of_[pair ? 2 : 3]));
      visit(*a, from, b, pair && !c.pure ? &phi2_ : 0, d, y, w, detail);
    }
  }

  std::vector<double> eq, work;
  if (c.eq) eq_.pooled(d, f, w, eq);
  if (!c.pure) x.resize((std::size_t)4 * ((c.h2 ? 6 : 3) * c.emb + eq.size() + terms + D_SET));
  LogSum total;
  for (int op = 0; op < ops; ++op) {
    double* t = &z[(std::size_t)4 * op * terms];
    for (int g = 0; g < c.h1; ++g) one.average.log((std::size_t)op * c.h1 + g, t + 4 * g);
    if (all) for (int g = 0; g < c.h2; ++g) two.average.log((std::size_t)op * c.h2 + g, t + 4 * (pair_at + g));
    if (all3) for (int g = 0; g < c.h3; ++g) three.average.log((std::size_t)op * c.h3 + g, t + 4 * (triple_at + g));
    total.reset(1);
    for (int k = 0; k < terms; ++k) total.add(0, t + 4 * k, w.term[k]);
    double s[4];
    total.log(0, s);
    if (!c.pure) {                          // the correction by a further network
      double* q = x.data();
      one.pooled(op, q); q += 12 * c.emb;
      if (c.h2) { two.pooled(op, q); q += 12 * c.emb; }
      for (double v : eq) for (int e = 0; e < 4; ++e) *q++ = v;
      for (int k = 0; k < 4 * terms; ++k) *q++ = asinh4(t[k]);
      for (int k = 0; k < 4 * D_SET; ++k) *q++ = d.sets[k / 4];
      const double* r = rho_.four(x.data(), work);
      for (int e = 0; e < 4; ++e) s[e] += r[e] * (c.cut ? 10.0 / std::sqrt((double)d.n) : 1.0);
    }
    for (int e = 0; e < 4 && 4 * op + e < y.count; ++e) out[4 * op + e] = s[e];
  }
  // the places without members: the whole row, and the random part of the linear predictor
  const auto single = [&](int place, int groups, int term) {
    const double weight = detail->weight[place] = log_sum_exp(&w.term[term], groups);
    for (int op = 0; op < ops; ++op) {
      double s[4];
      total.reset(1);
      for (int g = 0; g < groups; ++g) total.add(0, &z[4 * ((std::size_t)op * terms + term + g)], w.term[term + g]);
      total.log(0, s);
      for (int e = 0; e < 4 && 4 * op + e < y.count; ++e) detail->place[(std::size_t)(4 * op + e) * detail->places + place] = s[e] - weight;
    }
  };
  if (detail && c.h0) single(P + all + all3, c.h0, row_at);
  if (detail && c.hv) single(detail->places - 1, c.hv, spread_at);
}

// Given the scores U, the coefficients of a group are N((I + V)^-1 (U + mu), (I + V)^-1), a mixture of two such distributions
// for means of both signs, or they lie on the points with new probabilities. The groups are mixed with their posterior
// weights. The directions are shown after the projection: a part that the model can take up is not a misfit.
void BFNet::shape(const Design& d, const Fitted& f, const Outcomes& y, int place, Work& w, double* mean, double* variance) const {
  const int P = d.p, J = d.J, all = pairs(P), all3 = triples(P), ops = y.panels();
  const std::size_t n = d.n;
  if (!f.ok || place < 0 || place >= places(P)) throw std::runtime_error("no such place");
  propose(d, f, w);
  // 0 to 4: a covariate, the row, a pair, the random part of the linear predictor, a triple
  const int kind = place < P ? 0 : (place < P + all ? 2 : (place < P + all + all3 ? 4 : (c.h0 && place == P + all + all3 ? 1 : 3)));
  const DirectionSet::Kind kinds[5] = {DirectionSet::COVARIATES, DirectionSet::ROW, DirectionSet::PAIR, DirectionSet::SPREAD, DirectionSet::TRIPLE};
  const int groups_of[5] = {c.h1, c.h0, c.h2, c.hv, c.h3}, size_of[5] = {c.r1, c.r0, c.r2, P * (P + 1) / 2, c.r3};
  const int first_term[5] = {0, row_at, pair_at, spread_at, triple_at};
  const int groups = groups_of[kind], size = size_of[kind];
  int j = kind == 0 ? place : 0, l = kind == 0 ? place + 1 : 0, third = 0;
  if (kind == 2) {                          // the pairs (0, 1), (0, 2), ..., (0, P - 1), (1, 2), ...
    l = place - P;
    while (l >= P - 1 - j) l -= P - 1 - j++;
    l += j + 1;
  }
  if (kind == 4) {
    l = 1; third = 2;
    for (int s = P + all; s < place; ++s) next_triple(P, j, l, third);
  }
  std::vector<DirectionSet> sets;
  std::vector<double> weight(groups);
  for (int g = 0; g < groups; ++g) {
    sets.push_back({kinds[kind], g, j, l, third, size});
    weight[g] = w.term[first_term[kind] + g];
    if (kind == 0) weight[g] += w.one_weight[(std::size_t)place * groups + g];
    if (kind == 2) weight[g] += w.pair_weight[(std::size_t)(place - P) * groups + g];
    if (kind == 4) weight[g] += w.triple_weight[(std::size_t)(place - P - all) * groups + g];
  }
  collect(sets, d, f, y, w);

  struct Posterior { std::vector<double> mean, cov; };
  std::vector<Posterior> post(groups);
  for (int g = 0; g < groups; ++g) {
    const Factor b = factor(w, g, sets[g], 0, size, prior_of_[std::min(kind, 3)]);
    std::vector<double> U(4 * size), u(size), &a = post[g].mean, &S = post[g].cov;
    double bf[4];
    scores_of(w, b, ops, 0, U.data());
    for (int r = 0; r < size; ++r) u[r] = U[4 * r];
    log_bf(b, U.data(), bf);
    weight[g] += bf[0];
    a.assign(size, 0.0); S.assign((std::size_t)size * size, 0.0);
    const auto add = [&](const double* x, double p) {            // a point x with probability p, or a part of the covariance
      for (int r = 0; r < size; ++r) for (int t = 0; t < size; ++t) S[(std::size_t)r * size + t] += p * x[r] * x[t];
    };
    if (!b.offset.empty()) {
      for (std::size_t k = 0; k < b.offset.size(); ++k) {
        const double* x = &b.value[k * size];
        double t = b.offset[k] - bf[0];
        for (int r = 0; r < size; ++r) t += x[r] * u[r];
        const double p = std::exp(t);
        for (int r = 0; r < size; ++r) a[r] += p * x[r];
        add(x, p);
      }
      add(a.data(), -1.0);
      continue;
    }
    const auto solve = [&](std::vector<double>& x) { forward_solve(b.L.data(), size, x.data()); backward_solve(b.L.data(), size, x.data()); };
    for (int r = 0; r < size; ++r) {
      std::vector<double> x(size, 0.0);
      x[r] = 1.0;
      solve(x);
      std::copy(x.begin(), x.end(), S.begin() + (std::size_t)r * size);
    }
    a = u;
    solve(a);
    if (b.mu.empty()) continue;
    double t = 0.0, tilt = 1.0;
    for (int r = 0; r < size; ++r) t += a[r] * b.mu[r];
    if (b.both) tilt = std::tanh(t);                             // chance of the mean mu minus that of -mu
    std::vector<double> m = b.mu;
    solve(m);
    for (int r = 0; r < size; ++r) a[r] += tilt * m[r];
    add(m.data(), 1.0 - tilt * tilt);
  }
  const double total = log_sum_exp(weight.data(), groups);

  std::fill(mean, mean + n * J, 0.0); std::fill(variance, variance + n * J, 0.0);
  const std::size_t q = (std::size_t)4 * (J + (d.r + 3) / 4 * 4);
  std::vector<double> x(size);
  for (int row = 0; row < d.n; row += BLOCK) {
    const int rows = std::min(BLOCK, d.n - row);
    const std::size_t len = (std::size_t)J * rows;
    for (int g = 0; g < groups; ++g) {
      const Posterior& p = post[g];
      const double share = std::exp(weight[g] - total);
      fill(sets[g], d, f, w, row, rows, w.Q.data());
      for (int a = 0; a < panels_of(size); ++a) take_out(d, f, row, rows, &w.coef[(w.start[g] + a) * q], &w.Q[4 * a * len], w.s.data());
      for (int i = 0; i < rows; ++i) for (int k = J - 1; k >= 0; --k) {
        const std::size_t t = k * n + row + i;
        double A = 0.0, S = 0.0;
        for (int r = 0; r < size; ++r) {                         // from the weighted direction back to the direction itself
          double* v = &w.Q[4 * (r / 4 * len + (std::size_t)k * rows + i) + r % 4];
          if (k + 1 < J) *v -= f.l1[t] * v[4 * rows];
          x[r] = *v = f.l0[t] > 0.0 ? *v / f.l0[t] : 0.0;        // no information about this row: no misfit to be seen
          A += x[r] * p.mean[r];
        }
        for (int r = 0; r < size; ++r) S += x[r] * dot(&p.cov[(std::size_t)r * size], x.data(), size);
        mean[t] += share * A;
        variance[t] += share * (S + A * A);
      }
    }
  }
  for (std::size_t t = 0; t < n * J; ++t) variance[t] = std::max(variance[t] - mean[t] * mean[t], 0.0);
}

}  // namespace dg
