// layers.cpp -- see layers.h
#include "layers.h"

#include <algorithm>
#include <stdexcept>
#include "simd.h"

namespace dg {

// ---------------------------------------------------------------- weights by name
void Tensors::add(const std::string& name, int rows, int cols, const std::vector<float>& values) {
  Item it;
  it.name = name; it.rows = rows; it.cols = cols; it.v = values; it.read = values.empty();
  items_.push_back(it);
}

const std::vector<float>& Tensors::get(const std::string& name, int rows, int cols) const {
  for (const Item& it : items_) if (it.name == name) {
    if (it.rows != rows || it.cols != cols) throw std::runtime_error("weight file: wrong shape of " + name);
    it.read = true;
    return it.v;
  }
  throw std::runtime_error("weight file: no weights named " + name);
}

std::string Tensors::unread() const {
  for (const Item& it : items_) if (!it.read) return it.name;
  return "";
}

// ---------------------------------------------------------------- linear maps
void Linear::set(const std::vector<float>& w, int rows, int cols) {
  out = rows; in = cols;
  const int panels = pad8(out) / 8;
  w_.assign((std::size_t)panels * in * 8, 0.0f);
  for (int o = 0; o < out; ++o) for (int i = 0; i < in; ++i)
    w_[((std::size_t)(o / 8) * in + i) * 8 + o % 8] = w[(std::size_t)o * in + i];
}

namespace {

// eight outputs of four vectors at a time
inline void kernel4(const float* w, int in, const float* x, int ldx, float* y, int ldy) {
  const float *x0 = x, *x1 = x + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
  const vf z = splat(0.0f);
  vf a0 = z, a1 = z, a2 = z, a3 = z, b0 = z, b1 = z, b2 = z, b3 = z;
  for (int m = 0; m < in; ++m, w += 8) {
    const vf p = vload(w), q = vload(w + 4);
    vf s = splat(x0[m]); a0 += s * p; b0 += s * q;
    s = splat(x1[m]); a1 += s * p; b1 += s * q;
    s = splat(x2[m]); a2 += s * p; b2 += s * q;
    s = splat(x3[m]); a3 += s * p; b3 += s * q;
  }
  vstore(y, a0); vstore(y + 4, b0); y += ldy;
  vstore(y, a1); vstore(y + 4, b1); y += ldy;
  vstore(y, a2); vstore(y + 4, b2); y += ldy;
  vstore(y, a3); vstore(y + 4, b3);
}

inline void kernel1(const float* w, int in, const float* x, float* y) {
  vf a = splat(0.0f), b = a;
  for (int m = 0; m < in; ++m, w += 8) {
    const vf s = splat(x[m]);
    a += s * vload(w); b += s * vload(w + 4);
  }
  vstore(y, a); vstore(y + 4, b);
}

}  // namespace

void Linear::apply(const float* x, int ldx, int count, float* y, int ldy) const {
  const int panels = pad8(out) / 8;
  int t = 0;
  for (; t + 4 <= count; t += 4)
    for (int k = 0; k < panels; ++k)
      kernel4(&w_[(std::size_t)k * in * 8], in, x + (std::size_t)t * ldx, ldx, y + (std::size_t)t * ldy + 8 * k, ldy);
  for (; t < count; ++t)
    for (int k = 0; k < panels; ++k)
      kernel1(&w_[(std::size_t)k * in * 8], in, x + (std::size_t)t * ldx, y + (std::size_t)t * ldy + 8 * k);
}

void Mlp::load(const Tensors& t, const std::string& name, const std::vector<int>& widths, bool single, bool bias) {
  layers_.clear();
  for (std::size_t k = 0; k + 1 < widths.size(); ++k) {
    const std::string nm = single ? name : name + "." + std::to_string(2 * k);
    Layer L;
    L.in = widths[k]; L.out = widths[k + 1];
    const std::vector<float>& w = t.get(nm + ".weight", L.out, L.in);
    const int panels = (L.out + 3) / 4;
    L.w.assign((std::size_t)panels * L.in * 4, 0.0);
    L.b.assign((std::size_t)panels * 4, 0.0);
    for (int o = 0; o < L.out; ++o) for (int i = 0; i < L.in; ++i)
      L.w[((std::size_t)(o / 4) * L.in + i) * 4 + o % 4] = w[(std::size_t)o * L.in + i];
    if (bias) { const std::vector<float>& b = t.get(nm + ".bias", L.out, 0); std::copy(b.begin(), b.end(), L.b.begin()); }
    layers_.push_back(L);
  }
}

const double* Mlp::four(const double* x, std::vector<double>& work) const {
  std::size_t need = 0;
  for (const Layer& L : layers_) need += 4 * L.b.size();
  if (work.size() < need) work.resize(need);
  double* y = work.data();
  for (std::size_t k = 0; k < layers_.size(); ++k) {
    const Layer& L = layers_[k];
    const std::size_t out = L.b.size();
    for (std::size_t o = 0; o < out; ++o) for (int v = 0; v < 4; ++v) y[4 * o + v] = L.b[o];
    for (std::size_t o = 0; o < out; o += 4) cross4(&L.w[o * L.in], x, L.in, y + 4 * o, 4);
    if (k + 1 < layers_.size()) for (std::size_t o = 0; o < 4 * out; o += 2) vstore(y + o, relu(vload(y + o)));
    x = y;
    y += 4 * out;
  }
  return x;
}

std::vector<double> Mlp::operator()(const std::vector<double>& x) const {
  std::vector<double> x4(4 * x.size()), work;
  for (std::size_t i = 0; i < x4.size(); ++i) x4[i] = x[i / 4];
  const double* y = four(x4.data(), work);
  std::vector<double> out(layers_.back().out);
  for (std::size_t o = 0; o < out.size(); ++o) out[o] = y[4 * o];
  return out;
}

// ---------------------------------------------------------------- exchangeable trunk
void ExLayer::load(const Tensors& t, const std::string& name, int d_in, int d_out) {
  a.set(t.get(name + ".a.weight", d_out, d_in), d_out, d_in);
  r.set(t.get(name + ".r.weight", d_out, d_in), d_out, d_in);
  c.set(t.get(name + ".c.weight", d_out, d_in), d_out, d_in);
  g.set(t.get(name + ".g.weight", d_out, d_in), d_out, d_in);
  bias = t.get(name + ".a.bias", d_out, 0);
  bias.resize(pad8(d_out), 0.0f);
}

void Trunk::load(const Tensors& t, const std::string& prefix, int dt, int dr, int hid, int layers) {
  if (hid < 1 || layers < 1) throw std::runtime_error("weight file: bad width or number of layers");
  d_tok = dt; d_row = dr; hidden = hid; width = pad8(hid);
  tok_in_.load(t, prefix + "tok_in", d_tok, hidden);
  row_in_.set(t.get(prefix + "row_in.weight", hidden, d_row), hidden, d_row);
  rowmean_in_.set(t.get(prefix + "rowmean_in.weight", hidden, d_row), hidden, d_row);
  more_.assign(layers - 1, ExLayer());
  for (int l = 0; l + 1 < layers; ++l) more_[l].load(t, prefix + "layers." + std::to_string(l), hidden, hidden);
}

namespace {

// Rows are handled in blocks of about 64 tokens. The sums over the rows are kept in single precision for about 64 rows
// and then moved to double, so that they lose nothing for large n.
const int TOKENS = 64;
inline int block_rows(int P) { return std::max(4, TOKENS / P / 4 * 4); }

struct ColumnSums {
  std::vector<float>& acc;
  std::vector<double>& sum;
  int since;
  ColumnSums(TrunkWork& w, int P, int D) : acc(w.acc), sum(w.sum), since(0) {
    acc.assign((std::size_t)P * D, 0.0f); sum.assign((std::size_t)P * D, 0.0);
  }
  void done(int rows, bool last) {
    since += rows;
    if (since < TOKENS && !last) return;
    for (std::size_t k = 0; k < acc.size(); ++k) { sum[k] += acc[k]; acc[k] = 0.0f; }
    since = 0;
  }
};

// h_ij <- relu(h_ij + t_ij + u_i + v_j), or without the old h_ij, for a block of rows
template <bool RESIDUAL>
inline void finish(float* h, const float* t, const float* u, const float* v, int rows, int P, int D, float* acc) {
  for (int i = 0; i < rows; ++i, u += D) for (int j = 0; j < P; ++j, h += D, t += D) {
    const float* vj = v + (std::size_t)j * D;
    float* s = acc + (std::size_t)j * D;
    for (int k = 0; k < D; k += 4) {
      vf x = vload(t + k) + (vload(u + k) + vload(vj + k));
      if (RESIDUAL) x = vload(h + k) + x;
      x = relu(x);
      vstore(h + k, x); vstore(s + k, vload(s + k) + x);
    }
  }
}

}  // namespace

void Trunk::first(const float* tok, const float* rowf, int n, int P, float* h, TrunkWork& w) const {
  const int D = width, d = d_tok, nb = block_rows(P);
  // means of the tokens by row, by column and overall
  w.col.assign((std::size_t)P * d, 0.0);
  w.row.resize((std::size_t)n * d);
  for (int i = 0; i < n; ++i) for (int k = 0; k < d; ++k) {
    double s = 0.0;
    for (int j = 0; j < P; ++j) {
      const double x = tok[((std::size_t)i * P + j) * d + k];
      s += x; w.col[(std::size_t)j * d + k] += x;
    }
    w.row[(std::size_t)i * d + k] = (float)(s / P);
  }
  w.mean.resize((std::size_t)(P + 1) * d);
  for (int k = 0; k < d; ++k) {
    double g = 0.0;
    for (int j = 0; j < P; ++j) {
      const double c = w.col[(std::size_t)j * d + k] / n;
      g += c; w.mean[(std::size_t)j * d + k] = (float)c;
    }
    w.mean[(std::size_t)P * d + k] = (float)(g / P);
  }
  // v_j: column mean, grand mean, bias and the mean of the row features
  std::vector<float> grand(D), feat(D);
  w.v.resize((std::size_t)P * D);
  tok_in_.c.apply(w.mean.data(), d, P, w.v.data(), D);
  tok_in_.g.apply(&w.mean[(std::size_t)P * d], d, 1, grand.data(), D);
  w.col.assign(d_row, 0.0);
  for (int i = 0; i < n; ++i) for (int k = 0; k < d_row; ++k) w.col[k] += rowf[(std::size_t)i * d_row + k];
  w.mean.resize(d_row);
  for (int k = 0; k < d_row; ++k) w.mean[k] = (float)(w.col[k] / n);
  rowmean_in_.apply(w.mean.data(), d_row, 1, feat.data(), D);
  for (int j = 0; j < P; ++j) for (int k = 0; k < D; ++k)
    w.v[(std::size_t)j * D + k] += grand[k] + tok_in_.bias[k] + feat[k];

  // u_i: row mean and row features
  w.u.resize((std::size_t)nb * D); w.mean.resize((std::size_t)nb * D); w.tmp.resize((std::size_t)nb * P * D);
  ColumnSums cs(w, P, D);
  for (int i0 = 0; i0 < n; i0 += nb) {
    const int rows = std::min(nb, n - i0);
    tok_in_.r.apply(&w.row[(std::size_t)i0 * d], d, rows, w.u.data(), D);
    row_in_.apply(rowf + (std::size_t)i0 * d_row, d_row, rows, w.mean.data(), D);
    for (std::size_t k = 0; k < (std::size_t)rows * D; ++k) w.u[k] += w.mean[k];
    tok_in_.a.apply(tok + (std::size_t)i0 * P * d, d, rows * P, w.tmp.data(), D);
    finish<false>(h + (std::size_t)i0 * P * D, w.tmp.data(), w.u.data(), w.v.data(), rows, P, D, w.acc.data());
    cs.done(rows, i0 + rows == n);
  }
}

void Trunk::next(const ExLayer& L, int n, int P, float* h, TrunkWork& w) const {
  const int D = width, nb = block_rows(P);
  // v_j: column mean, grand mean and bias
  w.mean.resize((std::size_t)(P + 1) * D);
  for (int k = 0; k < D; ++k) {
    double g = 0.0;
    for (int j = 0; j < P; ++j) {
      const double c = w.sum[(std::size_t)j * D + k] / n;
      g += c; w.mean[(std::size_t)j * D + k] = (float)c;
    }
    w.mean[(std::size_t)P * D + k] = (float)(g / P);
  }
  std::vector<float> grand(D);
  w.v.resize((std::size_t)P * D);
  L.c.apply(w.mean.data(), D, P, w.v.data(), D);
  L.g.apply(&w.mean[(std::size_t)P * D], D, 1, grand.data(), D);
  for (int j = 0; j < P; ++j) for (int k = 0; k < D; ++k) w.v[(std::size_t)j * D + k] += grand[k] + L.bias[k];

  // u_i: row mean
  w.row.resize((std::size_t)nb * D); w.u.resize((std::size_t)nb * D); w.tmp.resize((std::size_t)nb * P * D);
  const vf inv = splat(1.0f / P);
  ColumnSums cs(w, P, D);
  for (int i0 = 0; i0 < n; i0 += nb) {
    const int rows = std::min(nb, n - i0);
    float* hb = h + (std::size_t)i0 * P * D;
    for (int i = 0; i < rows; ++i) {
      const float* x = hb + (std::size_t)i * P * D;
      for (int k = 0; k < D; k += 4) {
        vf s = vload(x + k);
        for (int j = 1; j < P; ++j) s += vload(x + (std::size_t)j * D + k);
        vstore(&w.row[(std::size_t)i * D + k], s * inv);
      }
    }
    L.r.apply(w.row.data(), D, rows, w.u.data(), D);
    L.a.apply(hb, D, rows * P, w.tmp.data(), D);
    finish<true>(hb, w.tmp.data(), w.u.data(), w.v.data(), rows, P, D, w.acc.data());
    cs.done(rows, i0 + rows == n);
  }
}

void Trunk::forward(const float* tok, const float* rowf, int n, int P, std::vector<float>& h, TrunkWork& w) const {
  h.resize((std::size_t)n * P * width);
  first(tok, rowf, n, P, h.data(), w);
  for (const ExLayer& L : more_) next(L, n, P, h.data(), w);
}

}  // namespace dg
