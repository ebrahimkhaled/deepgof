// layers.h -- the building blocks of the networks: linear maps, small multilayer perceptrons and the exchangeable trunk
// that reads a data set as a grid of rows and covariate columns.
#ifndef DEEPGOF_LAYERS_H
#define DEEPGOF_LAYERS_H

#include <string>
#include <vector>

namespace dg {

inline int pad8(int d) { return (d + 7) / 8 * 8; }

// The weights of one network: named matrices stored by rows, as PyTorch stores them. get() stops if a matrix is missing
// or has another shape than the architecture needs. unread() names a matrix that nobody asked for, and is empty if there
// is none: a network with such a matrix has a part that this code does not know.
class Tensors {
 public:
  void add(const std::string& name, int rows, int cols, const std::vector<float>& values);   // cols = 0 for a vector
  const std::vector<float>& get(const std::string& name, int rows, int cols) const;
  std::string unread() const;
 private:
  struct Item { std::string name; int rows, cols; std::vector<float> v; mutable bool read; };
  std::vector<Item> items_;
};

// y = W x for many vectors x at once, in single precision
class Linear {
 public:
  int in = 0, out = 0;
  void set(const std::vector<float>& w, int rows, int cols);
  // y_t = W x_t, t < count. The x_t are ldx apart, the y_t ldy >= pad8(out) apart.
  void apply(const float* x, int ldx, int count, float* y, int ldy) const;
 private:
  std::vector<float> w_;          // panels of 8 outputs: [panel][input][8]
};

// linear layers with ReLU between them, in double precision, for four vectors at a time
class Mlp {
 public:
  // the layers are called name.0, name.2, ..., or just `name` for a single one, which may have no bias
  void load(const Tensors& t, const std::string& name, const std::vector<int>& widths, bool single = false, bool bias = true);
  // x holds inputs x 4 numbers. The result, outputs x 4 numbers, stands in `work` until the next call with it.
  const double* four(const double* x, std::vector<double>& work) const;
  std::vector<double> operator()(const std::vector<double>& x) const;        // one vector
 private:
  struct Layer { int in, out; std::vector<double> w, b; };                   // w in panels of four outputs: [panel][input][4]
  std::vector<Layer> layers_;
};

// The exchangeable layer of Hartford et al. (2018): every token goes through its own map, and the mean of its row, the
// mean of its column and the grand mean through three more.
struct ExLayer {
  Linear a, r, c, g;
  std::vector<float> bias;
  void load(const Tensors& t, const std::string& name, int d_in, int d_out);
};

struct TrunkWork {
  std::vector<float> u, v, tmp, acc, mean, row;
  std::vector<double> sum, col;
};

// First layer (tokens plus row features), then residual exchangeable layers, with ReLU after each.
class Trunk {
 public:
  int d_tok = 0, d_row = 0, hidden = 0, width = 0;    // width = hidden rounded up to a multiple of 8
  void load(const Tensors& t, const std::string& prefix, int d_tok, int d_row, int hidden, int layers);
  // tok is n P x d_tok (row by row, then covariate by covariate), rowf n x d_row. h becomes n P x width, and w.sum holds
  // the sums of h over the rows (P x width) afterwards.
  void forward(const float* tok, const float* rowf, int n, int P, std::vector<float>& h, TrunkWork& w) const;
 private:
  ExLayer tok_in_;
  Linear row_in_, rowmean_in_;
  std::vector<ExLayer> more_;
  void first(const float* tok, const float* rowf, int n, int P, float* h, TrunkWork& w) const;
  void next(const ExLayer& L, int n, int P, float* h, TrunkWork& w) const;
};

}  // namespace dg

#endif
