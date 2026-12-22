// inputs.h -- what the networks read of a data set and of the model fitted to it.
#ifndef DEEPGOF_INPUTS_H
#define DEEPGOF_INPUTS_H

#include <cstddef>
#include <string>
#include <vector>

namespace dg {

const int MAX_K = 5;                        // the networks have inputs for five categories
const int D_TOK = 2, D_ROW = 22;            // EqNet: numbers for each covariate of a row, and for the row
const int D_WAVE = 12, D_DROW = 11;         // the same for BFNet
const int D_SET = 6;                        // numbers for the data set
const int BLOCK = 64;                       // rows that BFNet works on together

// The options of a network, as they stand in the header of its weight file
struct Config {
  std::string arch;                         // "eqnet" or "bfnet"
  bool randomised = false;                  // residual of a row: randomised quantile residual, or its mean given the outcome
  int hidden = 32, layers = 3, head = 64;
  // BFNet only. Groups and directions per group for one covariate (h1, r1), for the whole row (h0, r0), for pairs (h2, r2)
  // and for triples of covariates (h3, r3); hq groups for all squares and products of two covariates at once, and hv groups for
  // the same functions as variance of a random part of the linear predictor. joint: also all covariates together. psi: a direction may depend on
  // the linear predictor of its own cut point. mean: the coefficients of the directions have a learned mean (1), or this mean
  // and its negative with equal chances (2). nodes: the coefficients of single covariates and of the row lie on this many
  // learned points, and on their negatives too if sym is 1; nodes2: the same for pairs. pw: the weights of the places depend
  // on the data, like the directions. pure: the score is the averaged Bayes factor, without a correction by a further
  // network. cut: this correction is divided by sqrt(n) / 10. eq: width of an EqNet part. A zero switches a part off.
  // lev: the networks were trained with the factor for the observed outcome, see Fitted::shrink.
  int h1 = 4, r1 = 4, h0 = 2, r0 = 4, h2 = 2, r2 = 4, h3 = 0, r3 = 4, hq = 0, hv = 0, joint = 1, psi = 0, mean = 0, nodes = 0, nodes2 = 0,
      sym = 1, pw = 0, pure = 0, cut = 0, emb = 32, eq = 0, lev = 0;
  // Sizes of the training data. The networks are told the numbers of rows and columns, and never one outside this range.
  int least_rows = 100, most_rows = 800, most_columns = 15;
  // Steps of Fisher scoring that an outcome drawn at the fit takes towards its own fit before it is scored
  int steps = 0;
  // Several networks: average their scores, or the exponentials of them, which are Bayes factors if pure is 1
  bool average_exp = false;

  bool bayes() const { return arch == "bfnet"; }
  bool reads_outcome() const { return arch == "eqnet" || eq > 0; }
  bool needs_uniforms() const { return randomised && reads_outcome(); }
};

// The covariates. The networks see the columns X. The model was fitted with the columns `basis` and cut points, and a
// misfit is what is left outside their span; the two sets of columns may differ. An offset is a part of the linear predictor
// that has no parameter, so it is not among the columns.
struct Design {
  Design(const double* X, int p, const double* basis, int r, const double* offset, int n, int K, const Config& cfg);
  const double* basis;                      // n x r, by columns
  const double* offset;                     // n numbers, or NULL
  int n, p, r, K, J;                        // J = K - 1 cut points
  std::vector<double> Z;                    // X with standardised columns
  std::vector<float> tok;                   // EqNet: n p x 2, value and flag of a two-valued column
  std::vector<float> wave;                  // BFNet: n p x 12, functions of the value and of its rank
  std::vector<double> panels;               // BFNet: `basis` in panels of four columns, see cross4()
  std::vector<double> sets;                 // log n, one-hot K, p
};

// Outcome vectors for the rows of a design, in panels of four vectors, row by row. Categories count from 0 here.
class Outcomes {
 public:
  // The vectors below `observed` are outcomes that the model was fitted to, the others were drawn at this fit.
  Outcomes(int rows, int vectors, int fitted_to) : n(rows), count(vectors), observed(fitted_to), y_((std::size_t)panels() * rows * 4, 0) {}
  const int n, count, observed;
  int panels() const { return (count + 3) / 4; }
  void set(int vector, const int* y) { for (int i = 0; i < n; ++i) y_[((std::size_t)(vector / 4) * n + i) * 4 + vector % 4] = (unsigned char)(y[i] - 1); }
  const unsigned char* panel(int k, int row) const { return &y_[((std::size_t)k * n + row) * 4]; }
  // For many outcome vectors: runs of `run` rows and the combinations of their categories, see pick_runs(). Every block of rows
  // begins a new run. codes() gives the first run of a block; the next one follows 4 panels() numbers later.
  int run = 1;
  static const int MOST_SUMS = 512;
  void make_runs(int K);                         // to be called when all vectors are set; leaves run = 1 if it does not pay
  const unsigned short* codes(int row) const { return &codes_[(std::size_t)(row / BLOCK) * ((BLOCK + run - 1) / run) * 4 * panels()]; }
  // Standardised residuals, if they are not those at the fit, see Fitted::approach(). A panel holds blocks of rows, each of
  // them cut point by cut point and row by row.
  std::vector<double> residuals;
  const double* residual_panel(int k, int row, int J) const { return &residuals[((std::size_t)k * n + row) * 4 * J]; }
 private:
  std::vector<unsigned char> y_;
  std::vector<unsigned short> codes_;
};

// What the networks read of a fitted model. One object serves many fits to the same design.
//
// BFNet works with the linear predictors eta_k = theta_k - x'b, k = 1..J. Let I_i be the information of row i for them and
// s_i the score. Then I_i = L_i L_i' with L_i lower bidiagonal, and the numbers L_i^-1 s_i are the standardised residuals of
// the comparisons of Y <= k with Y = k + 1, given that Y <= k + 1.
class Fitted {
 public:
  // leverage: use the factor `shrink`. ridge: the one of CumLogit, if the estimates come from a fit with a prior.
  Fitted(const Design& d, const Config& cfg, bool leverage, double ridge = 0.0);
  void read(const double* psi);                  // psi = cut points and slopes of `basis`
  void respond(const int* y, const double* u);   // for networks that read the outcome: y holds 1..K, u uniforms (may be 0)
  // Gives the drawn outcome vectors the residuals they have after some steps of Fisher scoring from this fit towards their
  // own fits. The observed ones get their residuals at this fit. The information stays the one of this fit.
  void approach(Outcomes& y, int steps) const;
  const std::vector<double>& prob() const { return P; }                      // n x K, by columns
  std::vector<float> rowf;                  // EqNet: n x 22
  std::vector<float> drow, wave;            // BFNet: n x 11, and the covariate inputs with the fitted predictor put in
  // BFNet, n x J by columns: diagonal and lower diagonal of L_i, their sum v = L_i'1, the residual if Y <= k (`below`) and if
  // Y = k + 1 (minus `at`; it is 0 above), and the linear predictors, scaled. If needed, L_i'(1 - 2 F) with F = P(Y <= k), and the
  // logs of prob().
  std::vector<double> l0, l1, v, below, at, e, bend, log_prob;
  std::vector<double> L;                    // Cholesky factor of the information of the parameters, J + r rows
  // The fit has followed the observed outcome, so the fitted variances are too small for it, by about the factor 1 - h_i in a
  // row with leverage h_i. A drawn outcome has no part in the fit. To put both on the same footing the residuals of an
  // observed outcome are multiplied by sqrt(1 - h_i), one number for each row. Empty if the factor is switched off.
  std::vector<double> shrink;
  bool ok = true;                           // false if it does not exist
 private:
  const Design& d;
  const Config& cfg;
  bool leverage_;
  double ridge_;
  double spread_ = 1.0;                     // the linear predictor is divided by it in rowf
  std::vector<double> theta, eta, G, P, inv;                 // the linear predictors are theta_k - eta_i
  void information();
  void leverage(const std::vector<double>& factor);
};

}  // namespace dg

#endif
