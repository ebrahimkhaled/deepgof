// bfnet.h -- the network that proposes directions of misfit and turns their efficient scores into log Bayes factors.
//
// Let g_i be the values of some directions in row i, one row of g_i for each cut point, D_i = [I, -1 b_i'] the design of the
// model, and I_i = L_i L_i' the information of the row. R holds the weighted directions L_i'g_i after their projection on the
// weighted design L_i'D_i, and z the standardised residuals L_i^-1 s_i. Then
//     U = R'z   and   V = R'R
// are the efficient scores of the directions and their information, and
//     (U + mu)'(I + V)^-1 (U + mu) / 2 - mu'mu / 2 - log det(I + V) / 2
// is the log Bayes factor of a misfit along these directions, with independent N(mu, 1) coefficients, against no misfit.
// The outcome enters only through z. V is a product R'R and not a difference, which would lose every digit for a
// direction that the model contains.
//
// With the options `nodes` and `nodes2` the coefficients take one of a few values c instead. The misfit f = R c turns the probability p_k of
// category k in a row into p_k exp(z_k'f) / sum_l p_l exp(z_l'f), with z_k the residuals of the row if it falls in category k.
// For two categories this is a shift of the logit. The log likelihood ratio is then c'U - cost(c), where the cost is the sum over
// the rows of log sum_l p_l exp(z_l'f), and the Bayes factor is the weighted mean of the ratios over the values c.
#ifndef DEEPGOF_BFNET_H
#define DEEPGOF_BFNET_H

#include <vector>
#include "network.h"

namespace dg {

// A linear map with bias from the hidden vectors of the trunk to the values of the directions, in single precision
class Proposal {
 public:
  int width = 0;                            // distance between two outputs
  // The map has `each` outputs for every one of M directions; only the first `keep` of them are computed.
  void load(const Tensors& t, const std::string& name, int in, int M, int each, int keep);
  void apply(const float* x, int ldx, std::size_t count, std::vector<float>& y) const;
 private:
  Linear map_;
  std::vector<float> bias_;
};

// Directions of one group for the covariates first, ..., last - 1, for the whole row, for the pair (first, last), for the triple
// (first, last, third), for all squares and products of functions a(x_j) of the covariates, or for all these products times
// 1 - 2 F(eta_k). The last ones are what a random part of the linear predictor adds if its variance is v(x) = sum c_jl a(x_j) a(x_l),
// as with slopes that vary between the rows: E F(eta + d) is about F(eta) + v F''(eta) / 2, and F'' = F' (1 - 2 F). A set for a
// pair or a triple may go on with the directions of the next groups.
struct DirectionSet {
  enum Kind { COVARIATES, ROW, PAIR, TRIPLE, PRODUCTS, SPREAD } kind;
  int group, first, last, third, size;
  bool member() const { return kind == PAIR || kind == TRIPLE; }
  int group_at(int direction, int each) const { return member() ? group + direction / each : group; }
};

// Prior distributions of the coefficients of the directions of one group
struct Prior {
  std::vector<double> mu;                   // groups x directions: the means of normal distributions; empty if they are zero
  int points = 0;                           // or values c for the coefficients, groups x points x directions,
  std::vector<double> value, log_weight;    //   and the logs of their probabilities, groups x points
};

// One Bayes factor: m directions, counted from direction `first` of panel `panel` on
struct Factor {
  int panel, first, m;
  bool both;                                // the coefficients have mean mu or -mu
  double add;                               // the part that does not depend on the outcome
  std::vector<double> L, var, mu, w;        // Cholesky factor of I + V, diagonal of V, mu, and L^-1 mu
  std::vector<double> value, offset;        // for a prior on points: the points by rows, and log probability minus cost
};

class BFNet : public Net {
 public:
  BFNet(const Tensors& t, const Config& cfg);
  int places(int P) const override { return P + pairs(P) + triples(P) + (c.h0 > 0) + (c.hv > 0); }
  void score(const Design& d, const Fitted& f, const Outcomes& y, Work& w, double* out, Detail* detail) const override;
  void shape(const Design& d, const Fitted& f, const Outcomes& y, int place, Work& w, double* mean, double* variance) const override;

 private:
  struct Family;                            // what is summed up over the covariates, the pairs or the triples
  Config c;
  int M1, M0, M2, M3;                       // directions for one covariate, for the whole row, for a pair and for a triple
  int joint_at, row_at, pair_at, triple_at, product_at, spread_at, terms;   // the terms of the average: h1 for single covariates, then these
  Trunk dir_;
  Proposal g1_[MAX_K], g0_[MAX_K];          // by the number of cut points
  Proposal c1_, c0_, a2_, a3_, product_[2];             // product_: for PRODUCTS and for SPREAD
  Mlp scale_, scale3_, prior_, w1_, w2_, w3_, wg_, phi1_, phi2_, rho_;
  std::vector<double> product_scale_[2];    // log scales of squares and of products, by group
  Prior prior_of_[4];                       // for single covariates, the row, pairs, and N(0, 1) for all other sets
  EqBody eq_;

  int pairs(int P) const { return c.h2 ? P * (P - 1) / 2 : 0; }
  int triples(int P) const { return c.h3 ? P * (P - 1) * (P - 2) / 6 : 0; }
  void propose(const Design& d, const Fitted& f, Work& w) const;
  void fill(const DirectionSet& s, const Design& d, const Fitted& f, const Work& w, int row, int rows, double* Q) const;
  void collect(const std::vector<DirectionSet>& sets, const Design& d, const Fitted& f, const Outcomes& y, Work& w) const;
  void add_costs(const DirectionSet& s, const Prior& a, int m, const Fitted& f, int n, int K, int row, int rows, const double* T, double* cost) const;
  Factor factor(const Work& w, int set, const DirectionSet& s, int first, int m, const Prior& a) const;
  void visit(Family& a, int from, const std::vector<Factor>& b, const Mlp* phi, const Design& d, const Outcomes& y, Work& w, Detail* detail) const;
};

}  // namespace dg

#endif
