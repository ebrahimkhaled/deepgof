// network.h -- the networks and the weight file.
//
// A network maps a fitted cumulative logit model and an outcome vector to one number; a large number means misfit.
//   EqNet   reads the covariates, the fitted probabilities and the residuals of every row as a grid of rows and columns.
//           The outcome is part of the input, so every outcome vector needs a pass of its own.
//   BFNet   reads the covariates and the fitted probabilities only, and proposes directions in which the model could be
//           wrong. Their efficient scores give log Bayes factors for one covariate, for a pair of covariates, for the whole
//           row and for all covariates together. The outcome enters only there, so one pass serves any number of outcome
//           vectors. See bfnet.h.
#ifndef DEEPGOF_NETWORK_H
#define DEEPGOF_NETWORK_H

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "inputs.h"
#include "layers.h"

namespace dg {

// Log Bayes factors of the first outcome vector, and the logs of their weights in the average: members x groups, by rows
struct Factors {
  int members = 0, groups = 0;
  std::vector<double> log_bf, log_weight;
  void size(int m, int g) { members = m; groups = g; log_bf.assign((std::size_t)m * g, 0.0); log_weight = log_bf; }
};

// What BFNet finds on the way to its score
struct Detail {
  Factors covariate, pair, triple, row, spread, joint, products;
  // Log Bayes factors of the places where a misfit can sit, places x outcome vectors by columns: the covariates, the pairs
  // (1,2), (1,3), ..., (p-1,p), the triples (1,2,3), (1,2,4), ..., the whole row, and a random part of the linear predictor
  // (`spread`). The groups of a place are averaged with their weights. `weight` holds the logs of the sums of these weights, one
  // for each place.
  int places = 0;
  std::vector<double> place, weight;
  // The weights of all groups and places of a network add up to one. This is the log of their sum before they were scaled. A network
  // counts by it when its score is joined with those of others.
  double total = 0.0;
};

struct Work {                               // memory of one thread
  const std::function<void()>* pause = 0;   // called now and then in long runs, if it is given; it may throw to end them
  TrunkWork trunk;
  std::vector<float> h, mean;               // hidden vectors of a trunk, and their means over the covariates
  // BFNet: what the maps on the hidden vectors give for one covariate, for the row, for a factor of a pair, of a triple, and of
  // a square or product (two kinds, see DirectionSet); the scales of the directions; log weights of the terms, and of covariates,
  // pairs and triples within a term
  std::vector<float> one, row, pair, triple, product[2], psi;
  std::vector<double> scale, triple_scale, term, one_weight, pair_weight, triple_weight;
  double total = 0.0;                       // see Detail::total
  // BFNet: the statistics of some sets of directions. Every set begins a new panel of four directions.
  std::vector<int> start;                   // first panel of each set
  std::vector<std::size_t> vstart;          // where its V begins
  std::vector<double> coef;                 // panels x (J + r, rounded up) x 4: regression on the design of the model
  std::vector<double> V;                    // one matrix for each set, right on and above the diagonal
  std::vector<double> U;                    // panels x panels of outcome vectors x 4 x 4
  std::vector<std::size_t> cstart;          // for priors on points: where the costs of a set begin, see Factor
  std::vector<double> cost;
  std::vector<double> Q, T, s, x, sums;
};

class Net {
 public:
  virtual ~Net() {}
  virtual int places(int) const { return 0; }                   // number of places for a given number of covariates, see Detail
  // Writes one score for each outcome vector to `out`, and the parts of the scores to `detail` if that is not 0.
  virtual void score(const Design& d, const Fitted& f, const Outcomes& y, Work& w, double* out, Detail* detail) const = 0;
  // The estimated misfit at one of the places above for the first outcome vector: posterior mean and variance of what has
  // to be added to the linear predictors, n x J by columns.
  virtual void shape(const Design& d, const Fitted& f, const Outcomes& y, int place, Work& w, double* mean, double* variance) const;
};

// The trunk of EqNet and its pooling: for every covariate the mean over the rows and the scaled sum of a linear map, then
// the maximum and the mean over the covariates.
class EqBody {
 public:
  void load(const Tensors& t, const std::string& prefix, int hidden, int layers);
  void pooled(const Design& d, const Fitted& f, Work& w, std::vector<double>& out) const;      // adds 4 hidden numbers to out
 private:
  Trunk trunk_;
  std::vector<double> lin_;
};

class EqNet : public Net {
 public:
  EqNet(const Tensors& t, const Config& c);
  void score(const Design& d, const Fitted& f, const Outcomes& y, Work& w, double* out, Detail* detail) const override;
 private:
  EqBody body_;
  Mlp rho_;
};

// A weight file: a text header, an empty line, and the weights of one or more networks of the same shape. The header holds the
// options of the networks and the SHA-256 sum of the weights. The weights are little-endian 32-bit floats, or 16-bit integers
// with a scale for each row of a matrix, see data-raw/export_weights.py.
class Model {
 public:
  Model(const unsigned char* bytes, std::size_t len);       // throws std::runtime_error if the file is not sound
  const Config& config() const { return cfg_; }
  int size() const { return (int)nets_.size(); }
  const Net& net(int i) const { return *nets_[i]; }
  const std::vector<std::pair<std::string, std::string>>& header() const { return header_; }
 private:
  Config cfg_;
  std::vector<std::unique_ptr<Net>> nets_;
  std::vector<std::pair<std::string, std::string>> header_;
  std::string field(const std::string& key) const;
};

}  // namespace dg

#endif
