// cumlogit.h -- maximum likelihood for the cumulative logit model with common slopes,
//     P(y <= k | x) = 1 / (1 + exp(-(theta_k - x'b - offset))),  k = 1..K-1.
// K = 2 is binary logistic regression.
#ifndef DEEPGOF_CUMLOGIT_H
#define DEEPGOF_CUMLOGIT_H

#include <vector>
#include "smallmat.h"

namespace dg {

enum FitStatus {
  FIT_OK = 0,
  FIT_EMPTY_CATEGORY = 1,    // a response category has no observation
  FIT_BAD_START = 2,         // no start value gives a finite log-likelihood
  FIT_SINGULAR = 3,          // the information matrix cannot be inverted
  FIT_NO_ASCENT = 4,         // forty step halvings without progress
  FIT_DIVERGED = 5,          // estimates run off: complete or quasi-complete separation
  FIT_NO_CONVERGENCE = 6     // the score is still not zero at the end
};

// Fisher scoring with step halving. The object keeps its working arrays, so one object per thread refits the same
// design many times without new memory.
//
// With ridge > 0 the slopes have independent normal prior distributions with mean 0 and variance 1 / ridge, and the
// estimates maximise the likelihood times this prior density. The cut points have no prior. Such estimates exist for
// every response without an empty category, also if the covariates separate the categories.
class CumLogit {
 public:
  CumLogit(const double* X, const double* offset, int n, int p, int K, double ridge = 0.0);      // offset may be NULL

  // y holds 1..K. start = (theta, b), or NULL for the empirical cumulative logits with b = 0.
  FitStatus fit(const int* y, const double* start, int maxit = 200);

  int q() const { return q_; }
  int iterations() const { return iter_; }
  double loglik() const { return cur_.ll; }                    // without the prior
  double max_score() const;
  const std::vector<double>& psi() const { return cur_.psi; }
  const std::vector<double>& prob() const { return cur_.P; }   // n x K, by columns, at psi()

 private:
  struct State {
    std::vector<double> psi, P, f, U, I;
    double ll = 0.0, prior = 0.0;
    double value() const { return ll + prior; }
  };
  const double* X_;
  const double* offset_;
  int n_, p_, K_, J_, q_, iter_ = 0;
  double ridge_;
  State cur_, try_;
  std::vector<double> eta_, gam_, bar_, w_, v_, wx_;
  LU lu_;

  void default_start(const int* y, std::vector<double>& psi) const;
  bool evaluate(const int* y, State& s);       // probabilities and log-likelihood; false if one is not positive
  void derivatives(const int* y, State& s);    // score and expected information
};

}  // namespace dg

#endif
