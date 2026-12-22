// bootstrap.h -- the test: score the observed outcome, then outcomes simulated from the fitted model.
#ifndef DEEPGOF_BOOTSTRAP_H
#define DEEPGOF_BOOTSTRAP_H

#include <cstdint>
#include <functional>
#include <vector>
#include "cumlogit.h"
#include "network.h"

namespace dg {

const int MAX_DRAWS = 6;             // a simulated outcome that cannot be fitted is drawn again, at most five times

// The data and the model. The networks see the columns X, and the model is fitted with the columns `basis` and an offset. The
// response may have more categories than the networks can read. The model is fitted with all of them, and then neighbouring ones are
// merged: a proportional-odds model stays one, with the same slopes and with the cut points between the groups.
struct Problem {
  const double* X;
  int p;
  const double* basis;
  int r;
  const double* offset;              // n numbers, or NULL
  const int* y;                      // 1..K
  int n, K;
  std::vector<int> group;            // 1, ..., 1, 2, ..., 2, ...: the category after merging for each of the K categories
  double ridge;                      // for a fit with a prior, see CumLogit
  int seen() const { return group.back(); }
};

struct Settings {
  std::vector<int> networks;         // which networks of the file; how their scores are joined is in Config::average_exp
  bool leverage = false;             // multiply the residuals of observed outcomes by Fitted::shrink
  bool refit = false;                // fit the model again to every simulated outcome, or score all of them at the fit
  int nsim = 999;                    // number of simulated outcome vectors
  int h = 0;                         // with refits: stop after h scores at least as large as the observed one; 0 = never
  int cores = 1;
  std::uint32_t seed = 1;
};

struct Result {
  FitStatus status = FIT_OK;         // of the observed fit; nothing else is filled in if it is not FIT_OK
  std::vector<double> psi;           // its cut points and slopes, before categories are merged
  double loglik = 0.0;
  int iterations = 0;
  std::vector<double> scores;        // of the observed outcome, then of the simulated ones; NaN for a refit that does not exist
  std::vector<int> draws;            // with refits: how many outcomes were drawn for each of them
  bool stopped = false;              // true if the h-th exceedance ended the run
  std::vector<Detail> detail;        // of the observed outcome, one for each network; empty for EqNet
  // Log Bayes factors of the places over all networks, see join_places(): those of the observed outcome, the number of simulated
  // outcomes with at least the same value at a place, and the largest value over the places for every simulated one
  std::vector<double> place;
  std::vector<int> above;
  std::vector<double> largest;
};

// `pause` is called now and then from the calling thread; it may throw to end the run.
Result run_test(const Model& model, const Problem& a, const Settings& s, const std::function<void()>& pause);

}  // namespace dg

#endif
