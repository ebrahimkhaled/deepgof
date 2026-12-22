// interface.cpp -- the functions that R calls. Everything else in this folder is free of R.
#include <Rcpp.h>
#include "bootstrap.h"
#include "random.h"

using namespace Rcpp;

namespace {

NumericMatrix as_matrix(const std::vector<double>& v, int rows, int cols, bool by_row) {
  NumericMatrix M(rows, cols);
  for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
    M(i, j) = by_row ? v[(std::size_t)i * cols + j] : v[(std::size_t)j * rows + i];
  return M;
}

std::vector<int> network_index(const IntegerVector& networks, const dg::Model& m) {
  std::vector<int> k;
  for (int i : networks) {
    if (i < 1 || i > m.size()) stop("there is no network %d in this weight file", i);
    k.push_back(i - 1);
  }
  if (k.empty()) stop("no network was asked for");
  return k;
}

template <class Vector>
void check_response(const Vector& y, int n, int K) {
  if (y.size() != n) stop("the response and the covariates have different numbers of rows");
  for (int v : y) if (v == NA_INTEGER || v < 1 || v > K) stop("the response must hold 1 to %d", K);
}

void check_size(int n, int p, int K, int most = dg::MAX_K) {
  if (n < 2 || p < 1 || K < 2 || K > most) stop("bad size of the data set");
}

// an empty vector stands for no offset
const double* offset_of(const NumericVector& offset, int n) {
  if (offset.size() && offset.size() != n) stop("the offset has the wrong length");
  return offset.size() ? offset.begin() : 0;
}

// the log Bayes factors of one network and the logs of their weights
List factor_list(const dg::Detail& d) {
  const auto one = [](const dg::Factors& f) {
    return List::create(_["log_bf"] = as_matrix(f.log_bf, f.members, f.groups, true),
                        _["log_weight"] = as_matrix(f.log_weight, f.members, f.groups, true));
  };
  return List::create(_["covariate"] = one(d.covariate), _["pair"] = one(d.pair), _["triple"] = one(d.triple), _["row"] = one(d.row),
                      _["spread"] = one(d.spread), _["joint"] = one(d.joint), _["products"] = one(d.products));
}

}  // namespace

// Reads a weight file from memory. The header comes back as a named character vector.
// [[Rcpp::export(rng = false)]]
List dg_load(RawVector bytes) {
  XPtr<dg::Model> ptr(new dg::Model(RAW(bytes), bytes.size()), true);
  CharacterVector value, key;
  for (const auto& f : ptr->header()) { key.push_back(f.first); value.push_back(f.second); }
  value.names() = key;
  return List::create(_["ptr"] = ptr, _["header"] = value);
}

// Fit of the cumulative logit model by maximum likelihood, or with a normal prior for the slopes if ridge > 0; y holds 1..K, and an
// empty offset means none.
// [[Rcpp::export(rng = false)]]
List dg_fit(NumericMatrix X, IntegerVector y, int K, Nullable<NumericVector> start = R_NilValue, int maxit = 200,
            NumericVector offset = NumericVector(0), double ridge = 0) {
  const int n = X.nrow(), p = X.ncol();
  check_size(n, p, K, n);
  check_response(y, n, K);
  dg::CumLogit fit(X.begin(), offset_of(offset, n), n, p, K, ridge);
  NumericVector psi0;
  if (start.isNotNull()) {
    psi0 = NumericVector(start);
    if (psi0.size() != fit.q()) stop("wrong length of the start values");
  }
  const dg::FitStatus st = fit.fit(y.begin(), start.isNotNull() ? psi0.begin() : 0, maxit);
  return List::create(_["status"] = (int)st, _["psi"] = fit.psi(), _["loglik"] = fit.loglik(),
                      _["iterations"] = fit.iterations(), _["max_score"] = fit.max_score(),
                      _["prob"] = as_matrix(fit.prob(), n, K, false));
}

// The test itself: fit, simulate and score, see Problem and Settings in bootstrap.h. group[k] is the category that the networks
// see for category k of the response.
// [[Rcpp::export(rng = false)]]
List dg_run(SEXP ptr, IntegerVector networks, NumericMatrix X, NumericMatrix basis, NumericVector offset, IntegerVector y, IntegerVector group,
            double ridge, bool leverage, bool refit, int nsim, double seed, int h, int cores) {
  const dg::Model& m = *XPtr<dg::Model>(ptr).checked_get();
  const int n = X.nrow(), K = group.size();
  check_size(n, X.ncol(), K, n);
  check_response(y, n, K);
  if (basis.nrow() != n || basis.ncol() < 1) stop("sizes do not match");
  for (int k = 0; k < K; ++k) if (group[k] != (k ? group[k - 1] : 1) && (!k || group[k] != group[k - 1] + 1)) stop("bad groups of categories");
  check_size(n, X.ncol(), group[K - 1]);
  const dg::Problem a = {X.begin(), X.ncol(), basis.begin(), basis.ncol(), offset_of(offset, n), y.begin(), n, K,
                         std::vector<int>(group.begin(), group.end()), ridge};
  dg::Settings s;
  s.networks = network_index(networks, m);
  s.leverage = leverage; s.refit = refit; s.nsim = nsim; s.h = h; s.cores = cores; s.seed = (std::uint32_t)seed;
  const dg::Result r = dg::run_test(m, a, s, [] { checkUserInterrupt(); });
  List factors(r.detail.size());
  for (std::size_t k = 0; k < r.detail.size(); ++k) factors[k] = factor_list(r.detail[k]);
  return List::create(_["status"] = (int)r.status, _["psi"] = r.psi, _["loglik"] = r.loglik, _["iterations"] = r.iterations,
                      _["scores"] = r.scores, _["draws"] = r.draws, _["stopped"] = r.stopped, _["factors"] = factors,
                      _["place"] = r.place, _["above"] = r.above, _["largest"] = r.largest);
}

// The estimated misfit at one place (counted from 1) in the linear predictors of every row, network by network: posterior mean
// and variance, rows and cut points x networks. y, K and psi are those after merging.
// [[Rcpp::export(rng = false)]]
List dg_shape(SEXP ptr, IntegerVector networks, NumericMatrix X, NumericMatrix basis, NumericVector offset, IntegerVector y, int K,
              NumericVector psi, int place, double ridge, bool leverage) {
  const dg::Model& m = *XPtr<dg::Model>(ptr).checked_get();
  const std::vector<int> nets = network_index(networks, m);
  const int n = X.nrow();
  check_size(n, X.ncol(), K);
  check_response(y, n, K);
  if (basis.nrow() != n || psi.size() != K - 1 + basis.ncol()) stop("sizes do not match");
  const dg::Design d(X.begin(), X.ncol(), basis.begin(), basis.ncol(), offset_of(offset, n), n, K, m.config());
  dg::Fitted f(d, m.config(), leverage, ridge);
  f.read(psi.begin());
  dg::Outcomes one(n, 1, 1);
  one.set(0, y.begin());
  dg::Work w;
  NumericMatrix mean(n * (K - 1), nets.size()), variance(n * (K - 1), nets.size());
  for (std::size_t k = 0; k < nets.size(); ++k) m.net(nets[k]).shape(d, f, one, place - 1, w, &mean(0, k), &variance(0, k));
  return List::create(_["mean"] = mean, _["variance"] = variance);
}

// The next two are for the tests of the package.
//
// Scores of given fits to the same covariates. Y and U are n x m, Psi is (K - 1 + p) x m; the result is m x networks.
// [[Rcpp::export(rng = false)]]
NumericMatrix dg_score(SEXP ptr, IntegerVector networks, NumericMatrix X, int K, IntegerMatrix Y, NumericMatrix Psi, NumericMatrix U,
                       bool leverage) {
  const dg::Model& m = *XPtr<dg::Model>(ptr).checked_get();
  const std::vector<int> nets = network_index(networks, m);
  const int n = X.nrow(), p = X.ncol(), cases = Y.ncol();
  check_size(n, p, K);
  if (Y.nrow() != n || Psi.nrow() != K - 1 + p || Psi.ncol() != cases || U.nrow() != n || U.ncol() != cases) stop("sizes do not match");
  check_response(Y, n * cases, K);
  const dg::Design d(X.begin(), p, X.begin(), p, 0, n, K, m.config());
  dg::Fitted f(d, m.config(), leverage);
  dg::Outcomes one(n, 1, 1);
  dg::Work w;
  NumericMatrix out(cases, nets.size());
  for (int c = 0; c < cases; ++c) {
    f.read(&Psi(0, c));
    if (m.config().reads_outcome()) f.respond(&Y(0, c), &U(0, c));
    one.set(0, &Y(0, c));
    for (std::size_t k = 0; k < nets.size(); ++k) m.net(nets[k]).score(d, f, one, w, &out(c, k), 0);
    if (c % 10 == 9) checkUserInterrupt();
  }
  return out;
}

// Scores of many outcome vectors Y (n x m) at one fit psi by one network, with the factors of the first vector and the log Bayes
// factors of the places for all of them, and the factors for the residuals of the observed outcome, see Fitted::shrink. The first one
// is the observed outcome. The others take `steps` steps towards their own fits before.
// [[Rcpp::export(rng = false)]]
List dg_outcomes(SEXP ptr, int network, NumericMatrix X, NumericMatrix basis, int K, IntegerMatrix Y, NumericVector psi, int steps = 0,
                 bool leverage = false, NumericVector offset = NumericVector(0), double ridge = 0) {
  const dg::Model& m = *XPtr<dg::Model>(ptr).checked_get();
  const int net = network_index(IntegerVector::create(network), m)[0], n = X.nrow(), cases = Y.ncol();
  check_size(n, X.ncol(), K);
  if (Y.nrow() != n || basis.nrow() != n || psi.size() != K - 1 + basis.ncol()) stop("sizes do not match");
  check_response(Y, n * cases, K);
  const dg::Design d(X.begin(), X.ncol(), basis.begin(), basis.ncol(), offset_of(offset, n), n, K, m.config());
  dg::Fitted f(d, m.config(), leverage, ridge);
  f.read(psi.begin());
  dg::Outcomes all(n, cases, 1);
  for (int c = 0; c < cases; ++c) all.set(c, &Y(0, c));
  if (steps > 0) f.approach(all, steps); else all.make_runs(K);
  dg::Work w;
  dg::Detail detail;
  NumericVector score(cases);
  m.net(net).score(d, f, all, w, score.begin(), &detail);
  return List::create(_["score"] = score, _["factors"] = factor_list(detail), _["place"] = as_matrix(detail.place, detail.places, cases, false),
                      _["total"] = detail.total, _["shrink"] = f.shrink);
}

// The uniform numbers of the test, for the tests of the package: kind 0 draws outcomes, kind 1 residuals.
// [[Rcpp::export(rng = false)]]
NumericVector dg_uniforms(double seed, int kind, int refit, int attempt, int n) {
  NumericVector u(n);
  dg::uniforms((std::uint32_t)seed, kind ? dg::DRAW_RESIDUAL : dg::DRAW_RESPONSE, refit, attempt, n, u.begin());
  return u;
}

// [[Rcpp::export(rng = false)]]
NumericVector dg_qnorm(NumericVector p) {
  NumericVector z(p.size());
  for (R_xlen_t i = 0; i < p.size(); ++i) z[i] = dg::normal_quantile(p[i]);
  return z;
}
