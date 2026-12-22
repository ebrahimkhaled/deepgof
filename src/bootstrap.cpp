// bootstrap.cpp -- see bootstrap.h
#include "bootstrap.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include "random.h"

namespace dg {

namespace {

const double TIE = 1e-12;            // scores closer than this count as equal

// Calls work(t) for t = 0, ..., cores - 1, each in a thread of its own
void in_threads(int cores, const std::function<void(int)>& work) {
  std::vector<std::exception_ptr> err(cores);
  const auto safe = [&](int t) { try { work(t); } catch (...) { err[t] = std::current_exception(); } };
  std::vector<std::thread> threads;
  threads.reserve(cores);
  for (int t = 1; t < cores; ++t) {
    try { threads.push_back(std::thread(safe, t)); }
    catch (...) { safe(t); }         // no more threads to be had: do the work here
  }
  safe(0);
  for (std::thread& t : threads) t.join();
  for (std::exception_ptr& e : err) if (e) std::rethrow_exception(e);
}

// The outcome that the uniforms u stand for; P holds the fitted probabilities, n x K
void outcome(const std::vector<double>& P, int n, int K, const double* u, int* y) {
  for (int i = 0; i < n; ++i) {
    double c = 0.0;
    y[i] = 1;
    for (int k = 0; k + 1 < K; ++k) { c += P[(std::size_t)k * n + i]; if (u[i] > c) ++y[i]; }
  }
}

// The estimates for the merged categories: the cut points between the groups, and the slopes
std::vector<double> merged(const std::vector<double>& psi, const Problem& a) {
  std::vector<double> out;
  for (int k = 0; k + 1 < a.K; ++k) if (a.group[k] != a.group[k + 1]) out.push_back(psi[k]);
  out.insert(out.end(), psi.begin() + a.K - 1, psi.end());
  return out;
}

double log_sum_exp(const std::vector<double>& v) {
  const double top = *std::max_element(v.begin(), v.end());
  double sum = 0.0;
  for (double x : v) sum += std::exp(x - top);
  return top + std::log(sum);
}

double average(const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); }

// The score of several networks: the mean of their scores v, or with of_exp the log of the weighted sum of their exponentials. These
// are Bayes factors if the networks have no correction, and the sum goes over all places of all networks, with the weights of the
// training. share_weights() divides by the sum of the weights.
double join_scores(std::vector<double> v, const std::vector<Detail>& q, bool of_exp) {
  if (!of_exp) return average(v);
  for (std::size_t k = 0; k < v.size(); ++k) v[k] += q[k].total;
  return log_sum_exp(v);
}

// The log Bayes factor of a place, number `at` in Detail::place, over all networks. With of_exp a network counts by the weight that
// it gives to the place.
double join_places(const std::vector<Detail>& q, std::size_t at, bool of_exp) {
  std::vector<double> v(q.size()), weight(q.size());
  for (std::size_t k = 0; k < q.size(); ++k) {
    v[k] = q[k].place[at];
    if (of_exp) { weight[k] = q[k].weight[at % q[k].places] + q[k].total; v[k] += weight[k]; }
  }
  return of_exp ? log_sum_exp(v) - log_sum_exp(weight) : average(v);
}

// Makes the weights of all places of all networks add up to one at the observed fit. The same number is taken from the scores of all
// outcomes, so their order stays as it is. With refits the weights change a little from fit to fit, and the scores of the
// refits keep this change.
void share_weights(Result& r) {
  std::vector<double> total;
  for (const Detail& q : r.detail) total.push_back(q.total);
  const double all = log_sum_exp(total);
  for (double& s : r.scores) s -= all;
  for (Detail& q : r.detail) {
    q.total -= all;
    for (double& w : q.weight) w += q.total;
    for (Factors* f : {&q.covariate, &q.pair, &q.triple, &q.row, &q.spread, &q.joint, &q.products}) for (double& w : f->log_weight) w += q.total;
  }
}

// Adds the places of one simulated outcome to the result
void count_places(const double* place, Result& r) {
  double top = -std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < r.place.size(); ++j) {
    if (place[j] >= r.place[j] - TIE) ++r.above[j];
    top = std::max(top, place[j]);
  }
  r.largest.push_back(top);
}

// Draws at the fit: one pass of every network scores many outcomes. psi, P and y belong to the merged categories.
void score_draws(const Model& m, const Problem& a, const Design& d, const std::vector<double>& psi, const std::vector<double>& P,
                 const std::vector<int>& y, const Settings& s, const std::function<void()>& pause, Result& r) {
  const Config& c = m.config();
  if (c.reads_outcome()) throw std::runtime_error("these networks read the outcome, so they need refits");
  const int nets = (int)s.networks.size(), cores = std::max(1, std::min(s.cores, nets)), total = 1 + s.nsim;
  // the steps lead a draw to its maximum likelihood fit, which is not the estimate if there is a prior
  const int steps = a.ridge > 0.0 ? 0 : c.steps;
  // outcomes for one pass: at most 4096, and fewer if they need more than about 250 MB, which takes many pairs or triples
  const double tables = (double)m.net(0).places(d.p) * (nets + 1) + (c.hq + c.hv ? d.p * (d.p + 1) / 2 * cores : 0);     // of numbers
  const double size = 4.0 * (d.n * (steps ? 8.0 * d.J : 1.0) + 8.0 * tables);                                        // bytes for four of them
  const int most = std::max(1, (int)std::min(1024.0, 2.5e8 / size)) * 4;
  Fitted f(d, c, s.leverage, a.ridge);
  f.read(psi.data());
  std::vector<Work> work(cores);
  work[0].pause = &pause;            // the first one belongs to the calling thread
  std::vector<double> u(d.n);
  std::vector<int> draw(y);
  r.scores.assign(total, 0.0);
  for (int first = 0; first < total; first += most) {
    Outcomes part(d.n, std::min(most, total - first), first ? 0 : 1);
    for (int b = 0; b < part.count; ++b) {
      if (first + b > 0) {
        uniforms(s.seed, DRAW_RESPONSE, first + b, 0, d.n, u.data());
        outcome(P, d.n, d.K, u.data(), draw.data());
      }
      part.set(b, draw.data());
    }
    if (steps) f.approach(part, steps); else part.make_runs(d.K);
    pause();
    std::vector<std::vector<double>> T(nets, std::vector<double>(part.count));
    std::vector<Detail> detail(nets);
    for (int from = 0; from < nets; from += cores) {
      in_threads(std::min(cores, nets - from), [&](int t) {
        m.net(s.networks[from + t]).score(d, f, part, work[t], T[from + t].data(), &detail[from + t]);
      });
      pause();
    }
    const std::size_t places = detail[0].places;
    std::vector<double> place(places * part.count), v(nets);
    for (int b = 0; b < part.count; ++b) {
      for (int k = 0; k < nets; ++k) v[k] = T[k][b];
      r.scores[first + b] = join_scores(v, detail, c.average_exp);
    }
    for (std::size_t i = 0; i < place.size(); ++i) place[i] = join_places(detail, i, c.average_exp);
    for (Detail& q : detail) std::vector<double>().swap(q.place);
    if (!first) {
      r.place.assign(place.begin(), place.begin() + places);
      r.above.assign(places, 0);
      r.detail.swap(detail);
    }
    for (int b = first ? 0 : 1; b < part.count; ++b) count_places(&place[b * places], r);
  }
}

// One thread's share of the refits; the first worker belongs to the calling thread. Every random number depends only on the
// seed, the refit and the row, so the result does not depend on which thread makes a refit.
class Worker {
 public:
  Worker(const Model& model, const Problem& problem, const Design& design, const Settings& set)
      : m(model), a(problem), d(design), s(set), fit(a.basis, a.offset, a.n, a.r, a.K, a.ridge),
        f(design, model.config(), set.leverage, problem.ridge), one(d.n, 1, 1), u(d.n), y(d.n) {}

  // the score of one fit over all networks, with merged categories; the log Bayes factors of the places are written to `place`
  double score(const int* resp, const double* psi, int refit, std::vector<Detail>* keep, double* place) {
    if (m.config().needs_uniforms()) uniforms(s.seed, DRAW_RESIDUAL, refit, 0, d.n, u.data());
    f.read(psi);
    if (m.config().reads_outcome()) f.respond(resp, u.data());
    one.set(0, resp);
    const bool places = m.config().bayes(), of_exp = m.config().average_exp;
    const int nets = (int)s.networks.size();
    std::vector<double> T(nets);
    std::vector<Detail> own(nets), &detail = keep && places ? *keep : own;
    detail.resize(nets);
    for (int k = 0; k < nets; ++k) m.net(s.networks[k]).score(d, f, one, work, &T[k], places ? &detail[k] : 0);
    for (int j = 0; place && j < detail[0].places; ++j) place[j] = join_places(detail, j, of_exp);
    return join_scores(T, detail, of_exp);
  }

  // refit b: an outcome from the fitted probabilities P of all categories, fitted from the observed estimate psi
  double refit(int b, const std::vector<double>& psi, const std::vector<double>& P, int& draws, double* place) {
    for (draws = 1; draws <= MAX_DRAWS; ++draws) {
      uniforms(s.seed, DRAW_RESPONSE, b, draws - 1, d.n, u.data());
      outcome(P, a.n, a.K, u.data(), y.data());
      if (fit_again(psi)) return score(y.data(), own.data(), b, 0, place);
    }
    draws = MAX_DRAWS;
    return std::numeric_limits<double>::quiet_NaN();
  }

  Work work;

 private:
  const Model& m;
  const Problem& a;
  const Design& d;
  const Settings& s;
  CumLogit fit;
  Fitted f;
  Outcomes one;
  std::vector<double> u, own;
  std::vector<int> y;

  // Fits the model to the simulated outcome y, from the start values psi. Afterwards `own` holds the estimates and y the outcome
  // for the merged categories. An empty category does no harm if others of its group are not empty: its two cut points
  // fall together, so the model is fitted without it.
  bool fit_again(const std::vector<double>& psi) {
    std::vector<int> number(a.K, 0), size(a.seen(), 0);
    for (int c : y) { ++number[c - 1]; ++size[a.group[c - 1] - 1]; }
    for (int s : size) if (s == 0) return false;
    int left = 0;                                                // from here on `number` counts the categories that are not empty
    for (int& k : number) if (k) k = ++left;
    if (left == a.K) {
      if (fit.fit(y.data(), psi.data()) != FIT_OK) return false;
      own = merged(fit.psi(), a);
    } else {
      std::vector<double> start;
      for (int k = 0; k < a.K; ++k) if (number[k] && number[k] < left) start.push_back(psi[k]);
      start.insert(start.end(), psi.begin() + a.K - 1, psi.end());
      std::vector<int> z(a.n);
      for (int i = 0; i < a.n; ++i) z[i] = number[y[i] - 1];
      CumLogit fewer(a.basis, a.offset, a.n, a.r, left, a.ridge);
      if (fewer.fit(z.data(), start.data()) != FIT_OK) return false;
      own.clear();
      for (int k = 0, last = 0; k + 1 < a.K; ++k) {
        last = std::max(last, number[k]);
        if (a.group[k] != a.group[k + 1]) own.push_back(fewer.psi()[last - 1]);
      }
      own.insert(own.end(), fewer.psi().begin() + left - 1, fewer.psi().end());
    }
    for (int& c : y) c = a.group[c - 1];
    return true;
  }
};

// psi and y belong to the merged categories, and P holds the probabilities of all categories.
void score_refits(const Model& m, const Problem& a, const Design& d, const std::vector<double>& psi, const std::vector<double>& P,
                  const std::vector<int>& y, const Settings& s, const std::function<void()>& pause, Result& r) {
  const int cores = std::max(1, std::min(s.cores, s.nsim));
  std::vector<std::unique_ptr<Worker>> team;
  for (int t = 0; t < cores; ++t) team.push_back(std::unique_ptr<Worker>(new Worker(m, a, d, s)));
  const int places = m.net(0).places(d.p);
  r.place.assign(places, 0.0); r.above.assign(places, 0);
  r.scores.push_back(team[0]->score(y.data(), psi.data(), 0, &r.detail, places ? r.place.data() : 0));

  team[0]->work.pause = &pause;
  int above = 0, done = 0;
  while (done < s.nsim && !r.stopped) {
    // with early stopping a batch is never longer than what is needed at least, or one refit for each thread
    const int batch = std::min(s.nsim - done, s.h ? std::max(cores, s.h - above) : 8 * cores);
    std::vector<double> T(batch), place((std::size_t)batch * places);
    std::vector<int> draws(batch);
    in_threads(cores, [&](int t) {
      for (int k = t; k < batch; k += cores) T[k] = team[t]->refit(done + k + 1, r.psi, P, draws[k], places ? &place[(std::size_t)k * places] : 0);
    });
    for (int k = 0; k < batch && !r.stopped; ++k) {
      r.scores.push_back(T[k]); r.draws.push_back(draws[k]);
      if (places && !std::isnan(T[k])) count_places(&place[(std::size_t)k * places], r);
      if (T[k] >= r.scores[0] - TIE) ++above;
      r.stopped = s.h && above == s.h;
    }
    done += batch;
    pause();
  }
}

}  // namespace

Result run_test(const Model& model, const Problem& a, const Settings& s, const std::function<void()>& pause) {
  Result out;
  CumLogit fit(a.basis, a.offset, a.n, a.r, a.K, a.ridge);
  out.status = fit.fit(a.y, 0);
  if (out.status != FIT_OK) return out;
  out.psi = fit.psi(); out.loglik = fit.loglik(); out.iterations = fit.iterations();
  const Design d(a.X, a.p, a.basis, a.r, a.offset, a.n, a.seen(), model.config());
  const std::size_t n = a.n;
  std::vector<int> y(a.y, a.y + n);
  for (int& c : y) c = a.group[c - 1];
  if (s.refit) {
    score_refits(model, a, d, merged(out.psi, a), fit.prob(), y, s, pause, out);
  } else {
    std::vector<double> P(n * a.seen(), 0.0);
    for (int k = 0; k < a.K; ++k) for (std::size_t i = 0; i < n; ++i) P[(a.group[k] - 1) * n + i] += fit.prob()[k * n + i];
    score_draws(model, a, d, merged(out.psi, a), P, y, s, pause, out);
  }
  if (model.config().average_exp) share_weights(out);
  return out;
}

}  // namespace dg
