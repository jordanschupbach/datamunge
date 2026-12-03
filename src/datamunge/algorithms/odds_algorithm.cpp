/// @file odds_algorithm.cpp
/// @brief C++ wrappers over the C odds algorithm (datamunge/algorithms/odds_algorithm.h).
#include <datamunge/algorithms/odds_algorithm.h>
#include <datamunge/algorithms/odds_algorithm.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C run to the C++ struct.
OddsRun convert(const datamunge_algorithms_OddsRun& c) {
  OddsRun r;
  r.result      = {c.result.threshold, c.result.win_probability};
  r.visits      = c.visits;
  r.odds_sum    = c.odds_sum;
  r.no_success  = c.no_success;
  r.exactly_one = c.exactly_one;
  r.certain     = c.certain;
  return r;
}
} // namespace
OddsResult odds_algorithm(const std::vector<double>& p) {
  return odds_algorithm_run(p).result;
}
OddsRun odds_algorithm_run(const std::vector<double>& p) {
  datamunge_algorithms_OddsRun r{};
  base::check(datamunge_algorithms_odds_algorithm_run(p.data(), p.size(), &r));
  return convert(r);
}
OddsTrace odds_algorithm_trace(const std::vector<double>& p, std::size_t max_entries) {
  datamunge_algorithms_OddsTrace c{};
  base::check(datamunge_algorithms_odds_algorithm_trace(p.data(), p.size(), max_entries, &c));
  struct Owner {
    datamunge_algorithms_OddsTrace* p;
    ~Owner() { datamunge_algorithms_OddsTrace_free(p); }
  } owner{&c};
  OddsTrace t;
  t.probabilities = p;
  t.run           = convert(c.run);
  t.steps.reserve(c.run.visits);
  for (std::size_t i = 0; i < c.run.visits; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({s.event, s.probability, s.failure, s.odds, s.sum_before, s.sum_after, s.none_before,
                       s.none_after, s.one_before, s.one_after, s.certain, s.reached});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<OddsThresholdPoint> odds_threshold_curve(const std::vector<double>& p, std::size_t max_points) {
  base::check(datamunge_algorithms_odds_threshold_curve(p.data(), p.size(), max_points, nullptr));
  std::vector<datamunge_algorithms_OddsThresholdPoint> c(p.size() + 1);
  base::check(datamunge_algorithms_odds_threshold_curve(p.data(), p.size(), max_points, c.data()));
  std::vector<OddsThresholdPoint> rows;
  rows.reserve(c.size());
  for (auto& r : c)
    rows.push_back({r.threshold, r.win_probability, r.no_success_probability});
  return rows;
}
std::vector<double> odds_algorithm_demo_probabilities() {
  std::vector<double> p(10);
  datamunge_algorithms_odds_algorithm_demo_probabilities(p.data());
  return p;
}
std::vector<double> odds_secretary_probabilities(std::size_t n, std::size_t max_values) {
  base::check(datamunge_algorithms_odds_secretary_probabilities(n, max_values, nullptr));
  std::vector<double> p(n);
  base::check(datamunge_algorithms_odds_secretary_probabilities(n, max_values, p.data()));
  return p;
}
} // namespace datamunge::algorithms
