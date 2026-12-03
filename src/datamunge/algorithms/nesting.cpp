/// @file nesting.cpp
/// @brief C++ wrappers over the C first-fit-decreasing producer (datamunge/algorithms/nesting.h).
#include <datamunge/algorithms/nesting.h>
#include <datamunge/algorithms/nesting.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis (not released here).
NestingAnalysis convert(const datamunge_algorithms_NestingAnalysis& c) {
  NestingAnalysis a;
  a.result.bins = c.bins;
  a.result.loads.assign(c.loads, c.loads + c.bins);
  a.result.assignment.resize(static_cast<std::size_t>(c.bins));
  a.order.assign(c.order, c.order + c.item_count);
  for (std::size_t k = 0; k < c.item_count; ++k)
    a.result.assignment[static_cast<std::size_t>(c.placement_bin[k])].push_back(c.order[k]);
  a.volume_lower_bound = c.volume_lower_bound;
  a.bin_trials         = c.bin_trials;
  return a;
}
} // namespace
NestingResult nest_first_fit_decreasing(const std::vector<double>& s, double c) {
  return nesting_analyze(s, c).result;
}
int nesting_lower_bound(const std::vector<double>& s, double c) {
  int v = 0;
  base::check(datamunge_algorithms_nesting_lower_bound(s.data(), s.size(), c, &v));
  return v;
}
NestingAnalysis nesting_analyze(const std::vector<double>& s, double c) {
  datamunge_algorithms_NestingAnalysis a{};
  base::check(datamunge_algorithms_nesting_analyze(s.data(), s.size(), c, &a));
  struct Owner {
    datamunge_algorithms_NestingAnalysis* p;
    ~Owner() { datamunge_algorithms_NestingAnalysis_free(p); }
  } owner{&a};
  return convert(a);
}
NestingTrace nesting_trace(const std::vector<double>& s, double c, std::size_t quota) {
  datamunge_algorithms_NestingTrace ct{};
  base::check(datamunge_algorithms_nesting_trace(s.data(), s.size(), c, quota, &ct));
  struct Owner {
    datamunge_algorithms_NestingTrace* p;
    ~Owner() { datamunge_algorithms_NestingTrace_free(p); }
  } owner{&ct};
  NestingTrace t;
  t.sizes    = s;
  t.capacity = c;
  t.analysis = convert(ct.analysis);
  t.trials.reserve(ct.analysis.bin_trials);
  for (std::size_t i = 0; i < ct.analysis.bin_trials; ++i) {
    const auto& r = ct.trials[i];
    t.trials.push_back({r.item, r.bin, r.load_before, r.comparison, r.fits});
  }
  t.placements.reserve(ct.analysis.item_count);
  for (std::size_t i = 0; i < ct.analysis.item_count; ++i) {
    const auto& p = ct.placements[i];
    t.placements.push_back({p.item, p.bin, p.opened, p.load_after, p.first_trial, p.trial_count});
  }
  t.captured_entries = ct.captured_entries;
  return t;
}
bool nesting_feasible(
    const std::vector<double>&           s,
    double                               c,
    const std::vector<std::vector<int>>& assignment) {
  std::vector<datamunge_algorithms_NestingBin> bins;
  bins.reserve(assignment.size());
  for (auto& b : assignment)
    bins.push_back({b.data(), b.size()});
  bool ok = false;
  base::check(datamunge_algorithms_nesting_feasible(s.data(), s.size(), c, bins.data(), bins.size(), &ok));
  return ok;
}
std::vector<double> nesting_demo_sizes() {
  std::vector<double> s(30);
  datamunge_algorithms_nesting_demo_sizes(s.data());
  return s;
}
} // namespace datamunge::algorithms
