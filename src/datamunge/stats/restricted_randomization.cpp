/// @file restricted_randomization.cpp
/// @brief C++ wrapper over the C blocked randomization reference (restricted_randomization.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/restricted_randomization.h>
#include <datamunge/stats/restricted_randomization.hpp>

#include <memory>

namespace datamunge::stats {

/// @brief Conversion of C results.
namespace {

/// @brief Runs @p call on a fresh C record and returns the owned C++ result.
template <class F>
HypothesisTestResult run_c(F&& call) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  base::check(call(&r));
  HypothesisTestResult out;
  try {
    out.statistic      = r.statistic;
    out.parameter1     = r.parameter1;
    out.parameter2     = r.parameter2;
    out.p_value        = r.p_value;
    out.estimate1      = r.estimate1;
    out.estimate2      = r.estimate2;
    out.conf_int_lower = r.conf_int_lower;
    out.conf_int_upper = r.conf_int_upper;
    out.has_conf_int   = r.has_conf_int != 0;
    out.alternative    = static_cast<Alternative>(r.alternative);
    out.method         = r.method ? r.method : "";
  } catch (...) {
    datamunge_stats_HypothesisTestResult_clear(&r);
    throw;
  }
  datamunge_stats_HypothesisTestResult_clear(&r);
  return out;
}


} // namespace

RestrictedRandomization::RestrictedRandomization(const std::vector<double>& outcomes,
    const std::vector<bool>& treated, const std::vector<std::size_t>& blocks, std::size_t max_assignments)
    : RestrictedRandomization(outcomes, treated, blocks, max_assignments, nullptr) {}

RestrictedRandomization::RestrictedRandomization(const std::vector<double>& outcomes,
    const std::vector<bool>& treated, const std::vector<std::size_t>& blocks,
    std::size_t draws, random::RandomGenerator& rng)
    : RestrictedRandomization(outcomes, treated, blocks, draws, &rng) {}

RestrictedRandomization::RestrictedRandomization(const std::vector<double>& outcomes,
    const std::vector<bool>& treated, const std::vector<std::size_t>& labels,
    std::size_t limit, random::RandomGenerator* rng) : simulated_(rng != nullptr) {
  const auto flags = std::make_unique<bool[]>(treated.size() + 1);
  for (std::size_t i = 0; i < treated.size(); ++i)
    flags[i] = treated[i];
  datamunge_stats_RestrictedRandomization r{};
  if (rng) {
    random::RandomSource source(*rng);
    base::check(datamunge_stats_restricted_randomization(outcomes.data(), outcomes.size(), flags.get(),
                                                         treated.size(), labels.data(), labels.size(), limit,
                                                         source.get(), &r));
  } else {
    base::check(datamunge_stats_restricted_randomization(outcomes.data(), outcomes.size(), flags.get(),
                                                         treated.size(), labels.data(), labels.size(), limit,
                                                         nullptr, &r));
  }
  /// @brief Releases the C reference when this scope ends.
  struct Release {
    datamunge_stats_RestrictedRandomization* p; ///< Owned reference.
    ~Release() { datamunge_stats_RestrictedRandomization_clear(p); }
  } release{&r};
  estimate_ = r.estimate;
  starts_.assign(r.starts, r.starts + r.count);
  ends_.assign(r.ends, r.ends + r.count);
}

namespace {

/// @brief A borrowed C view of the reference.
datamunge_stats_RestrictedRandomization view(long double estimate, bool simulated, const std::vector<double>& starts,
                                              const std::vector<double>& ends) {
  return {estimate, simulated ? 1 : 0, const_cast<double*>(starts.data()), const_cast<double*>(ends.data()),
          starts.size()};
}

} // namespace

HypothesisTestResult RestrictedRandomization::test(double null_effect) const {
  const auto r = view(estimate_, simulated_, starts_, ends_);
  return run_c([&](datamunge_stats_HypothesisTestResult* out) {
    return datamunge_stats_RestrictedRandomization_test(&r, null_effect, out);
  });
}

std::pair<double, double> RestrictedRandomization::confidence_interval(double confidence_level) const {
  const auto r = view(estimate_, simulated_, starts_, ends_);
  std::pair<double, double> out{};
  base::check(datamunge_stats_RestrictedRandomization_confidence_interval(&r, confidence_level, &out.first,
                                                                          &out.second));
  return out;
}

} // namespace datamunge::stats
