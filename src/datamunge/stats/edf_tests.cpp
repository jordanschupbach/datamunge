/// @file edf_tests.cpp
/// @brief C++ wrappers over the C API in edf_tests.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/edf_tests.h>
#include <datamunge/stats/edf_tests.hpp>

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



/// @brief Calls a std::function CDF from C; exceptions are carried across the C frames.
datamunge_status cdf_trampoline(void* context, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(context))(x); });
}

/// @brief The C callback for @p cdf, or null when it is empty.
datamunge_random_CdfFn c_cdf(const std::function<double(double)>& cdf) {
  return cdf ? cdf_trampoline : nullptr;
}

/// @brief The context pointer of @p cdf.
void* c_context(const std::function<double(double)>& cdf) {
  return const_cast<std::function<double(double)>*>(&cdf);
}

/// @brief Runs a C test that draws from @p rng through a scoped RandomSource.
template <class F>
HypothesisTestResult run_with_rng(random::RandomGenerator& rng, F&& call) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    random::RandomSource source(rng);
    return call(source.get(), r);
  });
}

/// @brief Borrowed pointers and sizes of a list of samples.
struct GroupViews {
  std::vector<const double*> data;  ///< Sample pointers.
  std::vector<std::size_t>   sizes; ///< Sample sizes.
  /// @brief Views @p groups.
  explicit GroupViews(const std::vector<std::vector<double>>& groups) : data(groups.size()), sizes(groups.size()) {
    for (std::size_t i = 0; i < groups.size(); ++i) {
      data[i]  = groups[i].data();
      sizes[i] = groups[i].size();
    }
  }
};

} // namespace

HypothesisTestResult anderson_darling_test(const std::vector<double>& sample,
                                           const std::function<double(double)>& cdf,
                                           std::size_t draws, random::RandomGenerator& rng) {
  return run_with_rng(rng, [&](datamunge_random_Source* source, datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_anderson_darling_test(sample.data(), sample.size(), c_cdf(cdf), c_context(cdf), draws,
                                                 source, r);
  });
}

HypothesisTestResult anderson_darling_normal_test(const std::vector<double>& sample,
                                                  std::size_t draws, random::RandomGenerator& rng) {
  return run_with_rng(rng, [&](datamunge_random_Source* source, datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_anderson_darling_normal_test(sample.data(), sample.size(), draws, source, r);
  });
}

HypothesisTestResult anderson_darling_k_sample_test(const std::vector<std::vector<double>>& groups,
                                                    std::size_t draws, random::RandomGenerator& rng) {
  const GroupViews views(groups);
  return run_with_rng(rng, [&](datamunge_random_Source* source, datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_anderson_darling_k_sample_test(views.data.data(), views.sizes.data(), groups.size(), draws,
                                                          source, r);
  });
}

HypothesisTestResult anderson_darling_k_sample_test_exact(const std::vector<std::vector<double>>& groups,
                                                          std::size_t max_assignments) {
  const GroupViews views(groups);
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_anderson_darling_k_sample_test_exact(views.data.data(), views.sizes.data(), groups.size(),
                                                                max_assignments, r);
  });
}

HypothesisTestResult cramer_von_mises_test(const std::vector<double>& sample,
                                           const std::function<double(double)>& cdf,
                                           std::size_t draws, random::RandomGenerator& rng) {
  return run_with_rng(rng, [&](datamunge_random_Source* source, datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_cramer_von_mises_test(sample.data(), sample.size(), c_cdf(cdf), c_context(cdf), draws,
                                                 source, r);
  });
}

HypothesisTestResult cramer_von_mises_test_two_sample(const std::vector<double>& first,
                                                      const std::vector<double>& second,
                                                      std::size_t draws, random::RandomGenerator& rng) {
  return run_with_rng(rng, [&](datamunge_random_Source* source, datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_cramer_von_mises_test_two_sample(first.data(), first.size(), second.data(), second.size(),
                                                            draws, source, r);
  });
}

HypothesisTestResult cramer_von_mises_test_two_sample_exact(const std::vector<double>& first,
                                                            const std::vector<double>& second,
                                                            std::size_t max_assignments) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_cramer_von_mises_test_two_sample_exact(first.data(), first.size(), second.data(),
                                                                  second.size(), max_assignments, r);
  });
}

} // namespace datamunge::stats
