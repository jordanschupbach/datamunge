/// @file bootstrap_designs.cpp
/// @brief C++ wrappers over the C API in bootstrap_designs.h.

#include <datamunge/stats/bootstrap_designs.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/bootstrap_designs.hpp>

#include <algorithm>
#include <utility>

namespace datamunge::stats {

/// @brief Callback trampolines and result conversion.
namespace {

/// @brief Calls a borrowed SampleStatistic from C (exceptions are carried by base::guard).
datamunge_status statistic_trampoline(const double* x, std::size_t n, double* out, void* user) {
  return base::guard([&] { *out = (*static_cast<const SampleStatistic*>(user))(std::vector<double>(x, x + n)); });
}

/// @brief A borrowed SampleStatistic as C userdata (null for an empty function).
void* user(const SampleStatistic& f) { return const_cast<void*>(static_cast<const void*>(&f)); }

/// @brief The statistic trampoline, or null for an empty function (rejected by the C code).
datamunge_stats_SampleStatistic statistic_fn(const SampleStatistic& f) { return f ? &statistic_trampoline : nullptr; }

/// @brief A C++ response simulator bound to the caller's generator.
struct Simulator {
  const std::function<std::vector<double>(random::RandomGenerator&)>* simulate; ///< Borrowed simulator.
  random::RandomGenerator*                                           rng;      ///< Borrowed generator.
  std::vector<double>                                                last;     ///< Last response.
};

/// @brief Runs the simulator on the caller's generator; the response stays alive until the next call.
datamunge_status simulate_trampoline(datamunge_random_Source*, const double** sample, std::size_t* n, void* user) {
  auto& s = *static_cast<Simulator*>(user);
  return base::guard([&] {
    s.last  = (*s.simulate)(*s.rng);
    *sample = s.last.data();
    *n      = s.last.size();
  });
}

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

/// @brief Takes a library-allocated array of @p n values.
template <class T>
std::vector<T> take(T* data, std::size_t n) {
  const base::CBuffer<T> owned(data);
  return std::vector<T>(data, data + n);
}

} // namespace

std::vector<std::size_t> stratified_bootstrap_indices(const std::vector<std::size_t>& strata,
                                                        random::RandomGenerator& rng) {
  std::vector<std::size_t> indices(strata.size());
  datamunge_status         status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_stratified_bootstrap_indices(strata.data(), strata.size(), source.get(), indices.data());
  }
  base::check(status);
  return indices;
}

ClusterBootstrapSample cluster_bootstrap_indices(const std::vector<std::size_t>& clusters,
                                                  random::RandomGenerator& rng) {
  std::size_t *    indices = nullptr, *offsets = nullptr, count = 0, offset_count = 0;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_cluster_bootstrap_indices(clusters.data(), clusters.size(), source.get(), &indices,
                                                       &count, &offsets, &offset_count);
  }
  const base::CBuffer<std::size_t> owned_offsets(offsets);
  const base::CBuffer<std::size_t> owned_indices(indices);
  base::check(status);
  ClusterBootstrapSample result;
  result.indices.reserve(std::max(clusters.size(), count));
  result.indices.assign(indices, indices + count);
  result.cluster_offsets.assign(offsets, offsets + offset_count);
  return result;
}

std::vector<std::size_t> block_bootstrap_indices(std::size_t series_size, std::size_t block_size,
                                                   random::RandomGenerator& rng, bool circular) {
  std::size_t*     indices = nullptr;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_block_bootstrap_indices(series_size, block_size, source.get(), circular ? 1 : 0,
                                                     &indices);
  }
  base::check(status);
  return take(indices, series_size);
}

std::vector<std::size_t> stationary_bootstrap_indices(std::size_t series_size, double mean_block_size,
                                                        random::RandomGenerator& rng) {
  std::size_t*     indices = nullptr;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_stationary_bootstrap_indices(series_size, mean_block_size, source.get(), &indices);
  }
  base::check(status);
  return take(indices, series_size);
}

std::vector<std::vector<std::size_t>> balanced_bootstrap_indices(std::size_t sample_size,
                                                                  std::size_t replicates,
                                                                  random::RandomGenerator& rng) {
  std::size_t*     pool = nullptr;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_balanced_bootstrap_indices(sample_size, replicates, source.get(), &pool);
  }
  base::check(status);
  const base::CBuffer<std::size_t>      owned(pool);
  std::vector<std::vector<std::size_t>> result;
  result.reserve(replicates);
  for (std::size_t r = 0; r < replicates; ++r)
    result.emplace_back(pool + r * sample_size, pool + (r + 1) * sample_size);
  return result;
}

HypothesisTestResult parametric_bootstrap_test(
    double observed, std::size_t draws,
    const std::function<std::vector<double>(random::RandomGenerator&)>& simulate,
    const SampleStatistic& refit_statistic, random::RandomGenerator& rng, Alternative alternative) {
  // The simulator draws from the generator itself, so no C source is lent here.
  Simulator s{&simulate, &rng, {}};
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    return datamunge_stats_parametric_bootstrap_test(
        observed, draws, simulate ? &simulate_trampoline : nullptr, &s, statistic_fn(refit_statistic),
        user(refit_statistic), nullptr, static_cast<datamunge_stats_Alternative>(alternative), r);
  });
}

HypothesisTestResult wild_bootstrap_test(
    double observed, const std::vector<double>& fitted_null, const std::vector<double>& residuals,
    std::size_t draws, const SampleStatistic& refit_statistic, random::RandomGenerator& rng,
    WildBootstrapWeight weight, Alternative alternative) {
  return run_c([&](datamunge_stats_HypothesisTestResult* r) {
    random::RandomSource source(rng);
    return datamunge_stats_wild_bootstrap_test(observed, fitted_null.data(), fitted_null.size(), residuals.data(),
                                               residuals.size(), draws, statistic_fn(refit_statistic),
                                               user(refit_statistic), source.get(),
                                               static_cast<datamunge_stats_WildBootstrapWeight>(weight),
                                               static_cast<datamunge_stats_Alternative>(alternative), r);
  });
}

std::vector<double> bayesian_bootstrap(std::size_t observations, std::size_t draws,
                                       const SampleStatistic& weighted_functional, random::RandomGenerator& rng) {
  double*          posterior = nullptr;
  datamunge_status status;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_bayesian_bootstrap(observations, draws, statistic_fn(weighted_functional),
                                                user(weighted_functional), source.get(), &posterior);
  }
  base::check(status);
  return take(posterior, draws);
}

} // namespace datamunge::stats
