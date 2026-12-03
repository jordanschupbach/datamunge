/// @file bootstrap.cpp
/// @brief Bootstrap wrappers over the C implementation (bootstrap.h).
#include <datamunge/stats/bootstrap.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/bootstrap.hpp>

namespace datamunge::stats {
namespace {
/// @brief Calls a borrowed SampleStatistic from C (exceptions are carried by base::guard).
/// @param x Sample values.
/// @param n Their count.
/// @param out Receives the statistic.
/// @param user The SampleStatistic.
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception pending.
datamunge_status statistic_trampoline(const double* x, std::size_t n, double* out, void* user) {
  return base::guard([&] { *out = (*static_cast<const SampleStatistic*>(user))(std::vector<double>(x, x + n)); });
}
/// @brief The borrowed SampleStatistic as C userdata.
/// @param f The statistic.
/// @return Its address.
void* user(const SampleStatistic& f) { return const_cast<void*>(static_cast<const void*>(&f)); }
/// @brief The C options of @p o.
/// @param o C++ options.
/// @return The same fields.
datamunge_stats_BootstrapOptions c_options(const BootstrapOptions& o) {
  return {o.num_resamples, o.confidence_level, o.seed};
}
/// @brief Moves a C result into a C++ one, releasing the C replicates.
/// @param c The C result.
/// @param replicates The replicates to store.
/// @return The C++ result.
BootstrapResult convert(datamunge_stats_BootstrapResult& c, std::vector<double> replicates) {
  BootstrapResult r;
  r.estimate            = c.estimate;
  r.bias                = c.bias;
  r.standard_error      = c.standard_error;
  r.confidence_level    = c.confidence_level;
  r.replicates          = std::move(replicates);
  r.percentile_interval = {c.percentile_interval[0], c.percentile_interval[1]};
  r.basic_interval      = {c.basic_interval[0], c.basic_interval[1]};
  r.normal_interval     = {c.normal_interval[0], c.normal_interval[1]};
  r.bca_interval        = {c.bca_interval[0], c.bca_interval[1]};
  return r;
}
/// @brief Converts and releases a C result whose replicates were produced by C.
/// @param c The C result (released).
/// @return The C++ result.
BootstrapResult take(datamunge_stats_BootstrapResult& c) {
  const base::CBuffer<double> owned(c.replicates);
  return convert(c, std::vector<double>(c.replicates, c.replicates + c.replicate_count));
}
} // namespace

BootstrapResult bootstrap_summary(double estimate,std::vector<double> replicates,
    const std::vector<double>& jackknife_values,double confidence_level) {
  datamunge_stats_BootstrapResult c{};
  base::check(datamunge_stats_bootstrap_summary(estimate, replicates.data(), replicates.size(),
                                                jackknife_values.data(), jackknife_values.size(),
                                                confidence_level, &c));
  const base::CBuffer<double> owned(c.replicates);
  return convert(c, std::move(replicates));
}

Bootstrap::Bootstrap(BootstrapOptions options):options_(options) {
  const auto c = c_options(options_);
  base::check(datamunge_stats_BootstrapOptions_validate(&c));
}
BootstrapResult Bootstrap::run(const std::vector<double>& sample,const SampleStatistic& statistic) const {
  const auto c = c_options(options_);
  datamunge_stats_BootstrapResult r{};
  base::check(datamunge_stats_Bootstrap_run(&c, sample.data(), sample.size(), statistic_trampoline, user(statistic), &r));
  return take(r);
}
BootstrapResult Bootstrap::run(const std::vector<double>& sample,const SampleStatistic& statistic,
    random::RandomGenerator& generator) const {
  const auto c = c_options(options_);
  datamunge_stats_BootstrapResult r{};
  {
    random::RandomSource source(generator);
    base::check(datamunge_stats_Bootstrap_run_with_source(&c, sample.data(), sample.size(), statistic_trampoline,
                                                          user(statistic), source.get(), &r));
  }
  return take(r);
}

StudentizedBootstrapResult Bootstrap::run_studentized(const std::vector<double>& sample,
    const SampleStatistic& statistic, const SampleStatistic& standard_error) const {
  const auto c = c_options(options_);
  datamunge_stats_StudentizedBootstrapResult r{};
  base::check(datamunge_stats_Bootstrap_run_studentized(&c, sample.data(), sample.size(), statistic_trampoline,
                                                        user(statistic), statistic_trampoline,
                                                        user(standard_error), &r));
  const base::CBuffer<double> owned(r.pivots);
  StudentizedBootstrapResult result;
  result.estimate       = r.estimate;
  result.standard_error = r.standard_error;
  result.pivots.assign(r.pivots, r.pivots + r.pivot_count);
  result.discarded      = r.discarded;
  result.interval       = {r.interval[0], r.interval[1]};
  return result;
}

} // namespace datamunge::stats
