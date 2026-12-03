/// @file jackknife.cpp
/// @brief C++ API over the C implementation (datamunge/stats/jackknife.h).
#include <datamunge/stats/jackknife.h>
#include <datamunge/stats/jackknife.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {
/// @brief Calls a borrowed SampleStatistic from C.
/// @param x Sample.
/// @param n Size.
/// @param out Receives the statistic.
/// @param user The SampleStatistic.
/// @return The callback status.
datamunge_status statistic_trampoline(const double* x, std::size_t n, double* out, void* user) {
  return base::guard([&] { *out = (*static_cast<const SampleStatistic*>(user))(std::vector<double>(x, x + n)); });
}
/// @brief C callback for @p f (NULL when empty).
/// @param f Statistic.
/// @return Function pointer.
datamunge_stats_SampleStatistic callback(const SampleStatistic& f) { return f ? statistic_trampoline : nullptr; }
/// @brief User pointer for @p f.
/// @param f Statistic.
/// @return Pointer.
void* user(const SampleStatistic& f) { return const_cast<void*>(static_cast<const void*>(&f)); }
/// @brief Runs a delete-1 jackknife.
/// @param x Sample.
/// @param f Statistic.
/// @param limits Caps.
/// @return Owned result.
JackknifeResult delete_one(const std::vector<double>& x, const SampleStatistic& f, JackknifeLimits limits) {
  struct Owner {
    datamunge_stats_JackknifeResult c{};
    ~Owner() { datamunge_stats_JackknifeResult_free(&c); }
  } owner;
  base::check(datamunge_stats_jackknife_checked(
      x.data(), x.size(), callback(f), user(f), {limits.max_elements, limits.max_retained_values}, &owner.c));
  const auto&     c = owner.c;
  JackknifeResult out;
  out.estimate       = c.estimate;
  out.bias           = c.bias;
  out.bias_corrected = c.bias_corrected;
  out.standard_error = c.standard_error;
  out.leave_one_out.assign(c.leave_one_out, c.leave_one_out + c.n);
  out.pseudo_values.assign(c.pseudo_values, c.pseudo_values + c.n);
  return out;
}
/// @brief Converts a C delete-d summary.
/// @param c C summary.
/// @return C++ summary.
DeleteDJackknifeResult convert(const datamunge_stats_DeleteDJackknifeResult& c) {
  DeleteDJackknifeResult r;
  r.estimate       = c.estimate;
  r.standard_error = c.standard_error;
  r.d              = c.d;
  r.num_subsets    = c.num_subsets;
  r.complete       = c.complete;
  return r;
}
} // namespace
JackknifeResult jackknife(const std::vector<double>& sample, const SampleStatistic& statistic) {
  return delete_one(sample, statistic, {0, 0});
}
JackknifeResult jackknife_checked(
    const std::vector<double>& sample,
    const SampleStatistic&     statistic,
    JackknifeLimits            limits) {
  return delete_one(sample, statistic, limits);
}
DeleteDJackknifeResult jackknife_delete_d(
    const std::vector<double>& sample,
    const SampleStatistic&     statistic,
    DeleteDJackknifeOptions    options) {
  datamunge_stats_DeleteDJackknifeResult c{};
  base::check(datamunge_stats_jackknife_delete_d(
      sample.data(), sample.size(), callback(statistic), user(statistic),
      {options.d, options.max_subsets, options.seed}, &c));
  return convert(c);
}
DeleteDJackknifeTrace jackknife_delete_d_trace(
    const std::vector<double>& sample,
    const SampleStatistic&     statistic,
    DeleteDJackknifeOptions    options,
    JackknifeLimits            limits) {
  struct Owner {
    datamunge_stats_DeleteDJackknifeTrace c{};
    ~Owner() { datamunge_stats_DeleteDJackknifeTrace_free(&c); }
  } owner;
  base::check(datamunge_stats_jackknife_delete_d_trace(
      sample.data(), sample.size(), callback(statistic), user(statistic),
      {options.d, options.max_subsets, options.seed}, {limits.max_elements, limits.max_retained_values},
      &owner.c));
  const auto&           c = owner.c;
  const auto            d = c.result.d;
  DeleteDJackknifeTrace out;
  out.result = convert(c.result);
  out.deletion_sets.reserve(c.replicate_count);
  for (std::size_t k = 0; k < c.replicate_count; ++k)
    out.deletion_sets.emplace_back(c.deletion_sets + k * d, c.deletion_sets + (k + 1) * d);
  out.replicates.assign(c.replicates, c.replicates + c.replicate_count);
  out.mean_replicate                = c.mean_replicate;
  out.replicate_population_variance = c.replicate_population_variance;
  out.evaluations                   = c.evaluations;
  return out;
}
} // namespace datamunge::stats
