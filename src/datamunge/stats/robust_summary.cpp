/// @file robust_summary.cpp
/// @brief C++ wrappers over the C quantile and robust summary routines (robust_summary.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/robust_summary.h>
#include <datamunge/stats/robust_summary.hpp>

namespace datamunge::stats {

namespace {

/// @brief Point conversion from C.
EmpiricalCdfPoint from_c(const datamunge_stats_EmpiricalCdfPoint& p) {
  return {p.x, p.cdf, p.lower, p.upper};
}

} // namespace

std::vector<double> sample_quantiles(const std::vector<double>& values,
                                     const std::vector<double>& probabilities, int type) {
  std::vector<double> result(probabilities.size());
  base::check(datamunge_stats_sample_quantiles(values.data(), values.size(), probabilities.data(),
                                               probabilities.size(), type, result.data()));
  return result;
}

std::vector<double> weighted_empirical_quantiles(const std::vector<double>& values,
                                                  const std::vector<double>& weights,
                                                  const std::vector<double>& probabilities) {
  std::vector<double> result(probabilities.size());
  base::check(datamunge_stats_weighted_empirical_quantiles(values.data(), values.size(), weights.data(),
                                                           weights.size(), probabilities.data(),
                                                           probabilities.size(), result.data()));
  return result;
}

std::vector<double> harrell_davis_quantiles(const std::vector<double>& values,
                                            const std::vector<double>& probabilities) {
  std::vector<double> result(probabilities.size());
  base::check(datamunge_stats_harrell_davis_quantiles(values.data(), values.size(), probabilities.data(),
                                                      probabilities.size(), result.data()));
  return result;
}

ExactQuantileInterval exact_quantile_interval(const std::vector<double>& values,
                                               double probability, double confidence_level) {
  datamunge_stats_ExactQuantileInterval r{};
  base::check(datamunge_stats_exact_quantile_interval(values.data(), values.size(), probability, confidence_level,
                                                      &r));
  return {r.lower, r.upper, r.lower_rank, r.upper_rank, r.coverage};
}

EmpiricalCdfBand::EmpiricalCdfBand(const std::vector<double>& values, double confidence_level) {
  datamunge_stats_EmpiricalCdfBand band{};
  base::check(datamunge_stats_EmpiricalCdfBand_build(values.data(), values.size(), confidence_level, &band));
  /// @brief Releases the C band when this scope ends.
  struct Release {
    datamunge_stats_EmpiricalCdfBand* p; ///< Owned band.
    ~Release() { datamunge_stats_EmpiricalCdfBand_clear(p); }
  } release{&band};
  half_width_ = band.half_width;
  knots_.reserve(band.count);
  for (std::size_t i = 0; i < band.count; ++i)
    knots_.push_back(from_c(band.knots[i]));
}

EmpiricalCdfPoint EmpiricalCdfBand::evaluate(double x) const {
  std::vector<datamunge_stats_EmpiricalCdfPoint> knots;
  knots.reserve(knots_.size());
  for (const auto& k : knots_)
    knots.push_back({k.x, k.cdf, k.lower, k.upper});
  const datamunge_stats_EmpiricalCdfBand band{knots.data(), knots.size(), half_width_};
  datamunge_stats_EmpiricalCdfPoint out{};
  base::check(datamunge_stats_EmpiricalCdfBand_evaluate(&band, x, &out));
  return from_c(out);
}

EmpiricalCdfPoint EmpiricalCdfBand::band_point(double x, double cdf) const noexcept {
  const datamunge_stats_EmpiricalCdfBand band{nullptr, 0, half_width_};
  return from_c(datamunge_stats_EmpiricalCdfBand_point(&band, x, cdf));
}

double median_absolute_deviation(const std::vector<double>& values,
                                 std::optional<double> center, double scale) {
  double out = 0;
  base::check(datamunge_stats_median_absolute_deviation(values.data(), values.size(), center ? &*center : nullptr,
                                                        scale, &out));
  return out;
}

TrimmedSummary trimmed_summary(const std::vector<double>& values, double fraction) {
  datamunge_stats_TrimmedSummary r{};
  base::check(datamunge_stats_trimmed_summary(values.data(), values.size(), fraction, &r));
  return {r.trimmed_mean, r.winsorized_mean, r.winsorized_variance};
}

HuberLocationScale huber_location_scale(const std::vector<double>& values, double tuning_constant,
                                        double tolerance, std::size_t max_iterations) {
  datamunge_stats_HuberLocationScale r{};
  base::check(datamunge_stats_huber_location_scale(values.data(), values.size(), tuning_constant, tolerance,
                                                   max_iterations, &r));
  return {r.location, r.scale, r.tuning_constant, r.iterations, r.converged != 0};
}

double qn_scale(const std::vector<double>& values, bool finite_correction) {
  double out = 0;
  base::check(datamunge_stats_qn_scale(values.data(), values.size(), finite_correction ? 1 : 0, &out));
  return out;
}

double sn_scale(const std::vector<double>& values, bool finite_correction) {
  double out = 0;
  base::check(datamunge_stats_sn_scale(values.data(), values.size(), finite_correction ? 1 : 0, &out));
  return out;
}

EmpiricalLikelihoodMeanTest empirical_likelihood_mean_test(
    const std::vector<double>& values, double null_mean) {
  std::vector<double> weights(values.size());
  std::size_t count = 0;
  datamunge_stats_EmpiricalLikelihoodMeanTest r{};
  base::check(datamunge_stats_empirical_likelihood_mean_test(values.data(), values.size(), null_mean, &r,
                                                             weights.data(), &count));
  weights.resize(count);
  return {r.statistic, r.p_value, std::move(weights)};
}

EmpiricalLikelihoodMeanInterval empirical_likelihood_mean_interval(
    const std::vector<double>& values, double confidence_level) {
  datamunge_stats_EmpiricalLikelihoodMeanInterval r{};
  base::check(datamunge_stats_empirical_likelihood_mean_interval(values.data(), values.size(), confidence_level,
                                                                 &r));
  return {r.estimate, r.lower, r.upper, r.cutoff};
}

} // namespace datamunge::stats
