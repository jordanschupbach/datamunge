/// @file sample_moments.cpp
/// @brief C++ wrappers over the C sample moment routines (sample_moments.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/sample_moments.h>
#include <datamunge/stats/sample_moments.hpp>

namespace datamunge::stats {

namespace {

/// @brief A row-major C view of @p m.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

WeightedSampleMoments weighted_sample_moments(const linalg::DenseMatrix<double>& values,
                                              const std::vector<double>& weights,
                                              SampleWeightType type) {
  const auto p = values.cols();
  WeightedSampleMoments result{std::vector<double>(p), {p, p, 0.0}};
  base::check(datamunge_stats_weighted_sample_moments(view(values), weights.data(), weights.size(),
                                                      static_cast<datamunge_stats_SampleWeightType>(type),
                                                      result.mean.data(), result.covariance.data().data()));
  return result;
}

SampleShape sample_shape(const std::vector<double>& values, bool bias_correct) {
  datamunge_stats_SampleShape r{};
  base::check(datamunge_stats_sample_shape(values.data(), values.size(), bias_correct ? 1 : 0, &r));
  return {r.skewness, r.excess_kurtosis};
}

SampleLMoments sample_l_moments(const std::vector<double>& values) {
  datamunge_stats_SampleLMoments r{};
  base::check(datamunge_stats_sample_l_moments(values.data(), values.size(), &r));
  if (!r.has_ratios)
    return {r.location, r.scale, r.third, r.fourth, std::nullopt, std::nullopt};
  return {r.location, r.scale, r.third, r.fourth, r.skewness, r.kurtosis};
}

LorenzCurve lorenz_curve(const std::vector<double>& values, const std::vector<double>& weights) {
  LorenzCurve result{std::vector<double>(values.size() + 1), std::vector<double>(values.size() + 1), 0};
  std::size_t count = 0;
  base::check(datamunge_stats_lorenz_curve(values.data(), values.size(), weights.data(), weights.size(),
                                           result.population_share.data(), result.value_share.data(), &count,
                                           &result.gini));
  result.population_share.resize(count);
  result.value_share.resize(count);
  return result;
}

std::vector<std::pair<double, double>> fieller_confidence_set(
    double numerator, double denominator, double numerator_variance, double denominator_variance,
    double covariance, double critical_value) {
  double lower[2]{}, upper[2]{};
  std::size_t count = 0;
  base::check(datamunge_stats_fieller_confidence_set(numerator, denominator, numerator_variance,
                                                     denominator_variance, covariance, critical_value, lower, upper,
                                                     &count));
  std::vector<std::pair<double, double>> result;
  for (std::size_t i = 0; i < count; ++i)
    result.emplace_back(lower[i], upper[i]);
  return result;
}

linalg::DenseMatrix<double> delta_method_covariance(const linalg::DenseMatrix<double>& jacobian,
                                                      const linalg::DenseMatrix<double>& covariance) {
  linalg::DenseMatrix<double> result(jacobian.rows(), jacobian.rows());
  base::check(datamunge_stats_delta_method_covariance(view(jacobian), view(covariance), result.data().data()));
  return result;
}

} // namespace datamunge::stats
