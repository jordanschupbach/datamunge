/// @file power.cpp
/// @brief Power and sample-size calculations (wrapper over the C API in power.h).

#include <datamunge/stats/power.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/power.h>

namespace datamunge::stats {
namespace {

/// @brief C alternative.
datamunge_stats_Alternative calt(Alternative a) { return static_cast<datamunge_stats_Alternative>(a); }

/// @brief Converts a C design effect.
ClusterDesignEffect convert(const datamunge_stats_ClusterDesignEffect& e) {
  return {e.design_effect, e.effective_sample_size};
}

/// @brief Converts a C cluster power result.
ClusterRandomizedPower convert(const datamunge_stats_ClusterRandomizedPower& p) {
  return {p.power, convert(p.first), convert(p.second)};
}

} // namespace

double one_sample_t_test_power(std::size_t n, double standardized_effect, double alpha, Alternative alternative) {
  double out = 0;
  base::check(datamunge_stats_one_sample_t_test_power(n, standardized_effect, alpha, calt(alternative), &out));
  return out;
}

double paired_t_test_power(std::size_t pairs, double standardized_difference, double alpha, Alternative alternative) {
  return one_sample_t_test_power(pairs, standardized_difference, alpha, alternative);
}

double pooled_t_test_power(std::size_t first, std::size_t second, double standardized_effect,
                           double alpha, Alternative alternative) {
  double out = 0;
  base::check(
      datamunge_stats_pooled_t_test_power(first, second, standardized_effect, alpha, calt(alternative), &out));
  return out;
}

std::size_t one_sample_t_test_sample_size(double standardized_effect, double target_power,
                                          double alpha, Alternative alternative) {
  std::size_t out = 0;
  base::check(datamunge_stats_one_sample_t_test_sample_size(standardized_effect, target_power, alpha,
                                                            calt(alternative), &out));
  return out;
}

std::size_t paired_t_test_sample_size(double standardized_difference, double target_power,
                                      double alpha, Alternative alternative) {
  return one_sample_t_test_sample_size(standardized_difference, target_power, alpha, alternative);
}

std::pair<std::size_t, std::size_t> pooled_t_test_sample_size(
    double standardized_effect, double target_power, std::pair<std::size_t, std::size_t> allocation,
    double alpha, Alternative alternative) {
  std::pair<std::size_t, std::size_t> out{};
  base::check(datamunge_stats_pooled_t_test_sample_size(standardized_effect, target_power, allocation.first,
                                                        allocation.second, alpha, calt(alternative), &out.first,
                                                        &out.second));
  return out;
}

double one_way_anova_power(const std::vector<double>& means, const std::vector<std::size_t>& group_sizes,
                           double common_variance, double alpha) {
  double out = 0;
  base::check(datamunge_stats_one_way_anova_power(means.data(), means.size(), group_sizes.data(), group_sizes.size(),
                                                  common_variance, alpha, &out));
  return out;
}

double two_proportion_power(std::size_t first, std::size_t second,
                            std::pair<double, double> null_risks, std::pair<double, double> alternative_risks,
                            double alpha, Alternative alternative) {
  double out = 0;
  base::check(datamunge_stats_two_proportion_power(first, second, null_risks.first, null_risks.second,
                                                   alternative_risks.first, alternative_risks.second, alpha,
                                                   calt(alternative), &out));
  return out;
}

std::pair<std::size_t, std::size_t> two_proportion_sample_size(
    std::pair<double, double> null_risks, std::pair<double, double> alternative_risks,
    double target_power, std::pair<std::size_t, std::size_t> allocation, double alpha, Alternative alternative) {
  std::pair<std::size_t, std::size_t> out{};
  base::check(datamunge_stats_two_proportion_sample_size(null_risks.first, null_risks.second, alternative_risks.first,
                                                         alternative_risks.second, target_power, allocation.first,
                                                         allocation.second, alpha, calt(alternative), &out.first,
                                                         &out.second));
  return out;
}

std::size_t schoenfeld_event_count(double hazard_ratio, double allocation_fraction, double target_power,
                                   double alpha, Alternative alternative) {
  std::size_t out = 0;
  base::check(datamunge_stats_schoenfeld_event_count(hazard_ratio, allocation_fraction, target_power, alpha,
                                                     calt(alternative), &out));
  return out;
}

ClusterDesignEffect cluster_design_effect(const std::vector<std::size_t>& cluster_sizes, double rho) {
  datamunge_stats_ClusterDesignEffect out{};
  base::check(datamunge_stats_cluster_design_effect(cluster_sizes.data(), cluster_sizes.size(), rho, &out));
  return convert(out);
}

ClusterRandomizedPower cluster_randomized_mean_power(
    const std::vector<std::size_t>& first, const std::vector<std::size_t>& second,
    double rho, double standardized_effect, double alpha, Alternative alternative) {
  datamunge_stats_ClusterRandomizedPower out{};
  base::check(datamunge_stats_cluster_randomized_mean_power(first.data(), first.size(), second.data(), second.size(),
                                                            rho, standardized_effect, alpha, calt(alternative),
                                                            &out));
  return convert(out);
}

ClusterRandomizedPower cluster_randomized_proportion_power(
    const std::vector<std::size_t>& first, const std::vector<std::size_t>& second, double rho,
    std::pair<double, double> null_risks, std::pair<double, double> alternative_risks,
    double alpha, Alternative alternative) {
  datamunge_stats_ClusterRandomizedPower out{};
  base::check(datamunge_stats_cluster_randomized_proportion_power(
      first.data(), first.size(), second.data(), second.size(), rho, null_risks.first, null_risks.second,
      alternative_risks.first, alternative_risks.second, alpha, calt(alternative), &out));
  return convert(out);
}

} // namespace datamunge::stats
