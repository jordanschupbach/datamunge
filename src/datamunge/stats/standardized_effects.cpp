/// @file standardized_effects.cpp
/// @brief Standardized mean differences (wrapper over the C API in standardized_effects.h).

#include <datamunge/stats/standardized_effects.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/standardized_effects.h>

namespace datamunge::stats {

namespace {

/// @brief Converts a C result.
StandardizedMeanDifference convert(const datamunge_stats_StandardizedMeanDifference& c) {
  std::optional<double> hedges;
  if (c.has_hedges_g)
    hedges = c.hedges_g;
  return {c.cohen_d, hedges, {c.lower, c.upper}, static_cast<MeanDifferenceStandardization>(c.standardization),
          c.standardizer, c.degrees_of_freedom};
}

} // namespace

StandardizedMeanDifference one_sample_standardized_mean_difference(
    const std::vector<double>& sample, double reference_mean, double confidence_level) {
  datamunge_stats_StandardizedMeanDifference c{};
  base::check(datamunge_stats_one_sample_standardized_mean_difference(sample.data(), sample.size(), reference_mean,
                                                                      confidence_level, &c));
  return convert(c);
}

StandardizedMeanDifference paired_standardized_mean_difference(
    const std::vector<double>& first, const std::vector<double>& second, double confidence_level) {
  datamunge_stats_StandardizedMeanDifference c{};
  base::check(datamunge_stats_paired_standardized_mean_difference(first.data(), first.size(), second.data(),
                                                                  second.size(), confidence_level, &c));
  return convert(c);
}

StandardizedMeanDifference pooled_standardized_mean_difference(
    const std::vector<double>& first, const std::vector<double>& second, double confidence_level) {
  datamunge_stats_StandardizedMeanDifference c{};
  base::check(datamunge_stats_pooled_standardized_mean_difference(first.data(), first.size(), second.data(),
                                                                  second.size(), confidence_level, &c));
  return convert(c);
}

} // namespace datamunge::stats
