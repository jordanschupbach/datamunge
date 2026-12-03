/// @file segmented_regression.cpp
/// @brief Continuous segmented regression (wrapper over the C API in segmented_regression.h).

#include <datamunge/stats/segmented_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/segmented_regression.h>

namespace datamunge::stats {

SegmentedRegressionResult segmented_regression(const std::vector<double>& predictor,
    const std::vector<double>& response, const SegmentedRegressionOptions& options) {
    const datamunge_stats_SegmentedRegressionOptions copt{
        options.breakpoints, options.minimum_segment_size, options.starts, options.max_sweeps,
        options.tolerance, options.profile_intervals ? 1 : 0, options.confidence_level};
    datamunge_stats_SegmentedRegressionResult c{};
    base::check(datamunge_stats_segmented_regression(datamunge_cvec_f64_of(predictor.data(), predictor.size()),
                                                     datamunge_cvec_f64_of(response.data(), response.size()), &copt,
                                                     &c));
    SegmentedRegressionResult result{c.origin, c.value_at_origin,
        std::vector<double>(c.breakpoints, c.breakpoints + c.breakpoint_count),
        std::vector<double>(c.slopes, c.slopes + c.breakpoint_count + 1),
        std::vector<double>(c.fitted, c.fitted + c.n), c.residual_sum_squares, c.converged != 0, {}};
    result.intervals.reserve(c.interval_count);
    for (std::size_t j = 0; j < c.interval_count; ++j) {
        const auto& i = c.intervals[j];
        result.intervals.push_back({{i.lower.value, static_cast<ProfileEndpointStatus>(i.lower.status)},
                                    {i.upper.value, static_cast<ProfileEndpointStatus>(i.upper.status)},
                                    i.likelihood_ratio_cutoff});
    }
    datamunge_stats_SegmentedRegressionResult_clear(&c);
    return result;
}

} // namespace datamunge::stats
