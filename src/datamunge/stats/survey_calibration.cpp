/// @file survey_calibration.cpp
/// @brief Survey weight calibration and raking (wrapper over the C API in survey_calibration.h).

#include <datamunge/stats/survey_calibration.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survey_calibration.h>

namespace datamunge::stats {

namespace {

/// @brief Converts and releases a C result.
CalibrationResult convert(datamunge_stats_CalibrationResult& c) {
    CalibrationResult r;
    r.weights.assign(c.weights, c.weights + c.n);
    r.g.assign(c.g, c.g + c.n);
    r.achieved.assign(c.achieved, c.achieved + c.constraints);
    r.residual.assign(c.residual, c.residual + c.constraints);
    r.max_relative_residual = c.max_relative_residual;
    r.iterations = c.iterations;
    r.converged = c.converged != 0;
    datamunge_stats_CalibrationResult_clear(&c);
    return r;
}

} // namespace

CalibrationResult calibrate_weights(const std::vector<double>& weights, const linalg::DenseMatrix<double>& auxiliary,
                                    const std::vector<double>& targets, const CalibrationOptions& options) {
    const datamunge_stats_CalibrationOptions o{static_cast<datamunge_stats_CalibrationDistance>(options.distance),
                                               options.lower, options.upper, options.tolerance, options.max_iterations};
    datamunge_stats_CalibrationResult c{};
    base::check(datamunge_stats_calibrate_weights(
        weights.data(), weights.size(),
        datamunge_cmat_f64_of(auxiliary.data().data(), auxiliary.rows(), auxiliary.cols()), targets.data(),
        targets.size(), &o, &c));
    return convert(c);
}

CalibrationResult rake_weights(const std::vector<double>& weights, const std::vector<RakingMargin>& margins,
                               const RakingOptions& options) {
    std::vector<datamunge_stats_RakingMargin> cm;
    cm.reserve(margins.size());
    for (const auto& m : margins)
        cm.push_back({m.categories.data(), m.categories.size(), m.totals.data(), m.totals.size()});
    const datamunge_stats_RakingOptions o{options.tolerance, options.max_iterations};
    datamunge_stats_CalibrationResult c{};
    base::check(datamunge_stats_rake_weights(weights.data(), weights.size(), cm.data(), cm.size(), &o, &c));
    return convert(c);
}

} // namespace datamunge::stats
