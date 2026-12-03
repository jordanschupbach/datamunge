/// @file gpd.cpp
/// @brief C++ wrappers over the C GPD API (datamunge/stats/gpd.h).
#include <datamunge/stats/gpd.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gpd.h>

namespace datamunge::stats {

namespace {
/// @brief Converts a C fit.
GpdFit to_cpp(const datamunge_stats_GpdFit& c) {
    GpdFit fit;
    fit.threshold = c.threshold;
    fit.scale = c.scale;
    fit.shape = c.shape;
    fit.scale_se = c.scale_se;
    fit.shape_se = c.shape_se;
    if (c.covariance_size > 0) {
        const auto k = c.covariance_size;
        fit.covariance = linalg::DenseMatrix<double>(k, k, 0.0);
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < k; ++j)
                fit.covariance(i, j) = c.covariance[i * k + j];
    }
    fit.log_likelihood = c.log_likelihood;
    fit.exceedances = c.exceedances;
    fit.observations = c.observations;
    fit.exceedance_rate = c.exceedance_rate;
    fit.exponential = c.exponential;
    fit.iterations = c.iterations;
    fit.converged = c.converged;
    return fit;
}

/// @brief Converts a C++ fit (the leading 2 x 2 block of its covariance; missing entries are 0).
datamunge_stats_GpdFit to_c(const GpdFit& fit) {
    datamunge_stats_GpdFit c{};
    c.threshold = fit.threshold;
    c.scale = fit.scale;
    c.shape = fit.shape;
    c.scale_se = fit.scale_se;
    c.shape_se = fit.shape_se;
    const auto rows = fit.covariance.rows(), cols = fit.covariance.cols();
    const std::size_t k = rows < 2 ? rows : 2;
    c.covariance_size = k;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            c.covariance[i * k + j] = i < rows && j < cols ? fit.covariance(i, j) : 0.0;
    c.log_likelihood = fit.log_likelihood;
    c.exceedances = fit.exceedances;
    c.observations = fit.observations;
    c.exceedance_rate = fit.exceedance_rate;
    c.exponential = fit.exponential;
    c.iterations = fit.iterations;
    c.converged = fit.converged;
    return c;
}
} // namespace

double gpd_cdf(double y, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gpd_cdf(y, scale, shape, &out));
    return out;
}

double gpd_quantile(double p, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gpd_quantile(p, scale, shape, &out));
    return out;
}

double gpd_log_density(double y, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gpd_log_density(y, scale, shape, &out));
    return out;
}

GpdFit fit_gpd(const std::vector<double>& data, double threshold, const GpdOptions& options) {
    datamunge_stats_GpdOptions o{};
    o.exponential = options.exponential;
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    datamunge_stats_GpdFit c{};
    base::check(datamunge_stats_fit_gpd(data.data(), data.size(), threshold, &o, &c));
    return to_cpp(c);
}

GpdReturnLevel gpd_return_level(const GpdFit& fit, const std::vector<double>& data, double period, double per_period,
                                double confidence, double extremal_index) {
    const auto f = to_c(fit);
    datamunge_stats_GpdReturnLevel c{};
    base::check(datamunge_stats_gpd_return_level(&f, data.data(), data.size(), period, per_period, confidence,
                                                 extremal_index, &c));
    GpdReturnLevel r;
    r.period = c.period;
    r.observations = c.observations;
    r.level = c.level;
    r.standard_error = c.standard_error;
    r.wald_lower = c.wald_lower;
    r.wald_upper = c.wald_upper;
    r.profile_lower = c.profile_lower;
    r.profile_upper = c.profile_upper;
    return r;
}

std::vector<ThresholdDiagnostic> threshold_diagnostics(const std::vector<double>& data,
                                                       const std::vector<double>& thresholds, double confidence) {
    datamunge_stats_ThresholdDiagnostic* c = nullptr;
    std::size_t size = 0;
    base::check(datamunge_stats_threshold_diagnostics(data.data(), data.size(), thresholds.data(), thresholds.size(),
                                                      confidence, &c, &size));
    const std::unique_ptr<void, void (*)(void*)> guard(c, datamunge_free);
    std::vector<ThresholdDiagnostic> out;
    out.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
        const auto& d = c[i];
        out.push_back({d.threshold, d.exceedances, d.mean_excess, d.mean_excess_lower, d.mean_excess_upper, d.shape,
                       d.shape_lower, d.shape_upper, d.modified_scale, d.modified_scale_lower,
                       d.modified_scale_upper});
    }
    return out;
}

} // namespace datamunge::stats
