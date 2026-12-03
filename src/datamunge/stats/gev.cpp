/// @file gev.cpp
/// @brief C++ wrappers over the C GEV API (datamunge/stats/gev.h).
#include <datamunge/stats/gev.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gev.h>

namespace datamunge::stats {

namespace {
/// @brief Converts C++ options.
datamunge_stats_GevOptions to_c(const GevOptions& o) {
    datamunge_stats_GevOptions c{};
    c.method = static_cast<datamunge_stats_GevMethod>(o.method);
    c.gumbel = o.gumbel;
    c.max_iterations = o.max_iterations;
    c.tolerance = o.tolerance;
    return c;
}

/// @brief Converts a C fit.
GevFit to_cpp(const datamunge_stats_GevFit& c) {
    GevFit fit;
    fit.location = c.location;
    fit.scale = c.scale;
    fit.shape = c.shape;
    fit.location_se = c.location_se;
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
    fit.aic = c.aic;
    fit.n = c.n;
    fit.gumbel = c.gumbel;
    fit.iterations = c.iterations;
    fit.converged = c.converged;
    return fit;
}
} // namespace

double gev_cdf(double x, double location, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gev_cdf(x, location, scale, shape, &out));
    return out;
}

double gev_quantile(double p, double location, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gev_quantile(p, location, scale, shape, &out));
    return out;
}

double gev_log_density(double x, double location, double scale, double shape) {
    double out = 0;
    base::check(datamunge_stats_gev_log_density(x, location, scale, shape, &out));
    return out;
}

GevFit fit_gev(const std::vector<double>& maxima, const GevOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_GevFit c{};
    base::check(datamunge_stats_fit_gev(maxima.data(), maxima.size(), &o, &c));
    return to_cpp(c);
}

GumbelTest gumbel_test(const std::vector<double>& maxima) {
    datamunge_stats_GumbelTest c{};
    base::check(datamunge_stats_gumbel_test(maxima.data(), maxima.size(), &c));
    GumbelTest t;
    t.gev = to_cpp(c.gev);
    t.gumbel = to_cpp(c.gumbel);
    t.statistic = c.statistic;
    t.p_value = c.p_value;
    return t;
}

ReturnLevel gev_return_level(const GevFit& fit, const std::vector<double>& maxima, double period, double confidence) {
    datamunge_stats_GevReturnLevel c{};
    base::check(datamunge_stats_gev_return_level(
        fit.location, fit.scale, fit.shape, fit.log_likelihood,
        datamunge_cmat_f64_of(fit.covariance.data().data(), fit.covariance.rows(), fit.covariance.cols()),
        maxima.data(), maxima.size(), period, confidence, &c));
    ReturnLevel r;
    r.period = c.period;
    r.level = c.level;
    r.standard_error = c.standard_error;
    r.wald_lower = c.wald_lower;
    r.wald_upper = c.wald_upper;
    r.profile_lower = c.profile_lower;
    r.profile_upper = c.profile_upper;
    return r;
}

} // namespace datamunge::stats
