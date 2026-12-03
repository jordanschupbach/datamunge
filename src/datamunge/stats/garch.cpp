/// @file garch.cpp
/// @brief ARCH-LM test, GARCH fits and variance forecasts (wrapper over the C API in garch.h).

#include <datamunge/stats/garch.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/garch.h>

#include <stdexcept>
#include <vector>

namespace datamunge::stats {

ArchLmTest arch_lm_test(const std::vector<double>& residuals, std::size_t lags, std::size_t ddof) {
    datamunge_stats_ArchLmTest c{};
    base::check(datamunge_stats_arch_lm_test(residuals.data(), residuals.size(), lags, ddof, &c));
    ArchLmTest r;
    r.lm = c.lm;
    r.lm_p_value = c.lm_p_value;
    r.f = c.f;
    r.f_p_value = c.f_p_value;
    r.lags = c.lags;
    r.observations = c.observations;
    return r;
}

GarchFit fit_garch(const std::vector<double>& y, const GarchOptions& options) {
    const datamunge_stats_GarchOptions o{
        options.arch_order, options.garch_order,
        options.mean == GarchMean::constant ? DATAMUNGE_STATS_GARCH_MEAN_CONSTANT : DATAMUNGE_STATS_GARCH_MEAN_ZERO,
        options.max_iterations};
    datamunge_stats_GarchFit c{};
    base::check(datamunge_stats_fit_garch(y.data(), y.size(), o, &c));
    struct Release {
        datamunge_stats_GarchFit* p;
        ~Release() { datamunge_stats_GarchFit_clear(p); }
    } release{&c};
    const std::size_t k = c.parameter_count, n = c.observations;
    GarchFit fit;
    fit.mu = c.mu;
    fit.omega = c.omega;
    fit.alpha.assign(c.alpha, c.alpha + c.arch_order);
    fit.beta.assign(c.beta, c.beta + c.garch_order);
    fit.parameters.assign(c.parameters, c.parameters + k);
    fit.standard_errors.assign(c.standard_errors, c.standard_errors + k);
    fit.classical_standard_errors.assign(c.classical_standard_errors, c.classical_standard_errors + k);
    fit.log_likelihood = c.log_likelihood;
    fit.aic = c.aic;
    fit.bic = c.bic;
    fit.persistence = c.persistence;
    fit.unconditional_variance = c.unconditional_variance;
    fit.backcast = c.backcast;
    fit.residuals.assign(c.residuals, c.residuals + n);
    fit.conditional_variance.assign(c.conditional_variance, c.conditional_variance + n);
    fit.standardized_residuals.assign(c.standardized_residuals, c.standardized_residuals + n);
    fit.converged = c.converged != 0;
    return fit;
}

std::vector<double> forecast_garch_variance(const GarchFit& fit, std::size_t horizon) {
    if (horizon == 0)
        throw std::invalid_argument("forecast_garch_variance: horizon must be positive");
    std::vector<double> out(horizon);
    base::check(datamunge_stats_forecast_garch_variance(
        fit.omega, fit.alpha.data(), fit.alpha.size(), fit.beta.data(), fit.beta.size(), fit.residuals.data(),
        fit.residuals.size(), fit.conditional_variance.data(), fit.conditional_variance.size(), fit.backcast, horizon,
        out.data()));
    return out;
}

} // namespace datamunge::stats
