/// @file exponential_smoothing.cpp
/// @brief C++ wrapper over the C exponential smoothing API (exponential_smoothing.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/exponential_smoothing.h>
#include <datamunge/stats/exponential_smoothing.hpp>

namespace datamunge::stats {

namespace {

/// @brief The C options.
datamunge_stats_ExponentialSmoothingOptions to_c(const ExponentialSmoothingOptions& o) {
    datamunge_stats_ExponentialSmoothingOptions c{};
    c.trend              = static_cast<datamunge_stats_TrendType>(o.trend);
    c.seasonal           = static_cast<datamunge_stats_SeasonalType>(o.seasonal);
    c.seasonal_period    = o.seasonal_period;
    c.alpha              = o.alpha;
    c.beta               = o.beta;
    c.gamma              = o.gamma;
    c.phi                = o.phi;
    c.de_population_size = o.de_population_size;
    c.de_max_generations = o.de_max_generations;
    c.seed               = o.seed;
    return c;
}

} // namespace

ExponentialSmoothing::ExponentialSmoothing(const std::vector<double>& y, ExponentialSmoothingOptions options)
    : options_(options) {
    fit(y);
}

void ExponentialSmoothing::fit(const std::vector<double>& y) {
    const auto o = to_c(options_);
    const std::size_t n = y.size();
    std::vector<double> fitted(n), residuals(n), final_season(datamunge_stats_exponential_smoothing_season_size(&o));
    ExponentialSmoothingComponents components{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    datamunge_stats_ExponentialSmoothingFit f{};
    base::check(datamunge_stats_exponential_smoothing_fit(&o, y.data(), n, &f, fitted.data(), residuals.data(),
                                                          components.level.data(), components.trend.data(),
                                                          components.season.data(), final_season.data()));
    n_              = f.n;
    warmup_         = f.warmup;
    alpha_          = f.alpha;
    beta_           = f.beta;
    gamma_          = f.gamma;
    phi_            = f.phi;
    sse_            = f.sse;
    sigma2_         = f.sigma2;
    log_likelihood_ = f.log_likelihood;
    aic_            = f.aic;
    bic_            = f.bic;
    final_level_    = f.final_level;
    final_trend_    = f.final_trend;
    fitted_         = std::move(fitted);
    residuals_      = std::move(residuals);
    final_season_   = std::move(final_season);
    components_     = std::move(components);
}

std::vector<double> ExponentialSmoothing::forecast(std::size_t horizon) const {
    const auto o = to_c(options_);
    datamunge_stats_ExponentialSmoothingFit f{};
    f.n           = n_;
    f.phi         = phi_;
    f.final_level = final_level_;
    f.final_trend = final_trend_;
    std::vector<double> result(horizon);
    datamunge_stats_exponential_smoothing_forecast(&o, &f, final_season_.data(), horizon, result.data());
    return result;
}

std::vector<double> ExponentialSmoothing::forecast_standard_errors(std::size_t horizon) const {
    const auto o = to_c(options_);
    datamunge_stats_ExponentialSmoothingFit f{};
    f.alpha  = alpha_;
    f.beta   = beta_;
    f.gamma  = gamma_;
    f.phi    = phi_;
    f.sigma2 = sigma2_;
    std::vector<double> se(horizon);
    base::check(datamunge_stats_exponential_smoothing_forecast_standard_errors(&o, &f, horizon, se.data()));
    return se;
}

} // namespace datamunge::stats
