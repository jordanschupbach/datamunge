/// @file structural.cpp
/// @brief C++ wrapper over the C structural time-series models (structural.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/structural.h>
#include <datamunge/stats/structural.hpp>

namespace datamunge::stats {

StructuralFit fit_structural(const std::vector<double>& y, const StructuralOptions& options) {
    datamunge_stats_StructuralOptions o{static_cast<datamunge_stats_StructuralModel>(options.model), options.period,
                                        options.max_iterations};
    datamunge_stats_StructuralFit c{};
    base::check(datamunge_stats_fit_structural(y.data(), y.size(), &o, &c));
    /// @brief Releases the C fit when this scope ends.
    struct Release {
        datamunge_stats_StructuralFit* p; ///< Owned fit.
        ~Release() { datamunge_stats_StructuralFit_clear(p); }
    } release{&c};
    StructuralFit fit;
    fit.model = static_cast<StructuralModel>(c.model);
    fit.period = c.period;
    fit.level_variance = c.level_variance;
    fit.slope_variance = c.slope_variance;
    fit.seasonal_variance = c.seasonal_variance;
    fit.irregular_variance = c.irregular_variance;
    fit.log_likelihood = c.log_likelihood;
    fit.converged = c.converged != 0;
    fit.standardized_residuals.assign(c.standardized_residuals, c.standardized_residuals + c.n);
    fit.filtered = linalg::DenseMatrix<double>(c.n, c.components);
    fit.smoothed = linalg::DenseMatrix<double>(c.n, c.components);
    std::copy(c.filtered, c.filtered + c.n * c.components, fit.filtered.data().begin());
    std::copy(c.smoothed, c.smoothed + c.n * c.components, fit.smoothed.data().begin());
    fit.final_state.assign(c.final_state, c.final_state + c.state_size);
    fit.final_covariance = linalg::DenseMatrix<double>(c.state_size, c.state_size);
    std::copy(c.final_covariance, c.final_covariance + c.state_size * c.state_size,
              fit.final_covariance.data().begin());
    return fit;
}

StructuralForecast forecast_structural(const StructuralFit& fit, std::size_t horizon) {
    const auto m = fit.final_state.size();
    const bool square = fit.final_covariance.rows() == m && fit.final_covariance.cols() == m;
    datamunge_stats_StructuralFit c{};
    c.model = static_cast<datamunge_stats_StructuralModel>(fit.model);
    c.period = fit.period;
    c.level_variance = fit.level_variance;
    c.slope_variance = fit.slope_variance;
    c.seasonal_variance = fit.seasonal_variance;
    c.irregular_variance = fit.irregular_variance;
    c.state_size = square ? m : 0;
    c.final_state = const_cast<double*>(fit.final_state.data());
    c.final_covariance = const_cast<double*>(fit.final_covariance.data().data());
    StructuralForecast f;
    f.mean.resize(horizon);
    f.standard_error.resize(horizon);
    base::check(datamunge_stats_forecast_structural(&c, horizon, f.mean.data(), f.standard_error.data()));
    return f;
}

} // namespace datamunge::stats
