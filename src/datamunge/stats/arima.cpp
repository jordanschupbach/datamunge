/// @file arima.cpp
/// @brief ARIMA wrappers over the C implementation (arima.h): the C fit fills the C++ members,
///        and forecasts and psi-weights run on a borrowed C view of them.

#include <datamunge/stats/arima.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/arima.hpp>

namespace datamunge::stats {

/// @brief Option conversion and C-to-C++ copies.
namespace {

/// @brief The C options of @p o.
datamunge_stats_ARIMAOptions c_options(const ARIMAOptions& o) {
    datamunge_stats_ARIMAOptions c = datamunge_stats_ARIMAOptions_default();
    c.p = o.p;
    c.d = o.d;
    c.q = o.q;
    c.seasonal_p = o.seasonal_p;
    c.seasonal_d = o.seasonal_d;
    c.seasonal_q = o.seasonal_q;
    c.seasonal_period = o.seasonal_period;
    c.include_mean = o.include_mean ? 1 : 0;
    c.de_population_size = o.de_population_size;
    c.de_max_generations = o.de_max_generations;
    c.coefficient_bound = o.coefficient_bound;
    c.seed = o.seed;
    return c;
}

/// @brief A vector copy of @p n library values.
std::vector<double> copy(const double* data, std::size_t n) { return std::vector<double>(data, data + n); }

/// @brief Concatenates per-step differencing tails into the flat C layout.
std::vector<double> flatten(const std::vector<std::vector<double>>& tails) {
    std::vector<double> flat;
    for (const auto& tail : tails) flat.insert(flat.end(), tail.begin(), tail.end());
    return flat;
}

/// @brief A borrowed C view of the forecasting state (arrays are not owned; never cleared).
datamunge_stats_ARIMA view(const ARIMAOptions& options, double mean, double sigma2, const std::vector<double>& w,
                           const std::vector<double>& w_residuals, const std::vector<double>& combined_ar,
                           const std::vector<double>& combined_ma, const std::vector<double>& full_ar,
                           const std::vector<double>& full_ma, std::vector<double>& regular_tail,
                           std::vector<double>& seasonal_tail) {
    datamunge_stats_ARIMA m{};
    m.options = c_options(options);
    m.mean = mean;
    m.sigma2 = sigma2;
    m.w = const_cast<double*>(w.data());
    m.w_size = w.size();
    m.w_residuals = const_cast<double*>(w_residuals.data());
    m.combined_ar = const_cast<double*>(combined_ar.data());
    m.combined_ar_size = combined_ar.size();
    m.combined_ma = const_cast<double*>(combined_ma.data());
    m.combined_ma_size = full_ma.size();
    m.full_ar_regression = const_cast<double*>(full_ar.data());
    m.full_ar_size = full_ar.size();
    m.full_ma_regression = const_cast<double*>(full_ma.data());
    m.regular_diff_tail = regular_tail.data();
    m.seasonal_diff_tail = seasonal_tail.data();
    return m;
}

} // namespace

ARIMA::ARIMA(const std::vector<double>& y, ARIMAOptions options) : options_(options) { fit(y); }

void ARIMA::fit(const std::vector<double>& y) {
    const auto c = c_options(options_);
    datamunge_stats_ARIMA m{};
    base::check(datamunge_stats_ARIMA_fit(y.data(), y.size(), &c, &m));
    try {
        phi_ = copy(m.phi, c.p);
        theta_ = copy(m.theta, c.q);
        seasonal_phi_ = copy(m.seasonal_phi, c.seasonal_p);
        seasonal_theta_ = copy(m.seasonal_theta, c.seasonal_q);
        mean_ = m.mean;
        n_ = m.n;
        n_used_ = m.n_used;
        sigma2_ = m.sigma2;
        log_likelihood_ = m.log_likelihood;
        aic_ = m.aic;
        bic_ = m.bic;
        fitted_ = copy(m.fitted, m.n);
        residuals_ = copy(m.residuals, m.n);
        combined_ar_ = copy(m.combined_ar, m.combined_ar_size);
        combined_ma_ = copy(m.combined_ma, m.combined_ma_size);
        w_ = copy(m.w, m.w_size);
        w_residuals_ = copy(m.w_residuals, m.w_size);
        full_ar_regression_ = copy(m.full_ar_regression, m.full_ar_size);
        full_ma_regression_ = copy(m.full_ma_regression, m.combined_ma_size);
        regular_diff_tail_.clear();
        for (std::size_t k = 0; k < c.d; ++k) regular_diff_tail_.push_back({m.regular_diff_tail[k]});
        seasonal_diff_tail_.clear();
        for (std::size_t k = 0; k < c.seasonal_d; ++k)
            seasonal_diff_tail_.push_back(copy(m.seasonal_diff_tail + k * c.seasonal_period, c.seasonal_period));
    } catch (...) {
        datamunge_stats_ARIMA_clear(&m);
        throw;
    }
    datamunge_stats_ARIMA_clear(&m);
}

std::vector<double> ARIMA::forecast(std::size_t horizon) const {
    if (horizon == 0) return {};
    auto regular = flatten(regular_diff_tail_), seasonal = flatten(seasonal_diff_tail_);
    const auto m = view(options_, mean_, sigma2_, w_, w_residuals_, combined_ar_, combined_ma_, full_ar_regression_,
                        full_ma_regression_, regular, seasonal);
    std::vector<double> out(horizon);
    base::check(datamunge_stats_ARIMA_forecast(&m, horizon, out.data()));
    return out;
}

std::vector<double> ARIMA::psi_weights(std::size_t count) const {
    auto regular = flatten(regular_diff_tail_), seasonal = flatten(seasonal_diff_tail_);
    const auto m = view(options_, mean_, sigma2_, w_, w_residuals_, combined_ar_, combined_ma_, full_ar_regression_,
                        full_ma_regression_, regular, seasonal);
    std::vector<double> psi(count);
    base::check(datamunge_stats_ARIMA_psi_weights(&m, count, psi.data()));
    return psi;
}

std::pair<std::vector<double>, std::vector<double>> ARIMA::forecast_with_intervals(std::size_t horizon) const {
    auto regular = flatten(regular_diff_tail_), seasonal = flatten(seasonal_diff_tail_);
    const auto m = view(options_, mean_, sigma2_, w_, w_residuals_, combined_ar_, combined_ma_, full_ar_regression_,
                        full_ma_regression_, regular, seasonal);
    std::vector<double> point(horizon), se(horizon);
    base::check(datamunge_stats_ARIMA_forecast_with_intervals(&m, horizon, point.data(), se.data()));
    return {point, se};
}

} // namespace datamunge::stats
