/// @file arima_exact.cpp
/// @brief Exact ARIMA likelihood, fits and forecasts: C++ wrapper over the C API in arima_exact.h.

#include <datamunge/stats/arima_exact.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/arima_exact.h>

namespace datamunge::stats {
/// @brief Conversions between the C++ and C structs.
namespace {

/// @brief C orders from C++ orders.
/// @param o Orders.
/// @return The C struct.
datamunge_stats_ArimaOrder c_order(const ArimaOrder& o) {
    return {o.p, o.d, o.q, o.seasonal_p, o.seasonal_d, o.seasonal_q, o.period};
}

/// @brief Borrowed C view of C++ coefficients.
/// @param c Coefficients.
/// @return The view.
datamunge_stats_ArimaCoefficients c_coefficients(const ArimaCoefficients& c) {
    return {c.ar.data(),          c.ar.size(),          c.ma.data(),          c.ma.size(),
            c.seasonal_ar.data(), c.seasonal_ar.size(), c.seasonal_ma.data(), c.seasonal_ma.size()};
}

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return The view.
datamunge_cmat_f64 c_matrix(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Owns a C fit and clears it on scope exit.
struct FitGuard {
    datamunge_stats_ExactArimaFit fit{}; ///< The C fit.
    /// @brief Releases the fit.
    ~FitGuard() { datamunge_stats_ExactArimaFit_clear(&fit); }
};

/// @brief Copies a C array into a vector.
/// @param p Values (may be NULL when n is 0).
/// @param n Count.
/// @return The vector.
std::vector<double> to_vector(const double* p, std::size_t n) {
    return n ? std::vector<double>(p, p+n) : std::vector<double>{};
}

/// @brief Copies a row-major C matrix.
/// @param p Values.
/// @param rows Rows.
/// @param cols Columns.
/// @return The matrix.
linalg::DenseMatrix<double> to_matrix(const double* p, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows,cols);
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j)
            m(i,j) = p[i*cols+j];
    return m;
}

} // namespace

ArimaLikelihood arima_likelihood(const std::vector<double>& y, const ArimaOrder& order,
                                 const ArimaCoefficients& coefficients, double mean) {
    const auto o = c_order(order);
    const auto c = c_coefficients(coefficients);
    ArimaLikelihood out;
    out.residuals.resize(y.size());
    datamunge_stats_ArimaLikelihood l{};
    base::check(datamunge_stats_arima_likelihood(y.data(), y.size(), &o, &c, mean, &l, out.residuals.data()));
    out.log_likelihood = l.log_likelihood;
    out.sigma2 = l.sigma2;
    out.observations_used = l.observations_used;
    return out;
}

ExactArimaFit fit_arima_exact(const std::vector<double>& y, const ExactArimaOptions& options) {
    std::vector<datamunge_text> names;
    names.reserve(options.regressor_names.size());
    for (const auto& s : options.regressor_names)
        names.push_back(datamunge_text_n(s.data(), s.size()));
    datamunge_stats_ExactArimaOptions o = datamunge_stats_ExactArimaOptions_default();
    o.order = c_order(options.order);
    o.include_mean = options.include_mean ? 1 : 0;
    o.regressors = c_matrix(options.regressors);
    o.regressor_names = names.data();
    o.regressor_name_count = names.size();
    o.max_iterations = options.max_iterations;
    FitGuard g;
    base::check(datamunge_stats_fit_arima_exact(y.data(), y.size(), &o, &g.fit));
    const auto& f = g.fit;
    ExactArimaFit fit;
    fit.order = options.order;
    fit.coefficients.ar = to_vector(f.ar, f.order.p);
    fit.coefficients.ma = to_vector(f.ma, f.order.q);
    fit.coefficients.seasonal_ar = to_vector(f.seasonal_ar, f.order.seasonal_p);
    fit.coefficients.seasonal_ma = to_vector(f.seasonal_ma, f.order.seasonal_q);
    fit.mean = f.mean;
    fit.regression = to_vector(f.regression, f.regression_size);
    fit.estimates = to_vector(f.estimates, f.estimate_count);
    fit.names.reserve(f.estimate_count);
    for (std::size_t i = 0; i < f.estimate_count; ++i)
        fit.names.emplace_back(f.names[i], f.name_sizes[i]);
    fit.covariance = to_matrix(f.covariance, f.estimate_count, f.estimate_count);
    fit.standard_errors = to_vector(f.standard_errors, f.estimate_count);
    fit.sigma2 = f.sigma2;
    fit.log_likelihood = f.log_likelihood;
    fit.aic = f.aic;
    fit.observations_used = f.observations_used;
    fit.residuals = to_vector(f.residuals, f.residual_count);
    fit.converged = f.converged != 0;
    fit.final_state = to_vector(f.final_state, f.state_size);
    fit.final_state_covariance = to_matrix(f.final_state_covariance, f.state_size, f.state_size);
    return fit;
}

ArimaForecast forecast_arima_exact(const ExactArimaFit& fit, std::size_t horizon,
                                   const linalg::DenseMatrix<double>& future_regressors) {
    datamunge_stats_ExactArimaState s{};
    s.order = c_order(fit.order);
    s.coefficients = c_coefficients(fit.coefficients);
    s.mean = fit.mean;
    s.regression = fit.regression.data();
    s.regression_size = fit.regression.size();
    s.sigma2 = fit.sigma2;
    s.final_state = fit.final_state.data();
    s.final_state_size = fit.final_state.size();
    s.final_state_covariance = c_matrix(fit.final_state_covariance);
    ArimaForecast out;
    out.mean.resize(horizon);
    out.standard_error.resize(horizon);
    base::check(datamunge_stats_forecast_arima_exact(&s, horizon, c_matrix(future_regressors), out.mean.data(),
                                                     out.standard_error.data()));
    return out;
}

} // namespace datamunge::stats
