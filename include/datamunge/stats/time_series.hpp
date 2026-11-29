#pragma once

/// @file time_series.hpp
/// @brief Time-series building blocks: differencing, sample autocorrelation and partial
///        autocorrelation, and the Ljung-Box portmanteau test.

#include <datamunge/stats/hypothesis_test_result.hpp>

#include <cstddef>
#include <functional>
#include <vector>

namespace datamunge::stats {

/// @brief Lagged differences, like R's `diff(x, lag, differences)`.
///
/// One pass maps \f$x_t\f$ to \f$x_t-x_{t-\text{lag}}\f$, shortening the series by @p lag; the pass
/// is repeated @p differences times.
/// @param x The series.
/// @param lag The lag (1 for ordinary differences, the period for seasonal ones).
/// @param differences How many times to difference.
/// @return The differenced series, @c lag*differences values shorter.
/// @throws std::invalid_argument if @p lag is 0 or the series is too short.
std::vector<double> difference(const std::vector<double>& x, std::size_t lag = 1, std::size_t differences = 1);

/// @brief Sample autocorrelations \f$r_0,\dots,r_K\f$, as R's `acf()` computes them.
///
/// \f$r_k=\sum_{t=1}^{n-k}(x_t-\bar x)(x_{t+k}-\bar x)\big/\sum_{t=1}^{n}(x_t-\bar x)^2\f$, so
/// \f$r_0=1\f$. The common denominator keeps the sequence positive semi-definite.
/// @param x The series (at least 2 values, not constant).
/// @param max_lag Largest lag \f$K\f$ (less than the length of @p x).
/// @return @c max_lag+1 values, starting at lag 0.
/// @throws std::invalid_argument for a series that is too short or constant.
std::vector<double> acf(const std::vector<double>& x, std::size_t max_lag);

/// @brief Sample partial autocorrelations \f$\phi_{11},\dots,\phi_{KK}\f$ by the Durbin-Levinson
///        recursion on acf(), as R's `pacf()`.
///
/// \f$\phi_{kk}\f$ is the last coefficient of the best linear predictor of \f$x_t\f$ from
/// \f$x_{t-1},\dots,x_{t-k}\f$; for an AR(p) process it vanishes beyond lag p.
/// @param x The series.
/// @param max_lag Largest lag \f$K\f$ (at least 1).
/// @return @c max_lag values, starting at lag 1.
/// @throws std::invalid_argument as acf(), or if @p max_lag is 0.
std::vector<double> pacf(const std::vector<double>& x, std::size_t max_lag);

/// @brief Yule-Walker estimates of AR(p) coefficients, as R's `ar(x, aic = FALSE, order.max = p,
///        method = "yule-walker")`.
///
/// Solves \f$\sum_{j=1}^p\phi_jr_{|k-j|}=r_k\f$ (k = 1, …, p) for the sample autocorrelations of
/// acf() by the Durbin-Levinson recursion, so the fitted model is always stationary.
/// @param x The series.
/// @param order AR order p (at least 1, less than the length of @p x).
/// @return \f$\phi_1,\dots,\phi_p\f$.
/// @throws std::invalid_argument as acf(), or if @p order is 0.
/// @par Example
/// @code
/// std::vector<double> x{0};
/// std::mt19937 g(3);
/// for (int t = 1; t < 2000; ++t) x.push_back(0.6 * x.back() + g() / 4294967296.0 - 0.5);
/// std::println("{:.1f}", dm::stats::yule_walker(x, 1)[0]); // 0.6
/// @endcode
/// @par References
/// - P. J. Brockwell and R. A. Davis (2016). *Introduction to Time Series and Forecasting*, 3rd ed.,
///   section 5.1.1. Springer. doi:10.1007/978-3-319-29854-2
/// @see pacf(), acf()
std::vector<double> yule_walker(const std::vector<double>& x, std::size_t order);

/// @brief Sample cross-correlations of two series, as R's `ccf(x, y)` computes them.
///
/// Lag k estimates \f$\operatorname{cor}(x_{t+k},y_t)\f$:
/// \f$r_{xy}(k)=\sum_t(x_{t+k}-\bar x)(y_t-\bar y)\big/\sqrt{\sum(x_t-\bar x)^2\sum(y_t-\bar y)^2}\f$,
/// summing over the overlapping times. A peak at a negative lag means x moves before y.
/// @param x First series.
/// @param y Second series, of the same length.
/// @param max_lag Largest absolute lag K (less than the length).
/// @return 2K + 1 values, for lags −K, …, K.
/// @throws std::invalid_argument If the lengths differ, a series is constant, or the lag is too large.
/// @par Example
/// @code
/// const std::vector<double> x{2, -1, 0, 3, -2, 1, -1, 2}, y{0, 2, -1, 0, 3, -2, 1, -1}; // y(t) = x(t - 1)
/// const auto r = dm::stats::ccf(x, y, 2);
/// std::println("{} {:.2f}", r.size(), r[1]); // 5 0.94
/// @endcode
/// @par References
/// - G. E. P. Box, G. M. Jenkins, G. C. Reinsel and G. M. Ljung (2015). *Time Series Analysis:
///   Forecasting and Control*, 5th ed., section 12.1. Wiley.
/// @see acf()
std::vector<double> ccf(const std::vector<double>& x, const std::vector<double>& y, std::size_t max_lag);

/// @brief Theoretical autocorrelations \f$\rho_0,\dots,\rho_K\f$ of a stationary ARMA process, like
///        R's `ARMAacf()`.
///
/// The process is \f$x_t=\sum_i a_i x_{t-i}+\varepsilon_t+\sum_j b_j\varepsilon_{t-j}\f$. Its
/// \f$\psi\f$-weights solve \f$\psi_j=b_j+\sum_i a_i\psi_{j-i}\f$, and
/// \f$\gamma_k=\sigma^2\sum_j\psi_j\psi_{j+k}\f$; the sum is truncated once the weights are
/// negligible, so the AR part must be stationary.
/// @param ar The \f$a_i\f$ (may be empty).
/// @param ma The \f$b_j\f$ (may be empty).
/// @param max_lag Largest lag \f$K\f$.
/// @return @c max_lag+1 values, starting at \f$\rho_0=1\f$.
/// @throws std::invalid_argument if the \f$\psi\f$-weights do not die out (non-stationary AR part).
std::vector<double> arma_acf(const std::vector<double>& ar, const std::vector<double>& ma, std::size_t max_lag);

/// @brief Ljung-Box test that the first @p lag autocorrelations of @p residuals are all zero.
///
/// \f$Q=n(n+2)\sum_{k=1}^{h}r_k^2/(n-k)\f$ is compared with a chi-squared distribution on
/// \f$h-\f$ @p fitdf degrees of freedom, matching R's `Box.test(type = "Ljung-Box")`.
/// @param residuals The series to test, usually model residuals.
/// @param lag Number of autocorrelations \f$h\f$.
/// @param fitdf Degrees of freedom used by the fitted model (p+q+P+Q for an ARIMA).
/// @return statistic = Q, parameter1 = degrees of freedom, p_value.
/// @throws std::invalid_argument if @p lag is not greater than @p fitdf or is too large.
HypothesisTestResult ljung_box_test(const std::vector<double>& residuals, std::size_t lag, std::size_t fitdf = 0);

/// @brief Forecasting function for rolling_origin_errors(): given the history up to an origin,
///        returns forecasts for 1, …, horizon steps ahead.
using Forecaster = std::function<std::vector<double>(const std::vector<double>& history, std::size_t horizon)>;

/// @brief Forecast errors from a rolling (expanding-window) origin evaluation.
///
/// For origins \f$o=\text{initial},\text{initial}+\text{step},\dots<n\f$, the forecaster sees
/// \f$y_1,\dots,y_o\f$ and its h-step forecast is compared with \f$y_{o+h}\f$: the error is
/// \f$y_{o+h}-\hat y_{o+h\mid o}\f$. Targets beyond the end of the series are NaN. Each row thus
/// holds one origin, as in `forecast::tsCV` in R.
/// @param y The series.
/// @param forecaster Forecasting function (must return at least `horizon` values).
/// @param initial Length of the first training window (at least 1, less than the length).
/// @param horizon Largest forecast horizon H.
/// @param step Distance between successive origins.
/// @return One row per origin with H errors.
/// @throws std::invalid_argument For an invalid window, horizon or step, or a forecaster returning
///         too few values.
/// @par Example
/// @code
/// const std::vector<double> y{1, 2, 3, 4, 5, 6};
/// const dm::stats::Forecaster naive = [](const std::vector<double>& h, std::size_t k) {
///     return std::vector<double>(k, h.back());
/// };
/// const auto e = dm::stats::rolling_origin_errors(y, naive, 3, 2);
/// std::println("{} {} {}", e.size(), e[0][1], std::isnan(e[2][1])); // 3 2 true
/// @endcode
/// @par References
/// - L. J. Tashman (2000). "Out-of-sample tests of forecasting accuracy: an analysis and review".
///   *International Journal of Forecasting* 16(4), 437-450. doi:10.1016/S0169-2070(00)00065-0
/// - R. J. Hyndman and G. Athanasopoulos (2021). *Forecasting: Principles and Practice*, 3rd ed.,
///   section 5.10. OTexts. https://otexts.com/fpp3/tscv.html
/// @see diebold_mariano_test()
std::vector<std::vector<double>> rolling_origin_errors(const std::vector<double>& y, const Forecaster& forecaster,
                                                       std::size_t initial, std::size_t horizon,
                                                       std::size_t step = 1);

}  // namespace datamunge::stats
