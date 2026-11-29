#pragma once
/// @file time_series_plots.hpp
/// @brief Figures for time series and forecasting models: forecast fans, correlograms, residual
/// diagnostics, unit-circle root plots, decompositions, seasonal and lag plots, and
/// exponential-smoothing components, changepoints, regime probabilities, cointegration, forecast accuracy, Hawkes processes, cross-correlations, spectra, coherence, periodograms, GARCH volatility, and VAR impulse responses and variance
/// decompositions.

#include <datamunge/algorithms/gaussian_hmm.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/arima.hpp>
#include <datamunge/stats/arima_exact.hpp>
#include <datamunge/stats/changepoint.hpp>
#include <datamunge/stats/cointegration.hpp>
#include <datamunge/stats/diebold_mariano.hpp>
#include <datamunge/stats/exponential_smoothing.hpp>
#include <datamunge/stats/garch.hpp>
#include <datamunge/stats/hawkes.hpp>
#include <datamunge/stats/lomb_scargle.hpp>
#include <datamunge/stats/markov_switching.hpp>
#include <datamunge/stats/spectral_density.hpp>
#include <datamunge/stats/stl.hpp>
#include <datamunge/stats/structural.hpp>
#include <datamunge/stats/var.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws a series with point forecasts and normal prediction fans.
///
/// The history occupies times 1, …, n and the forecasts n + 1, …, n + h. Each level gets a
/// band \f$\hat y_{n+h}\pm z_{(1+\ell)/2}\,\mathrm{se}_h\f$, the widest the palest.
/// @param history Observed series.
/// @param mean Point forecasts.
/// @param standard_error Forecast standard errors (one per point forecast).
/// @param levels Prediction-interval coverages, each in (0, 1).
/// @param show_last Number of trailing observations drawn (0 draws all).
/// @return The plot.
/// @throws std::invalid_argument If the history or forecast is empty, the sizes differ, a
///         standard error is negative, or a level is outside (0, 1).
/// @par Example
/// @code
/// const auto p = dm::stats::plot_forecast({1, 2, 3, 4}, {5, 6}, {0.5, 0.8});
/// std::println("{}", p.title_text()); // Forecast
/// @endcode
/// @par References
/// - R. J. Hyndman and G. Athanasopoulos (2021). *Forecasting: Principles and Practice*, 3rd ed.,
///   section 5.5. OTexts. https://otexts.com/fpp3/
/// @see ARIMA::forecast_with_intervals(), forecast_arima_exact(), forecast_structural()
[[nodiscard]] graphics::RPlot plot_forecast(const std::vector<double>& history, const std::vector<double>& mean,
                                            const std::vector<double>& standard_error,
                                            const std::vector<double>& levels = {0.8, 0.95},
                                            std::size_t show_last = 0);

/// @brief Draws a conditional-sum-of-squares ARIMA fit's forecasts with prediction fans.
/// @param fit The fit.
/// @param history The series it was fitted to.
/// @param horizon Steps ahead.
/// @param levels Prediction-interval coverages.
/// @return The plot.
/// @throws std::invalid_argument If the history length differs from the fit's.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// const dm::stats::ARIMA fit(y, {.p = 1, .d = 1});
/// std::println("{}", dm::stats::plot_forecast(fit, y, 4).title_text()); // ARIMA(1,1,0) forecast
/// @endcode
/// @par References
/// - G. E. P. Box, G. M. Jenkins, G. C. Reinsel and G. M. Ljung (2015). *Time Series Analysis:
///   Forecasting and Control*, 5th ed., chapter 5. Wiley.
/// @see ARIMA::forecast_with_intervals()
[[nodiscard]] graphics::RPlot plot_forecast(const ARIMA& fit, const std::vector<double>& history, std::size_t horizon,
                                            const std::vector<double>& levels = {0.8, 0.95});

/// @brief Draws an exact-likelihood ARIMA fit's forecasts with prediction fans.
/// @param fit The fit (without regressors).
/// @param history The series it was fitted to.
/// @param horizon Steps ahead.
/// @param levels Prediction-interval coverages.
/// @return The plot.
/// @throws std::invalid_argument If the fit has regressors.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// const auto fit = dm::stats::fit_arima_exact(y, {.order = {.p = 1, .d = 1}});
/// std::println("{}", dm::stats::plot_forecast(fit, y, 4).title_text()); // ARIMA(1,1,0) forecast
/// @endcode
/// @par References
/// - J. Durbin and S. J. Koopman (2012). *Time Series Analysis by State Space Methods*, 2nd ed.,
///   section 4.11. Oxford University Press. doi:10.1093/acprof:oso/9780199641178.001.0001
/// @see forecast_arima_exact()
[[nodiscard]] graphics::RPlot plot_forecast(const ExactArimaFit& fit, const std::vector<double>& history,
                                            std::size_t horizon, const std::vector<double>& levels = {0.8, 0.95});

/// @brief Draws a structural time-series model's forecasts with prediction fans.
/// @param fit The fit.
/// @param history The series it was fitted to.
/// @param horizon Steps ahead.
/// @param levels Prediction-interval coverages.
/// @return The plot.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// const auto fit = dm::stats::fit_structural(y);
/// std::println("{}", dm::stats::plot_forecast(fit, y, 4).title_text()); // Local level forecast
/// @endcode
/// @par References
/// - A. C. Harvey (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*,
///   chapter 3. Cambridge University Press. doi:10.1017/CBO9781107049994
/// @see forecast_structural()
[[nodiscard]] graphics::RPlot plot_forecast(const StructuralFit& fit, const std::vector<double>& history,
                                            std::size_t horizon, const std::vector<double>& levels = {0.8, 0.95});

/// @brief Draws an exponential smoothing fit's forecasts with prediction fans.
/// @param fit The fit; an additive model (see ExponentialSmoothing::forecast_standard_errors()).
/// @param history The series it was fitted to.
/// @param horizon Steps ahead.
/// @param levels Prediction-interval coverages.
/// @return The plot.
/// @throws std::invalid_argument For multiplicative seasonality.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// const dm::stats::ExponentialSmoothing fit(y, {.trend = dm::stats::TrendType::Additive});
/// std::println("{}", dm::stats::plot_forecast(fit, y, 4).title_text()); // ETS(A,A,N) forecast
/// @endcode
/// @par References
/// - R. J. Hyndman, A. B. Koehler, J. K. Ord and R. D. Snyder (2008). *Forecasting with
///   Exponential Smoothing: The State Space Approach*, chapter 6. Springer.
///   doi:10.1007/978-3-540-71918-2
/// @see ExponentialSmoothing::forecast_standard_errors()
[[nodiscard]] graphics::RPlot plot_forecast(const ExponentialSmoothing& fit, const std::vector<double>& history,
                                            std::size_t horizon, const std::vector<double>& levels = {0.8, 0.95});

/// @brief Draws a series above its sample ACF and PACF, each with the ±1.96/√n bounds for
/// white noise.
/// @param x The series.
/// @param max_lag Largest lag (0 chooses min(10 log₁₀ n, n − 1)).
/// @param name Series name for the top panel's title.
/// @return A 3 × 1 layout.
/// @throws std::invalid_argument If the series has fewer than three values or is constant.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_time_series({1, 3, 2, 4, 3, 5, 4, 6}).panel_count()); // 3
/// @endcode
/// @par References
/// - G. E. P. Box, G. M. Jenkins, G. C. Reinsel and G. M. Ljung (2015). *Time Series Analysis:
///   Forecasting and Control*, 5th ed., section 6.2. Wiley.
/// @see acf(), pacf()
[[nodiscard]] graphics::RLayout plot_time_series(const std::vector<double>& x, std::size_t max_lag = 0,
                                                 const std::string& name = "Series");

/// @brief Draws residual diagnostics for a fitted time-series model: standardized residuals
/// over time, their ACF, a normal QQ plot, and Ljung–Box p-values by lag.
/// @param residuals Model residuals (NaN entries are dropped).
/// @param fitdf Number of fitted ARMA coefficients, subtracted from the Ljung–Box degrees of
///        freedom; lags up to fitdf are not tested.
/// @param max_lag Largest lag (0 chooses min(10 log₁₀ n, n − 1)).
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument If fewer than three finite residuals remain or max_lag ≤ fitdf.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_residual_diagnostics({0.1, -0.4, 0.3, 0.2, -0.1, -0.3, 0.5, -0.2}).panel_count()); // 4
/// @endcode
/// @par References
/// - G. M. Ljung and G. E. P. Box (1978). "On a measure of lack of fit in time series models".
///   *Biometrika* 65(2), 297-303. doi:10.1093/biomet/65.2.297
/// @see ljung_box_test()
[[nodiscard]] graphics::RLayout plot_residual_diagnostics(const std::vector<double>& residuals, std::size_t fitdf = 0,
                                                          std::size_t max_lag = 0);

/// @brief Draws the inverse roots of an ARMA model's AR and MA polynomials against the unit
/// circle.
///
/// The AR polynomial is \f$1-\sum_i\phi_iz^i\f$ and the MA polynomial \f$1+\sum_j\theta_jz^j\f$. The
/// model is stationary when every inverse AR root lies inside the unit circle and invertible
/// when every inverse MA root does; roots near the circle signal near non-stationarity or
/// near non-invertibility, and nearly equal AR and MA roots signal redundant factors.
/// @param ar AR coefficients \f$\phi_1,\dots,\phi_p\f$ (seasonal factors already multiplied in).
/// @param ma MA coefficients \f$\theta_1,\dots,\theta_q\f$.
/// @return A 1 × 2 layout (AR, MA); a polynomial of degree 0 gets an empty panel.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_unit_roots({0.5, 0.3}, {0.4}).panel_count()); // 2
/// @endcode
/// @par References
/// - R. J. Hyndman and G. Athanasopoulos (2021). *Forecasting: Principles and Practice*, 3rd ed.,
///   section 9.8. OTexts. https://otexts.com/fpp3/
/// @see ARIMA::expanded_ar_coefficients(), ARIMA::expanded_ma_coefficients()
[[nodiscard]] graphics::RLayout plot_unit_roots(const std::vector<double>& ar, const std::vector<double>& ma);

/// @brief Draws a series and its additive components in stacked panels, each with a scale bar
/// of the same height in data units, so the components' sizes compare at a glance.
/// @param y The series.
/// @param components Component series, each the length of y.
/// @param names One name per component.
/// @return A (1 + components) × 1 layout.
/// @throws std::invalid_argument If a length or the number of names does not match.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_decomposition({1, 2, 3, 4}, {{1, 2, 3, 4}, {0, 0, 0, 0}}, {"trend", "remainder"});
/// std::println("{}", p.panel_count()); // 3
/// @endcode
/// @par References
/// - R. B. Cleveland, W. S. Cleveland, J. E. McRae and I. Terpenning (1990). "STL: a
///   seasonal-trend decomposition procedure based on loess". *Journal of Official Statistics*
///   6(1), 3-73.
/// @see stl_decomposition(), fit_structural()
[[nodiscard]] graphics::RLayout plot_decomposition(const std::vector<double>& y,
                                                   const std::vector<std::vector<double>>& components,
                                                   const std::vector<std::string>& names);

/// @brief Draws an STL decomposition: data, trend, seasonal and remainder with scale bars.
/// @param y The decomposed series.
/// @param stl Its decomposition.
/// @return A 4 × 1 layout.
/// @throws std::invalid_argument If the lengths differ.
/// @par Example
/// @code
/// std::vector<double> y;
/// for (int t = 0; t < 24; ++t) y.push_back(t + 3 * (t % 4));
/// const auto d = dm::stats::stl_decomposition(y, {.period = 4, .seasonal_window = 7});
/// std::println("{}", dm::stats::plot_decomposition(y, d).panel_count()); // 4
/// @endcode
/// @par References
/// - R. B. Cleveland, W. S. Cleveland, J. E. McRae and I. Terpenning (1990). "STL: a
///   seasonal-trend decomposition procedure based on loess". *Journal of Official Statistics*
///   6(1), 3-73.
/// @see stl_decomposition()
[[nodiscard]] graphics::RLayout plot_decomposition(const std::vector<double>& y, const StlDecomposition& stl);

/// @brief Draws a structural model's smoothed components: data, level, slope (if any), seasonal
/// (if any) and irregular, with scale bars.
/// @param y The series it was fitted to.
/// @param fit The fit.
/// @return One panel per component plus the data.
/// @throws std::invalid_argument If the lengths differ.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// std::println("{}", dm::stats::plot_decomposition(y, dm::stats::fit_structural(y)).panel_count()); // 3
/// @endcode
/// @par References
/// - A. C. Harvey (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*,
///   chapter 4. Cambridge University Press. doi:10.1017/CBO9781107049994
/// @see fit_structural()
[[nodiscard]] graphics::RLayout plot_decomposition(const std::vector<double>& y, const StructuralFit& fit);

/// @brief Draws seasonal plots: each cycle as a line across the seasons, and seasonal
/// subseries (each season's values across cycles, with their mean).
/// @param x The series; the first value is season 1 of cycle 1.
/// @param period Observations per cycle (at least 2).
/// @param seasons Optional season names.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the period is below 2, the series has fewer than two
///         cycles, or the number of names differs from the period.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_seasonal({1, 5, 3, 2, 6, 4, 3, 7, 5}, 3).panel_count()); // 2
/// @endcode
/// @par References
/// - W. S. Cleveland and I. J. Terpenning (1982). "Graphical methods for seasonal adjustment".
///   *Journal of the American Statistical Association* 77(377), 52-62.
///   doi:10.1080/01621459.1982.10477766
/// @see stl_decomposition()
[[nodiscard]] graphics::RLayout plot_seasonal(const std::vector<double>& x, std::size_t period,
                                              const std::vector<std::string>& seasons = {});

/// @brief Draws lag plots: the series against each of its first lags, with the lag
/// autocorrelation in each panel's title.
/// @param x The series.
/// @param lags Number of lags (panels).
/// @return The layout.
/// @throws std::invalid_argument If lags is 0 or not below the series length minus 1.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_lags({1, 3, 2, 4, 3, 5, 4, 6}, 4).panel_count()); // 4
/// @endcode
/// @par References
/// - W. S. Cleveland (1993). *Visualizing Data*, section 3.6. Hobart Press.
/// @see acf()
[[nodiscard]] graphics::RLayout plot_lags(const std::vector<double>& x, std::size_t lags = 9);

/// @brief Draws an exponential smoothing fit's states over time: the data with one-step
/// fitted values, then the level, the trend and the seasonal term (as present).
/// @param fit The fit.
/// @param history The series it was fitted to.
/// @return One panel per state plus the data.
/// @throws std::invalid_argument If the history length differs from the fit's.
/// @par Example
/// @code
/// const std::vector<double> y{1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8};
/// const dm::stats::ExponentialSmoothing fit(y, {.trend = dm::stats::TrendType::Additive});
/// std::println("{}", dm::stats::plot_ets_components(fit, y).panel_count()); // 3
/// @endcode
/// @par References
/// - R. J. Hyndman, A. B. Koehler, J. K. Ord and R. D. Snyder (2008). *Forecasting with
///   Exponential Smoothing: The State Space Approach*, chapter 2. Springer.
///   doi:10.1007/978-3-540-71918-2
/// @see ExponentialSmoothing::components()
[[nodiscard]] graphics::RLayout plot_ets_components(const ExponentialSmoothing& fit,
                                                    const std::vector<double>& history);

/// @brief Draws a GARCH fit's volatility and standardized-residual checks.
///
/// Top row: the returns with the band \f$\hat\mu\pm2\hat\sigma_t\f$; the conditional
/// standard deviation \f$\hat\sigma_t\f$ with the unconditional level
/// \f$\sqrt{\omega/(1-\sum\alpha_i-\sum\beta_j)}\f$ and, if requested, its forecast; and the
/// news-impact curve, the next variance \f$\omega+\alpha_1\varepsilon^2+\cdots\f$ as a function
/// of today's shock \f$\varepsilon\f$ with every other lag held at the unconditional variance.
/// Bottom row: the ACF of the standardized residuals \f$z_t=\varepsilon_t/\hat\sigma_t\f$, the ACF
/// of \f$z_t^2\f$ with Engle's ARCH-LM test, and a normal QQ plot of \f$z_t\f$. A good fit leaves
/// no autocorrelation in either; heavy QQ tails point to a non-normal shock distribution.
/// @param fit The fit.
/// @param y The series it was fitted to.
/// @param horizon Variance forecast steps added to the standard-deviation panel (0 for none).
/// @param max_lag Largest ACF lag (0 chooses \f$10\log_{10}n\f$).
/// @return A 2 × 3 layout.
/// @throws std::invalid_argument If y's length differs from the fit's, or the fit has no
///         conditional variances.
/// @par Example
/// @code
/// std::vector<double> y;
/// for (int t = 0; t < 400; ++t) y.push_back(std::sin(0.7 * t) * (1 + (t / 50) % 2));
/// const auto fit = dm::stats::fit_garch(y);
/// std::println("{}", dm::stats::plot_volatility(fit, y, 20).panel_count()); // 6
/// @endcode
/// @par References
/// - R. F. Engle and V. K. Ng (1993). "Measuring and testing the impact of news on volatility".
///   *Journal of Finance* 48(5), 1749-1778. doi:10.1111/j.1540-6261.1993.tb05127.x
/// - T. Bollerslev (1986). "Generalized autoregressive conditional heteroskedasticity".
///   *Journal of Econometrics* 31(3), 307-327. doi:10.1016/0304-4076(86)90063-1
/// @see fit_garch(), forecast_garch_variance(), arch_lm_test()
[[nodiscard]] graphics::RLayout plot_volatility(const GarchFit& fit, const std::vector<double>& y,
                                                std::size_t horizon = 0, std::size_t max_lag = 0);

/// @brief Draws a VAR's impulse responses as a grid, one row per responding variable and one
/// column per shock, with the pointwise bands when present.
/// @param irf The result of var_impulse_response().
/// @param names One name per variable, in the model's order.
/// @return A K × K layout.
/// @throws std::invalid_argument If there are no responses or the number of names differs from K.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> y(200, 2);
/// std::mt19937 g(2);
/// for (std::size_t t = 1; t < 200; ++t) {
///     y(t, 0) = .5 * y(t - 1, 0) + g() / 4294967296.0;
///     y(t, 1) = .4 * y(t - 1, 0) + g() / 4294967296.0;
/// }
/// const auto r = dm::stats::var_impulse_response(dm::stats::fit_var(y), 8, {.draws = 100});
/// std::println("{}", dm::stats::plot_impulse_responses(r, {"x", "z"}).panel_count()); // 4
/// @endcode
/// @par References
/// - H. Lütkepohl (2005). *New Introduction to Multiple Time Series Analysis*, section 3.7.
///   Springer. doi:10.1007/978-3-540-27752-1
/// @see var_impulse_response()
[[nodiscard]] graphics::RLayout plot_impulse_responses(const VarImpulseResponse& irf,
                                                       const std::vector<std::string>& names);

/// @brief Draws a forecast-error variance decomposition: for each variable, the shares of its
/// forecast-error variance due to each orthogonal shock, stacked by horizon.
/// @param shares The result of var_variance_decomposition().
/// @param names One name per variable, in the model's order.
/// @return A 1 × K layout.
/// @throws std::invalid_argument If there are no horizons or the number of names differs from K.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> y(200, 2);
/// std::mt19937 g(2);
/// for (std::size_t t = 1; t < 200; ++t) {
///     y(t, 0) = .5 * y(t - 1, 0) + g() / 4294967296.0;
///     y(t, 1) = .4 * y(t - 1, 0) + g() / 4294967296.0;
/// }
/// const auto w = dm::stats::var_variance_decomposition(dm::stats::fit_var(y), 10);
/// std::println("{}", dm::stats::plot_variance_decomposition(w, {"x", "z"}).panel_count()); // 2
/// @endcode
/// @par References
/// - H. Lütkepohl (2005). *New Introduction to Multiple Time Series Analysis*, section 2.3.3.
///   Springer. doi:10.1007/978-3-540-27752-1
/// @see var_variance_decomposition()
[[nodiscard]] graphics::RLayout plot_variance_decomposition(const std::vector<linalg::DenseMatrix<double>>& shares,
                                                            const std::vector<std::string>& names);

/// @brief Draws the cross-correlation function of two series with ±1.96/√n bounds, raw and,
/// optionally, after prewhitening.
///
/// Lag k shows \f$\operatorname{cor}(x_{t+k},y_t)\f$, so a spike at a negative lag means x moves
/// first. The bounds are valid only when at least one series is white noise; otherwise two
/// unrelated autocorrelated series produce wide spurious ripples. Prewhitening (Box and Jenkins)
/// fits an AR(p) to x by Yule-Walker and applies the same filter
/// \f$1-\phi_1B-\cdots-\phi_pB^p\f$ to both series; the right panel then shows the CCF of the
/// filtered series, which is proportional to the impulse response from x to y.
/// @param x First series.
/// @param y Second series, of the same length.
/// @param max_lag Largest absolute lag (0 chooses \f$10\log_{10}n\f$).
/// @param names Names of the two series.
/// @param prewhiten_order AR order p of the prewhitening filter (0: raw panel only).
/// @return A 1 × 1 layout, or 1 × 2 when prewhitening.
/// @throws std::invalid_argument As ccf() and yule_walker().
/// @par Example
/// @code
/// std::vector<double> x{0, 1}, y{0, 0};
/// for (int t = 2; t < 60; ++t) x.push_back(std::sin(0.9 * t) + 0.5 * x[t - 1]), y.push_back(x[t - 2]);
/// std::println("{}", dm::stats::plot_cross_correlation(x, y, 6, {"x", "y"}, 1).panel_count()); // 2
/// @endcode
/// @par References
/// - G. E. P. Box, G. M. Jenkins, G. C. Reinsel and G. M. Ljung (2015). *Time Series Analysis:
///   Forecasting and Control*, 5th ed., sections 12.1-12.2. Wiley.
/// @see ccf(), yule_walker()
[[nodiscard]] graphics::RLayout plot_cross_correlation(const std::vector<double>& x, const std::vector<double>& y,
                                                       std::size_t max_lag = 0,
                                                       const std::array<std::string, 2>& names = {"x", "y"},
                                                       std::size_t prewhiten_order = 0);

/// @brief Draws one or more spectral density estimates against frequency, optionally in decibels
/// and with the chi-square confidence band of one of them.
///
/// The zero frequency is omitted (it reflects the mean, removed by detrending). In decibels,
/// \f$10\log_{10}\hat S\f$, a confidence band has the same width at every frequency, which is
/// why spectra are usually drawn on a log scale.
/// @param estimates Estimates from welch_spectrum() or multitaper_spectrum().
/// @param labels One label per estimate.
/// @param decibels Whether to plot \f$10\log_{10}\hat S\f$.
/// @param band Index of the estimate whose band is shaded (none by default).
/// @return The plot.
/// @throws std::invalid_argument If there are no estimates, the label count differs, an estimate is
///         empty, the band index is out of range, or (in decibels) a density is not positive.
/// @par Example
/// @code
/// std::vector<double> x{0};
/// std::mt19937 g(1);
/// for (int t = 1; t < 512; ++t) x.push_back(0.8 * x.back() + g() / 4294967296.0 - 0.5);
/// const auto w = dm::stats::welch_spectrum(x, {.segment_length = 64});
/// std::println("{}", dm::stats::plot_spectrum({w}, {"Welch"}, true, 0).title_text()); // Spectral density
/// @endcode
/// @par References
/// - D. B. Percival and A. T. Walden (1993). *Spectral Analysis for Physical Applications*,
///   chapter 6. Cambridge University Press. doi:10.1017/CBO9780511622762
/// @see welch_spectrum(), multitaper_spectrum()
[[nodiscard]] graphics::RPlot plot_spectrum(const std::vector<SpectralEstimate>& estimates,
                                            const std::vector<std::string>& labels, bool decibels = true,
                                            std::optional<std::size_t> band = std::nullopt);

/// @brief Draws a Lomb-Scargle periodogram with false-alarm levels, and the data folded at the
/// best period with the fitted sinusoid.
///
/// Each horizontal line is the power a peak from pure noise would exceed anywhere in the searched
/// band with the stated probability (lomb_scargle_false_alarm_level(), with the options' method).
/// The right panel plots each observation against its phase \f$((t-t_0)f^*)\bmod1\f$ at the best
/// frequency \f$f^*\f$, with error bars when uncertainties are given.
/// @param t Observation times.
/// @param y Observations.
/// @param dy Uncertainties (empty for unweighted).
/// @param options Periodogram options.
/// @param false_alarm Probabilities of the false-alarm levels drawn, each in (0, 1).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As lomb_scargle(), or for a probability outside (0, 1).
/// @par Example
/// @code
/// std::vector<double> t, y;
/// for (int i = 0; i < 60; ++i) t.push_back(i * 1.37), y.push_back(std::sin(t.back() / 3) + 0.1 * std::cos(7.0 * i));
/// std::println("{}", dm::stats::plot_lomb_scargle(t, y).panel_count()); // 2
/// @endcode
/// @par References
/// - J. T. VanderPlas (2018). "Understanding the Lomb-Scargle periodogram". *The Astrophysical
///   Journal Supplement Series* 236(1), 16. doi:10.3847/1538-4365/aab766
/// @see lomb_scargle(), lomb_scargle_false_alarm_level(), lomb_scargle_model()
[[nodiscard]] graphics::RLayout plot_lomb_scargle(const std::vector<double>& t, const std::vector<double>& y,
                                                  const std::vector<double>& dy = {},
                                                  const LombScargleOptions& options = {},
                                                  const std::vector<double>& false_alarm = {0.1, 0.01});

/// @brief Draws the squared coherence of two series with its zero-coherence threshold, and the
/// cross-spectral phase at the frequencies where the coherence exceeds it.
///
/// Phase is meaningful only where the series are coherent; there, a straight line through the
/// origin with slope \f$-2\pi d\f$ indicates that the second series lags the first by d time
/// units.
/// @param coherence The result of welch_coherence().
/// @param names Names of the two series.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the estimate is empty or its vectors differ in length.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// std::mt19937 g(5);
/// for (int t = 0; t < 1024; ++t) x.push_back(g() / 4294967296.0 - 0.5);
/// for (int t = 0; t < 1024; ++t) y.push_back((t > 0 ? x[t - 1] : 0) + 0.3 * (g() / 4294967296.0 - 0.5));
/// const auto c = dm::stats::welch_coherence(x, y, {.segment_length = 128});
/// std::println("{}", dm::stats::plot_coherence(c).panel_count()); // 2
/// @endcode
/// @par References
/// - D. B. Percival and A. T. Walden (1993). *Spectral Analysis for Physical Applications*,
///   section 5.11. Cambridge University Press. doi:10.1017/CBO9780511622762
/// @see welch_coherence()
[[nodiscard]] graphics::RLayout plot_coherence(const Coherence& coherence,
                                               const std::array<std::string, 2>& names = {"x", "y"});

/// @brief Draws a series with its detected changepoints and segment means and, given a CROPS
/// penalty path, the number of changes against the penalty and the cost "elbow".
///
/// The top panel shows the series, a red step function through the segment means, and dashed
/// vertical lines at the changepoints; with `show_spread`, each segment is shaded over mean ± 2 sd
/// (useful for the variance costs). The path panels show the optimal number of changes as a
/// step function of the penalty (log scale) with the fit's penalty marked, and the unpenalized
/// cost \f$Q_m\f$ against m: a clear bend marks the number of real changes, after which extra
/// changepoints only fit noise.
/// @param x The series.
/// @param fit The fit from pelt_changepoints() on x.
/// @param path Optional result of changepoint_penalty_path() on x (empty: series panel only).
/// @param show_spread Whether to shade each segment's mean ± 2 sd.
/// @return A 1 × 1 layout, or 3 × 1 with a path.
/// @throws std::invalid_argument If the fit does not match the series, or a path penalty is not
///         positive.
/// @par Example
/// @code
/// std::vector<double> x;
/// for (int i = 0; i < 300; ++i) x.push_back((i >= 100) + (i >= 200) * 2.0 + 0.3 * std::sin(1.7 * i));
/// const auto fit = dm::stats::pelt_changepoints(x);
/// const auto path = dm::stats::changepoint_penalty_path(x, {}, 1, 1000);
/// std::println("{}", dm::stats::plot_changepoints(x, fit, path).panel_count()); // 3
/// @endcode
/// @par References
/// - R. Killick, P. Fearnhead and I. A. Eckley (2012). "Optimal detection of changepoints with a
///   linear computational cost". *Journal of the American Statistical Association* 107(500),
///   1590-1598. doi:10.1080/01621459.2012.737745
/// - K. Haynes, I. A. Eckley and P. Fearnhead (2017). "Computationally efficient changepoint
///   detection for a range of penalties". *Journal of Computational and Graphical Statistics*
///   26(1), 134-143. doi:10.1080/10618600.2015.1116445
/// @see pelt_changepoints(), changepoint_penalty_path()
[[nodiscard]] graphics::RLayout plot_changepoints(const std::vector<double>& x, const ChangepointResult& fit,
                                                  const std::vector<ChangepointPathStep>& path = {},
                                                  bool show_spread = false);

/// @brief Draws a series shaded by its most probable regime, above the stacked regime
/// probabilities.
///
/// Model-agnostic: the probabilities can be filtered \f$P(s_t\mid y_{1:t})\f$ or smoothed
/// \f$P(s_t\mid y_{1:n})\f$ from any regime model. In the top panel each time point's background
/// takes the colour of its most probable regime; the bottom panel stacks the probabilities so
/// each time's column sums to one.
/// @param y The series (time 1, …, n).
/// @param probabilities n rows of K regime probabilities.
/// @param regimes One name per regime.
/// @param title Title of the probability panel.
/// @param true_regimes Optional known regime of each time (for simulations), drawn as a coloured
///        strip above the probabilities; empty for none.
/// @return A 2 × 1 layout.
/// @throws std::invalid_argument If the sizes do not match, there are fewer than two regimes, a
///         row does not sum to one (within 1e-6), or a true regime is out of range.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> p{{0.9, 0.1}, {0.6, 0.4}, {0.2, 0.8}};
/// std::println("{}", dm::stats::plot_regimes({1, 2, 5}, p, {"low", "high"}).panel_count()); // 2
/// @endcode
/// @par References
/// - J. D. Hamilton (1989). "A new approach to the economic analysis of nonstationary time series
///   and the business cycle". *Econometrica* 57(2), 357-384. doi:10.2307/1912559
/// @see fit_markov_switching(), algorithms::gaussian_hmm_posteriors()
[[nodiscard]] graphics::RLayout plot_regimes(const std::vector<double>& y,
                                             const std::vector<std::vector<double>>& probabilities,
                                             const std::vector<std::string>& regimes,
                                             const std::string& title = "Regime probabilities",
                                             const std::vector<std::size_t>& true_regimes = {});

/// @brief Draws a Markov-switching fit's smoothed (or filtered) regime probabilities under the
/// series.
/// @param fit The fit.
/// @param y The series it was fitted to.
/// @param regimes One name per regime.
/// @param smoothed Smoothed (Kim) probabilities if true, filtered otherwise.
/// @return A 2 × 1 layout.
/// @throws std::invalid_argument As the general overload.
/// @par Example
/// @code
/// dm::stats::MarkovSwitchingFit fit;
/// fit.smoothed_probabilities = dm::linalg::DenseMatrix<double>(3, 2, {0.9, 0.1, 0.5, 0.5, 0.2, 0.8});
/// std::println("{}", dm::stats::plot_regimes(fit, {1, 2, 5}, {"a", "b"}).panel_count()); // 2
/// @endcode
/// @par References
/// - C.-J. Kim (1994). "Dynamic linear models with Markov-switching". *Journal of Econometrics*
///   60(1-2), 1-22. doi:10.1016/0304-4076(94)90036-1
/// @see fit_markov_switching()
[[nodiscard]] graphics::RLayout plot_regimes(const MarkovSwitchingFit& fit, const std::vector<double>& y,
                                             const std::vector<std::string>& regimes, bool smoothed = true);

/// @brief Draws a Gaussian hidden Markov model's posterior state probabilities under the series.
/// @param model The model.
/// @param x The observations.
/// @param states One name per state.
/// @return A 2 × 1 layout.
/// @throws std::invalid_argument As the general overload, or if the observations are impossible
///         under the model.
/// @par Example
/// @code
/// dm::algorithms::GaussianHmm m{{0.5, 0.5}, {{0.9, 0.1}, {0.1, 0.9}}, {0, 5}, {1, 1}};
/// std::println("{}", dm::stats::plot_regimes(m, {0.1, 4.8, 5.2}, {"a", "b"}).panel_count()); // 2
/// @endcode
/// @par References
/// - L. R. Rabiner (1989). "A tutorial on hidden Markov models and selected applications in
///   speech recognition". *Proceedings of the IEEE* 77(2), 257-286. doi:10.1109/5.18626
/// @see algorithms::baum_welch_gaussian(), algorithms::gaussian_hmm_posteriors()
[[nodiscard]] graphics::RLayout plot_regimes(const algorithms::GaussianHmm& model, const std::vector<double>& x,
                                             const std::vector<std::string>& states);

/// @brief Draws a cointegrated system: the levels, each estimated equilibrium error with an ADF
/// test, and the error-correction adjustment coefficients.
///
/// The equilibrium error of relation j is \f$z_{jt}=\beta_j^\top y_t\f$ plus any restricted
/// constant and trend (the trend counts from 1 at the first observation). It should look
/// stationary even though every level wanders; its subtitle gives the augmented Dickey-Fuller
/// statistic (constant, AIC lags). Because \f$\beta\f$ is estimated to make \f$z\f$ as stationary as
/// possible, the ordinary Dickey-Fuller critical values are too lenient for it (Engle-Granger
/// critical values apply), so the statistic is descriptive here; the Johansen test is the formal
/// test of rank. The bottom panel shows the adjustment coefficients \f$\alpha_{ij}\f$ with 95%
/// intervals: \f$\Delta y_{it}\f$ moves by \f$\alpha_{ij}z_{j,t-1}\f$. Raising \f$y_i\f$ changes
/// \f$z_j\f$ by \f$\beta_{ij}\f$, so variable i is pulled back toward equilibrium when
/// \f$\alpha_{ij}\beta_{ij}<0\f$; a value near zero marks a variable that does not adjust (weakly
/// exogenous for that relation).
/// @param y n × K levels the model was fitted to.
/// @param model Fitted VECM.
/// @param names One name per variable.
/// @return A 3 × 1 layout.
/// @throws std::invalid_argument If the sizes do not match the model.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> y(200, 2);
/// std::mt19937 g(4);
/// double w = 0, e = 0;
/// for (std::size_t t = 0; t < 200; ++t) {
///     w += g() / 4294967296.0 - 0.5;
///     e = 0.5 * e + g() / 4294967296.0 - 0.5;
///     y(t, 0) = w;
///     y(t, 1) = w + e;
/// }
/// const auto m = dm::stats::fit_vecm(y, {.rank = 1});
/// std::println("{}", dm::stats::plot_cointegration(y, m, {"a", "b"}).panel_count()); // 3
/// @endcode
/// @par References
/// - R. F. Engle and C. W. J. Granger (1987). "Co-integration and error correction:
///   representation, estimation, and testing". *Econometrica* 55(2), 251-276. doi:10.2307/1913236
/// - S. Johansen (1991). "Estimation and hypothesis testing of cointegration vectors in Gaussian
///   vector autoregressive models". *Econometrica* 59(6), 1551-1580. doi:10.2307/2938278
/// @see fit_vecm(), johansen_test(), augmented_dickey_fuller()
[[nodiscard]] graphics::RLayout plot_cointegration(const linalg::DenseMatrix<double>& y, const VecmModel& model,
                                                   const std::vector<std::string>& names);

/// @brief Compares methods by their rolling-origin forecast errors: accuracy by horizon, and the
/// errors at one horizon over the origins.
///
/// The left panel shows \f$(\overline{|e|^p})^{1/p}\f$ at each horizon (RMSE for p = 2, MAE for
/// p = 1) over the finite errors, one line per method. The right panel shows each method's
/// errors at the chosen horizon by origin, which reveals whether an advantage is steady or
/// driven by a few periods.
/// @param errors One matrix per method from rolling_origin_errors(), all of the same shape.
/// @param methods One name per method.
/// @param power Loss exponent p (positive).
/// @param horizon Horizon (1-based) drawn in the right panel.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the shapes differ, a name is missing, p is not positive, the
///         horizon is out of range, or a horizon has no finite errors.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> a{{1, 2}, {-1, 2}, {0.5, NAN}}, b{{2, 3}, {1, -3}, {1, NAN}};
/// std::println("{}", dm::stats::plot_forecast_accuracy({a, b}, {"A", "B"}).panel_count()); // 2
/// @endcode
/// @par References
/// - R. J. Hyndman and A. B. Koehler (2006). "Another look at measures of forecast accuracy".
///   *International Journal of Forecasting* 22(4), 679-688. doi:10.1016/j.ijforecast.2006.03.001
/// @see rolling_origin_errors(), plot_loss_differential()
[[nodiscard]] graphics::RLayout plot_forecast_accuracy(const std::vector<std::vector<std::vector<double>>>& errors,
                                                       const std::vector<std::string>& methods, double power = 2,
                                                       std::size_t horizon = 1);

/// @brief Draws the Diebold-Mariano loss differential of two forecasts over time, with its mean
/// and the test's confidence band, and its autocorrelations.
///
/// With losses \f$|e_{it}|^p\f$, the differential is \f$d_t=|e_{1t}|^p-|e_{2t}|^p\f$; equal
/// accuracy means \f$E[d_t]=0\f$. The left panel shows \f$d_t\f$, its mean \f$\bar d\f$ and the
/// band \f$\bar d\pm t_{0.975,n-1}\sqrt{\hat V}/k\f$ with the test's long-run variance
/// \f$\hat V\f$ and small-sample factor k, which excludes zero exactly when the two-sided 5% test
/// rejects. The right panel shows the ACF of \f$d_t\f$: optimal h-step
/// forecasts have MA(h − 1) errors, so autocorrelation up to lag h − 1 (shaded) is expected, and
/// beyond it suggests the variance estimate is too small.
/// @param e1 Errors of the first forecast.
/// @param e2 Errors of the second forecast, aligned with e1.
/// @param options Test options (horizon, loss power, alternative, variance).
/// @param names Names of the two forecasts.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As diebold_mariano_test().
/// @par Example
/// @code
/// std::vector<double> a, b;
/// for (int t = 0; t < 60; ++t) a.push_back(std::sin(1.3 * t)), b.push_back(1.5 * std::cos(0.7 * t));
/// std::println("{}", dm::stats::plot_loss_differential(a, b).panel_count()); // 2
/// @endcode
/// @par References
/// - F. X. Diebold and R. S. Mariano (1995). "Comparing predictive accuracy". *Journal of
///   Business & Economic Statistics* 13(3), 253-263. doi:10.1080/07350015.1995.10524599
/// - F. X. Diebold (2015). "Comparing predictive accuracy, twenty years later". *Journal of
///   Business & Economic Statistics* 33(1), 1-9. doi:10.1080/07350015.2014.983236
/// @see diebold_mariano_test()
[[nodiscard]] graphics::RLayout plot_loss_differential(const std::vector<double>& e1, const std::vector<double>& e2,
                                                       const DieboldMarianoOptions& options = {},
                                                       const std::array<std::string, 2>& names = {"forecast 1", "forecast 2"});

/// @brief Draws a Hawkes process's conditional intensity with its events, and a QQ plot of the
/// time-rescaling residuals against the unit exponential.
///
/// The intensity is \f$\lambda(t)=\mu+\alpha\sum_{t_k<t}e^{-\beta(t-t_k)}\f$: it jumps by
/// \f$\alpha\f$ at each event and decays back toward \f$\mu\f$, so bursts of events show as
/// clusters of spikes. Under the model the residuals \f$\Lambda(t_k)-\Lambda(t_{k-1})\f$ are
/// independent unit exponentials (Ogata), so their QQ plot should follow the line; the dashed
/// lines are the Kolmogorov-Smirnov 95% band \f$F^{-1}(p_i\pm1.358/\sqrt n)\f$, and the subtitle
/// gives the KS p-value.
/// @param times Strictly increasing event times.
/// @param params Model parameters (usually hawkes_fit()'s).
/// @param from Start of the window drawn in the intensity panel.
/// @param to End of that window (NaN: the last event).
/// @return A 2 × 1 layout.
/// @throws std::invalid_argument If there are fewer than two events, the times are not increasing,
///         or the window is empty.
/// @par Example
/// @code
/// const auto t = dm::stats::hawkes_simulate({.mu = 0.5, .alpha = 0.6, .beta = 1.2}, 200, 3);
/// const auto fit = dm::stats::hawkes_fit(t, {.end_time = 200});
/// std::println("{}", dm::stats::plot_hawkes(t, fit.parameters).panel_count()); // 2
/// @endcode
/// @par References
/// - Y. Ogata (1988). "Statistical models for earthquake occurrences and residual analysis for point
///   processes". *Journal of the American Statistical Association* 83(401), 9-27.
///   doi:10.1080/01621459.1988.10478560
/// - A. G. Hawkes (1971). "Spectra of some self-exciting and mutually exciting point processes".
///   *Biometrika* 58(1), 83-90. doi:10.1093/biomet/58.1.83
/// @see hawkes_fit(), hawkes_residuals()
[[nodiscard]] graphics::RLayout plot_hawkes(const std::vector<double>& times, const HawkesParameters& params,
                                            double from = 0,
                                            double to = std::numeric_limits<double>::quiet_NaN());

} // namespace datamunge::stats
