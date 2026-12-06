#pragma once
/// @file predictive_plots.hpp
/// @brief Figures for checking and comparing Bayesian models: posterior predictive checks and
/// intervals, LOO-PIT calibration, Pareto-k diagnostics, model comparison by expected log
/// predictive density, and simulation-based calibration.

#include <datamunge/bayes/psis_loo.hpp>
#include <datamunge/bayes/sbc.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::bayes {

/// @brief Replicated datasets from the posterior predictive distribution: one row per draw, one
/// column per observation.
using Replicates = std::vector<std::vector<double>>;

/// @brief Test statistic of a dataset for plot_ppc_statistic().
using PredictiveStatistic = std::function<double(const std::vector<double>&)>;

/// @brief Posterior predictive check of the whole distribution: the observed data against
/// replicated datasets.
///
/// For continuous data, kernel densities of up to `max_draws` replicated datasets (light blue)
/// are drawn under the observed density (dark). For discrete data, bars give the observed
/// frequency of each value and points with lines the median and 90% interval of the replicated
/// frequencies. Systematic differences, such as too few zeros or tails that are too light, show
/// what the model misses.
/// @param y Observed data.
/// @param yrep Replicated datasets, each the length of y.
/// @param max_draws Largest number of replicated densities drawn (continuous data).
/// @param discrete Treat the values as counts (rounded to integers).
/// @return The plot.
/// @throws std::invalid_argument If y has fewer than 2 values, there are no replicates, or a
///         replicate differs in length. Discrete mode also requires the values to round to
///         representable integers.
/// @par Example
/// @code
/// const std::vector<double> y{0, 1, 1, 2, 3};
/// const dm::bayes::Replicates r{{0, 1, 2, 2, 1}, {1, 1, 0, 3, 2}};
/// std::println("{}", dm::bayes::plot_ppc_density(y, r, 10, true).title_text()); // Posterior predictive check
/// @endcode
/// @par References
/// - J. Gabry, D. Simpson, A. Vehtari, M. Betancourt and A. Gelman (2019). "Visualization in
///   Bayesian workflow". *Journal of the Royal Statistical Society A* 182(2), 389-402.
///   doi:10.1111/rssa.12378
/// - A. Gelman, X.-L. Meng and H. Stern (1996). "Posterior predictive assessment of model fitness
///   via realized discrepancies". *Statistica Sinica* 6(4), 733-760.
/// @see plot_ppc_statistic(), plot_predictive_intervals()
[[nodiscard]] graphics::RPlot plot_ppc_density(const std::vector<double>& y, const Replicates& yrep,
                                               std::size_t max_draws = 50, bool discrete = false);

/// @brief Posterior predictive check of one test statistic: the histogram of T(y_rep) with the
/// observed T(y), and the posterior predictive p-value \f$\Pr(T(y_\text{rep})\ge T(y)\mid y)\f$.
///
/// A p-value near 0 or 1 means the model rarely reproduces that feature of the data. Choose
/// statistics the model does not fit directly (the maximum, the number of zeros) rather than
/// ones it does (the mean of a model with a free mean).
/// @param y Observed data.
/// @param yrep Replicated datasets.
/// @param statistic Test statistic.
/// @param name Name of the statistic.
/// @return The plot.
/// @throws std::invalid_argument If the observations or replicate sizes are invalid, the statistic
///         is empty, or its computed values or range are nonfinite.
/// @par Example
/// @code
/// const auto mx = [](const std::vector<double>& v) { return *std::ranges::max_element(v); };
/// const auto p = dm::bayes::plot_ppc_statistic({0, 1, 5}, {{0, 1, 2}, {1, 6, 0}}, mx, "max");
/// std::println("{}", p.subtitle_text()); // observed 5; Pr(T(y_rep) ≥ T(y)) = 0.500 over 2 replicates
/// @endcode
/// @par References
/// - A. Gelman, X.-L. Meng and H. Stern (1996). "Posterior predictive assessment of model fitness
///   via realized discrepancies". *Statistica Sinica* 6(4), 733-760.
/// @see plot_ppc_density()
[[nodiscard]] graphics::RPlot plot_ppc_statistic(const std::vector<double>& y, const Replicates& yrep,
                                                 const PredictiveStatistic& statistic, const std::string& name);

/// @brief Posterior predictive 50% and 90% intervals for each observation, with the observed
/// values, by index or against a predictor.
///
/// Observations outside their 90% interval are drawn in red; for a calibrated model about 10% of
/// them are. The intervals are equal-tailed quantiles of the replicated values.
/// @param y Observed data.
/// @param yrep Replicated datasets.
/// @param x Predictor values (empty: observation index 1, ..., n).
/// @param x_label Axis label for x.
/// @return The plot.
/// @throws std::invalid_argument As plot_ppc_density(), or if x has the wrong length.
/// @par Example
/// @code
/// const auto p = dm::bayes::plot_predictive_intervals({1, 2, 9}, {{1, 2, 3}, {2, 1, 2}, {0, 3, 4}});
/// std::println("{}", p.subtitle_text()); // 1 of 3 observations outside their 90% interval (red)
/// @endcode
/// @par References
/// - J. Gabry, D. Simpson, A. Vehtari, M. Betancourt and A. Gelman (2019). "Visualization in
///   Bayesian workflow". *Journal of the Royal Statistical Society A* 182(2), 389-402.
///   doi:10.1111/rssa.12378
/// @see plot_ppc_density()
[[nodiscard]] graphics::RPlot plot_predictive_intervals(const std::vector<double>& y, const Replicates& yrep,
                                                        const std::vector<double>& x = {},
                                                        const std::string& x_label = "Observation");

/// @brief LOO-PIT calibration: the histogram of the LOO-PIT values against the uniform density,
/// and their ECDF minus the uniform CDF with a simultaneous 1 − alpha band.
///
/// A U-shaped histogram (ECDF difference rising then falling below zero) means the predictive
/// distributions are too narrow, a hump the opposite, and a slope a bias. Leaving the band at any
/// point rejects calibration at level alpha.
/// @param pit LOO-PIT values in [0, 1] (at least 2).
/// @param alpha Level of the simultaneous band.
/// @param bins Histogram bins.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For fewer than 2 values, values outside [0, 1], alpha outside
///         (0, 1) or zero bins.
/// @par Example
/// @code
/// const auto l = dm::bayes::plot_loo_pit({0.1, 0.35, 0.5, 0.62, 0.9, 0.2, 0.75, 0.4});
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @par References
/// - T. Säilynoja, P.-C. Bürkner and A. Vehtari (2022). "Graphical test for discrete uniformity
///   and its applications in goodness-of-fit evaluation and multiple sample comparison".
///   *Statistics and Computing* 32, 32. doi:10.1007/s11222-022-10090-6
/// @see loo_pit(), uniform_ecdf_band()
[[nodiscard]] graphics::RLayout plot_loo_pit(const std::vector<double>& pit, double alpha = 0.05,
                                             std::size_t bins = 20);

/// @brief Pareto-k diagnostic: the estimated shape \f$\hat k\f$ of each observation's importance
/// ratios, with the reliability threshold for the number of draws and the line k = 1.
///
/// Observations above the threshold (\f$\min(1-1/\log_{10}S, 0.7)\f$) make the PSIS-LOO estimate
/// unreliable; they are usually influential points, and refitting without them (exact LOO) or
/// moment matching is needed.
/// @param loo PSIS-LOO result.
/// @param x Values to plot against (empty: observation index).
/// @param x_label Axis label for x.
/// @return The plot.
/// @throws std::invalid_argument If there are no pointwise results or x has the wrong length.
/// @par Example
/// @code
/// dm::bayes::PsisLooResult r;
/// r.k_threshold = 0.7;
/// r.pointwise = {{.pareto_k = 0.1}, {.pareto_k = 0.9}};
/// std::println("{}", dm::bayes::plot_pareto_k(r).subtitle_text()); // 1 of 2 above 0.7 (red); 0 above 1
/// @endcode
/// @par References
/// - A. Vehtari, D. Simpson, A. Gelman, Y. Yao and J. Gabry (2024). "Pareto smoothed importance
///   sampling". *Journal of Machine Learning Research* 25(72), 1-58.
///   https://jmlr.org/papers/v25/19-556.html
/// @see psis_loo(), pareto_k_threshold()
[[nodiscard]] graphics::RPlot plot_pareto_k(const PsisLooResult& loo, const std::vector<double>& x = {},
                                            const std::string& x_label = "Observation");

/// @brief Model comparison by expected log predictive density: each model's elpd_loo with
/// ±1 standard error, and its difference from the best model with the standard error of the
/// difference.
///
/// The difference's standard error comes from the paired pointwise differences, so it is usually
/// much smaller than either model's own; differences within about two of their standard errors
/// are not decisive.
/// @param models PSIS-LOO results on the same observations.
/// @param names One name per model.
/// @return The plot.
/// @throws std::invalid_argument If fewer than 2 models are given, the names do not match, or the
///         observations differ.
/// @par Example
/// @code
/// dm::bayes::PsisLooResult a, b;
/// a.pointwise = {{.elpd = -1.0}, {.elpd = -2.0}}, a.elpd_loo = -3, a.se_elpd_loo = 0.5;
/// b.pointwise = {{.elpd = -1.5}, {.elpd = -2.5}}, b.elpd_loo = -4, b.se_elpd_loo = 0.5;
/// std::println("{}", dm::bayes::plot_model_comparison({a, b}, {"A", "B"}).subtitle_text()); // best: A
/// @endcode
/// @par References
/// - A. Vehtari, A. Gelman and J. Gabry (2017). "Practical Bayesian model evaluation using
///   leave-one-out cross-validation and WAIC". *Statistics and Computing* 27(5), 1413-1432.
///   doi:10.1007/s11222-016-9696-4
/// @see loo_compare()
[[nodiscard]] graphics::RPlot plot_model_comparison(const std::vector<PsisLooResult>& models,
                                                    const std::vector<std::string>& names);

/// @brief Simulation-based calibration plots: per parameter, the rank histogram with the 99%
/// band of a uniform bin count, and the ECDF difference of the scaled ranks with a simultaneous
/// 1 − alpha band.
///
/// Calibrated inference gives uniform ranks. A U shape (ECDF difference rising then falling)
/// means posteriors that are too narrow, a hump posteriors that are too wide, and a slope a
/// bias: ranks piled at the top mean the posterior underestimates the parameter.
/// @param result SBC result.
/// @param names One name per parameter.
/// @param alpha Level of the simultaneous ECDF band.
/// @return A K × 2 layout.
/// @throws std::invalid_argument If the names do not match, ranks are empty or outside the fitted
///         range, or alpha is outside (0, 1).
/// @par Example
/// @code
/// dm::bayes::SbcResult r;
/// r.posterior_draws = 9;
/// r.parameters.push_back({.ranks = {0, 3, 5, 9, 2, 7, 4, 6}, .histogram = {2, 2, 2, 2}});
/// std::println("{}", dm::bayes::plot_sbc(r, {"θ"}).panel_count()); // 2
/// @endcode
/// @par References
/// - S. Talts, M. Betancourt, D. Simpson, A. Vehtari and A. Gelman (2018). "Validating Bayesian
///   inference algorithms with simulation-based calibration". arXiv:1804.06788.
///   https://arxiv.org/abs/1804.06788
/// - T. Säilynoja, P.-C. Bürkner and A. Vehtari (2022). "Graphical test for discrete uniformity
///   and its applications in goodness-of-fit evaluation and multiple sample comparison".
///   *Statistics and Computing* 32, 32. doi:10.1007/s11222-022-10090-6
/// @see simulation_based_calibration(), uniform_ecdf_band()
[[nodiscard]] graphics::RLayout plot_sbc(const SbcResult& result, const std::vector<std::string>& names,
                                         double alpha = 0.05);

} // namespace datamunge::bayes
