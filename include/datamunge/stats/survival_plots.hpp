#pragma once
/// @file survival_plots.hpp
/// @brief Figures for survival and event-history models: survival and cumulative-hazard
/// curves, Cox hazard ratios and residuals, adjusted curves, competing risks, multistate
/// models, parametric checks, restricted mean survival and interval-censored estimates.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/aft.hpp>
#include <datamunge/stats/cox_counting.hpp>
#include <datamunge/stats/multistate.hpp>
#include <datamunge/stats/survival.hpp>
#include <datamunge/stats/turnbull.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_survival_curves().
struct SurvivalCurveOptions {
    double confidence{0.95};          ///< Coverage of the pointwise bands (0 draws none).
    std::vector<double> risk_times{}; ///< Times of the number-at-risk table (empty: five even times).
    bool medians{true};               ///< Draw lines to each reached median.
    bool log_rank{true};              ///< Report the log-rank test when there are several groups.
};

/// @brief Draws Kaplan–Meier curves with confidence bands, censoring marks, a number-at-risk
/// table, median lines and the log-rank p-value.
///
/// Bands use the log–log transform, \f$\hat S^{\exp(\pm z\,\mathrm{se}/(\hat S|\log\hat S|))}\f$ with
/// the Greenwood standard error, which keeps them inside [0, 1]. Censored times are marked
/// with a tick. The number at risk at each table time (subjects whose time is at least that
/// time) is printed in a table under the curves, one coloured row per group.
/// @param observations Times and event indicators.
/// @param groups Optional group per observation; empty draws one curve.
/// @param labels One label per group, in increasing group order (empty: the group numbers).
/// @param options Bands, table times, medians and test.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match, or the options are invalid.
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, false}, {3, true}, {4, true}, {5, false}, {6, true}};
/// std::println("{}", dm::stats::plot_survival_curves(s, {0, 0, 0, 1, 1, 1}).title_text()); // Survival
/// @endcode
/// @par References
/// - E. L. Kaplan and P. Meier (1958). "Nonparametric estimation from incomplete observations".
///   *Journal of the American Statistical Association* 53(282), 457-481.
///   doi:10.1080/01621459.1958.10501452
/// - J. P. Klein and M. L. Moeschberger (2003). *Survival Analysis*, 2nd ed., section 4.3.
///   Springer. doi:10.1007/b97377
/// @see kaplan_meier(), survival_group_test()
[[nodiscard]] graphics::RPlot plot_survival_curves(const std::vector<SurvivalObservation>& observations,
                                                   const std::vector<int>& groups = {},
                                                   const std::vector<std::string>& labels = {},
                                                   const SurvivalCurveOptions& options = {});

/// @brief Draws Nelson–Aalen cumulative hazards with bands, and the log cumulative hazard
/// against log time for checking proportional hazards.
///
/// Under proportional hazards the groups' \f$\log\hat H(t)\f$ curves are parallel; under a
/// Weibull model they are also straight lines.
/// @param observations Times and event indicators.
/// @param groups Optional group per observation.
/// @param labels One label per group (empty: the group numbers).
/// @param confidence Band coverage.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, false}, {3, true}, {4, true}, {5, false}, {6, true}};
/// std::println("{}", dm::stats::plot_cumulative_hazard(s).panel_count()); // 2
/// @endcode
/// @par References
/// - O. Aalen (1978). "Nonparametric inference for a family of counting processes". *Annals of
///   Statistics* 6(4), 701-726. doi:10.1214/aos/1176344247
/// @see nelson_aalen()
[[nodiscard]] graphics::RLayout plot_cumulative_hazard(const std::vector<SurvivalObservation>& observations,
                                                       const std::vector<int>& groups = {},
                                                       const std::vector<std::string>& labels = {},
                                                       double confidence = 0.95);

/// @brief Draws Cox coefficients as hazard ratios with Wald intervals on a log scale.
///
/// Each row is labelled with the hazard ratio and its interval, and the reference line marks
/// a ratio of one.
/// @param coefficients Log hazard ratios.
/// @param standard_errors Their standard errors.
/// @param names One name per coefficient.
/// @param level Interval coverage.
/// @return The forest plot.
/// @throws std::invalid_argument If the sizes differ or level is not in (0, 1).
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_hazard_ratios({0.4, -0.2}, {0.1, 0.15}, {"age", "dose"}).title_text()); // Hazard ratios
/// @endcode
/// @par References
/// - D. R. Cox (1972). "Regression models and life-tables". *Journal of the Royal Statistical
///   Society B* 34(2), 187-220. doi:10.1111/j.2517-6161.1972.tb00899.x
/// @see fit_cox_counting(), cox_ph()
[[nodiscard]] graphics::RPlot plot_hazard_ratios(const std::vector<double>& coefficients,
                                                 const std::vector<double>& standard_errors,
                                                 const std::vector<std::string>& names, double level = 0.95);

/// @brief Draws the scaled Schoenfeld residuals of each covariate against transformed time,
/// with a lowess smooth, the fitted coefficient and the proportional-hazards test.
///
/// Under proportional hazards each covariate's scaled residuals scatter around a horizontal
/// line at its coefficient; the smooth estimates \f$\beta(t)\f$ (Grambsch and Therneau 1994).
/// @param test The result of test_proportional_hazards().
/// @param fit The Cox fit tested.
/// @param names One name per covariate.
/// @return One panel per covariate.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::CountingRecord> r{{0, 1, true}, {0, 2, true}, {0, 3, true}, {0, 4, true}, {0, 5, false}};
/// const dm::linalg::DenseMatrix<double> x(5, 1, {1, 0, 1, 0, 1});
/// const auto fit = dm::stats::fit_cox_counting(r, x);
/// const auto t = dm::stats::test_proportional_hazards(r, x, fit);
/// std::println("{}", dm::stats::plot_schoenfeld(t, fit, {"x"}).panel_count()); // 1
/// @endcode
/// @par References
/// - P. M. Grambsch and T. M. Therneau (1994). "Proportional hazards tests and diagnostics based
///   on weighted residuals". *Biometrika* 81(3), 515-526. doi:10.1093/biomet/81.3.515
/// @see test_proportional_hazards()
[[nodiscard]] graphics::RLayout plot_schoenfeld(const ProportionalHazardsTest& test, const CoxCountingFit& fit,
                                                const std::vector<std::string>& names);

/// @brief Draws martingale residuals against each covariate with a lowess smooth (functional
/// form), and deviance residuals against record index (outliers).
/// @param records The records the model was fitted to.
/// @param covariates Their covariate rows.
/// @param fit The fit.
/// @param names One name per covariate.
/// @param options The options used for the fit.
/// @return One panel per covariate plus the deviance panel.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::CountingRecord> r{{0, 1, true}, {0, 2, true}, {0, 3, false}, {0, 4, true}, {0, 5, true}};
/// const dm::linalg::DenseMatrix<double> x(5, 1, {1, 0, 1, 0, 2});
/// const auto fit = dm::stats::fit_cox_counting(r, x);
/// std::println("{}", dm::stats::plot_cox_residuals(r, x, fit, {"x"}).panel_count()); // 2
/// @endcode
/// @par References
/// - T. M. Therneau, P. M. Grambsch and T. R. Fleming (1990). "Martingale-based residuals for
///   survival models". *Biometrika* 77(1), 147-160. doi:10.1093/biomet/77.1.147
/// @see cox_residuals()
[[nodiscard]] graphics::RLayout plot_cox_residuals(const std::vector<CountingRecord>& records,
                                                   const linalg::DenseMatrix<double>& covariates,
                                                   const CoxCountingFit& fit, const std::vector<std::string>& names,
                                                   const CoxCountingOptions& options = {});

/// @brief Draws predicted survival curves of a Cox model for chosen covariate profiles.
/// @param fit A counting-process Cox fit.
/// @param profiles Covariate rows, one per curve.
/// @param labels One label per profile.
/// @param horizon Last time drawn.
/// @param stratum Stratum of the baseline hazard.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match or the horizon is not positive.
/// @par Example
/// @code
/// const std::vector<dm::stats::CountingRecord> r{{0, 1, true}, {0, 2, true}, {0, 3, false}, {0, 4, true}};
/// const auto fit = dm::stats::fit_cox_counting(r, dm::linalg::DenseMatrix<double>(4, 1, {1, 0, 1, 0}));
/// std::println("{}", dm::stats::plot_adjusted_survival(fit, {{0}, {1}}, {"a", "b"}, 4).title_text()); // Adjusted survival
/// @endcode
/// @par References
/// - D. Y. Lin, L. J. Wei and Z. Ying (1993). "Checking the Cox model with cumulative sums of
///   martingale-based residuals". *Biometrika* 80(3), 557-572. doi:10.1093/biomet/80.3.557
/// @see CoxCountingFit::predict_survival()
[[nodiscard]] graphics::RPlot plot_adjusted_survival(const CoxCountingFit& fit,
                                                     const std::vector<std::vector<double>>& profiles,
                                                     const std::vector<std::string>& labels, double horizon,
                                                     int stratum = 0);

/// @brief Draws predicted survival curves of a right-censored Cox model (cox_ph()) for chosen
/// covariate profiles.
/// @param fit A Cox fit.
/// @param profiles Covariate rows, one per curve.
/// @param labels One label per profile.
/// @param horizon Last time drawn.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match or the horizon is not positive.
/// @par Example
/// @code
/// const auto fit = dm::stats::cox_ph({{1, true}, {2, true}, {3, false}, {4, true}}, {{1}, {0}, {1}, {0}});
/// std::println("{}", dm::stats::plot_adjusted_survival(fit, {{0}, {1}}, {"a", "b"}, 4).title_text()); // Adjusted survival
/// @endcode
/// @par References
/// - D. R. Cox (1972). "Regression models and life-tables". *Journal of the Royal Statistical
///   Society B* 34(2), 187-220. doi:10.1111/j.2517-6161.1972.tb00899.x
/// @see CoxPHFit::predict_survival()
[[nodiscard]] graphics::RPlot plot_adjusted_survival(const CoxPHFit& fit,
                                                     const std::vector<std::vector<double>>& profiles,
                                                     const std::vector<std::string>& labels, double horizon);

/// @brief Draws predicted survival curves of an accelerated failure time model for chosen
/// covariate profiles.
/// @param fit An AFT fit.
/// @param profiles Covariate rows (without the intercept), one per curve.
/// @param labels One label per profile.
/// @param horizon Last time drawn.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match or the horizon is not positive.
/// @par Example
/// @code
/// dm::stats::AftFit fit;
/// fit.coefficients = {1.0, 0.5};
/// fit.scale = 0.8;
/// std::println("{}", dm::stats::plot_adjusted_survival(fit, {{0}, {1}}, {"a", "b"}, 10).title_text()); // Adjusted survival
/// @endcode
/// @par References
/// - J. D. Kalbfleisch and R. L. Prentice (2002). *The Statistical Analysis of Failure Time
///   Data*, 2nd ed., chapter 2. Wiley. doi:10.1002/9781118032985
/// @see AftFit::predict_survival()
[[nodiscard]] graphics::RPlot plot_adjusted_survival(const AftFit& fit, const std::vector<std::vector<double>>& profiles,
                                                     const std::vector<std::string>& labels, double horizon);

/// @brief Draws competing-risks cumulative incidence curves by cause and group, overlaid with
/// Gray's test per cause, or stacked per group.
///
/// Overlaid: one panel per cause, one curve per group, with Gray's test of equal incidence
/// in the subtitle when there are several groups. Stacked: one panel per group, the causes'
/// incidences stacked from the bottom with event-free survival on top, so each vertical
/// slice sums to one.
/// @param observations Times and causes (0 for censoring).
/// @param groups Optional group per observation.
/// @param causes One name per cause 1, 2, ….
/// @param labels One label per group (empty: the group numbers).
/// @param stacked Draw stacked areas per group instead of overlaid curves per cause.
/// @return The layout.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::CompetingRiskObservation> o{{1, 1}, {2, 2}, {2, 0}, {3, 1}, {4, 0}, {5, 2}};
/// std::println("{}", dm::stats::plot_cumulative_incidence(o, {}, {"relapse", "death"}).panel_count()); // 2
/// @endcode
/// @par References
/// - R. J. Gray (1988). "A class of K-sample tests for comparing the cumulative incidence of a
///   competing risk". *Annals of Statistics* 16(3), 1141-1154. doi:10.1214/aos/1176350951
/// @see cumulative_incidence(), gray_test()
[[nodiscard]] graphics::RLayout plot_cumulative_incidence(const std::vector<CompetingRiskObservation>& observations,
                                                          const std::vector<int>& groups,
                                                          const std::vector<std::string>& causes,
                                                          const std::vector<std::string>& labels = {},
                                                          bool stacked = false);

/// @brief Draws a multistate model's state diagram with the number of observed transitions on
/// each arrow and the number of records starting in each state.
/// @param records Multistate records.
/// @param states One name per state.
/// @param positions One diagram position per state (y increases upwards).
/// @return The diagram.
/// @throws std::invalid_argument If a size does not match or a record's state is out of range.
/// @par Example
/// @code
/// const std::vector<dm::stats::MultiStateRecord> r{{0, 1, 0, 1, 1}, {1, 2, 1, 2, 1}, {0, 3, 0, 2, 2}};
/// const auto d = dm::stats::plot_multistate_diagram(r, {"healthy", "ill", "dead"}, {{0, 0}, {5, 2}, {10, 0}});
/// std::println("{}", d.to_svg().contains("healthy")); // true
/// @endcode
/// @par References
/// - H. Putter, M. Fiocco and R. B. Geskus (2007). "Tutorial in biostatistics: competing risks
///   and multi-state models". *Statistics in Medicine* 26(11), 2389-2430. doi:10.1002/sim.2712
/// @see aalen_johansen(), plot_state_occupation()
[[nodiscard]] graphics::Diagram plot_multistate_diagram(const std::vector<MultiStateRecord>& records,
                                                        const std::vector<std::string>& states,
                                                        const std::vector<graphics::DiagramPoint>& positions);

/// @brief Draws Aalen–Johansen state-occupation probabilities as stacked areas over time.
/// @param estimate An Aalen–Johansen estimate.
/// @param states One name per state.
/// @return The plot.
/// @throws std::invalid_argument If the number of names does not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::MultiStateRecord> r{{0, 1, 0, 1, 1}, {1, 2, 1, 2, 1}, {0, 3, 0, 2, 2}};
/// const auto e = dm::stats::aalen_johansen(r, 3);
/// std::println("{}", dm::stats::plot_state_occupation(e, {"healthy", "ill", "dead"}).title_text()); // State occupation
/// @endcode
/// @par References
/// - O. O. Aalen and S. Johansen (1978). "An empirical transition matrix for non-homogeneous
///   Markov chains based on censored observations". *Scandinavian Journal of Statistics* 5(3),
///   141-150.
/// @see aalen_johansen()
[[nodiscard]] graphics::RPlot plot_state_occupation(const AalenJohansenEstimate& estimate,
                                                    const std::vector<std::string>& states);

/// @brief Checks an accelerated failure time model's error distribution: the Kaplan–Meier
/// curve of the standardized residuals against the assumed error survival function, and a
/// probability plot in which a correct distribution gives a straight line of slope one.
///
/// The standardized residuals are \f$e_i=(\log t_i-x_i^\top\hat\beta)/\hat\sigma\f$, censored when
/// \f$t_i\f$ is. The probability plot transforms the residual Kaplan–Meier estimate by the
/// inverse of the assumed error survival: \f$\log(-\log S)\f$ (Weibull and exponential),
/// \f$\Phi^{-1}(1-S)\f$ (lognormal) or \f$\log\{(1-S)/S\}\f$ (log-logistic).
/// @param fit An AFT fit.
/// @param times The response used for the fit (exact or right-censored times).
/// @param covariates The covariate rows used for the fit.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the sizes do not match, or a time is left- or
///         interval-censored.
/// @par Example
/// @code
/// using C = dm::stats::CensoredTime;
/// const std::vector<C> t{C::exact(1), C::exact(2), C::right(3), C::exact(4), C::exact(6), C::right(7)};
/// const auto fit = dm::stats::fit_aft(t, dm::linalg::DenseMatrix<double>(6, 0));
/// std::println("{}", dm::stats::plot_aft_check(fit, t, dm::linalg::DenseMatrix<double>(6, 0)).panel_count()); // 2
/// @endcode
/// @par References
/// - D. R. Cox and E. J. Snell (1968). "A general definition of residuals". *Journal of the Royal
///   Statistical Society B* 30(2), 248-275. doi:10.1111/j.2517-6161.1968.tb00724.x
/// - J. D. Kalbfleisch and R. L. Prentice (2002). *The Statistical Analysis of Failure Time
///   Data*, 2nd ed., section 6.5. Wiley. doi:10.1002/9781118032985
/// @see fit_aft()
[[nodiscard]] graphics::RLayout plot_aft_check(const AftFit& fit, const std::vector<CensoredTime>& times,
                                               const linalg::DenseMatrix<double>& covariates);

/// @brief Draws two groups' Kaplan–Meier curves with the area under each shaded up to a
/// horizon, the restricted mean survival times and their difference.
/// @param observations Times and event indicators.
/// @param groups Group per observation; exactly two distinct values.
/// @param labels One label per group, in increasing group order.
/// @param tau Horizon.
/// @param confidence Interval coverage.
/// @return The plot.
/// @throws std::invalid_argument If there are not exactly two groups or the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, false}, {3, true}, {4, true}, {5, false}, {6, true}};
/// std::println("{}", dm::stats::plot_rmst(s, {0, 1, 0, 1, 0, 1}, {"a", "b"}, 4).title_text()); // Restricted mean survival
/// @endcode
/// @par References
/// - P. Royston and M. K. B. Parmar (2013). "Restricted mean survival time: an alternative to the
///   hazard ratio for the design and analysis of randomized trials with a time-to-event
///   outcome". *BMC Medical Research Methodology* 13, 152. doi:10.1186/1471-2288-13-152
/// @see rmst_compare()
[[nodiscard]] graphics::RPlot plot_rmst(const std::vector<SurvivalObservation>& observations,
                                        const std::vector<int>& groups, const std::vector<std::string>& labels,
                                        double tau, double confidence = 0.95);

/// @brief Draws a Turnbull estimate: the survival function between its innermost intervals,
/// and a shaded rectangle over each interval, where the estimate only says how much
/// probability falls in the interval, not where.
/// @param estimate The result of turnbull().
/// @return The plot.
/// @throws std::invalid_argument If the estimate has no intervals.
/// @par Example
/// @code
/// using C = dm::stats::CensoredTime;
/// const auto e = dm::stats::turnbull({C::interval(0, 2), C::interval(1, 3), C::right(2), C::interval(2, 4)});
/// std::println("{}", dm::stats::plot_turnbull(e).title_text()); // Turnbull estimate
/// @endcode
/// @par References
/// - B. W. Turnbull (1976). "The empirical distribution function with arbitrarily grouped,
///   censored and truncated data". *Journal of the Royal Statistical Society B* 38(3), 290-295.
///   doi:10.1111/j.2517-6161.1976.tb01597.x
/// @see turnbull()
[[nodiscard]] graphics::RPlot plot_turnbull(const TurnbullEstimate& estimate);

/// @brief Draws cumulative/dynamic ROC curves of a time-invariant risk marker at chosen
/// horizons, and the marker's time-dependent AUC over a grid of times.
///
/// At horizon t the cases are subjects with an event by t, weighted by \f$1/\hat G(T_i-)\f$ for
/// the Kaplan–Meier censoring survival \f$\hat G\f$, and the controls are subjects still under
/// observation after t (Heagerty, Lumley and Pepe 2000; Uno et al. 2007). The true-positive
/// rate at cut-off c is the weighted share of cases with marker above c; the false-positive
/// rate is the share of controls above c. The area under each curve is time_dependent_auc().
/// @param observations Times and event indicators.
/// @param marker One risk value per observation, higher meaning earlier failure.
/// @param horizons Times at which ROC curves are drawn (at most six).
/// @param times Grid for the AUC panel; empty uses 40 times between the first and last horizon.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the sizes do not match, a time has no cases or controls,
///         or there are more than six horizons.
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, true}, {3, false}, {4, true}, {5, true}, {6, false}};
/// std::println("{}", dm::stats::plot_time_dependent_roc(s, {6, 5, 1, 4, 2, 0}, {2.5, 4.5}).panel_count()); // 2
/// @endcode
/// @par References
/// - P. J. Heagerty, T. Lumley and M. S. Pepe (2000). "Time-dependent ROC curves for censored
///   survival data and a diagnostic marker". *Biometrics* 56(2), 337-344.
///   doi:10.1111/j.0006-341X.2000.00337.x
/// - H. Uno, T. Cai, L. Tian and L. J. Wei (2007). "Evaluating prediction rules for t-year
///   survivors with censored regression models". *Journal of the American Statistical
///   Association* 102(478), 527-537. doi:10.1198/016214507000000149
/// @see time_dependent_auc()
[[nodiscard]] graphics::RLayout plot_time_dependent_roc(const std::vector<SurvivalObservation>& observations,
                                                        const std::vector<double>& marker,
                                                        const std::vector<double>& horizons,
                                                        std::vector<double> times = {});

/// @brief Draws a survival model's calibration at a horizon: the Kaplan–Meier survival
/// observed in groups of subjects with similar predictions against the groups' mean
/// predicted survival.
///
/// Subjects are sorted by predicted survival and split into groups of nearly equal size. Each
/// group's observed survival at the horizon is its Kaplan–Meier estimate, with a 95% Greenwood
/// interval. Points on the diagonal mean the predictions are calibrated.
/// @param observations Times and event indicators.
/// @param predicted Predicted survival probability at the horizon for each observation.
/// @param horizon The horizon.
/// @param groups Number of risk groups.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match, a prediction is outside [0, 1], or
///         groups is below 2 or above the number of observations.
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, true}, {3, false}, {4, true}, {5, true}, {6, false}};
/// std::println("{}", dm::stats::plot_survival_calibration(s, {0.2, 0.3, 0.6, 0.5, 0.7, 0.9}, 3.5, 2).title_text()); // Calibration at t = 3.5
/// @endcode
/// @par References
/// - E. W. Steyerberg (2019). *Clinical Prediction Models*, 2nd ed., chapter 15. Springer.
///   doi:10.1007/978-3-030-16399-0
/// - J. D. Kalbfleisch and R. L. Prentice (2002). *The Statistical Analysis of Failure Time
///   Data*, 2nd ed., section 1.4. Wiley. doi:10.1002/9781118032985
/// @see kaplan_meier()
[[nodiscard]] graphics::RPlot plot_survival_calibration(const std::vector<SurvivalObservation>& observations,
                                                        const std::vector<double>& predicted, double horizon,
                                                        std::size_t groups = 10);

/// @brief Draws time-dependent Brier scores (prediction-error curves) of one or more models
/// against the Kaplan–Meier reference, with each model's integrated score and skill.
/// @param observations Times and event indicators.
/// @param survival One matrix per model of predicted survival (rows: observations, columns: times).
/// @param names One name per model.
/// @param times Evaluation grid.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match (see brier_score()).
/// @par Example
/// @code
/// const std::vector<dm::stats::SurvivalObservation> s{{1, true}, {2, true}, {3, false}, {4, true}, {5, true}, {6, false}};
/// const dm::linalg::DenseMatrix<double> p(6, 2, {0.6, 0.3, 0.7, 0.4, 0.8, 0.6, 0.8, 0.5, 0.9, 0.7, 0.9, 0.8});
/// std::println("{}", dm::stats::plot_prediction_error(s, {p}, {"model"}, {1.5, 3.5}).title_text()); // Prediction error
/// @endcode
/// @par References
/// - E. Graf, C. Schmoor, W. Sauerbrei and M. Schumacher (1999). "Assessment and comparison of
///   prognostic classification schemes for survival data". *Statistics in Medicine* 18(17-18),
///   2529-2545. doi:10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5
/// @see brier_score()
[[nodiscard]] graphics::RPlot plot_prediction_error(const std::vector<SurvivalObservation>& observations,
                                                    const std::vector<linalg::DenseMatrix<double>>& survival,
                                                    const std::vector<std::string>& names,
                                                    const std::vector<double>& times);

/// @brief Draws recurrent-event data: an event chart with one line of follow-up per subject,
/// and the mean cumulative function (expected number of events per subject by time t) by group.
///
/// The mean cumulative function is the Nelson–Aalen estimator over all records, with each
/// (start, stop] record at risk on its interval:
/// \f$\hat M(t)=\sum_{s\le t}d(s)/Y(s)\f$, where \f$d(s)\f$ counts events at s and \f$Y(s)\f$ subjects
/// under observation. Its band is the Poisson-type Nelson–Aalen interval, which is too narrow
/// when subjects differ in their event rates (use a robust variance for inference).
/// @param records Counting-process records; a subject's records must not overlap.
/// @param ids Subject of each record.
/// @param groups Optional group per record (constant within a subject).
/// @param labels One label per group (empty: the group numbers).
/// @param max_subjects Largest number of subjects drawn in the event chart (the first ones by id).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// const std::vector<dm::stats::CountingRecord> r{{0, 1, true}, {1, 3, false}, {0, 2, true}, {2, 2.5, true}, {2.5, 4, false}};
/// std::println("{}", dm::stats::plot_recurrent_events(r, {0, 0, 1, 1, 1}).panel_count()); // 2
/// @endcode
/// @par References
/// - W. Nelson (1988). "Graphical analysis of system repair data". *Journal of Quality
///   Technology* 20(1), 24-35. doi:10.1080/00224065.1988.11979080
/// - R. J. Cook and J. F. Lawless (2007). *The Statistical Analysis of Recurrent Events*,
///   section 3.2. Springer. doi:10.1007/978-0-387-69810-6
/// @see nelson_aalen(), fit_cox_counting()
[[nodiscard]] graphics::RLayout plot_recurrent_events(const std::vector<CountingRecord>& records,
                                                      const std::vector<int>& ids,
                                                      const std::vector<int>& groups = {},
                                                      const std::vector<std::string>& labels = {},
                                                      std::size_t max_subjects = 60);

} // namespace datamunge::stats
