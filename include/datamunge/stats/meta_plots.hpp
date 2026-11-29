#pragma once
/// @file meta_plots.hpp
/// @brief Meta-analysis figures: forest plot, contour-enhanced funnel plot, and Baujat, Galbraith
/// (radial) and L'Abbé plots.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/meta_analysis.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Forest plot: each study's estimate and confidence interval, with a square sized by its
/// weight in `fit`, the pooled estimate as a diamond and, when τ² > 0, the prediction interval as
/// a bar under it.
///
/// Labels carry the study weights in percent. With `ratio_scale`, effects are log ratios: the
/// axis is drawn on the log scale with ratio tick labels and the reference line is at ratio 1.
/// @param effects Study effects (log ratios when `ratio_scale`).
/// @param variances Their sampling variances.
/// @param fit Pooled analysis of the same studies (common_effect_meta() or random_effects_meta()).
/// @param labels Study labels (empty: "Study 1", …).
/// @param ratio_scale Show ratios on a log axis.
/// @param x_label Axis label (empty: "Effect" or "Ratio (log scale)").
/// @param confidence Study interval level.
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, a nonpositive variance, or a fit for a
///         different number of studies.
/// @par Example
/// @code
/// const std::vector<double> y{0.1, 0.3, -0.1}, v{0.04, 0.02, 0.05};
/// const auto m = dm::stats::random_effects_meta(y, v);
/// std::println("{}", dm::stats::plot_forest(y, v, m).title_text()); // Forest plot
/// @endcode
/// @par References
/// - S. Lewis and M. Clarke (2001). "Forest plots: trying to see the wood and the trees". *BMJ*
///   322(7300), 1479-1480. doi:10.1136/bmj.322.7300.1479
/// - J. P. T. Higgins, S. G. Thompson and D. J. Spiegelhalter (2009). "A re-evaluation of
///   random-effects meta-analysis". *JRSS A* 172(1), 137-159. doi:10.1111/j.1467-985X.2008.00552.x
/// @see random_effects_meta(), plot_funnel()
[[nodiscard]] graphics::RPlot plot_forest(const std::vector<double>& effects, const std::vector<double>& variances,
                                          const MetaAnalysis& fit, const std::vector<std::string>& labels = {},
                                          bool ratio_scale = false, const std::string& x_label = "",
                                          double confidence = 0.95);

/// @brief Contour-enhanced funnel plot: effects against their standard errors (increasing
/// downwards), with shaded regions where a study would be significant against zero at the 10%,
/// 5% and 1% levels and the pseudo 95% limits around the pooled estimate.
///
/// Asymmetry that is concentrated in the non-significant (white) region suggests publication
/// bias; asymmetry in the significant regions points to other small-study effects (Peters et al.
/// 2008).
/// @param effects Study effects.
/// @param variances Their sampling variances.
/// @param fit Pooled analysis of the same studies; its estimate centres the pseudo limits.
/// @param ratio_scale Label the effect axis with ratios.
/// @return The plot.
/// @throws std::invalid_argument As plot_forest().
/// @par Example
/// @code
/// const std::vector<double> y{0.1, 0.3, -0.1, 0.5}, v{0.04, 0.02, 0.05, 0.1};
/// const auto p = dm::stats::plot_funnel(y, v, dm::stats::common_effect_meta(y, v));
/// std::println("{}", p.title_text()); // Contour-enhanced funnel plot
/// @endcode
/// @par References
/// - J. L. Peters, A. J. Sutton, D. R. Jones, K. R. Abrams and L. Rushton (2008).
///   "Contour-enhanced meta-analysis funnel plots help distinguish publication bias from other
///   causes of asymmetry". *Journal of Clinical Epidemiology* 61(10), 991-996.
///   doi:10.1016/j.jclinepi.2007.11.010
/// @see egger_test(), plot_forest()
[[nodiscard]] graphics::RPlot plot_funnel(const std::vector<double>& effects, const std::vector<double>& variances,
                                          const MetaAnalysis& fit, bool ratio_scale = false);

/// @brief Baujat plot: each study's contribution to Cochran's Q against its influence on the
/// pooled common effect.
///
/// The contribution is \f$w_i(y_i-\hat\theta)^2\f$ with \f$w_i=1/v_i\f$; the influence is
/// \f$(\hat\theta-\hat\theta_{(-i)})^2/\mathrm{Var}(\hat\theta_{(-i)})\f$ from the common-effect fit
/// without study i. Studies in the upper right both drive heterogeneity and move the result.
/// Studies above 15% of the largest value on either axis are labelled.
/// @param effects Study effects.
/// @param variances Their sampling variances.
/// @param labels Study labels (empty: "1", "2", …).
/// @return The plot.
/// @throws std::invalid_argument For fewer than 3 studies, mismatched sizes, or a nonpositive
///         variance.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_baujat({0.1, 0.3, -0.1, 0.9}, {0.04, 0.02, 0.05, 0.03});
/// std::println("{}", p.title_text()); // Baujat plot
/// @endcode
/// @par References
/// - B. Baujat, C. Mahé, J.-P. Pignon and C. Hill (2002). "A graphical method for exploring
///   heterogeneity in meta-analyses: application to a meta-analysis of 65 trials". *Statistics in
///   Medicine* 21(18), 2641-2652. doi:10.1002/sim.1221
/// @see common_effect_meta()
[[nodiscard]] graphics::RPlot plot_baujat(const std::vector<double>& effects, const std::vector<double>& variances,
                                          const std::vector<std::string>& labels = {});

/// @brief Galbraith (radial) plot: standardized effects \f$y_i/s_i\f$ against precisions
/// \f$1/s_i\f$, with the common-effect line of slope \f$\hat\theta\f$ through the origin and the
/// band ±2 around it.
///
/// Under a common effect, about 95% of studies fall within the band; studies outside it are the
/// sources of heterogeneity, and the slope from the origin to any point is that study's estimate.
/// @param effects Study effects.
/// @param variances Their sampling variances.
/// @param labels Study labels used for points outside the band (empty: none).
/// @return The plot.
/// @throws std::invalid_argument For fewer than 2 studies, mismatched sizes, or a nonpositive
///         variance.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_galbraith({0.1, 0.3, -0.1, 0.9}, {0.04, 0.02, 0.05, 0.03});
/// std::println("{}", p.title_text()); // Galbraith plot
/// @endcode
/// @par References
/// - R. F. Galbraith (1988). "A note on graphical presentation of estimated odds ratios from
///   several clinical trials". *Statistics in Medicine* 7(8), 889-894. doi:10.1002/sim.4780070807
/// @see common_effect_meta(), plot_baujat()
[[nodiscard]] graphics::RPlot plot_galbraith(const std::vector<double>& effects, const std::vector<double>& variances,
                                             const std::vector<std::string>& labels = {});

/// @brief L'Abbé plot: event risk in the treatment arm against the control arm, one circle per
/// study with area proportional to its size, the line of no effect and the pooled risk ratio
/// line.
/// @param treatment_events Events in the treatment arms.
/// @param treatment_size Sizes of the treatment arms.
/// @param control_events Events in the control arms.
/// @param control_size Sizes of the control arms.
/// @param pooled_ratio Pooled risk ratio to draw as y = ratio · x (NaN: none).
/// @param log_scale Draw both risks on log10 axes (useful when risks span orders of magnitude).
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, a nonpositive arm size, events outside
///         [0, size], or (with log_scale) a zero risk.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_labbe({4, 6}, {123, 306}, {11, 29}, {139, 303});
/// std::println("{}", p.title_text()); // L'Abbé plot
/// @endcode
/// @par References
/// - K. A. L'Abbé, A. S. Detsky and K. O'Rourke (1987). "Meta-analysis in clinical research".
///   *Annals of Internal Medicine* 107(2), 224-233. doi:10.7326/0003-4819-107-2-224
/// @see plot_forest()
[[nodiscard]] graphics::RPlot plot_labbe(const std::vector<double>& treatment_events,
                                         const std::vector<double>& treatment_size,
                                         const std::vector<double>& control_events,
                                         const std::vector<double>& control_size,
                                         double pooled_ratio = std::numeric_limits<double>::quiet_NaN(),
                                         bool log_scale = false);

/// @brief Leave-one-out plot: the pooled random-effects estimate and its confidence interval
/// with each study removed in turn, against the estimate from all studies.
///
/// Rows are labelled "without <study>". The row whose removal moves the estimate most is drawn in
/// red, and the subtitle gives its shift and the range of the leave-one-out estimates.
/// @param effects Study effects (log ratios when `ratio_scale`).
/// @param variances Their sampling variances.
/// @param options Random-effects options (τ² estimator, inference, confidence).
/// @param labels Study labels (empty: "Study 1", …).
/// @param ratio_scale Show ratios on a log axis.
/// @return The plot.
/// @throws std::invalid_argument For fewer than 3 studies, mismatched sizes or labels, or a
///         nonpositive variance.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_leave_one_out({0.1, 0.3, -0.1, 0.9}, {0.04, 0.02, 0.05, 0.03});
/// std::println("{}", p.title_text()); // Leave-one-out meta-analysis
/// @endcode
/// @par References
/// - W. Viechtbauer and M. W.-L. Cheung (2010). "Outlier and influence diagnostics for
///   meta-analysis". *Research Synthesis Methods* 1(2), 112-125. doi:10.1002/jrsm.11
/// @see random_effects_meta(), plot_baujat(), plot_cumulative_meta()
[[nodiscard]] graphics::RPlot plot_leave_one_out(const std::vector<double>& effects, const std::vector<double>& variances,
                                                 const RandomEffectsOptions& options = {},
                                                 const std::vector<std::string>& labels = {},
                                                 bool ratio_scale = false);

/// @brief Cumulative meta-analysis plot: the pooled random-effects estimate and its confidence
/// interval after adding studies one at a time in the given order (typically by publication
/// year).
///
/// Row j pools studies 1..j and is labelled "+ <study j>". The first row is the first study
/// alone (with τ² = 0). The subtitle gives the first row whose interval excludes zero (or ratio
/// 1) and stays so for all later rows.
/// @param effects Study effects in the order of accumulation.
/// @param variances Their sampling variances.
/// @param options Random-effects options.
/// @param labels Study labels (empty: "Study 1", …).
/// @param ratio_scale Show ratios on a log axis.
/// @return The plot.
/// @throws std::invalid_argument For fewer than 2 studies, mismatched sizes or labels, or a
///         nonpositive variance.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_cumulative_meta({0.1, 0.3, -0.1, 0.9}, {0.04, 0.02, 0.05, 0.03});
/// std::println("{}", p.title_text()); // Cumulative meta-analysis
/// @endcode
/// @par References
/// - J. Lau, E. M. Antman, J. Jimenez-Silva, B. Kupelnick, F. Mosteller and T. C. Chalmers
///   (1992). "Cumulative meta-analysis of therapeutic trials for myocardial infarction". *New
///   England Journal of Medicine* 327(4), 248-254. doi:10.1056/NEJM199207233270406
/// @see random_effects_meta(), plot_leave_one_out()
[[nodiscard]] graphics::RPlot plot_cumulative_meta(const std::vector<double>& effects,
                                                   const std::vector<double>& variances,
                                                   const RandomEffectsOptions& options = {},
                                                   const std::vector<std::string>& labels = {},
                                                   bool ratio_scale = false);

} // namespace datamunge::stats
