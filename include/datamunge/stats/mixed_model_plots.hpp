/// @file mixed_model_plots.hpp
/// @brief Figures for mixed, longitudinal and panel models: random-effect caterpillar and QQ
///        plots, subject profiles, shrinkage, residuals by level, variance components, covariance
///        structures, means over time, profile zeta plots, panel effects and repeated measures.
#pragma once

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/glmm.hpp>
#include <datamunge/stats/lmm.hpp>
#include <datamunge/stats/mmrm.hpp>
#include <datamunge/stats/panel_fixed_effects.hpp>
#include <datamunge/stats/variance_components.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::stats {

// ---------------------------------------------------------------- random effects

/// @brief One random-effect term's predicted values across groups.
/// @par Example
/// @code
/// const dm::stats::RandomEffectSet r{"(Intercept)", {"a", "b"}, {0.5, -0.5}, {0.2, 0.2}};
/// std::println("{}", r.groups.size()); // 2
/// @endcode
struct RandomEffectSet {
  std::string term;                ///< Random-effect name, such as "(Intercept)" or a slope variable.
  std::vector<std::string> groups; ///< Group labels.
  std::vector<double> modes;       ///< Conditional modes (BLUPs), one per group.
  std::vector<double> sds;         ///< Conditional standard deviations, or empty when unknown.
};

/// @brief The random effects of a linear mixed model, one set per term, with conditional SDs.
/// @param fit Fitted LMM.
/// @return One set per random effect.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c"});
/// const auto sets = dm::stats::random_effect_sets(dm::stats::LMM(d, "y ~ 1 + (1 | g)"));
/// std::println("{} {}", sets.size(), sets[0].sds.size()); // 1 3
/// @endcode
[[nodiscard]] std::vector<RandomEffectSet> random_effect_sets(const LMM& fit);

/// @brief The random effects of a generalized linear mixed model (link scale), without SDs.
/// @param fit Fitted GLMM.
/// @return One set per random effect.
[[nodiscard]] std::vector<RandomEffectSet> random_effect_sets(const GLMM& fit);

/// @brief Draws a caterpillar plot for each random-effect term: groups sorted by their
///        conditional mode, with intervals of ± z conditional SDs when available.
/// @param sets Random-effect sets.
/// @param level Interval level.
/// @return One panel per set.
/// @throws std::invalid_argument If there are no sets, sizes differ or the level is not in (0, 1).
/// @par Example
/// @code
/// const dm::stats::RandomEffectSet r{"(Intercept)", {"a", "b", "c"}, {0.5, -0.5, 0.1}, {0.2, 0.2, 0.3}};
/// std::println("{}", dm::stats::plot_caterpillar({r}).panel(0).title_text()); // (Intercept)
/// @endcode
/// @par References
/// - D. Bates, M. Mächler, B. Bolker and S. Walker (2015). "Fitting Linear Mixed-Effects Models
///   Using lme4". Journal of Statistical Software 67(1). doi:10.18637/jss.v067.i01
[[nodiscard]] graphics::RLayout plot_caterpillar(const std::vector<RandomEffectSet>& sets, double level = 0.95);

/// @brief Draws each random-effect term's conditional modes against normal quantiles, with a line
///        through the quartiles.
/// @param sets Random-effect sets.
/// @return One panel per set.
/// @throws std::invalid_argument If there are no sets or a set has fewer than three groups.
/// @par Example
/// @code
/// const dm::stats::RandomEffectSet r{"(Intercept)", {"a", "b", "c", "d"}, {0.5, -0.5, 0.1, 0.2}, {}};
/// std::println("{}", dm::stats::plot_random_effects_qq({r}).panel_count()); // 1
/// @endcode
[[nodiscard]] graphics::RLayout plot_random_effects_qq(const std::vector<RandomEffectSet>& sets);

/// @brief Draws subject profiles: one panel per group with the observations, the group-specific
///        fit (with random effects) and the population fit (without them), joined in time order.
/// @param fit Fitted LMM.
/// @param time Time (or other x) of each row used in the fit.
/// @param time_name Axis label for @p time.
/// @param max_groups Most panels drawn; groups are chosen evenly across the sorted first random effect.
/// @return The layout.
/// @throws std::invalid_argument If @p time does not have one value per row.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("t", std::vector<double>{0, 1, 2, 0, 1, 2, 0, 1, 2});
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 8, 2, 3, 4});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c"});
/// const dm::stats::LMM m(d, "y ~ t + (1 | g)");
/// std::println("{}", dm::stats::plot_spaghetti(m, {0, 1, 2, 0, 1, 2, 0, 1, 2}, "t").panel_count()); // 3
/// @endcode
[[nodiscard]] graphics::RLayout plot_spaghetti(const LMM& fit, const std::vector<double>& time,
                                               const std::string& time_name, std::size_t max_groups = 12);

/// @brief Draws each group's unpooled least-squares random effect joined to its shrunken
///        conditional mode.
///
/// With one random effect, the two estimates are drawn on two rows against the effect value; with
/// two or more, the first two effects are drawn as a scatter with an arrow from each unpooled
/// estimate to its mode.
/// @param fit Fitted LMM.
/// @return The plot.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c"});
/// std::println("{}", dm::stats::plot_shrinkage(dm::stats::LMM(d, "y ~ 1 + (1 | g)")).title_text()); // Shrinkage of the group estimates
/// @endcode
/// @par References
/// - B. Efron and C. Morris (1975). "Data analysis using Stein's estimator and its generalizations".
///   JASA 70(350), 311–319. doi:10.1080/01621459.1975.10479864
[[nodiscard]] graphics::RPlot plot_shrinkage(const LMM& fit);

/// @brief Draws conditional residuals against conditional fitted values, marginal residuals against
///        marginal fitted values, and conditional residuals by group as box plots.
/// @param fit Fitted LMM.
/// @return A 1×3 layout.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c"});
/// std::println("{}", dm::stats::plot_mixed_residuals(dm::stats::LMM(d, "y ~ 1 + (1 | g)")).panel_count()); // 3
/// @endcode
[[nodiscard]] graphics::RLayout plot_mixed_residuals(const LMM& fit);

// ---------------------------------------------------------------- variance components

/// @brief Variance components with their shares of the total and intervals for the shares.
/// @par Example
/// @code
/// dm::stats::VarianceShares v;
/// std::println("{}", v.names.size()); // 0
/// @endcode
struct VarianceShares {
  std::vector<std::string> names; ///< Component names, residual last.
  std::vector<double> variances;  ///< Estimated variances.
  std::vector<double> shares;     ///< variance / total.
  std::vector<double> lower;      ///< Lower interval of each share (empty if unavailable).
  std::vector<double> upper;      ///< Upper interval of each share.
  double level{0.95};             ///< Interval level.
  std::string method;             ///< How the intervals were obtained.
};

/// @brief Variance shares of a linear mixed model with a single random intercept, with profile
///        likelihood intervals.
///
/// The intraclass correlation is \f$\rho=\theta^2/(1+\theta^2)\f$, a monotone function of the
/// relative standard deviation \f$\theta=\sigma_b/\sigma\f$, so the profile interval for
/// \f$\theta\f$ maps to an exact profile interval for \f$\rho\f$ (and for \f$1-\rho\f$).
/// For other random-effect structures the shares are given without intervals.
/// @param fit Fitted LMM.
/// @param level Interval level.
/// @return The shares.
/// @throws std::invalid_argument If the level is not in (0, 1).
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4, 8, 9, 7});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"});
/// const auto v = dm::stats::variance_shares(dm::stats::LMM(d, "y ~ 1 + (1 | g)"));
/// std::println("{}", v.lower[0] < v.shares[0] && v.shares[0] < v.upper[0]); // true
/// @endcode
/// @par References
/// - D. Bates, M. Mächler, B. Bolker and S. Walker (2015). "Fitting Linear Mixed-Effects Models
///   Using lme4". Journal of Statistical Software 67(1), section 5. doi:10.18637/jss.v067.i01
[[nodiscard]] VarianceShares variance_shares(const LMM& fit, double level = 0.95);

/// @brief Variance shares of a variance-components fit with parametric-bootstrap percentile
///        intervals: each replicate simulates from the fitted model and refits it.
/// @param fit The fit.
/// @param fixed_design Its fixed-effect design.
/// @param random_designs Its random-effect designs.
/// @param names Component names (one per random design; "residual" is appended).
/// @param bootstrap Replicates (0 for no intervals).
/// @param level Interval level.
/// @param seed Random seed.
/// @return The shares.
/// @throws std::invalid_argument If the names or designs do not match the fit.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(8, 1, 1.0), z(8, 2, 0.0);
/// for (std::size_t i = 0; i < 8; ++i) z(i, i / 4) = 1;
/// const std::vector<double> y{1, 2, 1.5, 2.2, 4, 5, 4.4, 5.1};
/// const auto fit = dm::stats::fit_variance_components(x, y, {z});
/// std::println("{}", dm::stats::variance_shares(fit, x, {z}, {"group"}).names.back()); // residual
/// @endcode
[[nodiscard]] VarianceShares variance_shares(const VarianceComponentsFit& fit,
                                             const linalg::DenseMatrix<double>& fixed_design,
                                             const std::vector<linalg::DenseMatrix<double>>& random_designs,
                                             const std::vector<std::string>& names, std::size_t bootstrap = 0,
                                             double level = 0.95, std::uint64_t seed = 1);

/// @brief Draws each variance component's share of the total variance as a horizontal bar with
///        its interval; with two components the subtitle gives the intraclass correlation.
/// @param shares Shares from variance_shares().
/// @return The plot.
/// @throws std::invalid_argument If @p shares is empty.
/// @par Example
/// @code
/// dm::stats::VarianceShares v{{"group", "residual"}, {1, 3}, {0.25, 0.75}, {0.1, 0.6}, {0.4, 0.9}, 0.95, "profile"};
/// std::println("{}", dm::stats::plot_variance_components(v).subtitle_text()); // intraclass correlation 0.25 [0.1, 0.4]; profile
/// @endcode
[[nodiscard]] graphics::RPlot plot_variance_components(const VarianceShares& shares);

// ---------------------------------------------------------------- covariance structures

/// @brief Draws a within-subject covariance matrix and its correlations as two heatmaps.
/// @param covariance Positive-diagonal covariance matrix.
/// @param labels Row labels (for example visit names); empty uses 1, 2, ...
/// @param title Overall title (prepended to the panel titles).
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the matrix is not square, a variance is not positive, or the labels do not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> v(2, 2, std::vector<double>{4, 1, 1, 1});
/// std::println("{}", dm::stats::plot_covariance_structure(v, {"v1", "v2"}).panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_covariance_structure(const linalg::DenseMatrix<double>& covariance,
                                                          const std::vector<std::string>& labels = {},
                                                          const std::string& title = "Within-subject");

// ---------------------------------------------------------------- means over time

/// @brief Adjusted means by arm and visit with standard errors, and each arm's difference from a
///        reference arm.
/// @par Example
/// @code
/// dm::stats::MeansOverTime m;
/// std::println("{}", m.arms.size()); // 0
/// @endcode
struct MeansOverTime {
  std::vector<std::string> arms;            ///< Arm names.
  std::vector<std::string> visits;          ///< Visit names.
  std::vector<std::vector<double>> means;   ///< means[arm][visit].
  std::vector<std::vector<double>> se;      ///< Standard errors of the means.
  std::size_t reference{0};                 ///< Reference arm for the differences.
  std::vector<std::vector<double>> difference;    ///< difference[arm][visit], arm − reference.
  std::vector<std::vector<double>> difference_se; ///< Their standard errors.
};

/// @brief Means over time from an MMRM fitted with a cell-means design: one indicator column per
///        arm × visit cell, arm-major (all visits of arm 0, then arm 1, ...).
/// @param fit MMRM fit with that design.
/// @param arms Arm names.
/// @param visits Visit names.
/// @param reference Reference arm.
/// @return Means, SEs and differences from the reference with SEs from the fixed-effect covariance.
/// @throws std::invalid_argument If the fit does not have arms × visits coefficients.
/// @par Example
/// @code
/// dm::stats::MMRMFit f;
/// f.coefficients = {1, 2, 1.5, 3};
/// f.covariance = dm::linalg::DenseMatrix<double>(4, 4, 0.0);
/// for (std::size_t i = 0; i < 4; ++i) f.covariance(i, i) = 0.04;
/// const auto m = dm::stats::mmrm_cell_means(f, {"placebo", "drug"}, {"wk1", "wk2"});
/// std::println("{} {:.3f}", m.difference[1][1], m.difference_se[1][1]); // 1 0.283
/// @endcode
/// @par References
/// - C. H. Mallinckrodt, P. W. Lane, D. Schnell, Y. Peng and J. P. Mancuso (2008). "Recommendations
///   for the primary analysis of continuous endpoints in longitudinal clinical trials". Drug
///   Information Journal 42(4), 303–319. doi:10.1177/009286150804200402
[[nodiscard]] MeansOverTime mmrm_cell_means(const MMRMFit& fit, const std::vector<std::string>& arms,
                                            const std::vector<std::string>& visits, std::size_t reference = 0);

/// @brief Draws adjusted means by arm across visits with intervals, and the differences from the
///        reference arm with intervals and a zero line.
/// @param means Means from mmrm_cell_means() or elsewhere.
/// @param level Interval level.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the shapes are inconsistent or the level is not in (0, 1).
/// @par Example
/// @code
/// dm::stats::MeansOverTime m{{"placebo", "drug"}, {"wk1", "wk2"}, {{1, 2}, {1.5, 3}}, {{.2, .2}, {.2, .2}}, 0,
///                            {{0, 0}, {.5, 1}}, {{0, 0}, {.28, .28}}};
/// std::println("{}", dm::stats::plot_means_over_time(m).panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_means_over_time(const MeansOverTime& means, double level = 0.95);

// ---------------------------------------------------------------- profile zeta

/// @brief Signed-root profiles of an LMM's relative covariance parameters \f$\theta\f$, and the
///        profile deviance over each pair.
/// @par Example
/// @code
/// dm::stats::ZetaProfile z;
/// std::println("{}", z.names.size()); // 0
/// @endcode
struct ZetaProfile {
  std::vector<std::string> names;              ///< Parameter names.
  std::vector<double> estimates;               ///< Estimates.
  std::vector<std::vector<double>> values;     ///< Grid of each parameter.
  std::vector<std::vector<double>> zeta;       ///< \f$\zeta=\mathrm{sign}(\theta-\hat\theta)\sqrt{d(\theta)-d(\hat\theta)}\f$ on each grid.
  /// For each pair (i < j), in order (0,1), (0,2), ..., the grids and the root profile deviance
  /// \f$\sqrt{d-\hat d}\f$ with the other parameters minimized.
  struct Pair {
    std::size_t first, second;                 ///< Parameter indices.
    std::vector<double> x, y;                  ///< Grids.
    std::vector<std::vector<double>> root;     ///< root[i][j] at (x[i], y[j]).
  };
  std::vector<Pair> pairs;                     ///< Pairwise profiles.
};

/// @brief Profiles the deviance of an LMM over each relative covariance parameter, minimizing over
///        the others, and over each pair of parameters.
///
/// For a single random intercept \f$\theta=\sigma_b/\sigma\f$. With several random effects the
/// parameters are the entries of the relative Cholesky factor \f$\Lambda\f$, as LMM::theta().
/// @param fit Fitted LMM.
/// @param points Grid points per parameter.
/// @param pair_points Grid points per axis of each pairwise profile (0 skips the pairs).
/// @return The profiles.
/// @throws std::invalid_argument If @p points is below five.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4, 8, 9, 7});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"});
/// const auto z = dm::stats::profile_lmm(dm::stats::LMM(d, "y ~ 1 + (1 | g)"));
/// std::println("{}", z.zeta[0].front() < 0 && z.zeta[0].back() > 0); // true
/// @endcode
/// @par References
/// - D. Bates, M. Mächler, B. Bolker and S. Walker (2015). "Fitting Linear Mixed-Effects Models
///   Using lme4". Journal of Statistical Software 67(1), section 5.1. doi:10.18637/jss.v067.i01
[[nodiscard]] ZetaProfile profile_lmm(const LMM& fit, std::size_t points = 25, std::size_t pair_points = 21);

/// @brief Draws profile zeta plots (zeta against each parameter, with the straight line a
///        quadratic deviance would give) and pairwise profile contours at joint 50–99% levels.
/// @param profile Profiles from profile_lmm().
/// @return The layout.
/// @throws std::invalid_argument If the profile is empty.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("y", std::vector<double>{1, 2, 3, 5, 6, 7, 2, 3, 4, 8, 9, 7});
/// d.add_column("g", std::vector<std::string>{"a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"});
/// std::println("{}", dm::stats::plot_zeta(dm::stats::profile_lmm(dm::stats::LMM(d, "y ~ 1 + (1 | g)"))).panel_count()); // 1
/// @endcode
[[nodiscard]] graphics::RLayout plot_zeta(const ZetaProfile& profile);

// ---------------------------------------------------------------- panels and repeated measures

/// @brief Draws a two-way fixed-effects panel fit: the estimated unit effects sorted with their
///        spread, and the within-unit against between-unit standard deviation of the outcome and
///        each predictor.
/// @param fit Panel fit.
/// @param outcome Outcome in row order.
/// @param predictors Predictors in row order.
/// @param unit Unit label of each row.
/// @param names Outcome name followed by the predictor names.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 1, std::vector<double>{1, 2, 3, 2, 3, 5});
/// const std::vector<double> y{2, 4, 6, 5, 7, 11};
/// const std::vector<std::int64_t> unit{1, 1, 1, 2, 2, 2}, time{1, 2, 3, 1, 2, 3};
/// const auto fit = dm::stats::fit_two_way_fixed_effects(x, y, unit, time);
/// std::println("{}", dm::stats::plot_panel_effects(fit, y, x, unit, {"y", "x"}).panel_count()); // 2
/// @endcode
/// @par References
/// - J. M. Wooldridge (2010). Econometric Analysis of Cross Section and Panel Data, 2nd ed. MIT Press, chapter 10.
[[nodiscard]] graphics::RLayout plot_panel_effects(const PanelFixedEffectsFit& fit, const std::vector<double>& outcome,
                                                   const linalg::DenseMatrix<double>& predictors,
                                                   const std::vector<std::int64_t>& unit,
                                                   const std::vector<std::string>& names);

/// @brief Draws a one-way repeated-measures design: each subject's profile across conditions, and
///        the condition means with Cousineau–Morey within-subject intervals. The subtitle gives
///        the Greenhouse–Geisser sphericity estimate and the corrected test.
/// @param response Subjects × conditions.
/// @param conditions Condition names.
/// @param level Interval level.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the names do not match or there are fewer than two subjects or conditions.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> y(4, 3, std::vector<double>{1, 2, 4, 2, 3, 4, 1, 3, 5, 3, 3, 6});
/// std::println("{}", dm::stats::plot_repeated_measures(y, {"a", "b", "c"}).panel_count()); // 2
/// @endcode
/// @par References
/// - R. D. Morey (2008). "Confidence intervals from normalized data: a correction to Cousineau
///   (2005)". Tutorials in Quantitative Methods for Psychology 4(2), 61–64. doi:10.20982/tqmp.04.2.p061
/// - S. W. Greenhouse and S. Geisser (1959). "On methods in the analysis of profile data".
///   Psychometrika 24(2), 95–112. doi:10.1007/BF02289823
[[nodiscard]] graphics::RLayout plot_repeated_measures(const linalg::DenseMatrix<double>& response,
                                                       const std::vector<std::string>& conditions, double level = 0.95);

} // namespace datamunge::stats
