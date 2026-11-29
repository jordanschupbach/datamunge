#pragma once
/// @file linear_model_plots.hpp
/// @brief Figures for linear models: coefficients, term diagnostics, influence, effects,
///        transformations, robust, quantile, segmented, nonlinear and isotonic fits,
///        method comparison, ANOVA and designed experiments.

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/isotonic_regression.hpp>
#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/line_regression.hpp>
#include <datamunge/stats/nonlinear_least_squares.hpp>
#include <datamunge/stats/quantile_regression.hpp>
#include <datamunge/stats/response_surface.hpp>
#include <datamunge/stats/robust_regression.hpp>
#include <datamunge/stats/segmented_regression.hpp>

#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief One coefficient estimate with its confidence interval.
/// @par Example
/// @code
/// const dm::stats::CoefficientEstimate c{"x", 2.0, 1.5, 2.5};
/// std::println("{}", c.upper - c.lower); // 1
/// @endcode
struct CoefficientEstimate {
  std::string term;  ///< Coefficient name.
  double estimate;   ///< Point estimate.
  double lower;      ///< Lower confidence limit.
  double upper;      ///< Upper confidence limit.
};

/// @brief The coefficients of one fitted model, labelled for a coefficient plot.
/// @par Example
/// @code
/// const dm::stats::CoefficientSet s{"model", {{"x", 2.0, 1.5, 2.5}}};
/// std::println("{}", s.terms.size()); // 1
/// @endcode
struct CoefficientSet {
  std::string model;                       ///< Model label for the legend.
  std::vector<CoefficientEstimate> terms;  ///< Coefficients in display order.
};

/// @brief Extracts a fitted linear model's coefficients with t confidence intervals.
/// @param fit Fitted model.
/// @param model Label for the legend.
/// @param level Confidence level in (0, 1).
/// @param intercept Keep the intercept (it is often on a different scale).
/// @return The labelled coefficients in model order.
/// @throws std::invalid_argument If @p level is outside (0, 1).
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto s = dm::stats::coefficient_set(dm::stats::LM(mt, "mpg ~ wt"), "wt only");
/// std::println("{} {:.2f}", s.terms[0].term, s.terms[0].estimate); // wt -5.34
/// @endcode
/// @see plot_coefficients()
[[nodiscard]] CoefficientSet coefficient_set(const LM& fit, std::string model = "model", double level = 0.95,
                                             bool intercept = false);

/// @brief Dot-and-whisker plot of coefficient estimates for one or several models.
///
/// Each term is a row; each model is a coloured point with its interval, offset vertically
/// so several models can be compared term by term. A vertical line marks zero.
/// @param models Coefficient sets; a term missing from a model is skipped for that model.
/// @return The plot; term order follows first appearance.
/// @throws std::invalid_argument If there are no models or no terms.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto p = dm::stats::plot_coefficients({dm::stats::coefficient_set(dm::stats::LM(mt, "mpg ~ wt + hp"))});
/// std::println("{}", p.title_text()); // Coefficient estimates
/// @endcode
/// @par References
/// - Kastellec and Leoni (2007), "Using graphs instead of tables in political science",
///   Perspectives on Politics 5(4), 755–771. doi:10.1017/S1537592707072209
/// @see coefficient_set()
[[nodiscard]] graphics::RPlot plot_coefficients(const std::vector<CoefficientSet>& models);

/// @brief The response and the predictors of a linear model as a design matrix.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto d = dm::stats::model_design(dm::stats::LM(mt, "mpg ~ wt"), mt);
/// std::println("{} {}", d.rows.size(), d.names[1]); // 32 wt
/// @endcode
struct ModelDesign {
  std::vector<std::vector<double>> rows;  ///< One design row per fitted observation.
  std::vector<double> response;           ///< Response for each row.
  std::vector<std::string> names;         ///< Coefficient names, intercept first when present.
};

/// @brief Rebuilds the design matrix and response that a linear model was fitted to.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @return Rows, response and coefficient names.
/// @throws std::invalid_argument If the fit is weighted or the rebuilt design does not match the fit.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// std::println("{}", dm::stats::model_design(dm::stats::LM(mt, "mpg ~ wt + hp"), mt).names.size()); // 3
/// @endcode
/// @see added_variables(), influence_measures()
[[nodiscard]] ModelDesign model_design(const LM& fit, const dstruct::DataFrame& data);

/// @brief The two residual vectors of one added-variable (partial regression) plot.
/// @par Example
/// @code
/// const dm::stats::AddedVariable a{"x", {1, -1}, {2, -2}, 2.0};
/// std::println("{}", a.slope); // 2
/// @endcode
struct AddedVariable {
  std::string term;                ///< Coefficient name.
  std::vector<double> x_residual;  ///< Residuals of the term's column regressed on the other columns.
  std::vector<double> y_residual;  ///< Residuals of the response regressed on the other columns.
  double slope;                    ///< Least-squares slope through the origin, equal to the coefficient.
};

/// @brief Added-variable residuals for every non-intercept coefficient.
///
/// By the Frisch–Waugh–Lovell theorem the slope of each plot equals the term's coefficient
/// in the full model and its residuals equal the full model's residuals.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @return One entry per non-intercept coefficient.
/// @throws std::invalid_argument If the model has no non-intercept coefficient.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto av = dm::stats::added_variables(dm::stats::LM(mt, "mpg ~ wt + hp"), mt);
/// std::println("{} {:.3f}", av[1].term, av[1].slope); // hp -0.032
/// @endcode
/// @par References
/// - Cook and Weisberg (1982), Residuals and Influence in Regression, Chapman & Hall, §2.3.2.
/// @see plot_added_variables()
[[nodiscard]] std::vector<AddedVariable> added_variables(const LM& fit, const dstruct::DataFrame& data);

/// @brief Draws an added-variable plot for every non-intercept coefficient.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @return A layout with one panel per coefficient, each with its least-squares line.
/// @throws std::invalid_argument As added_variables().
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// std::println("{}", dm::stats::plot_added_variables(dm::stats::LM(mt, "mpg ~ wt + hp"), mt).panel_count()); // 2
/// @endcode
/// @see added_variables()
[[nodiscard]] graphics::RLayout plot_added_variables(const LM& fit, const dstruct::DataFrame& data);

/// @brief Partial residuals of one numeric predictor.
/// @par Example
/// @code
/// const dm::stats::PartialResiduals r{"x", {0, 1}, {0.1, 0.9}, 1.0};
/// std::println("{}", r.x.size()); // 2
/// @endcode
struct PartialResiduals {
  std::string term;              ///< Coefficient name.
  std::vector<double> x;         ///< The predictor's design column.
  std::vector<double> partial;   ///< Residual plus the term's component \f$b_j x_j\f$.
  double slope;                  ///< The coefficient \f$b_j\f$.
};

/// @brief Partial residuals for every numeric main-effect coefficient.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @return One entry per coefficient that is a plain numeric column.
/// @throws std::invalid_argument If no coefficient is a plain numeric column.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto r = dm::stats::partial_residuals(dm::stats::LM(mt, "mpg ~ wt + hp"), mt);
/// std::println("{} {:.2f}", r[0].term, r[0].slope); // wt -3.88
/// @endcode
/// @par References
/// - Larsen and McCleary (1972), "The use of partial residual plots in regression analysis",
///   Technometrics 14(3), 781–790. doi:10.1080/00401706.1972.10488966
/// @see plot_component_residuals()
[[nodiscard]] std::vector<PartialResiduals> partial_residuals(const LM& fit, const dstruct::DataFrame& data);

/// @brief Component-plus-residual plots with the linear component and a lowess smooth.
///
/// Curvature of the smooth away from the straight component line suggests that the
/// predictor enters the mean nonlinearly.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @return A layout with one panel per numeric main-effect coefficient.
/// @throws std::invalid_argument As partial_residuals().
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// std::println("{}", dm::stats::plot_component_residuals(dm::stats::LM(mt, "mpg ~ wt + hp"), mt).panel_count()); // 2
/// @endcode
/// @see partial_residuals()
[[nodiscard]] graphics::RLayout plot_component_residuals(const LM& fit, const dstruct::DataFrame& data);

/// @brief Case-deletion influence statistics of a linear model.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto m = dm::stats::influence_measures(dm::stats::LM(mt, "mpg ~ wt"), mt);
/// std::println("{} {}", m.leverage.size(), m.dfbetas[0].size()); // 32 2
/// @endcode
struct InfluenceMeasures {
  std::vector<double> leverage;      ///< Hat values \f$h_i\f$.
  std::vector<double> studentized;   ///< Externally studentized residuals.
  std::vector<double> cooks;         ///< Cook's distances.
  std::vector<double> dffits;        ///< DFFITS, \f$t_i\sqrt{h_i/(1-h_i)}\f$.
  std::vector<std::vector<double>> dfbetas;  ///< dfbetas[i][j]: scaled change in coefficient j when case i is deleted.
  std::vector<std::string> names;    ///< Coefficient names.
  std::vector<std::string> labels;   ///< Case labels (row numbers from 1 unless given).
};

/// @brief Computes leverage, studentized residuals, Cook's distance, DFFITS and DFBETAS.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @param labels Optional case labels, one per fitted row; empty uses row numbers from 1.
/// @return The statistics in fitted-row order.
/// @throws std::invalid_argument If @p labels has the wrong length or the model has no residual df.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto fit = dm::stats::LM(mt, "mpg ~ wt");
/// const auto m = dm::stats::influence_measures(fit, mt);
/// std::println("{:.4f} {:.4f}", m.cooks[16], fit.cooks_distance()[16]); // 0.5319 0.5319
/// @endcode
/// @par References
/// - Belsley, Kuh and Welsch (1980), Regression Diagnostics, Wiley. doi:10.1002/0471725153
/// - R `influence.measures()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/influence.measures.html
/// @see plot_influence_index(), plot_influence_bubble()
[[nodiscard]] InfluenceMeasures influence_measures(const LM& fit, const dstruct::DataFrame& data,
                                                   std::vector<std::string> labels = {});

/// @brief Index plots of the influence statistics with their conventional cut-offs.
///
/// Panels: Cook's distance (cut-off \f$4/n\f$), DFFITS (\f$\pm2\sqrt{p/n}\f$), leverage
/// (\f$2p/n\f$), studentized residuals (\f$\pm2\f$) and DFBETAS of every coefficient
/// (\f$\pm2/\sqrt n\f$). Cases beyond a cut-off are labelled.
/// @param m Statistics from influence_measures().
/// @return The layout.
/// @throws std::invalid_argument If @p m is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto m = dm::stats::influence_measures(dm::stats::LM(mt, "mpg ~ wt"), mt);
/// std::println("{}", dm::stats::plot_influence_index(m).panel_count()); // 6
/// @endcode
/// @see influence_measures()
[[nodiscard]] graphics::RLayout plot_influence_index(const InfluenceMeasures& m);

/// @brief Studentized residuals against leverage, with circle area proportional to Cook's distance.
/// @param m Statistics from influence_measures().
/// @return The plot with reference lines at \f$\pm2\f$, \f$2p/n\f$ and \f$3p/n\f$.
/// @throws std::invalid_argument If @p m is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto m = dm::stats::influence_measures(dm::stats::LM(mt, "mpg ~ wt"), mt);
/// std::println("{}", dm::stats::plot_influence_bubble(m).title_text()); // Influence plot
/// @endcode
/// @par References
/// - Fox and Weisberg (2019), An R Companion to Applied Regression, 3rd ed., Sage, §8.3 (`car::influencePlot`).
/// @see influence_measures()
[[nodiscard]] graphics::RPlot plot_influence_bubble(const InfluenceMeasures& m);

/// @brief Fitted means for one predictor, averaged over the others.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto e = dm::stats::effect(dm::stats::LM(mt, "mpg ~ wt + hp"), mt, "wt");
/// std::println("{} {}", e.categorical, e.x.size()); // false 50
/// @endcode
struct EffectCurve {
  std::string term;                 ///< Predictor column.
  bool categorical{false};          ///< True for a factor: x holds 0, 1, ... and levels the labels.
  std::vector<double> x;            ///< Predictor values, or level positions.
  std::vector<std::string> levels;  ///< Factor levels (empty for a numeric predictor).
  std::vector<double> estimate;     ///< Marginal mean at each value.
  std::vector<double> lower;        ///< Lower pointwise confidence limit.
  std::vector<double> upper;        ///< Upper pointwise confidence limit.
  std::string response;             ///< Response name.
};

/// @brief Computes the effect of one predictor on a linear model's mean.
///
/// Builds a reference grid that sets the predictor to each value, other numeric predictors
/// to their means and crosses every level of the other factors with equal weight (the
/// estimated-marginal-means convention), and averages the predictions with
/// LM::estimated_marginal_means().
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @param column Predictor column used by the formula.
/// @param level Confidence level.
/// @param points Grid size for a numeric predictor.
/// @return The curve or the level means.
/// @throws std::invalid_argument If @p column is not a predictor of the model.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto e = dm::stats::effect(dm::stats::LM(mt, "mpg ~ wt + hp"), mt, "hp", 0.95, 2);
/// std::println("{:.2f}", e.estimate[0] - e.estimate[1]); // 8.99
/// @endcode
/// @par References
/// - Fox (2003), "Effect displays in R for generalised linear models", Journal of Statistical
///   Software 8(15). doi:10.18637/jss.v008.i15
/// @see plot_effect(), plot_effects()
[[nodiscard]] EffectCurve effect(const LM& fit, const dstruct::DataFrame& data, const std::string& column,
                                 double level = 0.95, std::size_t points = 50);

/// @brief Draws an effect curve with its band, or level means with intervals.
/// @param e Effect from effect().
/// @return The plot.
/// @throws std::invalid_argument If @p e is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto e = dm::stats::effect(dm::stats::LM(mt, "mpg ~ wt"), mt, "wt");
/// std::println("{}", dm::stats::plot_effect(e).title_text()); // Effect of wt
/// @endcode
/// @see effect()
[[nodiscard]] graphics::RPlot plot_effect(const EffectCurve& e);

/// @brief Effect plots for every predictor column of a linear model.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @param level Confidence level.
/// @return One panel per predictor column.
/// @throws std::invalid_argument As effect().
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// std::println("{}", dm::stats::plot_effects(dm::stats::LM(mt, "mpg ~ wt + hp"), mt).panel_count()); // 2
/// @endcode
/// @see effect()
[[nodiscard]] graphics::RLayout plot_effects(const LM& fit, const dstruct::DataFrame& data, double level = 0.95);

/// @brief Interaction plot: marginal means of a linear model over one predictor, one trace per level of a factor.
///
/// A numeric @p x gives fitted lines with bands; a factor @p x gives cell means joined by
/// lines with intervals. Non-parallel traces show an interaction.
/// @param fit Fitted model.
/// @param data The frame it was fitted on.
/// @param x Predictor on the horizontal axis.
/// @param trace Factor whose levels give the traces.
/// @param level Confidence level.
/// @return The plot.
/// @throws std::invalid_argument If @p trace is not a factor of the model or @p x is not a predictor.
/// @par Example
/// @code
/// const auto tg = dm::datasets::tooth_growth();
/// const auto p = dm::stats::plot_interaction(dm::stats::LM(tg, "len ~ supp * dose"), tg, "dose", "supp");
/// std::println("{}", p.title_text()); // Interaction of dose and supp
/// @endcode
/// @par References
/// - Montgomery (2017), Design and Analysis of Experiments, 9th ed., Wiley, §5.3.
/// @see effect()
[[nodiscard]] graphics::RPlot plot_interaction(const LM& fit, const dstruct::DataFrame& data, const std::string& x,
                                               const std::string& trace, double level = 0.95);

/// @brief Estimated marginal means of a factor with intervals, comparison arrows and adjusted p-values.
/// @par Example
/// @code
/// const auto pg = dm::datasets::iris();
/// const auto c = dm::stats::marginal_means_comparison(dm::stats::LM(pg, "Sepal.Length ~ Species"), pg, "Species");
/// std::println("{} {}", c.levels.size(), c.p_values.size()); // 3 3
/// @endcode
struct MarginalMeansComparison {
  std::string factor;                    ///< Factor column.
  std::vector<std::string> levels;       ///< Levels in sorted order.
  std::vector<double> estimate;          ///< Marginal means.
  std::vector<double> lower;             ///< Lower pointwise confidence limits.
  std::vector<double> upper;             ///< Upper pointwise confidence limits.
  std::vector<double> arrow;             ///< Comparison-arrow half lengths.
  std::vector<std::vector<double>> p_values;  ///< Bonferroni-adjusted pairwise p-values (1 on the diagonal).
  double level{0.95};                    ///< Confidence level.
};

/// @brief Computes marginal means of one factor and all pairwise comparisons.
///
/// Comparison arrows have half lengths \f$L_i\f$ chosen by least squares so that
/// \f$L_i+L_j\f$ approximates the Bonferroni half-width of each pairwise difference: two
/// arrows overlap roughly when the difference is not significant.
/// @param fit Fitted model containing @p factor.
/// @param data The frame it was fitted on.
/// @param factor Factor column.
/// @param level Confidence level.
/// @return The means, arrows and adjusted p-values.
/// @throws std::invalid_argument If @p factor is not a factor of the model or has fewer than two levels.
/// @par Example
/// @code
/// const auto pg = dm::datasets::iris();
/// const auto c = dm::stats::marginal_means_comparison(dm::stats::LM(pg, "Sepal.Length ~ Species"), pg, "Species");
/// std::println("{} {:.3f}", c.levels[2], c.p_values[1][2]); // virginica 0.000
/// @endcode
/// @par References
/// - Lenth, emmeans vignette "Comparisons and contrasts": https://cran.r-project.org/web/packages/emmeans/vignettes/comparisons.html
/// @see plot_marginal_means()
[[nodiscard]] MarginalMeansComparison marginal_means_comparison(const LM& fit, const dstruct::DataFrame& data,
                                                                const std::string& factor, double level = 0.95);

/// @brief Draws marginal means with intervals (bars) and comparison arrows (red).
/// @param c Comparison from marginal_means_comparison().
/// @return The plot.
/// @throws std::invalid_argument If @p c is empty.
/// @par Example
/// @code
/// const auto pg = dm::datasets::iris();
/// const auto c = dm::stats::marginal_means_comparison(dm::stats::LM(pg, "Sepal.Length ~ Species"), pg, "Species");
/// std::println("{}", dm::stats::plot_marginal_means(c).title_text()); // Estimated marginal means of Species
/// @endcode
/// @see marginal_means_comparison()
[[nodiscard]] graphics::RPlot plot_marginal_means(const MarginalMeansComparison& c);

/// @brief Profile log-likelihood of the Box–Cox transformation parameter.
/// @par Example
/// @code
/// const dm::stats::BoxCoxProfile b{{0, 1}, {-1, -2}, 0, -0.5, 0.5, 1.92};
/// std::println("{}", b.lambda.size()); // 2
/// @endcode
struct BoxCoxProfile {
  std::vector<double> lambda;          ///< Grid of transformation parameters.
  std::vector<double> log_likelihood;  ///< Profile log-likelihood at each value.
  double estimate;                     ///< Maximizing λ.
  double lower;                        ///< Lower confidence limit (NaN if outside the grid).
  double upper;                        ///< Upper confidence limit (NaN if outside the grid).
  double cutoff;                       ///< Drop from the maximum that defines the interval.
};

/// @brief Profiles the Box–Cox log-likelihood of a linear model's response.
/// @param fit Fitted model with a positive response.
/// @param data The frame it was fitted on.
/// @param low Smallest λ.
/// @param high Largest λ.
/// @param points Grid size (at least 3).
/// @param level Confidence level of the likelihood-ratio interval.
/// @return The profile; the estimate is refined by parabolic interpolation.
/// @throws std::invalid_argument If a response is not positive or the grid is invalid.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto b = dm::stats::box_cox_profile(dm::stats::LM(mt, "mpg ~ wt + hp"), mt);
/// std::println("{:.1f}", b.estimate); // -0.1
/// @endcode
/// @par References
/// - Box and Cox (1964), "An analysis of transformations", JRSS B 26(2), 211–252.
///   doi:10.1111/j.2517-6161.1964.tb00553.x
/// - R `MASS::boxcox()`: https://cran.r-project.org/package=MASS
/// @see plot_box_cox()
[[nodiscard]] BoxCoxProfile box_cox_profile(const LM& fit, const dstruct::DataFrame& data, double low = -2,
                                            double high = 2, std::size_t points = 101, double level = 0.95);

/// @brief Draws a Box–Cox profile with its maximum and interval.
/// @param b Profile from box_cox_profile().
/// @return The plot.
/// @throws std::invalid_argument If @p b is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto b = dm::stats::box_cox_profile(dm::stats::LM(mt, "mpg ~ wt"), mt);
/// std::println("{}", dm::stats::plot_box_cox(b).title_text()); // Box–Cox profile
/// @endcode
/// @see box_cox_profile()
[[nodiscard]] graphics::RPlot plot_box_cox(const BoxCoxProfile& b);

/// @brief Spread–level fit of absolute studentized residuals against fitted values on log scales.
/// @par Example
/// @code
/// const dm::stats::SpreadLevel s{{0, 1}, {0, 0.5}, 0.0, 0.5, 0.5};
/// std::println("{}", s.power); // 0.5
/// @endcode
struct SpreadLevel {
  std::vector<double> log_fitted;        ///< log of positive fitted values.
  std::vector<double> log_abs_residual;  ///< log of absolute studentized residuals.
  double intercept;                      ///< Least-squares intercept.
  double slope;                          ///< Least-squares slope b.
  double power;                          ///< Suggested variance-stabilizing power 1 − b.
};

/// @brief Fits the spread–level line of a linear model.
/// @param fit Fitted model; cases with nonpositive fitted values or zero residuals are dropped.
/// @return The points and the fitted line.
/// @throws std::invalid_argument If fewer than three cases remain.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// std::println("{:.2f}", dm::stats::spread_level(dm::stats::LM(mt, "mpg ~ wt + hp")).power); // 0.62
/// @endcode
/// @par References
/// - Tukey (1977), Exploratory Data Analysis, Addison-Wesley, ch. 3.
/// - Fox and Weisberg (2019), An R Companion to Applied Regression, 3rd ed., §8.5 (`car::spreadLevelPlot`).
/// @see plot_spread_level()
[[nodiscard]] SpreadLevel spread_level(const LM& fit);

/// @brief Draws the spread–level plot with its line and suggested power.
/// @param s Fit from spread_level().
/// @return The plot.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto p = dm::stats::plot_spread_level(dm::stats::spread_level(dm::stats::LM(mt, "mpg ~ wt")));
/// std::println("{}", p.title_text()); // Spread–level plot
/// @endcode
/// @see spread_level()
[[nodiscard]] graphics::RPlot plot_spread_level(const SpreadLevel& s);

/// @brief Autocorrelation function of ordered residuals with the Durbin–Watson statistic.
///
/// Draws the sample ACF at lags 1..@p max_lag with \f$\pm1.96/\sqrt n\f$ bounds; the subtitle
/// reports \f$d=\sum(e_t-e_{t-1})^2/\sum e_t^2\f$ and, when given, its p-value.
/// @param residuals Residuals in time or sequence order.
/// @param max_lag Largest lag; 0 uses \f$\min(n-1, 10\log_{10}n)\f$.
/// @param durbin_watson_p p-value to report, for example from LM::durbin_watson(); NaN omits it.
/// @return The plot.
/// @throws std::invalid_argument If fewer than three residuals are given.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_residual_acf({1, -1, 1, -1, 1, -1});
/// std::println("{}", p.subtitle_text()); // Durbin–Watson d = 3.333
/// @endcode
/// @par References
/// - Durbin and Watson (1950), "Testing for serial correlation in least squares regression I",
///   Biometrika 37, 409–428. doi:10.1093/biomet/37.3-4.409
/// @see LM::durbin_watson(), LM::breusch_godfrey()
[[nodiscard]] graphics::RPlot plot_residual_acf(const std::vector<double>& residuals, std::size_t max_lag = 0,
                                                double durbin_watson_p = std::numeric_limits<double>::quiet_NaN());

/// @brief Robustness weights and the residual-versus-distance classification of a robust fit.
/// @par Example
/// @code
/// dm::stats::RobustDiagnostics d;
/// std::println("{}", d.residual_cutoff); // 2.5
/// @endcode
struct RobustDiagnostics {
  std::vector<double> weights;                ///< Final IRLS weights.
  std::vector<double> standardized_residuals; ///< Residuals divided by the robust scale.
  std::vector<double> robust_distances;       ///< Predictor distances from the MCD location and scatter.
  double residual_cutoff{2.5};                ///< |standardized residual| cut-off.
  double distance_cutoff{0.0};                ///< \f$\sqrt{\chi^2_{p,0.975}}\f$.
  std::vector<std::size_t> outliers;          ///< Rows beyond the residual cut-off.
  std::vector<std::size_t> leverage_points;   ///< Rows beyond the distance cut-off.
};

/// @brief Classifies a robust regression's cases as outliers and leverage points.
/// @param fit Robust fit.
/// @param predictors Predictor matrix without an intercept column, one row per case.
/// @return Weights, standardized residuals and robust distances.
/// @throws std::invalid_argument If the sizes disagree, the predictors have no column or the robust scale is zero.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(8, 1), X(8, 2, 1.0);
/// std::vector<double> y;
/// for (std::size_t i = 0; i < 8; ++i) x(i, 0) = X(i, 1) = i, y.push_back(i == 7 ? 30 : 2 * i + (i % 2 ? 0.3 : -0.3));
/// const auto d = dm::stats::robust_diagnostics(dm::stats::robust_regression(X, y), x);
/// std::println("{}", d.outliers.back()); // 7
/// @endcode
/// @par References
/// - Rousseeuw and van Zomeren (1990), "Unmasking multivariate outliers and leverage points",
///   JASA 85(411), 633–639. doi:10.1080/01621459.1990.10474920
/// @see plot_robust_diagnostics(), minimum_covariance_determinant()
[[nodiscard]] RobustDiagnostics robust_diagnostics(const RobustRegressionResult& fit,
                                                   const linalg::DenseMatrix<double>& predictors);

/// @brief Draws robustness weights against case index, and standardized residuals against robust distances.
/// @param d Diagnostics from robust_diagnostics().
/// @param labels Optional case labels for flagged points; empty uses row numbers from 1.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p d is empty.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(8, 1), X(8, 2, 1.0);
/// std::vector<double> y;
/// for (std::size_t i = 0; i < 8; ++i) x(i, 0) = X(i, 1) = i, y.push_back(i == 7 ? 30 : 2 * i + (i % 2 ? 0.3 : -0.3));
/// const auto d = dm::stats::robust_diagnostics(dm::stats::robust_regression(X, y), x);
/// std::println("{}", dm::stats::plot_robust_diagnostics(d).panel_count()); // 2
/// @endcode
/// @see robust_diagnostics()
[[nodiscard]] graphics::RLayout plot_robust_diagnostics(const RobustDiagnostics& d,
                                                        const std::vector<std::string>& labels = {});

/// @brief Draws each quantile-regression coefficient against the quantile level.
///
/// Each panel shows the coefficient path with its confidence band and, when @p ols is given,
/// the least-squares estimate with its interval as horizontal lines.
/// @param process Quantile process from quantile_process().
/// @param ols Optional least-squares fit with the same coefficients.
/// @return One panel per coefficient.
/// @throws std::invalid_argument If @p process is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto q = dm::stats::quantile_process(mt, "mpg ~ wt", {0.25, 0.5, 0.75});
/// std::println("{}", dm::stats::plot_quantile_process(q).panel_count()); // 2
/// @endcode
/// @par References
/// - Koenker (2005), Quantile Regression, Cambridge University Press, §2.4. doi:10.1017/CBO9780511754098
/// @see quantile_process(), plot_quantile_fan()
[[nodiscard]] graphics::RLayout plot_quantile_process(const QuantileProcess& process, const LM* ols = nullptr);

/// @brief Draws fitted regression quantile lines of one predictor over the data.
/// @param data Frame holding the two columns.
/// @param response Response column.
/// @param predictor Numeric predictor column.
/// @param quantiles Quantile levels in (0, 1).
/// @return The plot, with the least-squares line dashed for reference.
/// @throws std::invalid_argument If @p quantiles is empty.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const auto p = dm::stats::plot_quantile_fan(mt, "mpg", "wt", {0.1, 0.5, 0.9});
/// std::println("{}", p.title_text()); // Regression quantiles of mpg on wt
/// @endcode
/// @see QuantileRegression, plot_quantile_process()
[[nodiscard]] graphics::RPlot plot_quantile_fan(const dstruct::DataFrame& data, const std::string& response,
                                                const std::string& predictor, const std::vector<double>& quantiles);

/// @brief Draws a segmented (broken-line) fit with breakpoints and their intervals.
/// @param x Predictor values used in the fit.
/// @param y Responses used in the fit.
/// @param fit Result of segmented_regression().
/// @return The plot.
/// @throws std::invalid_argument If the sizes disagree.
/// @par Example
/// @code
/// const std::vector<double> x{0, 1, 2, 3, 4, 5}, y{0, 1, 2, 2.5, 2.5, 2.5};
/// const auto fit = dm::stats::segmented_regression(x, y, {.profile_intervals = false});
/// std::println("{}", dm::stats::plot_segmented(x, y, fit).title_text()); // Segmented regression
/// @endcode
/// @see segmented_regression()
[[nodiscard]] graphics::RPlot plot_segmented(const std::vector<double>& x, const std::vector<double>& y,
                                             const SegmentedRegressionResult& fit);

/// @brief A one-predictor nonlinear mean function \f$f(x;\theta)\f$.
using CurveModel = std::function<double(double x, const std::vector<double>& theta)>;

/// @brief Draws a nonlinear least-squares curve with a delta-method confidence band.
/// @param x Predictor values used in the fit.
/// @param y Responses used in the fit.
/// @param model Mean function.
/// @param fit Result of nonlinear_least_squares() for @p model at @p x.
/// @param level Confidence level of the band (t quantile on n − p df).
/// @return The plot.
/// @throws std::invalid_argument If the sizes disagree or there are no residual df.
/// @par Example
/// @code
/// const std::vector<double> x{1, 2, 3, 4, 5}, y{2.7, 7.4, 20, 55, 148};
/// const dm::stats::CurveModel f = [](double t, const auto& b) { return b[0] * std::exp(b[1] * t); };
/// const auto fit = dm::stats::nonlinear_least_squares(y, {1, 1}, [&](const auto& b) {
///   std::vector<double> m; for (double t : x) m.push_back(f(t, b)); return m; });
/// std::println("{}", dm::stats::plot_nls_fit(x, y, f, fit).title_text()); // Nonlinear least-squares fit
/// @endcode
/// @par References
/// - Bates and Watts (1988), Nonlinear Regression Analysis and Its Applications, Wiley, §2.3.
///   doi:10.1002/9780470316757
/// @see nls_profile()
[[nodiscard]] graphics::RPlot plot_nls_fit(const std::vector<double>& x, const std::vector<double>& y,
                                           const CurveModel& model, const NonlinearLeastSquaresResult& fit,
                                           double level = 0.95);

/// @brief Profile traces and pairwise profile surfaces of a nonlinear least-squares fit.
/// @par Example
/// @code
/// dm::stats::NlsProfile p;
/// std::println("{}", p.grid.size()); // 0
/// @endcode
struct NlsProfile {
  std::vector<std::string> names;                ///< Parameter names.
  std::vector<double> estimate;                  ///< Fitted parameters.
  std::vector<std::vector<double>> grid;         ///< grid[j]: values of parameter j.
  std::vector<std::vector<double>> tau;          ///< tau[j][k]: signed root of the scaled RSS increase.
  std::vector<std::vector<std::vector<double>>> trace;  ///< trace[j][k][l]: parameter l refitted with j at grid[j][k].
  std::vector<std::vector<std::vector<double>>> surface; ///< surface[j·p+l][a][b]: |τ| over grid[j][a] × grid[l][b], j < l.
};

/// @brief Profiles each parameter, and each pair of parameters, of a nonlinear fit.
///
/// \f$\tau(\theta_j)=\operatorname{sign}(\theta_j-\hat\theta_j)\sqrt{(S(\theta_j)-S(\hat\theta))}/s\f$,
/// where \f$S\f$ is the residual sum of squares minimized over the other parameters; a
/// straight τ line means the linear approximation is adequate. Pair surfaces fix two
/// parameters and refit the rest.
/// @param x Predictor values.
/// @param y Responses.
/// @param model Mean function.
/// @param fit Fit at @p x.
/// @param names Parameter names; empty uses θ1, θ2, ...
/// @param width Half-width of each grid in standard errors.
/// @param points Grid size per parameter (at least 5).
/// @param weights Relative observation precisions used in the fit; empty for equal weights.
/// @return Traces and surfaces.
/// @throws std::invalid_argument If the sizes or the number of weights disagree.
/// @par Example
/// @code
/// const std::vector<double> x{1, 2, 3, 4, 5}, y{2.7, 7.4, 20, 55, 148};
/// const dm::stats::CurveModel f = [](double t, const auto& b) { return b[0] * std::exp(b[1] * t); };
/// const auto fit = dm::stats::nonlinear_least_squares(y, {1, 1}, [&](const auto& b) {
///   std::vector<double> m; for (double t : x) m.push_back(f(t, b)); return m; });
/// const auto p = dm::stats::nls_profile(x, y, f, fit, {"a", "b"}, 3, 9);
/// std::println("{:.0f}", p.tau[0][4]); // 0
/// @endcode
/// @par References
/// - Bates and Watts (1988), Nonlinear Regression Analysis and Its Applications, Wiley, §6.1.
/// - R `profile.nls()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/profile.nls.html
/// @see plot_nls_profile()
[[nodiscard]] NlsProfile nls_profile(const std::vector<double>& x, const std::vector<double>& y,
                                     const CurveModel& model, const NonlinearLeastSquaresResult& fit,
                                     std::vector<std::string> names = {}, double width = 3, std::size_t points = 15,
                                     const std::vector<double>& weights = {});

/// @brief Draws profile traces (top row) and pairwise profile contours with traces (below).
///
/// Contours are drawn at |τ| = 1, 2 and 3; dashed lines are the two profile traces.
/// @param p Profile from nls_profile().
/// @return The layout.
/// @throws std::invalid_argument If @p p is empty.
/// @par Example
/// @code
/// const std::vector<double> x{1, 2, 3, 4, 5}, y{2.7, 7.4, 20, 55, 148};
/// const dm::stats::CurveModel f = [](double t, const auto& b) { return b[0] * std::exp(b[1] * t); };
/// const auto fit = dm::stats::nonlinear_least_squares(y, {1, 1}, [&](const auto& b) {
///   std::vector<double> m; for (double t : x) m.push_back(f(t, b)); return m; });
/// std::println("{}", dm::stats::plot_nls_profile(dm::stats::nls_profile(x, y, f, fit, {}, 3, 7)).panel_count()); // 3
/// @endcode
/// @see nls_profile()
[[nodiscard]] graphics::RLayout plot_nls_profile(const NlsProfile& p);

/// @brief Draws an isotonic step fit over the data, shading each pooled block.
/// @param x Predictor values.
/// @param y Responses.
/// @param fit Isotonic model fitted to @p x and @p y.
/// @return The plot.
/// @throws std::invalid_argument If the sizes disagree.
/// @par Example
/// @code
/// const auto fit = dm::stats::fit_isotonic({1, 2, 3}, {1, 4, 2});
/// std::println("{}", dm::stats::plot_isotonic({1, 2, 3}, {1, 4, 2}, fit).subtitle_text()); // 2 blocks from 3 points (1 pooled)
/// @endcode
/// @see fit_isotonic()
[[nodiscard]] graphics::RPlot plot_isotonic(const std::vector<double>& x, const std::vector<double>& y,
                                            const IsotonicModel& fit);

/// @brief Fits the Passing–Bablok line: the shifted median of pairwise slopes.
///
/// Slopes of all pairs with distinct x are sorted after removing slopes of exactly −1; with
/// K slopes below −1 the estimate is the median shifted by K. The intercept is the median
/// of \f$y_i-bx_i\f$. The method is symmetric in x and y and suits method-comparison data.
/// @param x First method.
/// @param y Second method.
/// @return Intercept and slope.
/// @throws std::invalid_argument If the sizes differ or no pair has distinct x.
/// @par Example
/// @code
/// const auto l = dm::stats::passing_bablok_regression({1, 2, 3, 4}, {1.1, 2.0, 3.2, 3.9});
/// std::println("{:.2f}", l.slope); // 0.94
/// @endcode
/// @par References
/// - Passing and Bablok (1983), "A new biometrical procedure for testing the equality of
///   measurements from two different analytical methods", J. Clin. Chem. Clin. Biochem. 21, 709–720.
///   doi:10.1515/cclm.1983.21.11.709
/// @see theil_sen_regression(), deming_regression(), plot_line_fits()
[[nodiscard]] LineCoefficients passing_bablok_regression(const std::vector<double>& x, const std::vector<double>& y);

/// @brief Draws ordinary least-squares, Deming, Passing–Bablok and Theil–Sen lines with the identity.
/// @param x First method.
/// @param y Second method.
/// @param x_label x-axis label.
/// @param y_label y-axis label.
/// @param variance_ratio Deming error-variance ratio.
/// @return The plot; the legend gives each intercept and slope.
/// @throws std::invalid_argument If the sizes differ or fewer than three pairs are given.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_line_fits({1, 2, 3, 4}, {1.1, 2.0, 3.2, 3.9});
/// std::println("{}", p.title_text()); // Method comparison
/// @endcode
/// @see passing_bablok_regression()
[[nodiscard]] graphics::RPlot plot_line_fits(const std::vector<double>& x, const std::vector<double>& y,
                                             const std::string& x_label = "method x",
                                             const std::string& y_label = "method y", double variance_ratio = 1.0);

/// @brief Draws group means with intervals and the ANOVA sums of squares of each term.
/// @param fit Fitted model containing @p factor.
/// @param data The frame it was fitted on.
/// @param factor Factor whose means are drawn on the left.
/// @param level Confidence level for the means.
/// @return A 1×2 layout.
/// @throws std::invalid_argument As marginal_means_comparison().
/// @par Example
/// @code
/// const auto pg = dm::datasets::iris();
/// std::println("{}", dm::stats::plot_anova_decomposition(dm::stats::LM(pg, "Sepal.Length ~ Species"), pg, "Species").panel_count()); // 2
/// @endcode
/// @see LM::anova(), marginal_means_comparison()
[[nodiscard]] graphics::RLayout plot_anova_decomposition(const LM& fit, const dstruct::DataFrame& data,
                                                         const std::string& factor, double level = 0.95);

/// @brief Contours of a fitted second-order surface over two coded factors.
///
/// Other factors are held at zero. Design runs are black points, the stationary point is red
/// and the white path follows the gradient upward from the design centre (steepest ascent)
/// until it stops rising or reaches the edge of the region.
/// @param surface Fitted surface.
/// @param runs Optional design runs in coded units to draw as points (may be empty).
/// @param a First factor index.
/// @param b Second factor index.
/// @param radius Half-width of the plotted square in coded units.
/// @param names Factor names; empty uses x1, x2, ...
/// @return The plot.
/// @throws std::invalid_argument If an index is out of range.
/// @par Example
/// @code
/// const auto d = dm::stats::central_composite_design(2);
/// std::vector<double> y;
/// for (std::size_t r = 0; r < d.runs.rows(); ++r) y.push_back(10 - d.runs(r, 0) * d.runs(r, 0) - d.runs(r, 1));
/// const auto s = dm::stats::fit_quadratic_surface(d.runs, y);
/// std::println("{}", dm::stats::plot_response_surface(s, d.runs).title_text()); // Fitted response surface
/// @endcode
/// @par References
/// - Box and Draper (2007), Response Surfaces, Mixtures, and Ridge Analyses, 2nd ed., Wiley, ch. 6. doi:10.1002/0470072768
/// @see fit_quadratic_surface()
[[nodiscard]] graphics::RPlot plot_response_surface(const QuadraticSurface& surface,
                                                    const linalg::DenseMatrix<double>& runs = {}, std::size_t a = 0,
                                                    std::size_t b = 1, double radius = 2,
                                                    const std::vector<std::string>& names = {});

/// @brief Estimated effects of a two-level factorial experiment with Lenth's margins.
/// @par Example
/// @code
/// dm::stats::FactorialEffects e;
/// std::println("{}", e.labels.size()); // 0
/// @endcode
struct FactorialEffects {
  std::vector<std::string> labels;  ///< Effect labels in Yates order ("A", "B", "AB", ...).
  std::vector<double> effects;      ///< Mean at +1 minus mean at −1 for each effect column.
  double pse;                       ///< Lenth's pseudo standard error.
  double margin;                    ///< Individual margin of error, \f$t_{0.975,m/3}\,\mathrm{PSE}\f$.
  double simultaneous_margin;       ///< Simultaneous margin, with \f$\gamma=(1+0.95^{1/m})/2\f$.
};

/// @brief Estimates all main effects and interactions of a ±1 factorial design.
///
/// A contrast identical (up to sign) to one of lower order is skipped, so a fractional
/// design gives one effect per alias set, labelled by its lowest-order member.
/// @param runs Runs by factors, entries ±1.
/// @param y Response per run.
/// @param names Factor names; empty uses A, B, C, ...
/// @param max_order Highest interaction order (0 = all).
/// @return Effects and Lenth's margins.
/// @throws std::invalid_argument If entries are not ±1 or the sizes disagree.
/// @par Example
/// @code
/// const auto d = dm::stats::full_factorial_design(2);
/// const auto e = dm::stats::factorial_effects(d.runs, {1, 5, 2, 6});
/// std::println("{} {}", e.labels[0], e.effects[0]); // A 4
/// @endcode
/// @par References
/// - Lenth (1989), "Quick and easy analysis of unreplicated factorials", Technometrics 31(4),
///   469–473. doi:10.1080/00401706.1989.10488595
/// @see plot_factorial()
[[nodiscard]] FactorialEffects factorial_effects(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y,
                                                 std::vector<std::string> names = {}, std::size_t max_order = 0);

/// @brief Main-effects plot, interaction plot, half-normal plot and Pareto chart of a factorial experiment.
///
/// The interaction panel shows the largest two-factor interaction. Half-normal and Pareto
/// panels label effects beyond Lenth's margin.
/// @param runs Runs by factors, entries ±1.
/// @param y Response per run.
/// @param names Factor names; empty uses A, B, C, ...
/// @return A 2×2 layout.
/// @throws std::invalid_argument As factorial_effects().
/// @par Example
/// @code
/// const auto d = dm::stats::full_factorial_design(3);
/// std::vector<double> y;
/// for (std::size_t r = 0; r < 8; ++r) y.push_back(10 + 3 * d.runs(r, 0) + d.runs(r, 1) * d.runs(r, 2));
/// std::println("{}", dm::stats::plot_factorial(d.runs, y).panel_count()); // 4
/// @endcode
/// @par References
/// - Box, Hunter and Hunter (2005), Statistics for Experimenters, 2nd ed., Wiley, ch. 5.
/// @see factorial_effects()
[[nodiscard]] graphics::RLayout plot_factorial(const linalg::DenseMatrix<double>& runs, const std::vector<double>& y,
                                               std::vector<std::string> names = {});

/// @brief Polynomial model whose prediction variance a design is judged by.
enum class DesignModel {
  first_order,  ///< Intercept and main effects.
  interaction,  ///< Plus all two-factor interactions.
  second_order  ///< Plus pure quadratics.
};

/// @brief Scaled prediction variance \f$N\,f(x)^\top(F^\top F)^{-1}f(x)\f$ of a design at a point.
/// @param runs Design runs by factors, coded units.
/// @param model Model expansion f.
/// @param point Location, one value per factor.
/// @return The scaled prediction variance.
/// @throws std::invalid_argument If the sizes disagree or the design cannot estimate the model.
/// @par Example
/// @code
/// const auto d = dm::stats::full_factorial_design(2);
/// std::println("{}", dm::stats::scaled_prediction_variance(d.runs, dm::stats::DesignModel::first_order, {0, 0})); // 1
/// @endcode
/// @par References
/// - Zahran, Anderson-Cook and Myers (2003), "Fraction of design space to assess prediction
///   capability of response surface designs", J. Quality Technology 35(4), 377–386.
///   doi:10.1080/00224065.2003.11980235
/// @see plot_design_variance()
[[nodiscard]] double scaled_prediction_variance(const linalg::DenseMatrix<double>& runs, DesignModel model,
                                                const std::vector<double>& point);

/// @brief A named design for plot_design_variance().
/// @par Example
/// @code
/// const dm::stats::NamedDesign d{"2^2", dm::stats::full_factorial_design(2).runs};
/// std::println("{}", d.runs.rows()); // 4
/// @endcode
struct NamedDesign {
  std::string name;                  ///< Legend label.
  linalg::DenseMatrix<double> runs;  ///< Runs by factors in coded units.
};

/// @brief Prediction-variance contours of the first design and fraction-of-design-space curves of all designs.
///
/// The left panel shades the scaled prediction variance over the first two factors (others at
/// zero) within ±@p radius and marks the design points. The right panel sorts the variance at
/// 2000 Halton points spread uniformly over the cube \f$[-r,r]^k\f$ and plots it against the
/// fraction of the region with variance at most that value.
/// @param designs Designs over the same factors.
/// @param model Model expansion.
/// @param radius Half-width of the region in coded units.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p designs is empty or the factor counts differ.
/// @par Example
/// @code
/// const auto d = dm::stats::central_composite_design(2);
/// std::println("{}", dm::stats::plot_design_variance({{"CCD", d.runs}}, dm::stats::DesignModel::second_order).panel_count()); // 2
/// @endcode
/// @see scaled_prediction_variance()
[[nodiscard]] graphics::RLayout plot_design_variance(const std::vector<NamedDesign>& designs, DesignModel model,
                                                     double radius = 1.0);

}  // namespace datamunge::stats
