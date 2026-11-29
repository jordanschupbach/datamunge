/// @file glm_plots.hpp
/// @brief Figures for generalized linear, count, ordinal, multinomial, beta, Dirichlet, Tweedie and GEE fits.
///
/// The four default diagnostic plots of a linear model are hard to read when the response is
/// binary or a count: residuals fall on bands and the normal QQ plot has no reference. These
/// functions draw the figures that work for such responses: binned and randomized quantile
/// residuals, a half-normal plot with a simulated envelope, rootograms, and plots of fitted
/// probabilities. Most take plain vectors or a fitted result so that any model can use them,
/// with GLM overloads for convenience.
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/beta_regression.hpp>
#include <datamunge/stats/conditional_logistic.hpp>
#include <datamunge/stats/dirichlet_regression.hpp>
#include <datamunge/stats/firth_logistic.hpp>
#include <datamunge/stats/gee.hpp>
#include <datamunge/stats/glm.hpp>
#include <datamunge/stats/linear_model_plots.hpp>
#include <datamunge/stats/multinomial_logistic.hpp>
#include <datamunge/stats/ordinal_regression.hpp>
#include <datamunge/stats/regularized_discriminant.hpp>
#include <datamunge/stats/tweedie_regression.hpp>
#include <datamunge/stats/zero_augmented_count.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::stats {

// ---------------------------------------------------------------- binned residuals

/// @brief Average residuals in bins of the fitted value, with the bounds they should fall within.
/// @par Example
/// @code
/// const auto b = dm::stats::binned_residuals({.1, .2, .3, .4}, {0, 0, 1, 1}, 2);
/// std::println("{}", b.size[0]); // 2
/// @endcode
struct BinnedResiduals {
  std::vector<double> fitted;     ///< Mean fitted value in each bin.
  std::vector<double> residual;   ///< Mean residual (observed minus fitted) in each bin.
  std::vector<double> bound;      ///< Two model standard errors of the bin's mean residual.
  std::vector<std::size_t> size;  ///< Observations in each bin.
};

/// @brief Groups observations into bins of equal size by fitted value and averages the residuals.
///
/// Raw residuals of a binary response take only two values at each fitted probability, so a plot
/// of them shows two bands and nothing else. Averaging within bins of the fitted value removes the
/// bands: if the model is right each bin's mean residual is near zero, and about 95% of them lie
/// within two standard errors, \f$2\sqrt{\sum_i v_i}/n_b\f$, where \f$v_i\f$ is the model
/// variance of observation @c i. For a binary response \f$v_i=\hat p_i(1-\hat p_i)\f$.
/// @param fitted Fitted means, for example probabilities.
/// @param observed Observed responses on the same scale.
/// @param bins Number of bins; 0 uses \f$\lfloor\sqrt{n}\rfloor\f$ (at least 1).
/// @param variance Model variance of each observation; empty uses the binary variance
///        \f$\hat p(1-\hat p)\f$.
/// @return Bin means, bounds and sizes, in increasing order of fitted value.
/// @throws std::invalid_argument If the sizes differ, there are no observations, a value is not
///         finite, a variance is negative, or there are more bins than observations.
/// @par Example
/// @code
/// const auto b = dm::stats::binned_residuals({.1, .2, .3, .4}, {0, 0, 1, 1}, 2);
/// std::println("{:.2f} {:.2f}", b.residual[0], b.residual[1]); // -0.15 0.65
/// @endcode
/// @par References
/// - A. Gelman and J. Hill (2007). Data Analysis Using Regression and Multilevel/Hierarchical
///   Models, §5.6. Cambridge University Press. doi:10.1017/CBO9780511790942
/// @see plot_binned_residuals()
[[nodiscard]] BinnedResiduals binned_residuals(const std::vector<double>& fitted, const std::vector<double>& observed,
                                               std::size_t bins = 0, const std::vector<double>& variance = {});

/// @brief Draws binned residuals against the bin's mean fitted value with ±2 standard-error bounds.
///
/// Bins outside their bounds are drawn in red; the subtitle counts them.
/// @param b Binned residuals.
/// @return The plot.
/// @throws std::invalid_argument If @p b is empty.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_binned_residuals(dm::stats::binned_residuals({.1, .2, .3, .4}, {0, 0, 1, 1}, 2));
/// std::println("{}", p.title_text()); // Binned residuals
/// @endcode
/// @see binned_residuals()
[[nodiscard]] graphics::RPlot plot_binned_residuals(const BinnedResiduals& b);

/// @brief Binned residual plot of a fitted GLM, using its response-scale residuals and the
///        family's variance \f$\phi V(\hat\mu)/w\f$ for the bounds.
/// @param fit Fitted model (usually binomial).
/// @param bins Number of bins; 0 uses \f$\lfloor\sqrt{n}\rfloor\f$.
/// @return The plot.
/// @throws std::invalid_argument As binned_residuals().
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "am ~ wt", {.family = dm::stats::GLMFamily::Binomial});
/// std::println("{}", dm::stats::plot_binned_residuals(fit, 4).x_label_text()); // Mean fitted value in bin
/// @endcode
[[nodiscard]] graphics::RPlot plot_binned_residuals(const GLM& fit, std::size_t bins = 0);

// ---------------------------------------------------------------- randomized quantile residuals

/// @brief Randomized quantile (Dunn–Smyth) residuals from each observation's model CDF.
///
/// For a continuous response the residual is \f$\Phi^{-1}\{F(y)\}\f$. For a discrete response the
/// CDF jumps at @c y, so a uniform value is drawn between \f$F(y^-)\f$ and \f$F(y)\f$ first. If the
/// model is right the residuals are exactly standard normal, whatever the response distribution.
/// @param cdf_below \f$F(y^-)\f$, the probability of a value below the observation (equal to
///        @p cdf_at for continuous responses).
/// @param cdf_at \f$F(y)\f$.
/// @param seed Seed for the uniform draws (a fixed 64-bit generator, so results repeat across platforms).
/// @return One residual per observation, clamped to ±8.
/// @throws std::invalid_argument If the sizes differ or a probability is outside [0, 1] or
///         @p cdf_below exceeds @p cdf_at.
/// @par Example
/// @code
/// const auto r = dm::stats::randomized_quantile_residuals({.5}, {.5});
/// std::println("{:.1f}", r[0]); // 0.0
/// @endcode
/// @par References
/// - P. K. Dunn and G. K. Smyth (1996). "Randomized Quantile Residuals". Journal of Computational
///   and Graphical Statistics 5(3), 236–244. doi:10.1080/10618600.1996.10474708
/// @see plot_quantile_residuals()
[[nodiscard]] std::vector<double> randomized_quantile_residuals(const std::vector<double>& cdf_below,
                                                                const std::vector<double>& cdf_at,
                                                                std::uint64_t seed = 1);

/// @brief Randomized quantile residuals of a fitted GLM.
///
/// Binomial rows use their number of trials (the prior weight, which must be a whole number, so
/// case weights are not supported); Poisson rows use the fitted mean; Gaussian and Gamma rows use
/// the estimated dispersion.
/// @param fit Fitted model.
/// @param seed Seed for the uniform draws.
/// @return One residual per retained row.
/// @throws std::invalid_argument For a binomial fit whose prior weights are not whole numbers.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "carb ~ hp", {.family = dm::stats::GLMFamily::Poisson});
/// std::println("{}", dm::stats::randomized_quantile_residuals(fit).size()); // 32
/// @endcode
[[nodiscard]] std::vector<double> randomized_quantile_residuals(const GLM& fit, std::uint64_t seed = 1);

/// @brief Draws quantile residuals against fitted values (with a LOWESS trend) and in a normal QQ plot.
/// @param fitted Fitted means.
/// @param residuals Randomized quantile residuals.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the sizes differ or there are fewer than three values.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_quantile_residuals({1, 2, 3, 4}, {-1, .5, .2, -.3});
/// std::println("{}", l.panel_count()); // 2
/// @endcode
/// @see randomized_quantile_residuals()
[[nodiscard]] graphics::RLayout plot_quantile_residuals(const std::vector<double>& fitted,
                                                        const std::vector<double>& residuals);

// ---------------------------------------------------------------- half-normal envelope

/// @brief Sorted absolute residuals against half-normal quantiles, with a simulated envelope.
/// @par Example
/// @code
/// dm::stats::HalfNormalEnvelope e;
/// std::println("{}", e.observed.size()); // 0
/// @endcode
struct HalfNormalEnvelope {
  std::vector<double> quantile;    ///< Half-normal quantile for each order statistic.
  std::vector<double> observed;    ///< Sorted absolute residuals.
  std::vector<double> lower;       ///< Lower envelope of the simulated order statistics.
  std::vector<double> median;      ///< Median of the simulated order statistics.
  std::vector<double> upper;       ///< Upper envelope.
  std::vector<std::size_t> order;  ///< Original index of each sorted residual.
  double level{0.95};              ///< Pointwise coverage of the envelope.
};

/// @brief Builds a half-normal plot envelope from residuals of data simulated from the fitted model.
///
/// Each simulated data set is refitted and its absolute residuals sorted. The envelope at each
/// order statistic spans the central @p level of the simulated values. Observed residuals outside
/// it point to a wrong variance function, link or distribution, or to outliers.
/// @param residuals Residuals of the fitted model.
/// @param simulate Function returning the residuals of one refit to simulated data; its argument
///        is the simulation index.
/// @param simulations Number of simulated data sets (at least 19).
/// @param level Pointwise coverage, in (0, 1).
/// @return The envelope.
/// @throws std::invalid_argument If there are no residuals, the settings are invalid, or a
///         simulation returns a different number of residuals.
/// @par Example
/// @code
/// const auto e = dm::stats::half_normal_envelope({-1, 2, .5},
///     [](std::size_t s) { return std::vector<double>{.1 * s, -.2, .3}; }, 19);
/// std::println("{:.1f}", e.observed.back()); // 2.0
/// @endcode
/// @par References
/// - A. C. Atkinson (1985). Plots, Transformations and Regression, §4.2. Oxford University Press.
/// - J. Hinde and C. G. B. Demétrio (1998). "Overdispersion: models and estimation".
///   Computational Statistics & Data Analysis 27(2), 151–170. doi:10.1016/S0167-9473(98)00007-3
/// @see plot_half_normal()
[[nodiscard]] HalfNormalEnvelope half_normal_envelope(const std::vector<double>& residuals,
                                                      const std::function<std::vector<double>(std::size_t)>& simulate,
                                                      std::size_t simulations = 99, double level = 0.95);

/// @brief Half-normal envelope of a GLM's standardized deviance residuals, refitting to responses
///        simulated from the fit.
///
/// Binomial responses are simulated with the fit's trials (grouped fits must name the trials
/// column, and are unweighted); Poisson, Gaussian and Gamma responses use the fitted means and
/// the estimated dispersion.
/// @param fit Fitted model.
/// @param data The data it was fitted to.
/// @param simulations Number of simulated data sets.
/// @param seed Random seed.
/// @return The envelope.
/// @throws std::invalid_argument If the response column cannot be found in @p data.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "carb ~ hp", {.family = dm::stats::GLMFamily::Poisson});
/// std::println("{}", dm::stats::half_normal_envelope(fit, mt, 19).observed.size()); // 32
/// @endcode
[[nodiscard]] HalfNormalEnvelope half_normal_envelope(const GLM& fit, const dstruct::DataFrame& data,
                                                      std::size_t simulations = 99, std::uint64_t seed = 1);

/// @brief Draws a half-normal plot with its envelope, labelling the points that leave it.
/// @param e Envelope.
/// @param labels Optional label per original observation.
/// @return The plot.
/// @throws std::invalid_argument If the envelope is empty.
/// @par Example
/// @code
/// const auto e = dm::stats::half_normal_envelope({-1, 2, .5},
///     [](std::size_t) { return std::vector<double>{.1, -.2, .3}; }, 19);
/// std::println("{}", dm::stats::plot_half_normal(e).title_text()); // Half-normal plot
/// @endcode
[[nodiscard]] graphics::RPlot plot_half_normal(const HalfNormalEnvelope& e,
                                               const std::vector<std::string>& labels = {});

// ---------------------------------------------------------------- fitted probabilities

/// @brief Draws a binomial GLM's fitted probability against one predictor, with a confidence band,
///        the observed outcomes and binned observed proportions.
///
/// Other numeric predictors are held at their means and probabilities are averaged over the
/// levels of other factors.
/// @param fit Binomial fit.
/// @param data The data it was fitted to.
/// @param x Numeric predictor column.
/// @param level Confidence level of the band.
/// @return The plot.
/// @throws std::invalid_argument If @p x is not a numeric predictor of the fit or the fit is not binomial.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "am ~ wt", {.family = dm::stats::GLMFamily::Binomial});
/// std::println("{}", dm::stats::plot_logistic_curve(fit, mt, "wt").y_label_text()); // Probability
/// @endcode
/// @see plot_logistic_surface()
[[nodiscard]] graphics::RPlot plot_logistic_curve(const GLM& fit, const dstruct::DataFrame& data,
                                                  const std::string& x, double level = 0.95);

/// @brief Shades a binomial GLM's fitted probability over two predictors, with the 0.5 boundary and
///        the observations coloured by outcome.
/// @param fit Binomial fit.
/// @param data The data it was fitted to.
/// @param x Numeric predictor on the horizontal axis.
/// @param y Numeric predictor on the vertical axis.
/// @param resolution Grid points per axis.
/// @return The plot.
/// @throws std::invalid_argument If @p x or @p y is not a numeric predictor or the fit is not binomial.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "am ~ wt + hp", {.family = dm::stats::GLMFamily::Binomial});
/// std::println("{}", dm::stats::plot_logistic_surface(fit, mt, "wt", "hp", 20).x_label_text()); // wt
/// @endcode
/// @see plot_probability_surface()
[[nodiscard]] graphics::RPlot plot_logistic_surface(const GLM& fit, const dstruct::DataFrame& data,
                                                    const std::string& x, const std::string& y,
                                                    std::size_t resolution = 60);

// ---------------------------------------------------------------- odds ratios

/// @brief A GLM's coefficients with Wald intervals on the link scale.
/// @param fit Fitted model.
/// @param model Label for the legend.
/// @param level Confidence level.
/// @param intercept Whether to include the intercept.
/// @return The coefficient set.
/// @throws std::invalid_argument If @p level is not in (0, 1).
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "am ~ wt", {.family = dm::stats::GLMFamily::Binomial});
/// std::println("{}", dm::stats::coefficient_set(fit).terms[0].term); // wt
/// @endcode
[[nodiscard]] CoefficientSet coefficient_set(const GLM& fit, std::string model = "model", double level = 0.95,
                                             bool intercept = false);

/// @brief A Firth logistic fit's coefficients with its penalized profile-likelihood intervals.
/// @param fit Firth fit, with profile intervals.
/// @param names One name per design column.
/// @param model Label for the legend.
/// @param intercept Whether to include a column named "(Intercept)".
/// @return The coefficient set.
/// @throws std::invalid_argument If @p names does not match the coefficients or the fit has no intervals.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 2);
/// for (std::size_t i = 0; i < 4; ++i) x(i, 0) = 1, x(i, 1) = i;
/// const auto fit = dm::stats::firth_logistic(x, {0, 1, 0, 1});
/// std::println("{}", dm::stats::coefficient_set(fit, {"(Intercept)", "x"}).terms.size()); // 1
/// @endcode
[[nodiscard]] CoefficientSet coefficient_set(const FirthLogisticResult& fit, const std::vector<std::string>& names,
                                             std::string model = "Firth", bool intercept = false);

/// @brief A conditional logistic fit's coefficients with Wald intervals.
/// @param fit Converged conditional logistic fit.
/// @param names One name per predictor column.
/// @param model Label for the legend.
/// @param level Confidence level.
/// @return The coefficient set.
/// @throws std::invalid_argument If @p names does not match, the fit has no covariance, or the level is invalid.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(8, 1);
/// const std::vector<double> v{1, 0, .5, 1, 2, 1, .2, .8};
/// for (std::size_t i = 0; i < 8; ++i) x(i, 0) = v[i];
/// const auto fit = dm::stats::conditional_logistic(x, {1, 0, 1, 0, 1, 0, 1, 0}, {0, 0, 1, 1, 2, 2, 3, 3});
/// std::println("{}", dm::stats::coefficient_set(fit, {"x"}).terms[0].term); // x
/// @endcode
[[nodiscard]] CoefficientSet coefficient_set(const ConditionalLogisticResult& fit,
                                             const std::vector<std::string>& names,
                                             std::string model = "conditional", double level = 0.95);

/// @brief Draws exponentiated coefficients (odds or rate ratios) with intervals on a log axis.
///
/// The input sets are on the link scale, as coefficient_set() returns them; this function
/// exponentiates them, draws a reference line at 1 and labels the axis in ratio units. Values
/// beyond \f$10^{\pm10}\f$ (such as Wald limits under separation) are cut at the axis edge and
/// the subtitle says so.
/// @param models One or more coefficient sets on the log-odds (or log-rate) scale.
/// @param x_label Axis label.
/// @return The plot.
/// @throws std::invalid_argument If there are no coefficients.
/// @par Example
/// @code
/// const dm::stats::CoefficientSet s{"m", {{"x", std::log(2.0), 0.0, std::log(4.0)}}};
/// std::println("{}", dm::stats::plot_odds_ratios({s}).title_text()); // Odds ratios
/// @endcode
/// @see plot_coefficients()
[[nodiscard]] graphics::RPlot plot_odds_ratios(const std::vector<CoefficientSet>& models,
                                               const std::string& x_label = "Odds ratio (log scale)");

// ---------------------------------------------------------------- count models

/// @brief Probability that observation @p i takes count @p k under a fitted count model.
using CountProbability = std::function<double(std::size_t i, std::size_t k)>;

/// @brief Observed and expected frequencies of each count, for a rootogram.
/// @par Example
/// @code
/// dm::stats::Rootogram r{"Poisson", {0, 1}, {3, 1}, {2.5, 1.2}};
/// std::println("{}", r.model); // Poisson
/// @endcode
struct Rootogram {
  std::string model;             ///< Model label.
  std::vector<double> count;     ///< Counts 0, 1, ..., max.
  std::vector<double> observed;  ///< Number of observations with each count.
  std::vector<double> expected;  ///< Sum over observations of the model probability of each count.
};

/// @brief Poisson count probabilities with the given means.
/// @param mean Fitted mean per observation.
/// @return The probability function.
/// @par Example
/// @code
/// const auto p = dm::stats::poisson_probabilities({2.0});
/// std::println("{:.4f}", p(0, 0)); // 0.1353
/// @endcode
[[nodiscard]] CountProbability poisson_probabilities(std::vector<double> mean);

/// @brief Negative binomial (NB2) probabilities with variance \f$\mu+\alpha\mu^2\f$.
/// @param mean Fitted mean per observation.
/// @param alpha Overdispersion; 0 gives the Poisson.
/// @return The probability function.
/// @throws std::invalid_argument If @p alpha is negative.
/// @par Example
/// @code
/// const auto p = dm::stats::negative_binomial_probabilities({2.0}, 1.0);
/// std::println("{:.4f}", p(0, 0)); // 0.3333
/// @endcode
[[nodiscard]] CountProbability negative_binomial_probabilities(std::vector<double> mean, double alpha);

/// @brief Count probabilities of a fitted zero-inflated or hurdle model at its training rows.
/// @param fit Fitted zero-augmented model.
/// @return The probability function.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 1);
/// for (std::size_t i = 0; i < 6; ++i) x(i, 0) = 1;
/// const auto fit = dm::stats::hurdle_count_regression(x, x, {0, 0, 1, 2, 3, 2});
/// std::println("{:.3f}", dm::stats::zero_augmented_probabilities(fit)(0, 0)); // 0.333
/// @endcode
[[nodiscard]] CountProbability zero_augmented_probabilities(const ZeroAugmentedCountResult& fit);

/// @brief Tallies observed count frequencies and the expected frequencies under a model.
/// @param counts Observed counts.
/// @param probability Model probability of each count for each observation.
/// @param model Label.
/// @param max_count Largest count shown; 0 uses the largest observed count.
/// @return The rootogram data.
/// @throws std::invalid_argument If there are no counts.
/// @par Example
/// @code
/// const auto r = dm::stats::rootogram({0, 1, 1, 3}, dm::stats::poisson_probabilities({1, 1, 1, 1}), "Poisson");
/// std::println("{} {:.2f}", r.observed[1], r.expected[1]); // 2 1.47
/// @endcode
/// @see plot_rootogram()
[[nodiscard]] Rootogram rootogram(const std::vector<std::size_t>& counts, const CountProbability& probability,
                                  std::string model, std::size_t max_count = 0);

/// @brief Draws a hanging rootogram: bars of \f$\sqrt{\text{observed}}\f$ hang from the curve of
///        \f$\sqrt{\text{expected}}\f$, so misfit shows as bars that end above or below zero.
/// @param r Rootogram data.
/// @return The plot.
/// @throws std::invalid_argument If @p r is empty.
/// @par Example
/// @code
/// const auto r = dm::stats::rootogram({0, 1, 1, 3}, dm::stats::poisson_probabilities({1, 1, 1, 1}), "Poisson");
/// std::println("{}", dm::stats::plot_rootogram(r).title_text()); // Poisson
/// @endcode
/// @par References
/// - C. Kleiber and A. Zeileis (2016). "Visualizing Count Data Regressions Using Rootograms".
///   The American Statistician 70(3), 296–303. doi:10.1080/00031305.2016.1173590
/// - J. W. Tukey (1977). Exploratory Data Analysis. Addison-Wesley.
[[nodiscard]] graphics::RPlot plot_rootogram(const Rootogram& r);

/// @brief Draws several rootograms side by side on a common vertical scale.
/// @param rs Rootograms (one per model).
/// @return The layout.
/// @throws std::invalid_argument If @p rs is empty.
/// @par Example
/// @code
/// const auto r = dm::stats::rootogram({0, 1, 1, 3}, dm::stats::poisson_probabilities({1, 1, 1, 1}), "Poisson");
/// std::println("{}", dm::stats::plot_rootograms({r, r}).panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_rootograms(const std::vector<Rootogram>& rs);

/// @brief Mean and variance of the response in groups of similar fitted mean.
/// @par Example
/// @code
/// dm::stats::MeanVariance m;
/// std::println("{}", m.mean.size()); // 0
/// @endcode
struct MeanVariance {
  std::vector<double> mean;       ///< Mean fitted value in each group.
  std::vector<double> variance;   ///< Mean squared raw residual in each group.
  std::vector<std::size_t> size;  ///< Observations in each group.
};

/// @brief Groups observations by fitted mean and estimates the variance in each group.
///
/// The variance estimate is the mean of \f$(y-\hat\mu)^2\f$, which estimates \f$\phi V(\mu)\f$
/// whatever the model, so it can be compared with candidate variance functions.
/// @param observed Responses.
/// @param fitted Fitted means.
/// @param groups Number of groups of equal size.
/// @return Group means, variances and sizes.
/// @throws std::invalid_argument If the sizes differ or there are fewer observations than groups.
/// @par Example
/// @code
/// const auto m = dm::stats::mean_variance({0, 2, 4, 8}, {1, 1, 5, 5}, 2);
/// std::println("{} {}", m.mean[1], m.variance[1]); // 5 5
/// @endcode
/// @see plot_mean_variance()
[[nodiscard]] MeanVariance mean_variance(const std::vector<double>& observed, const std::vector<double>& fitted,
                                         std::size_t groups = 10);

/// @brief A named variance function \f$V(\mu)\f$ to compare with grouped variances.
/// @par Example
/// @code
/// const dm::stats::VarianceFunction v{"Poisson", [](double m) { return m; }};
/// std::println("{}", v.variance(3)); // 3
/// @endcode
struct VarianceFunction {
  std::string label;                         ///< Legend label.
  std::function<double(double)> variance;    ///< Variance as a function of the mean.
};

/// @brief Draws grouped variance against mean on log–log axes with candidate variance functions.
/// @param m Grouped means and variances (positive values only are drawn).
/// @param curves Candidate variance functions.
/// @return The plot.
/// @throws std::invalid_argument If no group has a positive mean and variance.
/// @par Example
/// @code
/// const auto m = dm::stats::mean_variance({0, 2, 4, 8}, {1, 1, 5, 5}, 2);
/// const auto p = dm::stats::plot_mean_variance(m, {{"Poisson", [](double v) { return v; }}});
/// std::println("{}", p.title_text()); // Mean–variance relationship
/// @endcode
/// @par References
/// - J. M. Ver Hoef and P. L. Boveng (2007). "Quasi-Poisson vs. negative binomial regression".
///   Ecology 88(11), 2766–2772. doi:10.1890/07-0043.1
[[nodiscard]] graphics::RPlot plot_mean_variance(const MeanVariance& m, const std::vector<VarianceFunction>& curves);

// ---------------------------------------------------------------- separation

/// @brief Draws each coefficient against the IRLS iteration, with optional reference estimates.
///
/// Under complete or quasi-complete separation the maximum likelihood estimate does not exist and
/// some coefficients grow steadily with each iteration instead of settling. Supplying the Firth
/// estimates as @p reference shows the finite values a penalized fit gives instead.
/// @param fit Fitted GLM.
/// @param reference Optional reference value per coefficient (drawn as horizontal lines).
/// @param reference_label Legend label for the reference.
/// @return The plot.
/// @throws std::invalid_argument If @p reference is non-empty and does not match the coefficients.
/// @par Example
/// @code
/// const auto mt = dm::datasets::mtcars();
/// const dm::stats::GLM fit(mt, "am ~ wt", {.family = dm::stats::GLMFamily::Binomial});
/// std::println("{}", dm::stats::plot_coefficient_iterations(fit).x_label_text()); // IRLS iteration
/// @endcode
/// @par References
/// - A. Albert and J. A. Anderson (1984). "On the existence of maximum likelihood estimates in
///   logistic regression models". Biometrika 71(1), 1–10. doi:10.1093/biomet/71.1.1
/// - G. Heinze and M. Schemper (2002). "A solution to the problem of separation in logistic
///   regression". Statistics in Medicine 21(16), 2409–2419. doi:10.1002/sim.1047
[[nodiscard]] graphics::RPlot plot_coefficient_iterations(const GLM& fit, const std::vector<double>& reference = {},
                                                          const std::string& reference_label = "Firth");

// ---------------------------------------------------------------- multinomial and ordinal

/// @brief A design swept along one column with the other columns at their means.
/// @par Example
/// @code
/// dm::stats::DesignSweep s;
/// std::println("{}", s.values.size()); // 0
/// @endcode
struct DesignSweep {
  std::vector<double> values;          ///< Values of the swept column.
  linalg::DenseMatrix<double> design;  ///< One row per value.
};

/// @brief Builds design rows that vary one column over its observed range and hold the others at
///        their means (so a column of ones stays one).
/// @param design Fitted design.
/// @param column Column to vary.
/// @param points Number of values.
/// @return The sweep.
/// @throws std::invalid_argument If @p column is out of range, the design is empty or @p points < 2.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(2, 2);
/// x(0, 0) = 1, x(1, 0) = 3, x(0, 1) = 0, x(1, 1) = 10;
/// const auto s = dm::stats::sweep_design(x, 1, 3);
/// std::println("{} {}", s.values[1], s.design(1, 0)); // 5 2
/// @endcode
[[nodiscard]] DesignSweep sweep_design(const linalg::DenseMatrix<double>& design, std::size_t column,
                                       std::size_t points = 101);

/// @brief Draws class probabilities against one predictor, as lines or stacked areas.
/// @param x Predictor values (increasing).
/// @param probabilities One row per value of @p x, one column per class.
/// @param classes Class names.
/// @param stacked Stack the classes so they fill [0, 1].
/// @param x_label Axis label.
/// @return The plot.
/// @throws std::invalid_argument If the shapes do not match.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> p(2, 2);
/// p(0, 0) = .8, p(0, 1) = .2, p(1, 0) = .3, p(1, 1) = .7;
/// std::println("{}", dm::stats::plot_class_probabilities({0, 1}, p, {"a", "b"}).y_label_text()); // Probability
/// @endcode
[[nodiscard]] graphics::RPlot plot_class_probabilities(const std::vector<double>& x,
                                                       const linalg::DenseMatrix<double>& probabilities,
                                                       const std::vector<std::string>& classes, bool stacked = false,
                                                       const std::string& x_label = "x");

/// @brief Draws a multinomial logistic fit's decision regions over two design columns, the others
///        held at their means, with the observations coloured by class.
/// @param fit Multinomial fit.
/// @param design Its design matrix.
/// @param labels Class label (index into @p classes) per row.
/// @param x_column Design column on the horizontal axis.
/// @param y_column Design column on the vertical axis.
/// @param classes Class names, in the fit's class order.
/// @param axis_names Names of the two axes.
/// @param resolution Grid points per axis.
/// @return The plot.
/// @throws std::invalid_argument If a column is out of range or the sizes differ.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(9, 3);
/// const std::vector<double> u{0, 1, 2, 3, 4, 5, 6, 7, 8}, v{1, 0, 2, 5, 3, 4, 1, 2, 0};
/// for (std::size_t i = 0; i < 9; ++i) x(i, 0) = 1, x(i, 1) = u[i], x(i, 2) = v[i];
/// const std::vector<std::int64_t> y{0, 0, 1, 1, 1, 2, 2, 0, 2};
/// const auto fit = dm::stats::multinomial_logistic(x, y);
/// const auto p = dm::stats::plot_multinomial_regions(fit, x, {0, 0, 1, 1, 1, 2, 2, 0, 2}, 1, 2, {"a", "b", "c"}, {"u", "v"}, 10);
/// std::println("{}", p.title_text()); // Decision regions
/// @endcode
[[nodiscard]] graphics::RPlot plot_multinomial_regions(const MultinomialLogisticResult& fit,
                                                       const linalg::DenseMatrix<double>& design,
                                                       const std::vector<std::size_t>& labels, std::size_t x_column,
                                                       std::size_t y_column, const std::vector<std::string>& classes,
                                                       const std::array<std::string, 2>& axis_names,
                                                       std::size_t resolution = 80);

/// @brief Draws a regularized discriminant fit's decision regions over two predictors, the others
///        at their means, with class means and the observations.
/// @param fit Discriminant fit.
/// @param predictors Its predictor matrix.
/// @param labels Class label per row.
/// @param x_column Predictor on the horizontal axis.
/// @param y_column Predictor on the vertical axis.
/// @param axis_names Names of the two axes.
/// @param resolution Grid points per axis.
/// @return The plot.
/// @throws std::invalid_argument If a column is out of range or a label is not a fitted class.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 2);
/// const std::vector<double> a{0, .5, 1, 3, 3.5, 4}, b{0, 1, .2, 3, 2, 3.1};
/// for (std::size_t i = 0; i < 6; ++i) x(i, 0) = a[i], x(i, 1) = b[i];
/// const std::vector<std::string> y{"u", "u", "u", "v", "v", "v"};
/// const auto fit = dm::stats::fit_regularized_discriminant(x, y, {.shrinkage = .5});
/// std::println("{}", dm::stats::plot_discriminant_regions(fit, x, y, 0, 1, {"a", "b"}, 10).x_label_text()); // a
/// @endcode
[[nodiscard]] graphics::RPlot plot_discriminant_regions(const RegularizedDiscriminantFit& fit,
                                                        const linalg::DenseMatrix<double>& predictors,
                                                        const std::vector<std::string>& labels, std::size_t x_column,
                                                        std::size_t y_column,
                                                        const std::array<std::string, 2>& axis_names,
                                                        std::size_t resolution = 80);

/// @brief The uniform name for plot_multinomial_regions(): the same figure and arguments.
/// @return The decision-region plot.
/// @par Example
/// See plot_multinomial_regions().
/// @see plot_multinomial_regions()
[[nodiscard]] inline graphics::RPlot plot_decision_regions(const MultinomialLogisticResult& fit, const linalg::DenseMatrix<double>& design,
                                                         const std::vector<std::size_t>& labels, std::size_t x_column,
                                                         std::size_t y_column, const std::vector<std::string>& classes,
                                                         const std::array<std::string, 2>& axis_names, std::size_t resolution = 80) {
  return plot_multinomial_regions(fit, design, labels, x_column, y_column, classes, axis_names, resolution);
}

/// @brief The uniform name for plot_discriminant_regions() on a regularized discriminant fit.
/// @return The decision-region plot.
/// @par Example
/// See plot_discriminant_regions().
/// @see plot_discriminant_regions()
[[nodiscard]] inline graphics::RPlot plot_decision_regions(const RegularizedDiscriminantFit& fit, const linalg::DenseMatrix<double>& predictors,
                                                         const std::vector<std::string>& labels, std::size_t x_column,
                                                         std::size_t y_column, const std::array<std::string, 2>& axis_names,
                                                         std::size_t resolution = 80) {
  return plot_discriminant_regions(fit, predictors, labels, x_column, y_column, axis_names, resolution);
}

/// @brief Draws an ordinal fit's cumulative and category probabilities against one predictor.
///
/// The left panel shows \f$P(Y\le k)\f$ for each threshold; each curve crosses 0.5 where the
/// linear predictor equals that cut-point, marked by a vertical line. The right panel shows the
/// probability of each category. Other predictors are held at their means.
/// @param fit Ordinal fit.
/// @param design Its design matrix (no constant column).
/// @param column Column to vary.
/// @param levels Category names, lowest first.
/// @param x_label Name of the varied predictor.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p column is out of range or @p levels does not match the fit.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 1);
/// const std::vector<double> v{0, 1, 2, 3, 4, 5};
/// for (std::size_t i = 0; i < 6; ++i) x(i, 0) = v[i];
/// const auto fit = dm::stats::ordinal_regression(x, {0, 1, 0, 2, 1, 2});
/// std::println("{}", dm::stats::plot_ordinal_probabilities(fit, x, 0, {"lo", "mid", "hi"}, "x").panel_count()); // 2
/// @endcode
/// @par References
/// - A. Agresti (2010). Analysis of Ordinal Categorical Data, 2nd ed., ch. 3. Wiley. doi:10.1002/9780470594001
[[nodiscard]] graphics::RLayout plot_ordinal_probabilities(const OrdinalRegressionResult& fit,
                                                           const linalg::DenseMatrix<double>& design,
                                                           std::size_t column, const std::vector<std::string>& levels,
                                                           const std::string& x_label);

/// @brief Separate binary-logistic slopes for each split of an ordinal response, beside the pooled
///        proportional-odds slope.
/// @par Example
/// @code
/// dm::stats::ThresholdSlopes t;
/// std::println("{}", t.names.size()); // 0
/// @endcode
struct ThresholdSlopes {
  std::vector<std::string> names;       ///< Predictor names.
  std::vector<std::string> splits;      ///< Split labels, such as "> lo".
  std::vector<std::vector<double>> estimate;  ///< estimate[split][predictor].
  std::vector<std::vector<double>> lower;     ///< Lower Wald limits.
  std::vector<std::vector<double>> upper;     ///< Upper Wald limits.
  std::vector<double> pooled;           ///< Proportional-odds slope per predictor.
  std::vector<double> pooled_lower;     ///< Its lower Wald limit.
  std::vector<double> pooled_upper;     ///< Its upper Wald limit.
  double level{0.95};                   ///< Confidence level.
};

/// @brief Fits a binary logistic regression of \f$Y>k\f$ for every threshold @c k.
///
/// Under proportional odds each split has the same slope as the pooled fit (whose cumulative logits
/// are cut-point minus design times slope, so \f$P(Y>k)\f$ rises with the slope). Slopes that drift
/// across splits show where the assumption fails.
/// @param design Design without a constant column.
/// @param labels Ordered outcomes (increasing integers).
/// @param pooled Proportional-odds fit to the same data.
/// @param names Predictor names.
/// @param levels Category names, lowest first.
/// @param level Confidence level.
/// @param weights Positive case weights (for example category counts); empty uses unit weights.
/// @return The per-split and pooled slopes.
/// @throws std::invalid_argument If the sizes do not match, a weight is not positive, the pooled
///         fit has no covariance, or a split is separated.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(9, 1);
/// const std::vector<std::int64_t> y{0, 0, 1, 0, 1, 2, 1, 2, 2};
/// for (std::size_t i = 0; i < 9; ++i) x(i, 0) = static_cast<double>(i);
/// const auto pooled = dm::stats::ordinal_regression(x, y);
/// std::println("{}", dm::stats::threshold_slopes(x, y, pooled, {"x"}, {"lo", "mid", "hi"}).splits[0]); // > lo
/// @endcode
/// @par References
/// - F. E. Harrell (2015). Regression Modeling Strategies, 2nd ed., §13.3. Springer. doi:10.1007/978-3-319-19425-7
/// @see plot_threshold_slopes()
[[nodiscard]] ThresholdSlopes threshold_slopes(const linalg::DenseMatrix<double>& design,
                                               const std::vector<std::int64_t>& labels,
                                               const OrdinalRegressionResult& pooled,
                                               const std::vector<std::string>& names,
                                               const std::vector<std::string>& levels, double level = 0.95,
                                               const std::vector<double>& weights = {});

/// @brief Draws each predictor's per-split slopes with intervals and the pooled slope as a band.
/// @param t Threshold slopes.
/// @return One panel per predictor.
/// @throws std::invalid_argument If @p t is empty.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(9, 1);
/// const std::vector<std::int64_t> y{0, 0, 1, 0, 1, 2, 1, 2, 2};
/// for (std::size_t i = 0; i < 9; ++i) x(i, 0) = static_cast<double>(i);
/// const auto t = dm::stats::threshold_slopes(x, y, dm::stats::ordinal_regression(x, y), {"x"}, {"lo", "mid", "hi"});
/// std::println("{}", dm::stats::plot_threshold_slopes(t).panel_count()); // 1
/// @endcode
[[nodiscard]] graphics::RLayout plot_threshold_slopes(const ThresholdSlopes& t);

// ---------------------------------------------------------------- beta, Dirichlet, Tweedie

/// @brief Standardized weighted residuals of a beta regression (Espinheira, Ferrari and Cribari-Neto's type 1).
///
/// \f$r_i=(y_i^*-\mu_i^*)/\sqrt{v_i}\f$ with \f$y^*=\operatorname{logit} y\f$,
/// \f$\mu^*=\psi(\mu\phi)-\psi((1-\mu)\phi)\f$ and \f$v=\psi'(\mu\phi)+\psi'((1-\mu)\phi)\f$.
/// @param fit Beta regression fit (its fitted means and precisions are used).
/// @param response Responses in (0, 1).
/// @return One residual per row.
/// @throws std::invalid_argument If the sizes differ or a response is outside (0, 1).
/// @par Example
/// @code
/// dm::stats::BetaRegressionResult f{};
/// f.fitted = {{.5}, {4}};
/// std::println("{:.2f}", dm::stats::beta_weighted_residuals(f, {.5})[0]); // 0.00
/// @endcode
/// @par References
/// - P. L. Espinheira, S. L. P. Ferrari and F. Cribari-Neto (2008). "On beta regression residuals".
///   Journal of Applied Statistics 35(4), 407–419. doi:10.1080/02664760701834931
[[nodiscard]] std::vector<double> beta_weighted_residuals(const BetaRegressionResult& fit,
                                                          const std::vector<double>& response);

/// @brief Draws a beta regression's fitted mean against one mean-design column with 50% and 90%
///        beta prediction bands, and its weighted residuals against the linear predictor and in a QQ plot.
///
/// The bands come from the fitted beta distribution, so they narrow where the precision is high.
/// The precision design is held at @p precision_row along the sweep.
/// @param fit Beta regression fit.
/// @param mean_design Mean design.
/// @param precision_design Precision design.
/// @param response Responses in (0, 1).
/// @param column Mean-design column to sweep.
/// @param x_label Its name.
/// @param precision_row Precision-design values held along the sweep; empty uses its column means.
/// @return A 1×3 layout.
/// @throws std::invalid_argument If the sizes differ, @p column is out of range, or
///         @p precision_row has the wrong length.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 2), z(6, 1);
/// const std::vector<double> v{0, 1, 2, 3, 4, 5}, y{.2, .3, .35, .5, .6, .7};
/// for (std::size_t i = 0; i < 6; ++i) x(i, 0) = 1, x(i, 1) = v[i], z(i, 0) = 1;
/// const auto fit = dm::stats::beta_regression(x, z, y);
/// std::println("{}", dm::stats::plot_beta_regression(fit, x, z, y, 1, "x").panel_count()); // 3
/// @endcode
/// @par References
/// - S. Ferrari and F. Cribari-Neto (2004). "Beta Regression for Modelling Rates and Proportions".
///   Journal of Applied Statistics 31(7), 799–815. doi:10.1080/0266476042000214501
[[nodiscard]] graphics::RLayout plot_beta_regression(const BetaRegressionResult& fit,
                                                     const linalg::DenseMatrix<double>& mean_design,
                                                     const linalg::DenseMatrix<double>& precision_design,
                                                     const std::vector<double>& response, std::size_t column,
                                                     const std::string& x_label,
                                                     const std::vector<double>& precision_row = {});

/// @brief Position of a three-part composition in an equilateral ternary diagram.
///
/// Part one is at the bottom left (0, 0), part two at the bottom right (1, 0) and part three at
/// the top \f$(1/2, \sqrt3/2)\f$. The composition is closed (divided by its sum) first.
/// @param a First part.
/// @param b Second part.
/// @param c Third part.
/// @return {x, y}.
/// @throws std::invalid_argument If a part is negative or all are zero.
/// @par Example
/// @code
/// const auto [x, y] = dm::stats::ternary_xy(0, 1, 0);
/// std::println("{} {}", x, y); // 1 0
/// @endcode
[[nodiscard]] std::array<double, 2> ternary_xy(double a, double b, double c);

/// @brief Draws an empty ternary diagram: the triangle, 20% grid lines and the part names at the corners.
/// @param parts Names of the three parts.
/// @return The plot, with axes and grid hidden.
/// @par Example
/// @code
/// std::println("{}", dm::stats::ternary_frame({"sand", "silt", "clay"}).series().size() > 3); // true
/// @endcode
[[nodiscard]] graphics::RPlot ternary_frame(const std::array<std::string, 3>& parts);

/// @brief Draws a Dirichlet regression's fitted mean compositions as a path in a ternary diagram as
///        one mean-design column varies, over the observed compositions.
///
/// Red points mark the path at a quarter, half and three quarters of the column's range, labelled
/// with its value. The response must have three parts. For designs whose columns are functions of
/// one covariate (such as polynomials) use the overload that takes the path's design rows.
/// @param fit Dirichlet regression fit.
/// @param mean_design Mean design.
/// @param precision_design Precision design.
/// @param response Observed compositions (n × 3).
/// @param column Mean-design column to sweep.
/// @param parts Part names.
/// @param x_label Name of the swept column.
/// @return The plot.
/// @throws std::invalid_argument If the response does not have three parts or @p column is out of range.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 2), z(6, 1), y(6, 3);
/// const std::vector<double> v{0, 1, 2, 3, 4, 5};
/// for (std::size_t i = 0; i < 6; ++i) {
///   x(i, 0) = 1, x(i, 1) = v[i], z(i, 0) = 1;
///   y(i, 0) = .5 - .05 * v[i] + .01 * (i % 2), y(i, 1) = .3, y(i, 2) = 1 - y(i, 0) - y(i, 1);
/// }
/// const auto fit = dm::stats::dirichlet_regression(x, z, y);
/// std::println("{}", dm::stats::plot_dirichlet_paths(fit, x, z, y, 1, {"A", "B", "C"}, "x").title_text()); // Fitted compositions
/// @endcode
/// @par References
/// - M. J. Maier (2014). "DirichletReg: Dirichlet Regression for Compositional Data in R".
///   Research Report Series 125, WU Vienna. https://epub.wu.ac.at/4077/
[[nodiscard]] graphics::RPlot plot_dirichlet_paths(const DirichletRegression& fit,
                                                   const linalg::DenseMatrix<double>& mean_design,
                                                   const linalg::DenseMatrix<double>& precision_design,
                                                   const linalg::DenseMatrix<double>& response, std::size_t column,
                                                   const std::array<std::string, 3>& parts,
                                                   const std::string& x_label);

/// @brief Draws a Dirichlet regression's fitted mean compositions along given design rows as a
///        path in a ternary diagram, over the observed compositions.
///
/// Use this when a covariate enters the design through several columns (a polynomial or spline):
/// build one mean-design row and one precision-design row per covariate value.
/// @param fit Dirichlet regression fit.
/// @param response Observed compositions (n × 3).
/// @param path_mean_design Mean-design rows along the path.
/// @param path_precision_design Precision-design rows along the path.
/// @param values Covariate value of each path row (used for the labels).
/// @param parts Part names.
/// @param x_label Name of the covariate.
/// @return The plot.
/// @throws std::invalid_argument If the response does not have three parts, the path has fewer than
///         two rows, or the path sizes differ.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(6, 2), z(6, 1), y(6, 3);
/// const std::vector<double> v{0, 1, 2, 3, 4, 5};
/// for (std::size_t i = 0; i < 6; ++i) {
///   x(i, 0) = 1, x(i, 1) = v[i], z(i, 0) = 1;
///   y(i, 0) = .5 - .05 * v[i] + .01 * (i % 2), y(i, 1) = .3, y(i, 2) = 1 - y(i, 0) - y(i, 1);
/// }
/// const auto fit = dm::stats::dirichlet_regression(x, z, y);
/// const auto p = dm::stats::plot_dirichlet_path(fit, y, x, z, v, {"A", "B", "C"}, "x");
/// std::println("{}", p.title_text()); // Fitted compositions
/// @endcode
[[nodiscard]] graphics::RPlot plot_dirichlet_path(const DirichletRegression& fit,
                                                  const linalg::DenseMatrix<double>& response,
                                                  const linalg::DenseMatrix<double>& path_mean_design,
                                                  const linalg::DenseMatrix<double>& path_precision_design,
                                                  const std::vector<double>& values,
                                                  const std::array<std::string, 3>& parts,
                                                  const std::string& x_label);

/// @brief Draws a Tweedie fit's profile log likelihood of the variance power with its
///        likelihood-ratio interval.
/// @param fit Tweedie fit with a profile.
/// @param level Confidence level of the interval.
/// @return The plot.
/// @throws std::invalid_argument If the profile has fewer than three points.
/// @par Example
/// @code
/// dm::stats::TweedieRegressionResult f{};
/// f.power = 1.5;
/// f.profile = {{1.2, 1, -10}, {1.5, 1, -9}, {1.8, 1, -10}};
/// std::println("{}", dm::stats::plot_tweedie_profile(f).x_label_text()); // Variance power p
/// @endcode
/// @par References
/// - P. K. Dunn and G. K. Smyth (2005). "Series evaluation of Tweedie exponential dispersion model
///   densities". Statistics and Computing 15(4), 267–280. doi:10.1007/s11222-005-4070-y
[[nodiscard]] graphics::RPlot plot_tweedie_profile(const TweedieRegressionResult& fit, double level = 0.95);

// ---------------------------------------------------------------- profile likelihood

/// @brief A profile log likelihood traced over a grid, with its likelihood-ratio and Wald intervals.
/// @par Example
/// @code
/// dm::stats::LikelihoodProfile p;
/// std::println("{}", p.level); // 0.95
/// @endcode
struct LikelihoodProfile {
  std::string parameter;              ///< Parameter name.
  double estimate{};                  ///< Maximum likelihood estimate.
  double standard_error{};            ///< Its standard error (for the Wald approximation).
  double max_log_likelihood{};        ///< Log likelihood at the estimate.
  std::vector<double> value;          ///< Grid of parameter values.
  std::vector<double> log_likelihood; ///< Profile log likelihood at each grid value.
  double lower{};                     ///< Likelihood-ratio interval lower limit.
  double upper{};                     ///< Likelihood-ratio interval upper limit.
  double wald_lower{};                ///< Wald interval lower limit.
  double wald_upper{};                ///< Wald interval upper limit.
  double level{0.95};                 ///< Confidence level.
};

/// @brief Traces a profile log likelihood and finds its likelihood-ratio interval with
///        profile_likelihood_interval().
/// @param parameter Parameter name.
/// @param estimate Maximum likelihood estimate.
/// @param standard_error Wald standard error (positive).
/// @param profile Maximized log likelihood with the parameter fixed.
/// @param level Confidence level.
/// @param points Grid points.
/// @param width Half-width of the grid in standard errors, widened to cover the interval.
/// @param lower_bound Smallest admissible parameter value (the grid and the search stay above it).
/// @param upper_bound Largest admissible parameter value.
/// @return The profile.
/// @throws std::invalid_argument If the standard error is not positive, the bounds do not contain
///         the estimate, or the settings are invalid.
/// @par Example
/// @code
/// const auto p = dm::stats::likelihood_profile("m", 2, 1, [](double x) { return -.5 * (x - 2) * (x - 2); });
/// std::println("{:.2f} {:.2f}", p.lower, p.wald_lower); // 0.04 0.04
/// @endcode
/// @see profile_likelihood_interval(), plot_likelihood_profile()
[[nodiscard]] LikelihoodProfile likelihood_profile(std::string parameter, double estimate, double standard_error,
                                                   const std::function<double(double)>& profile, double level = 0.95,
                                                   std::size_t points = 81, double width = 4,
                                                   double lower_bound = -std::numeric_limits<double>::infinity(),
                                                   double upper_bound = std::numeric_limits<double>::infinity());

/// @brief Draws the likelihood-ratio statistic \f$2\{\ell(\hat\theta)-\ell_p(\theta)\}\f$ with the
///        Wald parabola, the chi-square cut-off and both intervals.
///
/// Where the profile is not quadratic the two curves part and the intervals differ; the
/// likelihood-ratio interval is then the one to trust.
/// @param p Profile.
/// @return The plot.
/// @throws std::invalid_argument If the profile is empty.
/// @par Example
/// @code
/// const auto p = dm::stats::likelihood_profile("m", 2, 1, [](double x) { return -.5 * (x - 2) * (x - 2); });
/// std::println("{}", dm::stats::plot_likelihood_profile(p).x_label_text()); // m
/// @endcode
/// @par References
/// - D. J. Venzon and S. H. Moolgavkar (1988). "A Method for Computing Profile-Likelihood-Based
///   Confidence Intervals". Applied Statistics 37(1), 87–94. doi:10.2307/2347496
[[nodiscard]] graphics::RPlot plot_likelihood_profile(const LikelihoodProfile& p);

// ---------------------------------------------------------------- GEE

/// @brief Draws a GEE fit's working correlation matrix for one cluster and its model-based against
///        sandwich standard errors.
///
/// Standard errors far from the identity line mean the working correlation is wrong; the sandwich
/// errors stay valid, but the estimates lose efficiency.
/// @param fit GEE fit.
/// @param correlation Working correlation used in the fit.
/// @param cluster_size Visits shown in the matrix.
/// @param names Coefficient names.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p names does not match or @p cluster_size is zero.
/// @par Example
/// @code
/// dm::stats::GEEFit f{};
/// f.coefficients = {1};
/// f.correlation_parameter = .5;
/// f.model_covariance = dm::linalg::DenseMatrix<double>(1, 1, 1.0);
/// f.sandwich_covariance = dm::linalg::DenseMatrix<double>(1, 1, 2.0);
/// std::println("{}", dm::stats::plot_gee_correlation(f, dm::stats::GEECorrelation::AR1, 3, {"x"}).panel_count()); // 2
/// @endcode
/// @par References
/// - K.-Y. Liang and S. L. Zeger (1986). "Longitudinal data analysis using generalized linear
///   models". Biometrika 73(1), 13–22. doi:10.1093/biomet/73.1.13
[[nodiscard]] graphics::RLayout plot_gee_correlation(const GEEFit& fit, GEECorrelation correlation,
                                                     std::size_t cluster_size, const std::vector<std::string>& names);

} // namespace datamunge::stats
