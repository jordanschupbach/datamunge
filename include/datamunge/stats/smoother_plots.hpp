/// @file smoother_plots.hpp
/// @brief Figures for smoothers and density estimates: GAM terms and checks, spline bases,
///        smoothing-parameter selection, LOWESS, kernel densities and Gaussian processes.
#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/fda/bspline.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/gam.hpp>
#include <datamunge/stats/gaussian_process_regression.hpp>
#include <datamunge/stats/kernel_density.hpp>
#include <datamunge/stats/lowess.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::stats {

// ---------------------------------------------------------------- GAM

/// @brief Draws every term of an additive model in one grid: each univariate smooth with its
///        pointwise band and partial residuals, and each tensor interaction as filled contours.
///
/// Partial residuals are \f$\hat f_j(x_{ij})+r_i\f$ with working residuals \f$r_i\f$; they scatter
/// around the curve when the term is adequate. Bands are \f$\hat f_j\pm z\,\mathrm{se}\f$ from the
/// Bayesian covariance, so they include the smoothing bias. Panel subtitles give each term's
/// effective degrees of freedom.
/// @param fit Fitted additive model.
/// @param names Predictor names; empty uses x1, x2, ...
/// @param level Band level.
/// @param points Evaluation points per smooth.
/// @return The layout.
/// @throws std::invalid_argument If @p names does not match or the level is not in (0, 1).
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 40; ++i) x.push_back(i / 39.0), y.push_back(std::sin(6 * x.back()));
/// const auto fit = dm::stats::fit_gam(y, {x});
/// std::println("{}", dm::stats::plot_gam_terms(fit, {"x"}).panel_count()); // 1
/// @endcode
/// @par References
/// - S. N. Wood (2017). Generalized Additive Models: An Introduction with R, 2nd ed. CRC.
///   doi:10.1201/9781315370279
/// - G. Marra and S. N. Wood (2012). "Coverage properties of confidence intervals for generalized
///   additive model components". Scand. J. Statist. 39(1), 53–74. doi:10.1111/j.1467-9469.2011.00760.x
/// @see plot_gam_check()
[[nodiscard]] graphics::RLayout plot_gam_terms(const AdditiveModel& fit, const std::vector<std::string>& names = {},
                                               double level = 0.95, std::size_t points = 100);

/// @brief Draws the four standard GAM checks: a normal QQ plot of the deviance residuals, the
///        residuals against the linear predictor, their histogram and the response against the fitted values.
/// @param fit Fitted additive model.
/// @return A 2×2 layout.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 40; ++i) x.push_back(i / 39.0), y.push_back(std::sin(6 * x.back()) + 0.1 * (i % 3));
/// std::println("{}", dm::stats::plot_gam_check(dm::stats::fit_gam(y, {x})).panel_count()); // 4
/// @endcode
/// @par References
/// - S. N. Wood (2017). Generalized Additive Models, 2nd ed., section 6.9 (gam.check). doi:10.1201/9781315370279
[[nodiscard]] graphics::RLayout plot_gam_check(const AdditiveModel& fit);

// ---------------------------------------------------------------- splines

/// @brief Draws a B-spline basis with its knots and, when coefficients are given, the weighted
///        basis functions \f$c_jB_j(x)\f$ whose sum is the fitted curve.
/// @param basis The basis.
/// @param coefficients One coefficient per basis function, or empty.
/// @param points Evaluation points.
/// @return One panel without coefficients, two with them.
/// @throws std::invalid_argument If the coefficient count does not match.
/// @par Example
/// @code
/// const auto b = dm::fda::BSplineBasis::open_uniform(3, 6);
/// std::println("{}", dm::stats::plot_spline_basis(b, {0, 1, 0, 2, 1, 0}).panel_count()); // 2
/// @endcode
/// @par References
/// - C. de Boor (2001). A Practical Guide to Splines, revised ed. Springer.
/// - P. H. C. Eilers and B. D. Marx (1996). "Flexible smoothing with B-splines and penalties".
///   Statistical Science 11(2), 89–121. doi:10.1214/ss/1038425655
[[nodiscard]] graphics::RLayout plot_spline_basis(const fda::BSplineBasis& basis,
                                                  const std::vector<double>& coefficients = {},
                                                  std::size_t points = 200);

/// @brief GCV, AIC and REML scores of P-spline fits over a grid of smoothing parameters.
/// @par Example
/// @code
/// dm::stats::SmoothingCriteria c;
/// std::println("{}", c.lambda.size()); // 0
/// @endcode
struct SmoothingCriteria {
  std::vector<double> lambda;  ///< Smoothing parameters, increasing.
  std::vector<double> edf;     ///< Effective degrees of freedom of each fit.
  std::vector<double> gcv;     ///< \f$n\,\mathrm{RSS}/(n-\mathrm{edf})^2\f$.
  std::vector<double> aic;     ///< \f$n\log(\mathrm{RSS}/n)+2\,\mathrm{edf}\f$ (constant dropped).
  std::vector<double> reml;    ///< Minus twice the restricted log-likelihood, up to a constant.
  std::size_t best_gcv{0};     ///< Index of the smallest GCV.
  std::size_t best_aic{0};     ///< Index of the smallest AIC.
  std::size_t best_reml{0};    ///< Index of the smallest REML criterion.
};

/// @brief Fits a Gaussian P-spline at each smoothing parameter and scores it by GCV, AIC and REML.
///
/// The REML criterion treats the penalty as a Gaussian prior on the penalized part of the
/// coefficients, with the scale profiled out:
/// \f$(n-m)\log\hat\phi+\log|X^\top X+\lambda P|-(K-m)\log\lambda\f$,
/// \f$\hat\phi=(\mathrm{RSS}+\lambda\beta^\top P\beta)/(n-m)\f$, where @c m is the penalty order.
/// @param x Covariate.
/// @param y Response.
/// @param basis Spline basis.
/// @param lambdas Smoothing parameters (positive; sorted internally).
/// @param penalty_order Difference order of the penalty.
/// @return The scores.
/// @throws std::invalid_argument If a parameter is not positive or there are too few.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 50; ++i) x.push_back(i / 49.0), y.push_back(std::sin(6 * x.back()) + 0.2 * std::cos(37.0 * i));
/// const auto c = dm::stats::pspline_smoothing_criteria(x, y, dm::fda::BSplineBasis::open_uniform(3, 15), {1e-3, 1, 1e3});
/// std::println("{}", c.edf[0] > c.edf[2]); // true
/// @endcode
/// @par References
/// - S. N. Wood (2011). "Fast stable restricted maximum likelihood and marginal likelihood
///   estimation of semiparametric generalized linear models". JRSS B 73(1), 3–36.
///   doi:10.1111/j.1467-9868.2010.00749.x
/// - P. Craven and G. Wahba (1979). "Smoothing noisy data with spline functions". Numerische
///   Mathematik 31, 377–403. doi:10.1007/BF01404567
[[nodiscard]] SmoothingCriteria pspline_smoothing_criteria(const std::vector<double>& x, const std::vector<double>& y,
                                                           const fda::BSplineBasis& basis,
                                                           std::vector<double> lambdas,
                                                           std::size_t penalty_order = 2);

/// @brief Draws GCV, AIC and REML against log10 of the smoothing parameter, each minimum marked,
///        with effective degrees of freedom along the top.
/// @param criteria Scores from pspline_smoothing_criteria().
/// @return A 1×3 layout.
/// @throws std::invalid_argument If there are fewer than two parameters.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 50; ++i) x.push_back(i / 49.0), y.push_back(std::sin(6 * x.back()) + 0.2 * std::cos(37.0 * i));
/// const auto c = dm::stats::pspline_smoothing_criteria(x, y, dm::fda::BSplineBasis::open_uniform(3, 15), {1e-3, 1, 1e3});
/// std::println("{}", dm::stats::plot_smoothing_criteria(c).panel_count()); // 3
/// @endcode
[[nodiscard]] graphics::RLayout plot_smoothing_criteria(const SmoothingCriteria& criteria);

// ---------------------------------------------------------------- LOWESS

/// @brief A LOWESS fit with a pointwise bootstrap band.
/// @par Example
/// @code
/// dm::stats::LowessBand b;
/// std::println("{}", b.lower.size()); // 0
/// @endcode
struct LowessBand {
  LowessFit fit;              ///< The fit to the data.
  std::vector<double> lower;  ///< Lower band at fit.x (empty without bootstrap).
  std::vector<double> upper;  ///< Upper band at fit.x.
  double span{2.0 / 3.0};     ///< Fraction of points in each local fit.
  double level{0.95};         ///< Band level.
};

/// @brief Fits LOWESS and, optionally, a residual-bootstrap band.
///
/// Each replicate adds resampled residuals to the fitted values and refits. The band is the fit
/// plus the pointwise percentiles of each refit's deviation from the mean refit, so it is centred
/// on the fit. It shows variability, not bias.
/// @param x Covariate.
/// @param y Response.
/// @param span Fraction of points in each local fit.
/// @param iterations Robustness iterations.
/// @param bootstrap Replicates (0 for no band).
/// @param level Band level.
/// @param seed Random seed.
/// @return The fit and band.
/// @throws std::invalid_argument As lowess(), or if the level is not in (0, 1).
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 30; ++i) x.push_back(i), y.push_back(i % 5);
/// const auto b = dm::stats::lowess_band(x, y, 0.5, 3, 50);
/// std::println("{}", b.lower.size()); // 30
/// @endcode
/// @par References
/// - W. S. Cleveland (1979). "Robust locally weighted regression and smoothing scatterplots".
///   JASA 74(368), 829–836. doi:10.1080/01621459.1979.10481038
[[nodiscard]] LowessBand lowess_band(const std::vector<double>& x, const std::vector<double>& y, double span = 2.0 / 3.0,
                                     int iterations = 3, std::size_t bootstrap = 0, double level = 0.95,
                                     std::uint64_t seed = 1);

/// @brief Draws a LOWESS fit over the data, with its band when present and a bracket showing the
///        width of the local window at the median of x.
/// @param x Covariate.
/// @param y Response.
/// @param band Fit from lowess_band().
/// @return The plot.
/// @throws std::invalid_argument If @p x and @p y differ in size.
/// @par Example
/// @code
/// std::vector<double> x, y;
/// for (int i = 0; i < 30; ++i) x.push_back(i), y.push_back(i % 5);
/// std::println("{}", dm::stats::plot_lowess(x, y, dm::stats::lowess_band(x, y, 0.5)).subtitle_text()); // span 0.5 (15 of 30 points per local fit)
/// @endcode
[[nodiscard]] graphics::RPlot plot_lowess(const std::vector<double>& x, const std::vector<double>& y,
                                          const LowessBand& band);

// ---------------------------------------------------------------- kernel density

/// @brief Draws a kernel density estimate with a rug of the sample, the support boundary when
///        reflection is used and, optionally, a bootstrap variability band.
/// @param kde The density.
/// @param bootstrap Bootstrap replicates for the band (0 for none).
/// @param level Band level.
/// @param seed Random seed.
/// @param points Evaluation points.
/// @return The plot; the subtitle gives the bandwidth.
/// @throws std::invalid_argument If the level is not in (0, 1) or @p points is below two.
/// @par Example
/// @code
/// const dm::stats::GaussianKernelDensity k({1, 2, 2.5, 4}, 0.5);
/// std::println("{}", dm::stats::plot_kde(k).subtitle_text()); // bandwidth 0.5, n = 4
/// @endcode
/// @par References
/// - B. W. Silverman (1986). Density Estimation for Statistics and Data Analysis. Chapman and Hall.
///   doi:10.1201/9781315140919
[[nodiscard]] graphics::RPlot plot_kde(const GaussianKernelDensity& kde, std::size_t bootstrap = 0, double level = 0.95,
                                       std::uint64_t seed = 1, std::size_t points = 256);

/// @brief Least-squares cross-validation score of a Gaussian KDE,
///        \f$\int\hat f^2-\frac2n\sum_i\hat f_{-i}(x_i)\f$, computed exactly.
/// @param sample Sample (at least two values).
/// @param bandwidth Positive bandwidth.
/// @return The score; smaller is better.
/// @throws std::invalid_argument If the sample is too small or the bandwidth is not positive.
/// @par Example
/// @code
/// const std::vector<double> s{-2.1, -1.9, -2.0, -1.7, -2.3, 2.0, 1.8, 2.2, 2.1, 1.9};
/// const auto best = dm::stats::kde_lscv_bandwidth(s);
/// std::println("{}", dm::stats::kde_lscv_objective(s, best.bandwidth) <= dm::stats::kde_lscv_objective(s, 2 * best.bandwidth)); // true
/// @endcode
/// @see kde_lscv_bandwidth()
[[nodiscard]] double kde_lscv_objective(const std::vector<double>& sample, double bandwidth);

/// @brief Draws densities at several bandwidths, and the LSCV score against bandwidth with each
///        bandwidth and the LSCV minimum marked.
/// @param sample Sample.
/// @param bandwidths Bandwidths to compare.
/// @param labels One label per bandwidth (for example the selector that chose it); empty uses the values.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If there are no bandwidths or the labels do not match.
/// @par Example
/// @code
/// const std::vector<double> s{0, 0.3, 1, 1.4, 2, 2.2, 3.5};
/// std::println("{}", dm::stats::plot_bandwidths(s, {0.2, 0.6}).panel_count()); // 2
/// @endcode
/// @par References
/// - M. P. Wand and M. C. Jones (1995). Kernel Smoothing. Chapman and Hall. doi:10.1201/b14876
[[nodiscard]] graphics::RLayout plot_bandwidths(const std::vector<double>& sample, const std::vector<double>& bandwidths,
                                                const std::vector<std::string>& labels = {});

// ---------------------------------------------------------------- Gaussian processes

/// @brief Draws sample paths from a Gaussian process's prior and posterior over the range of one
///        predictor, with the mean and pointwise band.
/// @param gp Fitted Gaussian process with a single predictor.
/// @param data Training data (its points are drawn on the posterior panel).
/// @param predictor Predictor column name.
/// @param response Response column name.
/// @param samples Number of sample paths per panel.
/// @param seed Random seed.
/// @param points Grid points.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If the model has more than one predictor or the columns are missing.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("x", std::vector<double>{0, 1, 2, 3, 4});
/// d.add_column("y", std::vector<double>{0, 1, 0, -1, 0});
/// const dm::stats::GaussianProcessRegression gp(d, "y ~ x", {.length_scale = 1, .noise_ratio = .1});
/// std::println("{}", dm::stats::plot_gp_samples(gp, d, "x", "y").panel_count()); // 2
/// @endcode
/// @par References
/// - C. E. Rasmussen and C. K. I. Williams (2006). Gaussian Processes for Machine Learning. MIT
///   Press, chapter 2.
[[nodiscard]] graphics::RLayout plot_gp_samples(const GaussianProcessRegression& gp, const dstruct::DataFrame& data,
                                                const std::string& predictor, const std::string& response,
                                                std::size_t samples = 5, std::uint64_t seed = 1,
                                                std::size_t points = 120);

/// @brief Draws a Gaussian process's fitted covariance against distance (with the noise variance
///        at zero distance) and its prior covariance over the training rows as a heatmap.
/// @param gp Fitted Gaussian process.
/// @param data Training data.
/// @param predictor Predictor whose units the distance axis uses; empty uses standardized distance.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p predictor is not the model's single predictor.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("x", std::vector<double>{0, 1, 2, 3, 4});
/// d.add_column("y", std::vector<double>{0, 1, 0, -1, 0});
/// const dm::stats::GaussianProcessRegression gp(d, "y ~ x", {.length_scale = 1, .noise_ratio = .1});
/// std::println("{}", dm::stats::plot_gp_kernel(gp, d, "x").panel_count()); // 2
/// @endcode
/// @par References
/// - C. E. Rasmussen and C. K. I. Williams (2006). Gaussian Processes for Machine Learning, chapter 4.
[[nodiscard]] graphics::RLayout plot_gp_kernel(const GaussianProcessRegression& gp, const dstruct::DataFrame& data,
                                               const std::string& predictor = "");

/// @brief Draws the log marginal likelihood over the length-scale × noise-ratio search grid as
///        filled contours on log axes, with the selected pair marked.
/// @param gp Gaussian process fitted with both hyperparameters selected by grid search.
/// @return The plot.
/// @throws std::invalid_argument If either hyperparameter was fixed.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("x", std::vector<double>{0, 1, 2, 3, 4, 5});
/// d.add_column("y", std::vector<double>{0, 1, 0, -1, 0, 1});
/// const dm::stats::GaussianProcessRegression gp(d, "y ~ x", {.n_length_scale_grid = 5, .n_noise_grid = 4});
/// std::println("{}", dm::stats::plot_gp_likelihood(gp).title_text()); // Log marginal likelihood
/// @endcode
/// @par References
/// - C. E. Rasmussen and C. K. I. Williams (2006). Gaussian Processes for Machine Learning, section 5.4.
[[nodiscard]] graphics::RPlot plot_gp_likelihood(const GaussianProcessRegression& gp);

} // namespace datamunge::stats
