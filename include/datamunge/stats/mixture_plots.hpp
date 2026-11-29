#pragma once
/// @file mixture_plots.hpp
/// @brief Model-agnostic plots for two-dimensional Gaussian mixtures: component ellipses,
///        information-criterion curves and classification uncertainty.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief One bivariate Gaussian component of a mixture.
struct GaussianComponent2D {
  double weight{1};  ///< Mixing weight.
  double mean_x{0};  ///< Mean of the first coordinate.
  double mean_y{0};  ///< Mean of the second coordinate.
  double var_x{1};   ///< Variance of the first coordinate.
  double cov_xy{0};  ///< Covariance of the two coordinates.
  double var_y{1};   ///< Variance of the second coordinate.
};

/// @brief Points on the ellipse that holds probability @p mass of a bivariate normal.
///
/// The ellipse is mean + sqrt(c) L u for unit vectors u, where L L' is the covariance and
/// c = −2 log(1 − mass) is the chi-squared(2) quantile.
/// @param component Mean and covariance.
/// @param mass Probability inside the ellipse, in (0, 1).
/// @param segments Number of segments (the first point is repeated at the end).
/// @return x then y coordinates.
/// @throws std::invalid_argument For mass outside (0, 1), fewer than 3 segments, or a covariance that is not positive definite.
/// @par Example
/// @code
/// const auto [x, y] = dm::stats::gaussian_ellipse({.var_x = 4, .var_y = 1}, 1 - std::exp(-0.5), 4);
/// std::println("{} {}", x[0], y[1]); // 2 1
/// @endcode
/// @see plot_mixture_components()
[[nodiscard]] std::pair<std::vector<double>, std::vector<double>> gaussian_ellipse(const GaussianComponent2D& component, double mass,
                                                                                   std::size_t segments = 72);

/// @brief Draws a two-dimensional Gaussian mixture over its data: points coloured by their most
///        probable component, the 50% and 95% probability ellipses of every component, and its
///        mean as a dark point; each legend entry gives the component's weight.
///
/// The subtitle reads "K components; weights w₁, w₂, …".
/// @param x First coordinates.
/// @param y Second coordinates.
/// @param components Mixture components.
/// @param responsibilities Posterior membership, rows × components.
/// @param x_label X-axis label.
/// @param y_label Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, no components, or as gaussian_ellipse().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> r(2, 2, {1, 0, 0, 1});
/// const auto p = dm::stats::plot_mixture_components({0, 3}, {0, 0}, {{.weight = 0.5}, {.weight = 0.5, .mean_x = 3}}, r);
/// std::println("{}", p.subtitle_text()); // 2 components; weights 0.5, 0.5
/// @endcode
/// @par References
/// - G. McLachlan and D. Peel (2000). Finite Mixture Models. Wiley.
/// @see gaussian_ellipse(), plot_classification_uncertainty(), plot_information_criterion()
[[nodiscard]] graphics::RPlot plot_mixture_components(const std::vector<double>& x, const std::vector<double>& y,
                                                      const std::vector<GaussianComponent2D>& components,
                                                      const linalg::DenseMatrix<double>& responsibilities, const std::string& x_label = "x1",
                                                      const std::string& y_label = "x2");

/// @brief One scored model in a comparison (e.g. a mixture with a given component count and covariance structure).
struct ModelScore {
  std::string family; ///< Line the model belongs to (e.g. "Tied").
  double size{0};     ///< Position on the x axis (e.g. number of components).
  double score{0};    ///< Criterion value; non-finite scores (failed fits) are skipped.
};

/// @brief Draws an information criterion against model size, one line per family, and marks the best model.
///
/// The subtitle reads "best: FAMILY at SIZE (CRITERION S); next family F at SIZE, D higher" (or
/// "lower" when larger is better); the second clause is omitted with one family. Integer sizes
/// (at most 12 distinct) get one x tick each.
/// @param scores Scored models.
/// @param criterion Criterion name for labels (e.g. "BIC").
/// @param lower_is_better Whether smaller scores are better.
/// @param size_label X-axis label.
/// @return The plot.
/// @throws std::invalid_argument If no score is finite.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_information_criterion({{"A", 1, 10}, {"A", 2, 7}, {"B", 1, 9}, {"B", 2, 8}});
/// std::println("{}", p.subtitle_text()); // best: A at 2 (BIC 7); next family B at 2, 1 higher
/// @endcode
/// @par References
/// - G. Schwarz (1978). Estimating the dimension of a model. Annals of Statistics 6(2), 461–464.
/// @see plot_mixture_components()
[[nodiscard]] graphics::RPlot plot_information_criterion(const std::vector<ModelScore>& scores, const std::string& criterion = "BIC",
                                                         bool lower_is_better = true, const std::string& size_label = "components");

/// @brief Classification uncertainty 1 − maxₖ rᵢₖ for every row of a responsibility matrix.
/// @param responsibilities Posterior membership, rows × components.
/// @return One value per row, between 0 and 1 − 1/K.
/// @par Example
/// @code
/// std::println("{}", dm::stats::classification_uncertainty(dm::linalg::DenseMatrix<double>(2, 2, {0.9, 0.1, 0.5, 0.5}))); // [0.09999999999999998, 0.5]
/// @endcode
/// @see plot_classification_uncertainty()
[[nodiscard]] std::vector<double> classification_uncertainty(const linalg::DenseMatrix<double>& responsibilities);

/// @brief Draws points coloured by their most probable component, with marker radius growing
///        with classification uncertainty; points above @p threshold get an orange halo.
///
/// The radius is 2 + 10 u / (1 − 1/K) pixels; a halo is 4 pixels wider. The subtitle reads "M of N points with uncertainty
/// above T; largest U".
/// @param x First coordinates.
/// @param y Second coordinates.
/// @param responsibilities Posterior membership, rows × components (K ≥ 2).
/// @param threshold Uncertainty above which a point is ringed.
/// @param x_label X-axis label.
/// @param y_label Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes or fewer than two components.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> r(3, 2, {1, 0, 0.6, 0.4, 0, 1});
/// std::println("{}", dm::stats::plot_classification_uncertainty({0, 1, 2}, {0, 0, 0}, r).subtitle_text()); // 1 of 3 points with uncertainty above 0.1; largest 0.4
/// @endcode
/// @par References
/// - C. Fraley and A. E. Raftery (2002). Model-based clustering, discriminant analysis, and density estimation. JASA 97(458), 611–631.
/// @see classification_uncertainty(), plot_mixture_components()
[[nodiscard]] graphics::RPlot plot_classification_uncertainty(const std::vector<double>& x, const std::vector<double>& y,
                                                              const linalg::DenseMatrix<double>& responsibilities, double threshold = 0.1,
                                                              const std::string& x_label = "x1", const std::string& y_label = "x2");

} // namespace datamunge::stats
