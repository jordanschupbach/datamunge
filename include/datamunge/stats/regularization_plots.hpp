/// @file regularization_plots.hpp
/// @brief Figures for penalized regression and covariance estimation: coefficient paths, fused and
///        graphical lasso, knockoff statistics, covariance shrinkage and partial least squares.
#pragma once

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/covariance_shrinkage.hpp>
#include <datamunge/stats/elastic_net.hpp>
#include <datamunge/stats/fused_lasso.hpp>
#include <datamunge/stats/graphical_lasso.hpp>
#include <datamunge/stats/group_lasso.hpp>
#include <datamunge/stats/knockoffs.hpp>
#include <datamunge/stats/simpls.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

// ---------------------------------------------------------------- coefficient paths

/// @brief Quantity on the horizontal axis of a coefficient-path plot.
/// @par Example
/// @code
/// const auto a = dm::stats::PathAxis::l1_norm;
/// std::println("{}", a == dm::stats::PathAxis::l1_norm); // true
/// @endcode
enum class PathAxis {
  log_lambda,          ///< Natural log of the penalty (strongest penalty on the right).
  l1_norm,             ///< Sum of absolute coefficients.
  deviance_explained,  ///< Fraction of the response sum of squares explained (R²).
};

/// @brief Coefficients along a regularization path with the summaries used as plot axes.
/// @par Example
/// @code
/// dm::stats::CoefficientPath p;
/// std::println("{}", p.lambda.size()); // 0
/// @endcode
struct CoefficientPath {
  std::vector<std::string> names;          ///< Coefficient names.
  std::vector<double> lambda;              ///< Penalty of each fit, in path order.
  linalg::DenseMatrix<double> coefficients;///< One row per fit, one column per coefficient.
  std::vector<double> l1_norm;             ///< Sum of |coefficient| per fit.
  std::vector<double> deviance_explained;  ///< 1 − RSS/TSS per fit.
  std::vector<std::size_t> nonzero;        ///< Nonzero coefficients per fit (degrees of freedom of the lasso).
  std::vector<std::size_t> groups;         ///< Optional group label per coefficient; empty if ungrouped.
  std::vector<std::string> group_names;    ///< Names of the groups in ascending label order.
};

/// @brief Builds a coefficient path from any sequence of fits on the same design.
///
/// The explained fraction is \f$1-\sum(y-\hat y)^2/\sum(y-\bar y)^2\f$ with
/// \f$\hat y=b_0+x^\top\beta\f$; when @p intercepts is empty each fit's intercept is the mean
/// residual \f$\bar y-\bar x^\top\beta\f$.
/// @param names Coefficient names.
/// @param lambda Penalty of each fit.
/// @param coefficients One row per fit.
/// @param x Design without the intercept column.
/// @param y Response.
/// @param intercepts Intercept of each fit, or empty.
/// @return The path.
/// @throws std::invalid_argument If the shapes do not match.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(3, 1, std::vector<double>{0, 1, 2}), b(2, 1, std::vector<double>{0, 1});
/// const auto p = dm::stats::coefficient_path({"x"}, {1, 0}, b, x, {0, 1, 2});
/// std::println("{} {}", p.deviance_explained[0], p.deviance_explained[1]); // 0 1
/// @endcode
/// @see plot_coefficient_path()
[[nodiscard]] CoefficientPath coefficient_path(std::vector<std::string> names, std::vector<double> lambda,
                                               const linalg::DenseMatrix<double>& coefficients,
                                               const linalg::DenseMatrix<double>& x, const std::vector<double>& y,
                                               const std::vector<double>& intercepts = {});

/// @brief The full-data path of an elastic net fitted with cross-validation.
/// @param fit Elastic net with an automatic penalty path.
/// @param x Its design matrix without the intercept, columns in predictor_names() order.
/// @param y Its response.
/// @return The path.
/// @throws std::invalid_argument If the fit has no path (a fixed penalty) or the shapes differ.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("x", std::vector<double>{-1, -1, 1, 1});
/// d.add_column("y", std::vector<double>{1, 1, 5, 5});
/// const dm::stats::ElasticNet m(d, "y ~ x", {.5, -1, 5, 2});
/// const dm::linalg::DenseMatrix<double> x(4, 1, std::vector<double>{-1, -1, 1, 1});
/// std::println("{}", dm::stats::coefficient_path(m, x, {1, 1, 5, 5}).lambda.size()); // 5
/// @endcode
[[nodiscard]] CoefficientPath coefficient_path(const ElasticNet& fit, const linalg::DenseMatrix<double>& x,
                                               const std::vector<double>& y);

/// @brief The path of a group lasso, with each coefficient's group.
/// @param path Fits from group_lasso_path().
/// @param x Its design.
/// @param y Its response.
/// @param groups Group label of each column, as passed to group_lasso_path().
/// @param names Coefficient names; empty uses x1, x2, ...
/// @param group_names Group names in ascending label order; empty uses the labels.
/// @return The path.
/// @throws std::invalid_argument If the path is empty or the shapes differ.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 2, std::vector<double>{1, 0, 0, 1, -1, 0, 0, -1});
/// const auto path = dm::stats::group_lasso_path(x, {1, 1, -1, -1}, {0, 1}, {.lambdas = {1, 0.1}});
/// std::println("{}", dm::stats::coefficient_path(path, x, {1, 1, -1, -1}, {0, 1}).names[1]); // x2
/// @endcode
[[nodiscard]] CoefficientPath coefficient_path(const std::vector<GroupLassoFit>& path,
                                               const linalg::DenseMatrix<double>& x, const std::vector<double>& y,
                                               const std::vector<std::size_t>& groups,
                                               std::vector<std::string> names = {},
                                               std::vector<std::string> group_names = {});

/// @brief Draws every coefficient along a regularization path.
///
/// Numbers along the top give the count of nonzero coefficients where it changes, and each line is
/// named at its least penalized fit. For a grouped path the lines are
/// coloured by group and a vertical line marks where each group enters the model.
/// @param path Coefficient path.
/// @param axis Horizontal axis.
/// @return The plot.
/// @throws std::invalid_argument If the path is empty.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(3, 1, std::vector<double>{0, 1, 2}), b(2, 1, std::vector<double>{0, 1});
/// const auto p = dm::stats::coefficient_path({"x"}, {1, 0.5}, b, x, {0, 1, 2});
/// std::println("{}", dm::stats::plot_coefficient_path(p, dm::stats::PathAxis::l1_norm).x_label_text()); // L1 norm of the coefficients
/// @endcode
/// @par References
/// - J. Friedman, T. Hastie and R. Tibshirani (2010). "Regularization Paths for Generalized Linear
///   Models via Coordinate Descent". Journal of Statistical Software 33(1). doi:10.18637/jss.v033.i01
/// - M. Yuan and Y. Lin (2006). "Model selection and estimation in regression with grouped
///   variables". JRSS B 68(1), 49–67. doi:10.1111/j.1467-9868.2005.00532.x
[[nodiscard]] graphics::RPlot plot_coefficient_path(const CoefficientPath& path, PathAxis axis = PathAxis::log_lambda);

// ---------------------------------------------------------------- fused lasso

/// @brief Draws a fused-lasso fit as a step function over ordered coefficients, with the unpenalized
///        values and vertical lines at the jumps.
/// @param fit Fused-lasso fit.
/// @param observed Unpenalized value at each position (for example the raw signal); empty omits them.
/// @param position Position of each coefficient; empty uses 1, 2, ...
/// @return The plot.
/// @throws std::invalid_argument If the sizes differ from the number of coefficients.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 4);
/// for (std::size_t i = 0; i < 4; ++i) x(i, i) = 1;
/// const auto fit = dm::stats::fused_lasso(x, {0, 0, 2, 2}, {.lambda_difference = 0.01});
/// std::println("{}", dm::stats::plot_fused_lasso(fit, {0, 0, 2, 2}).subtitle_text()); // 2 segments, 1 jump
/// @endcode
/// @par References
/// - R. Tibshirani, M. Saunders, S. Rosset, J. Zhu and K. Knight (2005). "Sparsity and smoothness
///   via the fused lasso". JRSS B 67(1), 91–108. doi:10.1111/j.1467-9868.2005.00490.x
[[nodiscard]] graphics::RPlot plot_fused_lasso(const FusedLassoFit& fit, const std::vector<double>& observed = {},
                                               const std::vector<double>& position = {});

// ---------------------------------------------------------------- graphical lasso

/// @brief Partial correlations \f$-\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}\f$ from a precision matrix (ones on the diagonal).
/// @param precision Positive-definite precision matrix.
/// @return The partial-correlation matrix.
/// @throws std::invalid_argument If the matrix is not square or a diagonal entry is not positive.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> t(2, 2, std::vector<double>{2, -1, -1, 2});
/// std::println("{}", dm::stats::partial_correlations(t)(0, 1)); // 0.5
/// @endcode
[[nodiscard]] linalg::DenseMatrix<double> partial_correlations(const linalg::DenseMatrix<double>& precision);

/// @brief Draws a graphical-lasso fit as a conditional-independence network and a heatmap of the
///        partial correlations.
/// @param fit Graphical-lasso fit.
/// @param names Variable names.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p names does not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(3, 3, std::vector<double>{1, .5, .2, .5, 1, .4, .2, .4, 1});
/// std::println("{}", dm::stats::plot_graphical_lasso(dm::stats::graphical_lasso(s, .1), {"a", "b", "c"}).panel_count()); // 2
/// @endcode
/// @par References
/// - J. Friedman, T. Hastie and R. Tibshirani (2008). "Sparse inverse covariance estimation with
///   the graphical lasso". Biostatistics 9(3), 432–441. doi:10.1093/biostatistics/kxm045
[[nodiscard]] graphics::RLayout plot_graphical_lasso(const GraphicalLassoResult& fit,
                                                     const std::vector<std::string>& names);

/// @brief Fits the graphical lasso at each penalty.
/// @param covariance Empirical covariance.
/// @param penalties Penalties, in any order.
/// @return One fit per penalty.
/// @throws std::invalid_argument As graphical_lasso().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(2, 2, std::vector<double>{1, .5, .5, 1});
/// std::println("{}", dm::stats::graphical_lasso_path(s, {.1, .6})[1].edges.size()); // 0
/// @endcode
[[nodiscard]] std::vector<GraphicalLassoResult> graphical_lasso_path(const linalg::DenseMatrix<double>& covariance,
                                                                     const std::vector<double>& penalties);

/// @brief Draws the networks of a graphical-lasso path on a common circular layout, with the number
///        of edges against the penalty.
/// @param penalties Penalty of each fit.
/// @param fits Fits from graphical_lasso_path() (at most four networks are drawn, evenly chosen).
/// @param names Variable names.
/// @return The layout.
/// @throws std::invalid_argument If the sizes differ or there are no fits.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(2, 2, std::vector<double>{1, .5, .5, 1});
/// const auto fits = dm::stats::graphical_lasso_path(s, {.1, .6});
/// std::println("{}", dm::stats::plot_graphical_lasso_path({.1, .6}, fits, {"a", "b"}).panel_count()); // 3
/// @endcode
[[nodiscard]] graphics::RLayout plot_graphical_lasso_path(const std::vector<double>& penalties,
                                                          const std::vector<GraphicalLassoResult>& fits,
                                                          const std::vector<std::string>& names);

// ---------------------------------------------------------------- knockoffs

/// @brief Draws knockoff statistics \f$W_j\f$ with the selection threshold, selected predictors in red.
///
/// Predictors at or above the threshold are selected. The count of statistics at or below minus
/// the threshold estimates the number of false selections, so the negative threshold is drawn too.
/// @param result Knockoff filter result.
/// @param names Predictor names; empty uses X1, X2, ...
/// @param fdr Target false discovery rate (for the subtitle).
/// @return The plot.
/// @throws std::invalid_argument If @p names does not match the statistics.
/// @par Example
/// @code
/// dm::stats::KnockoffFilterResult r;
/// r.statistics = {2, -0.5, 1.5, 0.1};
/// r.threshold = 1.5;
/// r.selected = {0, 2};
/// std::println("{}", dm::stats::plot_knockoff_statistics(r, {}, 0.2).subtitle_text()); // target FDR 0.2; threshold 1.5; 2 selected
/// @endcode
/// @par References
/// - E. Candès, Y. Fan, L. Janson and J. Lv (2018). "Panning for gold: model-X knockoffs for high
///   dimensional controlled variable selection". JRSS B 80(3), 551–577. doi:10.1111/rssb.12265
[[nodiscard]] graphics::RPlot plot_knockoff_statistics(const KnockoffFilterResult& result,
                                                       const std::vector<std::string>& names, double fdr);

// ---------------------------------------------------------------- covariance shrinkage

/// @brief A named covariance estimate.
/// @par Example
/// @code
/// const dm::stats::NamedCovariance c{"sample", dm::linalg::DenseMatrix<double>(2, 2, 1.0)};
/// std::println("{}", c.name); // sample
/// @endcode
struct NamedCovariance {
  std::string name;                       ///< Legend label.
  linalg::DenseMatrix<double> covariance; ///< Covariance matrix.
};

/// @brief Draws the sorted eigenvalues of several covariance estimates, and the last estimate as a
///        correlation heatmap.
///
/// Sample covariances from few observations have eigenvalues that are too spread out: the large
/// ones too large and the small ones too small (zero when there are fewer observations than
/// variables). Shrinkage pulls them toward their mean. When the leading eigenvalue dwarfs the rest
/// the axis is clipped and the leading values are given in the subtitle. Correlations are coloured
/// blue when positive and red when negative.
/// @param estimates Covariance estimates (the first is usually the sample covariance).
/// @param names Variable names for the heatmap; empty omits labels.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If there are no estimates or their sizes differ.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(2, 2, std::vector<double>{2, 1, 1, 2}), t(2, 2, std::vector<double>{2, .5, .5, 2});
/// std::println("{}", dm::stats::plot_covariance_shrinkage({{"sample", s}, {"shrunk", t}}).panel_count()); // 2
/// @endcode
/// @par References
/// - O. Ledoit and M. Wolf (2004). "A well-conditioned estimator for large-dimensional covariance
///   matrices". Journal of Multivariate Analysis 88(2), 365–411. doi:10.1016/S0047-259X(03)00096-4
[[nodiscard]] graphics::RLayout plot_covariance_shrinkage(const std::vector<NamedCovariance>& estimates,
                                                          const std::vector<std::string>& names = {});

// ---------------------------------------------------------------- partial least squares

/// @brief Variable importance in projection (VIP) of each predictor.
///
/// \f$\mathrm{VIP}_j=\sqrt{p\sum_a \mathrm{SS}_a(w_{ja}/\lVert w_a\rVert)^2/\sum_a\mathrm{SS}_a}\f$,
/// where \f$\mathrm{SS}_a\f$ is the response sum of squares explained by component @c a. Their
/// squares average one, so values above one are usually read as important.
/// @param fit SIMPLS fit.
/// @param count Components used; empty uses all.
/// @return One score per predictor.
/// @throws std::invalid_argument If @p count is zero or exceeds the fitted components.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 2, std::vector<double>{1, 0, 2, 1, 3, 0, 4, 1}), y(4, 1, std::vector<double>{1, 2, 3, 4});
/// const auto v = dm::stats::vip_scores(dm::stats::fit_simpls(x, y, 1));
/// std::println("{:.3f}", v[0] * v[0] + v[1] * v[1]); // 2.000
/// @endcode
/// @par References
/// - S. Wold, M. Sjöström and L. Eriksson (2001). "PLS-regression: a basic tool of chemometrics".
///   Chemometrics and Intelligent Laboratory Systems 58(2), 109–130. doi:10.1016/S0169-7439(01)00155-1
[[nodiscard]] std::vector<double> vip_scores(const SIMPLSFit& fit, std::optional<std::size_t> count = std::nullopt);

/// @brief Draws a PLS fit: scores on the first two components, predictor loadings, held-out error by
///        number of components (when given) and VIP scores.
/// @param fit SIMPLS fit.
/// @param predictor_names Predictor names.
/// @param held_out_error Held-out error for 0, 1, ... components (from cross_validate_simpls()); empty omits the panel.
/// @return A layout of three or four panels.
/// @throws std::invalid_argument If @p predictor_names does not match the fit.
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(4, 2, std::vector<double>{1, 0, 2, 1, 3, 0, 4, 1}), y(4, 1, std::vector<double>{1, 2, 3, 4});
/// std::println("{}", dm::stats::plot_pls(dm::stats::fit_simpls(x, y, 2), {"a", "b"}).panel_count()); // 3
/// @endcode
/// @see vip_scores()
[[nodiscard]] graphics::RLayout plot_pls(const SIMPLSFit& fit, const std::vector<std::string>& predictor_names,
                                         const std::vector<double>& held_out_error = {});

} // namespace datamunge::stats
