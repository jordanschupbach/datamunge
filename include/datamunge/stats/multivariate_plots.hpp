/// @file multivariate_plots.hpp
/// @brief Figures for multivariate analysis: PCA biplots, loadings, explained variance and
///        outlier maps; factor path diagrams and rotation comparisons.
#pragma once

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/confirmatory_factor_analysis.hpp>
#include <datamunge/stats/factor_analysis.hpp>
#include <datamunge/stats/canonical_correlation.hpp>
#include <datamunge/stats/lda.hpp>
#include <datamunge/stats/manova.hpp>
#include <datamunge/stats/minimum_covariance_determinant.hpp>
#include <datamunge/stats/pca.hpp>
#include <datamunge/stats/permanova.hpp>
#include <datamunge/stats/regularized_discriminant.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

// ---------------------------------------------------------------- PCA

/// @brief How a biplot splits the singular values between the scores and the variable arrows.
///
/// With preprocessed data \f$X=UDV^\top\f$ (\f$n\f$ rows), the scores are \f$UD^{1-\alpha}\f$ and
/// the arrows \f$VD^\alpha\f$, up to a constant.
/// @par Example
/// @code
/// std::println("{}", static_cast<int>(dm::stats::BiplotScaling::correlation)); // 1
/// @endcode
enum class BiplotScaling {
  /// \f$\alpha=1\f$: scores \f$UD\f$ are the principal component scores, so distances between
  /// points approximate distances between rows; arrows are the unit loadings \f$V\f$, stretched by
  /// a stated factor.
  distance,
  /// \f$\alpha=0\f$: scores are standardized to unit variance and arrows are
  /// \f$VD/\sqrt{n-1}\f$, so arrow lengths approximate standard deviations and the cosines of the
  /// angles between arrows approximate correlations (Gabriel, 1971).
  correlation,
};

/// @brief Draws a PCA biplot: the scores of two components with the variables as arrows.
/// @param pca Fitted PCA.
/// @param groups Optional group label per kept row, used to colour the points; empty for none.
/// @param scaling Score and arrow scaling.
/// @param component_x Horizontal component (zero-based).
/// @param component_y Vertical component.
/// @return The plot; the subtitle states the scaling and any arrow stretch factor.
/// @throws std::invalid_argument If @p groups has the wrong length or a component is out of range.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("a", std::vector<double>{1, 2, 3, 4, 5});
/// d.add_column("b", std::vector<double>{2, 1, 4, 3, 6});
/// d.add_column("c", std::vector<double>{5, 3, 4, 1, 2});
/// const dm::stats::PCA p(d, {"a", "b", "c"});
/// std::println("{}", dm::stats::plot_biplot(p, {}, dm::stats::BiplotScaling::correlation).title_text()); // PCA biplot
/// @endcode
/// @par References
/// - K. R. Gabriel (1971). "The biplot graphic display of matrices with application to principal
///   component analysis". Biometrika 58(3), 453–467. doi:10.1093/biomet/58.3.453
[[nodiscard]] graphics::RPlot plot_biplot(const PCA& pca, const std::vector<std::string>& groups = {},
                                          BiplotScaling scaling = BiplotScaling::distance,
                                          std::size_t component_x = 0, std::size_t component_y = 1);

/// @brief Correlations between each preprocessed variable and each principal component,
///        \f$v_{jk}\sqrt{\lambda_k}/\sqrt{c_{jj}}\f$.
/// @param pca Fitted PCA.
/// @return Variables × components.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("a", std::vector<double>{1, 2, 3, 4, 5});
/// d.add_column("b", std::vector<double>{2, 1, 4, 3, 6});
/// const auto r = dm::stats::pca_correlations(dm::stats::PCA(d, {"a", "b"}));
/// std::println("{:.3f}", r(0, 0) * r(0, 0) + r(0, 1) * r(0, 1)); // 1.000
/// @endcode
[[nodiscard]] linalg::DenseMatrix<double> pca_correlations(const PCA& pca);

/// @brief Draws PCA loadings: bars per component, a heatmap of the loadings, and the correlation
///        circle of the first two components.
/// @param pca Fitted PCA.
/// @param components Number of components in the bars and heatmap.
/// @return A layout: one bar panel per component, then the heatmap and the circle.
/// @throws std::invalid_argument If @p components is zero or exceeds the number of components.
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("a", std::vector<double>{1, 2, 3, 4, 5});
/// d.add_column("b", std::vector<double>{2, 1, 4, 3, 6});
/// d.add_column("c", std::vector<double>{5, 3, 4, 1, 2});
/// std::println("{}", dm::stats::plot_pca_loadings(dm::stats::PCA(d, {"a", "b", "c"}), 2).panel_count()); // 4
/// @endcode
/// @par References
/// - I. T. Jolliffe (2002). Principal Component Analysis, 2nd ed. Springer, chapter 5.
[[nodiscard]] graphics::RLayout plot_pca_loadings(const PCA& pca, std::size_t components = 3);

/// @brief Eigenvalues with references for how many components to keep.
/// @par Example
/// @code
/// dm::stats::ExplainedVariance e;
/// std::println("{}", e.eigenvalues.size()); // 0
/// @endcode
struct ExplainedVariance {
  std::vector<double> eigenvalues;  ///< In decreasing order.
  std::vector<double> ratio;        ///< Share of the total.
  std::vector<double> cumulative;   ///< Cumulative share.
  std::vector<double> broken_stick; ///< Expected shares under the broken-stick model.
  std::vector<double> parallel;     ///< Parallel-analysis eigenvalue quantile per component (empty if not computed).
  double parallel_quantile{0.95};   ///< Quantile used for @ref parallel.
  std::size_t retained_parallel{0}; ///< Leading components whose eigenvalue exceeds the parallel reference.
  std::size_t retained_broken_stick{0}; ///< Leading components whose share exceeds the broken stick.
};

/// @brief Eigenvalues of a PCA with broken-stick and permutation parallel-analysis references.
///
/// Parallel analysis permutes each preprocessed column independently, which keeps every variable's
/// distribution and destroys the correlations, and records the given quantile of each ordered
/// eigenvalue across permutations (Horn, 1965; Buja and Eyuboglu, 1992).
/// @param pca Fitted PCA.
/// @param permutations Permutations (0 skips parallel analysis).
/// @param quantile Quantile of the permutation eigenvalues.
/// @param seed Random seed.
/// @return The eigenvalues and references.
/// @throws std::invalid_argument If @p quantile is not in (0, 1).
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("a", std::vector<double>{1, 2, 3, 4, 5, 6});
/// d.add_column("b", std::vector<double>{2, 1, 4, 3, 6, 5});
/// const auto e = dm::stats::explained_variance(dm::stats::PCA(d, {"a", "b"}), 50);
/// std::println("{:.3f}", e.broken_stick[0]); // 0.750
/// @endcode
/// @par References
/// - J. L. Horn (1965). "A rationale and test for the number of factors in factor analysis".
///   Psychometrika 30(2), 179–185. doi:10.1007/BF02289447
/// - A. Buja and N. Eyuboglu (1992). "Remarks on parallel analysis". Multivariate Behavioral
///   Research 27(4), 509–540. doi:10.1207/s15327906mbr2704_2
/// - D. A. Jackson (1993). "Stopping rules in principal components analysis: a comparison of
///   heuristical and statistical approaches". Ecology 74(8), 2204–2214. doi:10.2307/1939574
[[nodiscard]] ExplainedVariance explained_variance(const PCA& pca, std::size_t permutations = 200,
                                                   double quantile = 0.95, std::uint64_t seed = 1);

/// @brief Draws individual and cumulative explained variance, with the broken-stick shares and the
///        parallel-analysis eigenvalues as references.
/// @param e Explained variance.
/// @return A 1×2 layout: eigenvalues with references, and cumulative share.
/// @throws std::invalid_argument If @p e is empty.
/// @par Example
/// @code
/// dm::stats::ExplainedVariance e{{2, 1, .5}, {.571, .286, .143}, {.571, .857, 1}, {.611, .278, .111}};
/// std::println("{}", dm::stats::plot_explained_variance(e).panel_count()); // 2
/// @endcode
[[nodiscard]] graphics::RLayout plot_explained_variance(const ExplainedVariance& e);

/// @brief Score and orthogonal distances of each row for a k-component PCA, with cut-offs.
/// @par Example
/// @code
/// dm::stats::PcaDistances d;
/// std::println("{}", d.score.size()); // 0
/// @endcode
struct PcaDistances {
  std::vector<double> score;      ///< \f$\sqrt{\sum_{a<k}t_{ia}^2/\lambda_a}\f$, the Mahalanobis distance within the PCA subspace.
  std::vector<double> orthogonal; ///< \f$\lVert x_i-\hat x_i\rVert\f$, the distance to the PCA subspace.
  double score_cutoff{};          ///< \f$\sqrt{\chi^2_{k,q}}\f$.
  double orthogonal_cutoff{};     ///< \f$(m+s\,z_q)^{3/2}\f$ from the median and MAD of \f$OD^{2/3}\f$.
  std::size_t components{};       ///< k.
  double level{};                 ///< q.
};

/// @brief Score and orthogonal distances for an outlier map.
/// @param pca Fitted PCA.
/// @param components Components kept (k).
/// @param level Cut-off quantile q.
/// @return The distances.
/// @throws std::invalid_argument If @p components is zero or not below the number of components, or the level is not in (0, 1).
/// @par Example
/// @code
/// dm::dstruct::DataFrame d;
/// d.add_column("a", std::vector<double>{1, 2, 3, 4, 5, 6});
/// d.add_column("b", std::vector<double>{2, 1, 4, 3, 6, 5});
/// const auto o = dm::stats::pca_distances(dm::stats::PCA(d, {"a", "b"}), 1);
/// std::println("{:.3f}", o.score_cutoff); // 2.241
/// @endcode
/// @par References
/// - M. Hubert, P. J. Rousseeuw and K. Vanden Branden (2005). "ROBPCA: a new approach to robust
///   principal component analysis". Technometrics 47(1), 64–79. doi:10.1198/004017004000000563
[[nodiscard]] PcaDistances pca_distances(const PCA& pca, std::size_t components, double level = 0.975);

/// @brief Draws the PCA outlier map: orthogonal distance against score distance with both
///        cut-offs, labelling rows beyond either.
/// @param d Distances from pca_distances().
/// @param labels Optional label per row; empty uses row numbers (1-based).
/// @return The plot.
/// @throws std::invalid_argument If @p labels has the wrong length.
/// @par Example
/// @code
/// dm::stats::PcaDistances o{{1, 2, 3}, {.1, .2, 1.5}, 2.2, 1.0, 1, .975};
/// std::println("{}", dm::stats::plot_pca_outliers(o).subtitle_text()); // 1 component; 1 of 3 rows beyond a 97.5% cut-off
/// @endcode
[[nodiscard]] graphics::RPlot plot_pca_outliers(const PcaDistances& d, const std::vector<std::string>& labels = {});

// ---------------------------------------------------------------- factor analysis

/// @brief Standardized solution of a factor model for a path diagram.
/// @par Example
/// @code
/// dm::stats::FactorSolution s;
/// std::println("{}", s.indicators.size()); // 0
/// @endcode
struct FactorSolution {
  std::vector<std::string> indicators;           ///< Observed variable names.
  std::vector<std::string> factors;              ///< Factor names.
  linalg::DenseMatrix<double> loadings{0, 0};    ///< Standardized loadings, indicators × factors.
  linalg::DenseMatrix<double> factor_correlation{0, 0}; ///< Factor correlations; empty for orthogonal factors.
  std::vector<double> uniquenesses;              ///< Standardized unique variances.
  linalg::DenseMatrix<std::uint8_t> free{0, 0};  ///< One where a loading was estimated; empty treats every loading as free.
};

/// @brief The standardized solution of an exploratory factor analysis.
/// @param fa Fitted factor analysis (orthogonal factors).
/// @return The solution; with unstandardized fits the loadings are divided by each variable's SD.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> l(4, 2, std::vector<double>{.8, 0, .7, 0, 0, .8, 0, .7});
/// const auto data = dm::stats::factor_model_sample(l, {.36, .51, .36, .51}, 200);
/// const dm::stats::FactorAnalysis fa(data, {"v1", "v2", "v3", "v4"});
/// std::println("{}", dm::stats::factor_solution(fa).factors.size()); // 2
/// @endcode
[[nodiscard]] FactorSolution factor_solution(const FactorAnalysis& fa);

/// @brief The solution of an oblique rotation (pattern loadings and factor correlations).
/// @param rotation Oblique rotation of standardized loadings.
/// @param indicators Observed variable names.
/// @return The solution; uniquenesses are \f$1-\mathrm{diag}(P\Phi P^\top)\f$.
/// @throws std::invalid_argument If the names do not match the pattern rows.
[[nodiscard]] FactorSolution factor_solution(const ObliqueRotation& rotation, const std::vector<std::string>& indicators);

/// @brief The completely standardized solution of a confirmatory factor analysis.
/// @param fit CFA fit.
/// @param specification Its specification (fixed zeros are not drawn).
/// @param indicators Observed variable names.
/// @param factors Factor names.
/// @return The solution.
/// @throws std::invalid_argument If the names do not match the fit.
/// @par Example
/// @code
/// dm::stats::CFAFit f;
/// f.loadings = dm::linalg::DenseMatrix<double>(2, 1, std::vector<double>{1, 2});
/// f.factor_covariance = dm::linalg::DenseMatrix<double>(1, 1, 1.0);
/// f.residual_covariance = dm::linalg::DenseMatrix<double>(2, 2, std::vector<double>{1, 0, 0, 1});
/// f.implied_covariance = dm::linalg::DenseMatrix<double>(2, 2, std::vector<double>{2, 2, 2, 5});
/// const auto s = dm::stats::factor_solution(f, {}, {"a", "b"}, {"F"});
/// std::println("{:.3f} {:.3f}", s.loadings(1, 0), s.uniquenesses[1]); // 0.894 0.200
/// @endcode
[[nodiscard]] FactorSolution factor_solution(const CFAFit& fit, const CFASpecification& specification,
                                             const std::vector<std::string>& indicators,
                                             const std::vector<std::string>& factors);

/// @brief Draws a factor path diagram: factors (circles) with arrows to their indicators (boxes)
///        labelled by standardized loadings, uniquenesses below the indicators, and factor
///        correlations as arcs between the factors.
/// @param s Standardized solution.
/// @param threshold Loadings smaller than this in absolute value are not drawn (free loadings
///        of a confirmatory fit are always drawn).
/// @return The diagram.
/// @throws std::invalid_argument If the dimensions are inconsistent.
/// @par Example
/// @code
/// dm::stats::FactorSolution s{{"a", "b"}, {"F"}, dm::linalg::DenseMatrix<double>(2, 1, std::vector<double>{.8, .7}),
///                             {0, 0}, {.36, .51}, {0, 0}};
/// std::println("{}", dm::stats::plot_factor_diagram(s).to_svg().contains("0.80")); // true
/// @endcode
/// @par References
/// - R. B. Kline (2016). Principles and Practice of Structural Equation Modeling, 4th ed.
///   Guilford, chapter 5 (path diagram conventions).
[[nodiscard]] graphics::Diagram plot_factor_diagram(const FactorSolution& s, double threshold = 0.3);

/// @brief Draws loadings before and after rotation as heatmaps: unrotated, varimax, quartimin
///        (oblimin with gamma 0) and promax pattern loadings. Oblique panels give the factor
///        correlations in their subtitles.
/// @param unrotated Unrotated loadings (indicators × factors, at least two factors).
/// @param indicators Indicator names.
/// @return A 1×4 layout.
/// @throws std::invalid_argument If there are fewer than two factors or the names do not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> l(4, 2, std::vector<double>{.7, .5, .6, .6, .5, -.6, .6, -.5});
/// std::println("{}", dm::stats::plot_rotation_comparison(l, {"a", "b", "c", "d"}).panel_count()); // 4
/// @endcode
/// @par References
/// - A. B. Costello and J. W. Osborne (2005). "Best practices in exploratory factor analysis".
///   Practical Assessment, Research and Evaluation 10, 7. doi:10.7275/jyj1-4868
[[nodiscard]] graphics::RLayout plot_rotation_comparison(const linalg::DenseMatrix<double>& unrotated,
                                                         const std::vector<std::string>& indicators);

// ---------------------------------------------------------------- canonical correlation

/// @brief Draws a canonical correlation analysis: the scores of the first canonical pairs against
///        each other, the canonical loadings (structure correlations) of both views, and a helio
///        plot of the loadings of one pair.
/// @param fit Canonical correlation fit.
/// @param x_names Names of the first view's variables.
/// @param y_names Names of the second view's variables.
/// @param pairs Number of canonical pairs in the scatter and loading panels.
/// @return A layout: one scatter per pair, the loading heatmap and the helio plot of the first pair.
/// @throws std::invalid_argument If the names do not match the fit or @p pairs is zero.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(6, 2, std::vector<double>{1, 2, 2, 1, 3, 4, 4, 3, 5, 5, 6, 7});
/// const dm::linalg::DenseMatrix<double> y(6, 2, std::vector<double>{2, 1, 3, 3, 5, 4, 4, 6, 6, 5, 7, 8});
/// const auto fit = dm::stats::canonical_correlation(x, y);
/// std::println("{}", dm::stats::plot_canonical_correlation(fit, {"x1", "x2"}, {"y1", "y2"}, 1).panel_count()); // 3
/// @endcode
/// @par References
/// - M. Degani, M. Shafto and L. Olson (2006). "Helio plots: a visual approach to canonical
///   correlation analysis". NASA technical report; see also the `CCA` package helio plot.
/// - H. Hotelling (1936). "Relations between two sets of variates". Biometrika 28(3/4), 321–377.
///   doi:10.1093/biomet/28.3-4.321
[[nodiscard]] graphics::RLayout plot_canonical_correlation(const CanonicalCorrelationFit& fit,
                                                           const std::vector<std::string>& x_names,
                                                           const std::vector<std::string>& y_names,
                                                           std::size_t pairs = 2);

// ---------------------------------------------------------------- discriminant analysis

/// @brief Classifier used to colour decision regions: maps rows of two predictors to labels.
using TwoPredictorClassifier = std::function<std::vector<std::string>(const linalg::DenseMatrix<double>&)>;

/// @brief Draws the decision regions of any two-predictor classifier, the training points and each
///        class's 95% normal-theory covariance ellipse (from the class's sample covariance).
///
/// For regularized discriminant fits on more than two predictors, see the overload in
/// glm_plots.hpp, which draws the fitted (regularized) class covariances.
/// @param x Training predictors (n × 2).
/// @param labels Class label per row.
/// @param classify Classifier for grid points.
/// @param names Axis names of the two predictors.
/// @param title Plot title.
/// @param grid Grid points per axis.
/// @return The plot; the subtitle gives the training error.
/// @throws std::invalid_argument If @p x does not have two columns or the sizes differ.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(6, 2, std::vector<double>{0, 0, 1, 0, 0, 1, 3, 3, 4, 3, 3, 4});
/// const std::vector<std::string> y{"a", "a", "a", "b", "b", "b"};
/// const auto fit = dm::stats::fit_regularized_discriminant(x, y, {.pooling = 1});
/// const auto classify = [&](const dm::linalg::DenseMatrix<double>& g) { return fit.predict(g).class_label; };
/// std::println("{}", dm::stats::plot_discriminant_regions(x, y, classify, {"u", "v"}).subtitle_text()); // training error 0.0%; ellipses hold 95% of each class
/// @endcode
[[nodiscard]] graphics::RPlot plot_discriminant_regions(const linalg::DenseMatrix<double>& x,
                                                        const std::vector<std::string>& labels,
                                                        const TwoPredictorClassifier& classify,
                                                        const std::vector<std::string>& names,
                                                        const std::string& title = "Decision regions",
                                                        std::size_t grid = 120);

/// @brief Decision regions of an LDA fitted on exactly two numeric predictors.
/// @param fit LDA fit.
/// @param data Its training data.
/// @return The plot.
/// @throws std::invalid_argument If the fit does not have exactly two predictors.
[[nodiscard]] graphics::RPlot plot_discriminant_regions(const LDA& fit, const dstruct::DataFrame& data);

/// @brief The uniform name for plot_discriminant_regions() on a two-predictor classifier.
/// @return The decision-region plot.
/// @par Example
/// See plot_discriminant_regions().
/// @see plot_discriminant_regions()
[[nodiscard]] inline graphics::RPlot plot_decision_regions(const linalg::DenseMatrix<double>& x, const std::vector<std::string>& labels,
                                                         const TwoPredictorClassifier& classify, const std::vector<std::string>& names,
                                                         const std::string& title = "Decision regions", std::size_t grid = 120) {
  return plot_discriminant_regions(x, labels, classify, names, title, grid);
}

/// @brief The uniform name for plot_discriminant_regions() on a fitted LDA.
/// @return The decision-region plot.
/// @par Example
/// See plot_discriminant_regions().
/// @see plot_discriminant_regions()
[[nodiscard]] inline graphics::RPlot plot_decision_regions(const LDA& fit, const dstruct::DataFrame& data) {
  return plot_discriminant_regions(fit, data);
}

/// @brief Cross-validated error of regularized discriminant analysis over a pooling × shrinkage grid.
/// @par Example
/// @code
/// dm::stats::DiscriminantGrid g;
/// std::println("{}", g.error.size()); // 0
/// @endcode
struct DiscriminantGrid {
  std::vector<double> pooling;              ///< Pooling fractions (0 = QDA, 1 = LDA).
  std::vector<double> shrinkage;            ///< Shrinkage fractions towards a scaled identity.
  std::vector<std::vector<double>> error;   ///< error[i][j] at pooling[i], shrinkage[j].
  std::size_t best_pooling{}, best_shrinkage{}; ///< Indices of the smallest error (first on ties).
  std::size_t folds{};                      ///< Cross-validation folds.
};

/// @brief K-fold cross-validated misclassification rate of regularized discriminant analysis on a
///        grid of pooling and shrinkage values (Friedman, 1989).
/// @param x Predictors.
/// @param labels Class labels.
/// @param pooling Pooling fractions in [0, 1].
/// @param shrinkage Shrinkage fractions in [0, 1].
/// @param folds Folds (stratified by class).
/// @param seed Fold-assignment seed.
/// @return The grid.
/// @throws std::invalid_argument If a grid is empty or out of range, or @p folds is below two.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(8, 1, std::vector<double>{0, .5, 1, 1.5, 3, 3.5, 4, 4.5});
/// const std::vector<std::string> y{"a", "a", "a", "a", "b", "b", "b", "b"};
/// const auto g = dm::stats::discriminant_grid(x, y, {0, 1}, {0, .5}, 2);
/// std::println("{}", g.error[1][0]); // 0
/// @endcode
/// @par References
/// - J. H. Friedman (1989). "Regularized discriminant analysis". JASA 84(405), 165–175.
///   doi:10.1080/01621459.1989.10478752
[[nodiscard]] DiscriminantGrid discriminant_grid(const linalg::DenseMatrix<double>& x, const std::vector<std::string>& labels,
                                                 const std::vector<double>& pooling, const std::vector<double>& shrinkage,
                                                 std::size_t folds = 5, std::uint64_t seed = 1);

/// @brief Draws the cross-validated error over the pooling × shrinkage grid as a heatmap, marking
///        the minimum.
/// @param grid The grid.
/// @return The plot.
/// @throws std::invalid_argument If the grid is empty.
/// @par Example
/// @code
/// dm::stats::DiscriminantGrid g{{0, 1}, {0, .5}, {{.1, .2}, {.05, .1}}, 1, 0, 5};
/// std::println("{}", dm::stats::plot_discriminant_grid(g).subtitle_text()); // smallest error 5.0% at pooling 1, shrinkage 0
/// @endcode
[[nodiscard]] graphics::RPlot plot_discriminant_grid(const DiscriminantGrid& grid);

// ---------------------------------------------------------------- MANOVA and Hotelling

/// @brief Draws a hypothesis–error (HE) plot of a one-way MANOVA for two response variables: the
///        error ellipse (within-group covariance, centred at the grand mean), the hypothesis ellipse
///        scaled so that it leaves the error ellipse exactly when Roy's test is significant at
///        @p alpha, and the group means.
/// @param response Responses (n × p).
/// @param groups Group label per row.
/// @param names Response names.
/// @param first First response shown.
/// @param second Second response shown.
/// @param alpha Significance level for the hypothesis-ellipse scaling.
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match, a response index is out of range,
///         there are fewer than two groups, or alpha is not in (0, 1).
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> y(6, 2, std::vector<double>{1, 2, 2, 3, 1.5, 2.2, 4, 5, 5, 4.5, 4.4, 5.6});
/// std::println("{}", dm::stats::plot_he(y, {"a", "a", "a", "b", "b", "b"}, {"u", "v"}).title_text()); // HE plot
/// @endcode
/// @par References
/// - M. Friendly (2007). "HE plots for multivariate linear models". Journal of Computational and
///   Graphical Statistics 16(2), 421–444. doi:10.1198/106186007X208407
[[nodiscard]] graphics::RPlot plot_he(const linalg::DenseMatrix<double>& response, const std::vector<std::string>& groups,
                                      const std::vector<std::string>& names, std::size_t first = 0,
                                      std::size_t second = 1, double alpha = 0.05);

/// @brief Draws the two-sample mean difference of each variable with simultaneous intervals: the
///        Hotelling T² (Scheffé-type) intervals and the narrower Bonferroni intervals.
/// @param first First sample (rows × p).
/// @param second Second sample.
/// @param names Variable names.
/// @param level Simultaneous coverage.
/// @return The plot; the subtitle gives T² and its p-value.
/// @throws std::invalid_argument If the samples have different columns, the names do not match,
///         or there are too few rows for the pooled covariance.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> a(4, 2, std::vector<double>{1, 2, 2, 3, 1.5, 2.2, 1.2, 2.9});
/// const dm::linalg::DenseMatrix<double> b(4, 2, std::vector<double>{4, 5, 5, 4.5, 4.4, 5.6, 4.1, 5.0});
/// std::println("{}", dm::stats::plot_mean_differences(a, b, {"u", "v"}).title_text()); // Mean differences
/// @endcode
/// @par References
/// - R. A. Johnson and D. W. Wichern (2007). Applied Multivariate Statistical Analysis, 6th ed.
///   Pearson, section 6.3.
[[nodiscard]] graphics::RPlot plot_mean_differences(const linalg::DenseMatrix<double>& first,
                                                    const linalg::DenseMatrix<double>& second,
                                                    const std::vector<std::string>& names, double level = 0.95);

// ---------------------------------------------------------------- distances

/// @brief Draws classical against robust (MCD) Mahalanobis distances with the
///        \f$\sqrt{\chi^2_{p,q}}\f$ cut-offs, and a chi-square QQ plot of the classical squared
///        distances for multivariate normality.
/// @param x Observations (n × p).
/// @param labels Optional label per row. Distinct labels are written next to the flagged rows
/// (empty uses row numbers); repeated labels are treated as groups, which colour the points
/// and appear in a legend instead.
/// @param level Cut-off quantile q.
/// @param options MCD options.
/// @return A 1×2 layout.
/// @throws std::invalid_argument If @p labels has the wrong length or the level is not in (0, 1).
/// @par Example
/// @code
/// dm::linalg::DenseMatrix<double> x(30, 2);
/// for (std::size_t i = 0; i < 30; ++i) x(i, 0) = std::sin(1.3 * i), x(i, 1) = std::cos(.7 * i) + .5 * x(i, 0);
/// x(0, 0) = 6;
/// std::println("{}", dm::stats::plot_mahalanobis(x).panel_count()); // 2
/// @endcode
/// @par References
/// - P. J. Rousseeuw and B. C. van Zomeren (1990). "Unmasking multivariate outliers and leverage
///   points". JASA 85(411), 633–639. doi:10.1080/01621459.1990.10474920
[[nodiscard]] graphics::RLayout plot_mahalanobis(const linalg::DenseMatrix<double>& x,
                                                 const std::vector<std::string>& labels = {}, double level = 0.975,
                                                 const MCDOptions& options = {});

/// @brief Draws a principal coordinates ordination by group: points, spider lines to each group's
///        centroid in the plotted plane, and one-standard-deviation dispersion ellipses. The
///        subtitle gives the dispersion test, and the PERMANOVA when provided.
/// @param dispersion Result of dispersion_test() (its PCoA coordinates are used).
/// @param groups Group label per row, as passed to dispersion_test().
/// @param permanova Optional PERMANOVA of the same distances (empty rows to omit).
/// @return The plot.
/// @throws std::invalid_argument If the sizes do not match or fewer than two axes are available.
/// @par Example
/// @code
/// const auto d = dm::stats::bray_curtis_distances(
///     dm::linalg::DenseMatrix<double>(6, 3, std::vector<double>{5, 1, 2, 6, 1, 1, 5, 2, 1, 1, 5, 4, 1, 6, 5, 2, 5, 6}));
/// const std::vector<std::string> g{"a", "a", "a", "b", "b", "b"};
/// const auto disp = dm::stats::dispersion_test(d, g, {.permutations = 99});
/// std::println("{}", dm::stats::plot_pcoa(disp, g).title_text()); // Principal coordinates
/// @endcode
/// @par References
/// - M. J. Anderson (2006). "Distance-based tests for homogeneity of multivariate dispersions".
///   Biometrics 62(1), 245–253. doi:10.1111/j.1541-0420.2005.00440.x
/// - J. C. Gower (1966). "Some distance properties of latent root and vector methods used in
///   multivariate analysis". Biometrika 53(3/4), 325–338. doi:10.1093/biomet/53.3-4.325
[[nodiscard]] graphics::RPlot plot_pcoa(const Dispersion& dispersion, const std::vector<std::string>& groups,
                                        const Permanova& permanova = {});

} // namespace datamunge::stats
