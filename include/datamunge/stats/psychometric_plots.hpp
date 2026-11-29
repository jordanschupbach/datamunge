#pragma once
/// @file psychometric_plots.hpp
/// @brief Figures for measurement models: latent class profiles, item response curves and
/// person–item maps, item-total reliability statistics, Bangdiwala agreement charts and
/// polychoric correlation heatmaps.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/item_response.hpp>
#include <datamunge/stats/latent_class_analysis.hpp>
#include <datamunge/stats/reliability.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws a latent class model's class sizes and item-response probabilities by class.
///
/// The left panel shows the estimated class proportions. The right panel is a heatmap with
/// one row per item and response category and one column per class; each cell holds
/// \f$P(\text{response}\mid\text{class})\f$, so each item's rows sum to one within a column.
/// @param fit A fitted latent class model.
/// @param items One name per item.
/// @param categories Optional category names per item; empty uses the codes 0, 1, ….
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the numbers of item or category names do not match the fit.
/// @par Example
/// @code
/// dm::stats::LatentClassFit fit;
/// fit.class_probabilities = {0.6, 0.4};
/// fit.item_probabilities = {dm::linalg::DenseMatrix<double>(2, 2, {0.9, 0.1, 0.2, 0.8})};
/// std::println("{}", dm::stats::plot_latent_class_profiles(fit, {"A"}).panel_count()); // 2
/// @endcode
/// @par References
/// - D. A. Linzer and J. B. Lewis (2011). "poLCA: An R package for polytomous variable latent
///   class analysis". *Journal of Statistical Software* 42(10), 1-29. doi:10.18637/jss.v042.i10
/// @see fit_latent_class_analysis()
[[nodiscard]] graphics::RLayout plot_latent_class_profiles(const LatentClassFit& fit, const std::vector<std::string>& items,
                                                           const std::vector<std::vector<std::string>>& categories = {});

/// @brief Draws a binary IRT model's item characteristic curves, item information and test
/// information with the standard error of measurement.
///
/// For item j, \f$P_j(\theta)=1/(1+e^{-a_j(\theta-b_j)})\f$ and its information is
/// \f$a_j^2P_j(1-P_j)\f$, which peaks at the difficulty \f$b_j\f$. The test information is their
/// sum, and \f$1/\sqrt{I(\theta)}\f$ is the standard error of the maximum-likelihood ability.
/// @param fit A fitted Rasch or 2PL model.
/// @param items One name per item.
/// @param theta_range Half-width of the ability range drawn.
/// @return A 1 × 3 layout.
/// @throws std::invalid_argument If the number of names does not match the fit, or the range is
///         not positive.
/// @par Example
/// @code
/// dm::stats::IrtFit fit;
/// fit.items = {{.difficulty = -1, .discrimination = 1.2}, {.difficulty = 0.5, .discrimination = 0.8}};
/// std::println("{}", dm::stats::plot_item_curves(fit, {"q1", "q2"}).panel_count()); // 3
/// @endcode
/// @par References
/// - F. B. Baker and S.-H. Kim (2017). *The Basics of Item Response Theory Using R*, chapters 2 and
///   6. Springer. doi:10.1007/978-3-319-54205-8
/// @see fit_irt(), irt_probability(), irt_test_information()
[[nodiscard]] graphics::RLayout plot_item_curves(const IrtFit& fit, const std::vector<std::string>& items,
                                                 double theta_range = 4.0);

/// @brief Draws a graded response model's category response curves for one item, the
/// information of every item and the test information with the standard error of measurement.
/// @param fit A fitted graded response model.
/// @param items One name per item.
/// @param item Index of the item whose category curves are drawn.
/// @param categories Optional names of that item's categories; empty uses 0, 1, ….
/// @param theta_range Half-width of the ability range drawn.
/// @return A 1 × 3 layout.
/// @throws std::invalid_argument If a size does not match, the item index is out of range, or the
///         range is not positive.
/// @par Example
/// @code
/// dm::stats::GradedFit fit;
/// fit.items = {{.thresholds = {-1, 0.5}, .discrimination = 1.5}};
/// std::println("{}", dm::stats::plot_item_curves(fit, {"q1"}).panel_count()); // 3
/// @endcode
/// @par References
/// - F. Samejima (1969). "Estimation of latent ability using a response pattern of graded
///   scores". *Psychometrika Monograph Supplement* 34(4, part 2). doi:10.1007/BF03372160
/// @see fit_graded_response(), graded_category_probabilities(), graded_item_information()
[[nodiscard]] graphics::RLayout plot_item_curves(const GradedFit& fit, const std::vector<std::string>& items,
                                                 std::size_t item = 0,
                                                 const std::vector<std::string>& categories = {},
                                                 double theta_range = 4.0);

/// @brief Draws a person–item (Wright) map: the distribution of person abilities above a
/// common ability axis, and the item locations below it.
///
/// Persons are placed at their expected a posteriori (EAP) abilities. Items are placed at
/// their difficulties \f$b_j\f$, where a person has a 50% chance of a correct response, so the
/// map shows whether the items cover the abilities of the people tested.
/// @param fit A fitted Rasch or 2PL model.
/// @param responses The 0/1 responses (rows: persons; same items as the fit).
/// @param items One name per item.
/// @return The map.
/// @throws std::invalid_argument If the sizes do not match.
/// @par Example
/// @code
/// dm::stats::IrtFit fit;
/// fit.items = {{.difficulty = -1, .discrimination = 1}, {.difficulty = 1, .discrimination = 1}};
/// const dm::linalg::DenseMatrix<double> x(3, 2, {1, 0, 1, 1, 0, 0});
/// std::println("{}", dm::stats::plot_person_item_map(fit, x, {"a", "b"}).title_text()); // Person–item map
/// @endcode
/// @par References
/// - B. D. Wright and M. H. Stone (1979). *Best Test Design*. MESA Press.
/// @see irt_scores()
[[nodiscard]] graphics::RPlot plot_person_item_map(const IrtFit& fit, const linalg::DenseMatrix<double>& responses,
                                                   const std::vector<std::string>& items);

/// @brief Draws item-total reliability statistics: each item's corrected item–rest correlation,
/// and Cronbach's alpha with that item deleted against the alpha of all items.
/// @param alpha The result of cronbach_alpha().
/// @param items One name per item.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If the number of names does not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(5, 3, {1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5, 4, 5, 4, 5});
/// const auto a = dm::stats::cronbach_alpha(x);
/// std::println("{}", dm::stats::plot_item_total(a, {"a", "b", "c"}).panel_count()); // 2
/// @endcode
/// @par References
/// - L. J. Cronbach (1951). "Coefficient alpha and the internal structure of tests".
///   *Psychometrika* 16(3), 297-334. doi:10.1007/BF02310555
/// @see cronbach_alpha()
[[nodiscard]] graphics::RLayout plot_item_total(const AlphaEstimate& alpha, const std::vector<std::string>& items);

/// @brief Draws Bangdiwala's agreement chart for two raters.
///
/// The square has side n. Category k gets a rectangle whose width is the first rater's count
/// \f$n_{k+}\f$ and whose height is the second rater's count \f$n_{+k}\f$, placed corner to corner
/// along the diagonal. Inside, a black square of side \f$n_{kk}\f$ shows exact agreement, and grey
/// rectangles extend it by the counts one category away (partial agreement). The less the
/// rectangles are filled, the poorer the agreement; rectangles far from the diagonal line show
/// different marginal distributions. The subtitle gives Bangdiwala's
/// \f$B=\sum_kn_{kk}^2/\sum_kn_{k+}n_{+k}\f$, its partial-agreement version, and Cohen's kappa.
/// @param table Square table: rows are the first rater's categories, columns the second's.
/// @param categories One name per category.
/// @param raters Names of the two raters (x axis, y axis).
/// @return The chart.
/// @throws std::invalid_argument If the table is empty or not square, a size does not match, or a
///         row or column total is zero.
/// @par Example
/// @code
/// const std::vector<std::vector<std::size_t>> t{{20, 5}, {3, 22}};
/// std::println("{}", dm::stats::plot_agreement_chart(t, {"no", "yes"}).title_text()); // Agreement chart
/// @endcode
/// @par References
/// - S. I. Bangdiwala (1985). "A graphical test for observer agreement". *Proceedings of the 45th
///   Session of the International Statistical Institute*, 307-308.
/// - M. Friendly and D. Meyer (2016). *Discrete Data Analysis with R*, section 4.5.2. CRC Press.
///   doi:10.1201/b19022
/// @see cohen_kappa()
[[nodiscard]] graphics::RPlot plot_agreement_chart(const std::vector<std::vector<std::size_t>>& table,
                                                   const std::vector<std::string>& categories,
                                                   const std::array<std::string, 2>& raters = {"Rater 1", "Rater 2"});

/// @brief Draws polychoric correlations against Pearson correlations of the category codes,
/// and each variable's latent thresholds.
///
/// The heatmap's upper triangle holds the two-step polychoric correlations and its lower
/// triangle the Pearson correlations of the codes, so each pair can be read both ways. The
/// right panel places each variable's thresholds \f$\Phi^{-1}(\hat F_k)\f$, the standard normal
/// quantiles of its cumulative category proportions, on the latent scale.
/// @param columns Ordinal codes, one vector per variable, all of length n.
/// @param names One name per variable.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If there are fewer than two variables, the lengths differ, a
///         variable has a single category, or the number of names does not match.
/// @par Example
/// @code
/// const std::vector<std::vector<int>> c{{0, 0, 1, 1, 2, 2, 1, 0}, {0, 1, 1, 1, 2, 2, 2, 0}};
/// std::println("{}", dm::stats::plot_polychoric(c, {"a", "b"}).panel_count()); // 2
/// @endcode
/// @par References
/// - U. Olsson (1979). "Maximum likelihood estimation of the polychoric correlation
///   coefficient". *Psychometrika* 44(4), 443-460. doi:10.1007/BF02296207
/// @see polychoric_matrix(), polychoric_correlation()
[[nodiscard]] graphics::RLayout plot_polychoric(const std::vector<std::vector<int>>& columns,
                                                const std::vector<std::string>& names);

} // namespace datamunge::stats
