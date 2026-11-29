#pragma once
/// @file consensus_plots.hpp
/// @brief Consensus-clustering summaries and plots: ordered consensus matrices, the consensus CDF,
///        the delta-area curve and the proportion of ambiguous clustering.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief Leaf order of an average-linkage tree on the distance 1 − M, so that observations that
///        are often clustered together sit next to each other. NaN entries count as consensus 0.
/// @param consensus Square consensus matrix (e.g. ConsensusClusteringResult::probability).
/// @return A permutation of the rows.
/// @throws std::invalid_argument If @p consensus is empty or not square.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(3, 3, {1, 0, 1, 0, 1, 0, 1, 0, 1});
/// std::println("{}", dm::stats::consensus_order(m)); // [0, 2, 1]
/// @endcode
/// @see plot_consensus_matrix()
[[nodiscard]] std::vector<std::size_t> consensus_order(const linalg::DenseMatrix<double>& consensus);

/// @brief Empirical CDF of the off-diagonal consensus values (upper triangle, NaN skipped).
/// @param consensus Square consensus matrix.
/// @return Sorted values and the CDF at each.
/// @throws std::invalid_argument If no off-diagonal value is finite.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1});
/// std::println("{}", dm::stats::consensus_cdf(m).second); // [0.3333333333333333, 0.6666666666666666, 1]
/// @endcode
/// @see consensus_cdf_area(), plot_consensus_cdf()
[[nodiscard]] std::pair<std::vector<double>, std::vector<double>> consensus_cdf(const linalg::DenseMatrix<double>& consensus);

/// @brief Area under the empirical consensus CDF between its smallest and largest value,
///        Σ (xᵢ − xᵢ₋₁) CDF(xᵢ₋₁) over the sorted distinct values.
///
/// This is the exact integral of the step function. Monti et al. (2003) print the sum with
/// CDF(xᵢ), the right end of each step, which gives a perfectly clean matrix (values only 0 and
/// 1) an area of 1 whatever the share of zeros; the exact integral gives that share instead.
/// @param consensus Square consensus matrix.
/// @return The area, between 0 and 1.
/// @throws std::invalid_argument As consensus_cdf().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1});
/// std::println("{:.4f}", dm::stats::consensus_cdf_area(m)); // 0.5000
/// @endcode
/// @see consensus_delta_area()
[[nodiscard]] double consensus_cdf_area(const linalg::DenseMatrix<double>& consensus);

/// @brief Relative change in the CDF area: Δ(K₁) = A(K₁), and Δ(K) = (A(K) − maxₖ₍<K₎ A(k)) / maxₖ₍<K₎ A(k) after,
///        as in ConsensusClusterPlus.
/// @param areas Areas for increasing cluster counts.
/// @return One value per area.
/// @throws std::invalid_argument If @p areas is empty.
/// @par Example
/// @code
/// std::println("{}", dm::stats::consensus_delta_area({0.5, 0.75, 0.375})); // [0.5, 0.5, -0.5]
/// @endcode
/// @see plot_consensus_delta_area()
[[nodiscard]] std::vector<double> consensus_delta_area(const std::vector<double>& areas);

/// @brief Proportion of ambiguous clustering: the share of off-diagonal pairs whose consensus lies
///        strictly between @p lower and @p upper (Șenbabaoğlu et al. 2014).
/// @param consensus Square consensus matrix.
/// @param lower Lower bound of the ambiguous range.
/// @param upper Upper bound of the ambiguous range.
/// @return The proportion.
/// @throws std::invalid_argument As consensus_cdf(), or if lower ≥ upper.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1});
/// std::println("{:.4f}", dm::stats::proportion_ambiguous(m)); // 0.3333
/// @endcode
/// @see plot_consensus_cdf()
[[nodiscard]] double proportion_ambiguous(const linalg::DenseMatrix<double>& consensus, double lower = 0.1, double upper = 0.9);

/// @brief Draws a consensus matrix as a heatmap in consensus_order(), from white (never together) to dark blue (always).
///
/// The subtitle reads "N observations; P% of pairs ambiguous (0.1–0.9)".
/// @param consensus Square consensus matrix.
/// @param title Plot title.
/// @param names Optional observation names (shown for at most 40 observations).
/// @return The plot.
/// @throws std::invalid_argument As consensus_order(), or if names do not match.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1});
/// std::println("{}", dm::stats::plot_consensus_matrix(m).subtitle_text()); // 3 observations; 33.3% of pairs ambiguous (0.1–0.9)
/// @endcode
/// @par References
/// - S. Monti, P. Tamayo, J. Mesirov and T. Golub (2003). Consensus clustering. Machine Learning 52, 91–118. doi:10.1023/A:1023949509487
/// @see consensus_order(), plot_consensus_cdf()
[[nodiscard]] graphics::RPlot plot_consensus_matrix(const linalg::DenseMatrix<double>& consensus, const std::string& title = "Consensus matrix",
                                                    const std::vector<std::string>& names = {});

/// @brief Draws the consensus CDF for each cluster count, one step line per K.
///
/// The subtitle reads "lowest PAC at K = k (p)", with PAC from proportion_ambiguous().
/// @param clusters Cluster counts.
/// @param consensus One consensus matrix per count.
/// @return The plot.
/// @throws std::invalid_argument If the sizes differ or are zero, or as consensus_cdf().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> a(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1}), b(3, 3, {1, 0, 1, 0, 1, 0, 1, 0, 1});
/// std::println("{}", dm::stats::plot_consensus_cdf({2, 3}, {a, b}).subtitle_text()); // lowest PAC at K = 3 (0)
/// @endcode
/// @par References
/// - Y. Șenbabaoğlu, G. Michailidis and J. Z. Li (2014). Critical limitations of consensus clustering in class
///   discovery. Scientific Reports 4, 6207. doi:10.1038/srep06207
/// @see consensus_cdf(), plot_consensus_delta_area()
[[nodiscard]] graphics::RPlot plot_consensus_cdf(const std::vector<std::size_t>& clusters, const std::vector<linalg::DenseMatrix<double>>& consensus);

/// @brief Draws consensus_delta_area() against the cluster count.
///
/// The subtitle reads "Δ falls below 0.1 after K = k" (the last K before the first later Δ under
/// 0.1; the largest K if none is).
/// @param clusters Cluster counts, increasing.
/// @param consensus One consensus matrix per count.
/// @return The plot.
/// @throws std::invalid_argument As plot_consensus_cdf().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> a(3, 3, {1, 0, 1, 0, 1, 0.5, 1, 0.5, 1}), b(3, 3, {1, 0, 1, 0, 1, 0, 1, 0, 1});
/// std::println("{}", dm::stats::plot_consensus_delta_area({2, 3}, {a, b}).subtitle_text()); // Δ falls below 0.1 after K = 3
/// @endcode
/// @see consensus_delta_area(), plot_consensus_cdf()
[[nodiscard]] graphics::RPlot plot_consensus_delta_area(const std::vector<std::size_t>& clusters,
                                                        const std::vector<linalg::DenseMatrix<double>>& consensus);

} // namespace datamunge::stats
