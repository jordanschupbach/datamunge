#pragma once
/// @file spectral_plots.hpp
/// @brief Affinity matrix, eigenvalue gap and spectral embedding plots for spectral clustering.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/spectral_clustering.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief All eigenvalues of the symmetric normalized Laplacian I − D^{-1/2} W D^{-1/2}, ascending.
///
/// Isolated vertices (zero degree) contribute a zero row and column, as in fit_spectral_clustering().
/// The number of zero eigenvalues equals the number of connected components.
/// @param affinity Square, symmetric, nonnegative weights with zero diagonal.
/// @return n eigenvalues in [0, 2], ascending.
/// @throws std::invalid_argument If @p affinity is empty, not square, not symmetric, or has a negative weight.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> w(2, 2, {0, 1, 1, 0});
/// const auto v = dm::stats::normalized_laplacian_spectrum(w);
/// std::println("{:.3f} {:.3f}", v[0], v[1]); // 0.000 2.000
/// @endcode
/// @see eigengap_index(), plot_eigengap(), fit_spectral_clustering()
[[nodiscard]] std::vector<double> normalized_laplacian_spectrum(const linalg::DenseMatrix<double>& affinity);

/// @brief Cluster count suggested by the eigengap heuristic: the k in 1 … @p max_k that
///        maximises λ_{k+1} − λ_k for ascending eigenvalues λ_1 ≤ λ_2 ≤ ….
/// @param eigenvalues Ascending eigenvalues.
/// @param max_k Largest count considered (clamped to size − 1).
/// @return The suggested k.
/// @throws std::invalid_argument For fewer than two eigenvalues.
/// @par Example
/// @code
/// std::println("{}", dm::stats::eigengap_index({0, 0.01, 0.9, 1.0}, 3)); // 2
/// @endcode
/// @par References
/// - U. von Luxburg (2007). A tutorial on spectral clustering. Statistics and Computing 17(4), 395–416.
/// @see plot_eigengap()
[[nodiscard]] std::size_t eigengap_index(const std::vector<double>& eigenvalues, std::size_t max_k = 10);

/// @brief Draws the smallest Laplacian eigenvalues against their index and marks the largest gap
///        with a vertical bar between indices K and K + 1.
///
/// The subtitle reads "gap after λK (a → b): suggests K clusters".
/// @param eigenvalues Ascending eigenvalues, e.g. normalized_laplacian_spectrum().
/// @param max_k Largest cluster count considered; max_k + 1 eigenvalues are drawn.
/// @return The plot.
/// @throws std::invalid_argument As eigengap_index().
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_eigengap({0, 0.01, 0.9, 1.0}, 3).subtitle_text()); // gap after λ2 (0.01 → 0.9): suggests 2 clusters
/// @endcode
/// @see eigengap_index(), normalized_laplacian_spectrum()
[[nodiscard]] graphics::RPlot plot_eigengap(const std::vector<double>& eigenvalues, std::size_t max_k = 10);

/// @brief Draws an affinity matrix as a heatmap with rows and columns grouped by cluster, and
///        lines between the cluster blocks.
///
/// Within a cluster the original order is kept. The subtitle reads "mean affinity within clusters
/// A, between clusters B" (means over off-diagonal pairs).
/// @param affinity Square weights.
/// @param labels Cluster label per vertex.
/// @param names Optional vertex names (shown when there are at most 40 vertices).
/// @return The plot.
/// @throws std::invalid_argument If sizes differ or @p affinity is not square.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> w(3, 3, {0, 1, 0, 1, 0, 0.2, 0, 0.2, 0});
/// std::println("{}", dm::stats::plot_affinity_matrix(w, {0, 0, 1}).subtitle_text()); // mean affinity within clusters 1, between clusters 0.1
/// @endcode
/// @see plot_spectral_embedding(), plot_eigengap()
[[nodiscard]] graphics::RPlot plot_affinity_matrix(const linalg::DenseMatrix<double>& affinity, const std::vector<std::size_t>& labels,
                                                   const std::vector<std::string>& names = {});

/// @brief Draws two columns of a spectral embedding, points coloured by cluster.
///
/// With row normalisation every point lies on the unit sphere, so the plot is drawn at a 1:1
/// aspect ratio. The subtitle reads "K clusters; columns i and j of the embedding".
/// @param fit Result of fit_spectral_clustering().
/// @param column_x Embedding column on the x axis.
/// @param column_y Embedding column on the y axis.
/// @param names Optional point labels (drawn when there are at most 40 points).
/// @return The plot.
/// @throws std::invalid_argument If a column is out of range.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> w(4, 4, {0, 1, 0.01, 0, 1, 0, 0, 0, 0.01, 0, 0, 1, 0, 0, 1, 0});
/// const auto fit = dm::stats::fit_spectral_clustering(w, {.n_clusters = 2, .seed = 1});
/// std::println("{}", dm::stats::plot_spectral_embedding(fit).subtitle_text()); // 2 clusters; columns 1 and 2 of the embedding
/// @endcode
/// @par References
/// - A. Y. Ng, M. I. Jordan and Y. Weiss (2001). On spectral clustering: analysis and an algorithm. NIPS 14.
/// @see fit_spectral_clustering(), plot_affinity_matrix()
[[nodiscard]] graphics::RPlot plot_spectral_embedding(const SpectralClusteringFit& fit, std::size_t column_x = 0, std::size_t column_y = 1,
                                                      const std::vector<std::string>& names = {});

} // namespace datamunge::stats
