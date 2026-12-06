#pragma once
/// @file density_cluster_plots.hpp
/// @brief Plots for choosing and reading density-based clusterings (DBSCAN and relatives).

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/hdbscan.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Each observation's distance to its k-th nearest other observation (Euclidean).
/// @param data Observations (rows). NaN distances rank after other distances.
/// @param k Neighbour rank, 1 … rows − 1. For DBSCAN with min_samples counting the point itself, use k = min_samples − 1.
/// @return One distance per row, in row order.
/// @throws std::invalid_argument If k is out of range.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 3, 10});
/// std::println("{}", dm::stats::k_distances(x, 1)); // [1, 1, 2, 7]
/// @endcode
/// @see plot_k_distance()
[[nodiscard]] std::vector<double> k_distances(const linalg::DenseMatrix<double>& data, std::size_t k);

/// @brief Draws the sorted k-nearest-neighbour distances (the "k-distance graph") used to choose
///        DBSCAN's radius, and marks its knee.
///
/// Distances are sorted in increasing order against their rank. The knee is the point furthest
/// below the chord from the first to the last point after both axes are scaled to [0, 1], as in
/// elbow_index(). The subtitle reads "knee at D (rank R of N)". When @p eps is given, a horizontal
/// line marks it, labelled "eps = E: C of N core" with the number of points whose k-th neighbour
/// lies within it (the core points for min_samples = k + 1).
/// @param data Observations (rows).
/// @param k Neighbour rank (see k_distances()).
/// @param eps Optional radius to mark.
/// @return The plot.
/// @throws std::invalid_argument As k_distances(), or for fewer than 3 rows.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(5, 1, {0, 0.1, 0.2, 0.3, 5});
/// const auto p = dm::stats::plot_k_distance(x, 1, 0.15);
/// std::println("{} | {}", p.subtitle_text(), p.series().back().label); // knee at 0.1 (rank 4 of 5) | eps = 0.15: 4 of 5 core
/// @endcode
/// @par References
/// - M. Ester, H.-P. Kriegel, J. Sander and X. Xu (1996). A density-based algorithm for discovering clusters in large
///   spatial databases with noise. KDD-96, 226–231.
/// @see k_distances(), dbscan_point_types(), elbow_index()
[[nodiscard]] graphics::RPlot plot_k_distance(const linalg::DenseMatrix<double>& data, std::size_t k, std::optional<double> eps = std::nullopt);

/// @brief DBSCAN's role for each point.
enum class DensityPointType {
  Core,   ///< At least min_samples points (itself included) within eps.
  Border, ///< Not core, but within eps of a core point.
  Noise   ///< Neither.
};

/// @brief Classifies every observation as a DBSCAN core, border or noise point (Euclidean).
/// @param data Observations (rows).
/// @param eps Radius (> 0).
/// @param min_samples Neighbourhood size that makes a core point (≥ 1). A row counts itself
///        when its self-distance is within the radius.
/// @return One type per row.
/// @throws std::invalid_argument For a non-positive eps or min_samples of 0.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 0.1, 0.2, 2});
/// const auto t = dm::stats::dbscan_point_types(x, 0.15, 3);
/// std::println("{} {}", t[1] == dm::stats::DensityPointType::Core, t[3] == dm::stats::DensityPointType::Noise); // true true
/// @endcode
/// @see plot_dbscan_point_types(), DBSCAN
[[nodiscard]] std::vector<DensityPointType> dbscan_point_types(const linalg::DenseMatrix<double>& data, double eps, std::size_t min_samples);

/// @brief Draws two-dimensional points by DBSCAN role: core points filled in their cluster's
///        colour, border points as smaller dots in their cluster's colour inside a ring, and noise
///        points grey; an eps circle is drawn around every border and noise point, so its sparse
///        neighbourhood can be seen.
///
/// The plot uses a 1:1 aspect ratio so circles are round. The subtitle reads "eps E, min_samples
/// M: C core, B border, N noise; K clusters".
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param labels Cluster index per point (−1 for noise), e.g. DBSCAN::labels().
/// @param types Point types from dbscan_point_types() on the same two coordinates.
/// @param eps Radius used.
/// @param min_samples Neighbourhood size used.
/// @param x_label X-axis label.
/// @param y_label Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ, there are no points, or a noise type has a non-negative label.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> m(4, 2, {0, 0, 0.1, 0, 0.2, 0, 2, 2});
/// const auto t = dm::stats::dbscan_point_types(m, 0.15, 3);
/// const auto p = dm::stats::plot_dbscan_point_types({0, 0.1, 0.2, 2}, {0, 0, 0, 2}, {0, 0, 0, -1}, t, 0.15, 3);
/// std::println("{}", p.subtitle_text()); // eps 0.15, min_samples 3: 1 core, 2 border, 1 noise; 1 cluster
/// @endcode
/// @see dbscan_point_types(), plot_k_distance()
[[nodiscard]] graphics::RPlot plot_dbscan_point_types(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                                                      const std::vector<DensityPointType>& types, double eps, std::size_t min_samples,
                                                      const std::string& x_label = "x1", const std::string& y_label = "x2");

/// @brief Draws an HDBSCAN condensed tree as an icicle plot: each condensed cluster is a band
///        whose width is the number of its points still present, narrowing as points fall out
///        with rising density λ = 1 / distance (drawn downward).
///
/// Children are placed under their parent, joined by a horizontal line at the split density.
/// Selected clusters (the flat partition) are filled in class colours, outlined in orange and
/// labelled with their stability just below their birth. Infinite densities (zero distances) are drawn at 5% beyond the largest finite one.
/// The subtitle reads "K of C condensed clusters selected; stability s₁, s₂, …".
/// @param fit Result of fit_hdbscan().
/// @return The plot.
/// @throws std::invalid_argument If the fit has no clusters.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(8, 1, {0, 0.1, 0.2, 0.3, 5, 5.1, 5.2, 5.3});
/// const auto p = dm::stats::plot_condensed_tree(dm::stats::fit_hdbscan(x, {.min_cluster_size = 3}));
/// std::println("{}", p.subtitle_text().substr(0, 32)); // 2 of 3 condensed clusters select
/// @endcode
/// @par References
/// - R. J. G. B. Campello, D. Moulavi, A. Zimek and J. Sander (2015). Hierarchical density estimates for data clustering,
///   visualization, and outlier detection. ACM TKDD 10(1), 5. doi:10.1145/2733381
/// @see fit_hdbscan(), plot_mst_reachability()
[[nodiscard]] graphics::RPlot plot_condensed_tree(const HdbscanFit& fit);

/// @brief Points in the order a Prim walk of the mutual-reachability spanning tree reaches them,
///        each with the edge weight that reached it (infinity for the first point).
struct MstReachability {
  std::vector<std::size_t> order; ///< Point indices in walk order.
  std::vector<double> distance;   ///< Reachability of order[i]: the weight of the edge that added it.
};

/// @brief Walks the spanning tree from point 0, always taking the lightest edge to an unvisited
///        point. Clusters become runs of low values (valleys) separated by high values.
/// @param fit Result of fit_hdbscan().
/// @return The walk.
/// @throws std::invalid_argument If the tree does not span the points.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 10, 11});
/// std::println("{}", dm::stats::mst_reachability(dm::stats::fit_hdbscan(x, {.min_cluster_size = 2})).order); // [0, 1, 2, 3]
/// @endcode
/// @see plot_mst_reachability()
[[nodiscard]] MstReachability mst_reachability(const HdbscanFit& fit);

/// @brief Draws the reachability-style plot of an HDBSCAN fit: one bar per point in
///        mst_reachability() order, its height the mutual-reachability distance at which it is
///        reached, coloured by the fitted label (grey for noise).
///
/// The first point, which has no incoming edge, is drawn as a pale "walk start" bar at the
/// largest height. The subtitle reads "K clusters, N noise; tallest bar D".
/// @param fit Result of fit_hdbscan().
/// @return The plot.
/// @throws std::invalid_argument As mst_reachability().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(8, 1, {0, 0.1, 0.2, 0.3, 5, 5.1, 5.2, 5.3});
/// std::println("{}", dm::stats::plot_mst_reachability(dm::stats::fit_hdbscan(x, {.min_cluster_size = 3})).subtitle_text()); // 2 clusters, 0 noise; tallest bar 4.7
/// @endcode
/// @par References
/// - M. Ankerst, M. M. Breunig, H.-P. Kriegel and J. Sander (1999). OPTICS: ordering points to identify the clustering
///   structure. SIGMOD '99, 49–60. doi:10.1145/304181.304187
/// @see mst_reachability(), plot_condensed_tree()
[[nodiscard]] graphics::RPlot plot_mst_reachability(const HdbscanFit& fit);

} // namespace datamunge::stats
