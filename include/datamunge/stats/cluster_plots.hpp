#pragma once
/// @file cluster_plots.hpp
/// @brief Plots for choosing and checking a clustering: silhouette, elbow and gap statistic.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/gap_statistic.hpp>
#include <datamunge/stats/silhouette.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws silhouette widths as horizontal bars, grouped by cluster and sorted from widest
///        to narrowest within each cluster, with a grey line at the mean width.
///
/// Clusters are stacked from the top in ascending label order, separated by a gap of 4% of the observations (at least two bars),
/// and each cluster's bars take one palette colour. The y ticks name each cluster with its size
/// and mean width. Negative widths (observations closer on average to their neighbouring
/// cluster) extend left of zero. The subtitle reads "mean width W; N of M widths negative".
/// @param result Result of silhouette_analysis().
/// @return The plot.
/// @throws std::invalid_argument If @p result has no observations.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> d(3, 3, {0, 1, 4, 1, 0, 3, 4, 3, 0});
/// const auto p = dm::stats::plot_silhouette(dm::stats::silhouette_analysis(d, {2, 2, 8}));
/// std::println("{}", p.subtitle_text()); // mean width 0.4722; 0 of 3 widths negative
/// @endcode
/// @par References
/// - P. J. Rousseeuw (1987). Silhouettes: a graphical aid to the interpretation and validation of
///   cluster analysis. Journal of Computational and Applied Mathematics 20, 53–65. doi:10.1016/0377-0427(87)90125-7
/// @see silhouette_analysis()
[[nodiscard]] graphics::RPlot plot_silhouette(const SilhouetteResult& result);

/// @brief Draws a within-cluster sum of squares (or any decreasing objective) against the number
///        of clusters and marks the elbow.
///
/// The elbow is the k whose point lies furthest below the straight chord from the first to the
/// last point, after both axes are scaled to [0, 1] (the "kneedle" rule). The subtitle reads
/// "elbow at k = K; WCSS falls by P% from k = k₁".
/// @param clusters Candidate counts, increasing (at least 3).
/// @param wcss Objective at each count.
/// @param y_label Y-axis label.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ, there are fewer than 3 counts, or counts do not increase.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_elbow({1, 2, 3, 4, 5}, {100, 40, 15, 12, 10});
/// std::println("{}", p.subtitle_text()); // elbow at k = 3; WCSS falls by 85% from k = 1
/// @endcode
/// @par References
/// - V. Satopää, J. Albrecht, D. Irwin and B. Raghavan (2011). Finding a "kneedle" in a haystack:
///   detecting knee points in system behavior. ICDCS Workshops, 166–171. doi:10.1109/ICDCSW.2011.20
/// @see elbow_index(), plot_gap_statistic()
[[nodiscard]] graphics::RPlot plot_elbow(const std::vector<double>& clusters, const std::vector<double>& wcss,
                                         const std::string& y_label = "within-cluster sum of squares");

/// @brief The index of the elbow plot_elbow() marks.
/// @param clusters Candidate counts, increasing (at least 3).
/// @param wcss Objective at each count.
/// @return Index into @p clusters.
/// @throws std::invalid_argument As plot_elbow().
/// @par Example
/// @code
/// std::println("{}", dm::stats::elbow_index({1, 2, 3, 4, 5}, {100, 40, 15, 12, 10})); // 2
/// @endcode
/// @see plot_elbow()
[[nodiscard]] std::size_t elbow_index(const std::vector<double>& clusters, const std::vector<double>& wcss);

/// @brief Draws a gap-statistic fit as two panels: the observed and reference log dispersions by
///        number of clusters, and the gap with ±1 simulation-error bars and the selected count.
///
/// The right panel's subtitle reads "selected k = K: first k with gap(k) ≥ gap(k+1) − s(k+1)".
/// @param result Result of gap_statistic().
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument If @p result has no entries.
/// @par Example
/// @code
/// dm::stats::GapStatisticResult r;
/// r.entries = {{1, 5, 5.5, 0.5, 0.1}, {2, 3, 4.5, 1.5, 0.1}, {3, 2.8, 4, 1.2, 0.1}};
/// r.selected_clusters = 2;
/// std::println("{}", dm::stats::plot_gap_statistic(r).panel(1).subtitle_text()); // selected k = 2: first k with gap(k) ≥ gap(k+1) − s(k+1)
/// @endcode
/// @par References
/// - R. Tibshirani, G. Walther and T. Hastie (2001). Estimating the number of clusters in a data set
///   via the gap statistic. JRSS B 63, 411–423. doi:10.1111/1467-9868.00293
/// @see gap_statistic(), plot_elbow()
[[nodiscard]] graphics::RLayout plot_gap_statistic(const GapStatisticResult& result);

/// @brief Internal validity indices of one partition.
struct ClusterValidity {
  std::size_t clusters{};     ///< Number of distinct labels.
  double wcss{};              ///< Within-cluster sum of squared distances to the centroids.
  double calinski_harabasz{}; ///< Between- over within-cluster dispersion, each per degree of freedom (higher is better; 0 for one cluster).
  double davies_bouldin{};    ///< Mean over clusters of the worst (sᵢ + sⱼ) / dᵢⱼ ratio (lower is better; 0 for one cluster).
  double dunn{};              ///< Smallest between-cluster point distance over largest cluster diameter (higher is better; 0 for one cluster).
  double silhouette{};        ///< Mean silhouette width with Euclidean distances (higher is better; 0 for one cluster).
};

/// @brief Computes the Calinski–Harabasz, Davies–Bouldin, Dunn and mean-silhouette indices and
///        the WCSS of a partition, with Euclidean distances.
/// @param data Observations (rows).
/// @param labels Cluster label per row (any identifiers).
/// @return The indices.
/// @throws std::invalid_argument If sizes differ, data are empty, or as many clusters as rows are given with more than one cluster.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 10, 11});
/// const auto v = dm::stats::cluster_validity(x, {0, 0, 1, 1});
/// std::println("{} {} {:.3f}", v.wcss, v.dunn, v.davies_bouldin); // 1 9 0.100
/// @endcode
/// @par References
/// - T. Caliński and J. Harabasz (1974). A dendrite method for cluster analysis. Communications in Statistics 3, 1–27. doi:10.1080/03610927408827101
/// - D. L. Davies and D. W. Bouldin (1979). A cluster separation measure. IEEE TPAMI 1, 224–227. doi:10.1109/TPAMI.1979.4766909
/// - J. C. Dunn (1974). Well-separated clusters and optimal fuzzy partitions. Journal of Cybernetics 4, 95–104. doi:10.1080/01969727408546059
/// @see cluster_index_sweep(), silhouette_analysis()
[[nodiscard]] ClusterValidity cluster_validity(const linalg::DenseMatrix<double>& data, const std::vector<std::size_t>& labels);

/// @brief Partitions the rows of a matrix into k clusters.
using ClusterPartitioner = std::function<std::vector<std::size_t>(const linalg::DenseMatrix<double>& data, std::size_t k)>;

/// @brief Validity indices for each candidate number of clusters.
/// @param data Observations (rows).
/// @param ks Candidate counts, increasing, each between 1 and the number of rows − 1.
/// @param partition Clustering method, called once per count.
/// @return One ClusterValidity per count, in order.
/// @throws std::invalid_argument If ks is empty or not increasing, a count is out of range, or as cluster_validity().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(6, 1, {0, 1, 2, 10, 11, 12});
/// const auto s = dm::stats::cluster_index_sweep(x, {1, 2, 3}, [](const auto& d, std::size_t k) {
///     std::vector<std::size_t> l(d.rows());
///     for (std::size_t i = 0; i < l.size(); ++i) l[i] = i * k / l.size();
///     return l; });
/// std::println("{}", s[1].calinski_harabasz > s[2].calinski_harabasz); // true
/// @endcode
/// @see plot_cluster_indices()
[[nodiscard]] std::vector<ClusterValidity> cluster_index_sweep(const linalg::DenseMatrix<double>& data, const std::vector<std::size_t>& ks,
                                                               const ClusterPartitioner& partition);

/// @brief Draws Calinski–Harabasz, Davies–Bouldin, Dunn and mean silhouette against the number of
///        clusters, one panel each, marking each index's best count.
///
/// The best count maximises Calinski–Harabasz, Dunn and silhouette and minimises Davies–Bouldin;
/// one-cluster rows are skipped, because the indices are undefined there. Each panel's subtitle
/// reads "best k = K (higher|lower is better)".
/// @param sweep Result of cluster_index_sweep(), with at least one row of 2 or more clusters.
/// @return The 1 × 4 layout.
/// @throws std::invalid_argument If no row has 2 or more clusters.
/// @par Example
/// @code
/// const std::vector<dm::stats::ClusterValidity> s{{2, 10, 50, 0.4, 0.9, 0.7}, {3, 6, 40, 0.6, 0.5, 0.5}};
/// std::println("{}", dm::stats::plot_cluster_indices(s).panel(1).subtitle_text()); // best k = 2 (lower is better)
/// @endcode
/// @see cluster_index_sweep(), plot_elbow(), plot_gap_statistic()
[[nodiscard]] graphics::RLayout plot_cluster_indices(const std::vector<ClusterValidity>& sweep);

/// @brief Options for plot_partition().
struct PartitionPlotOptions {
  bool voronoi{true};                            ///< Shade each centre's Voronoi cell (nearest-centre region) in a pale cluster colour.
  bool hulls{true};                              ///< Outline each cluster's convex hull.
  std::optional<std::array<double, 4>> box;      ///< {x_min, x_max, y_min, y_max}; default: the data range padded 6% / 8%.
  std::size_t resolution{200};                   ///< Cells per axis for the Voronoi shading.
  std::string title{"Partition"};                ///< Plot title.
  std::string x_label{"x1"};                     ///< X-axis label.
  std::string y_label{"x2"};                     ///< Y-axis label.
};

/// @brief Draws a centroid-based partition of two-dimensional points: points coloured by cluster,
///        the centres as large crosses, each centre's Voronoi cell shaded, and each cluster's
///        convex hull outlined.
///
/// For k-means fitted on these two coordinates, a converged fit puts every point in its own
/// centre's cell; the subtitle reads "K clusters; M points outside their centre's cell", so a
/// nonzero M flags an unconverged fit or centres from a different space (e.g. a fit on more
/// features, projected).
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param labels Cluster index per point, 0 … k−1 (index into the centres).
/// @param cx Centre x coordinates.
/// @param cy Centre y coordinates.
/// @param options Shading, hulls, box and labels.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ, there are no points or centres, or a label is out of range.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_partition({0, 1, 9, 10}, {0, 1, 9, 10}, {0, 0, 1, 1}, {0.5, 9.5}, {0.5, 9.5}, {.resolution = 20});
/// std::println("{}", p.subtitle_text()); // 2 clusters; 0 points outside their centre's cell
/// @endcode
/// @see geometry::convex_hull(), plot_cluster_indices()
[[nodiscard]] graphics::RPlot plot_partition(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::size_t>& labels,
                                             const std::vector<double>& cx, const std::vector<double>& cy,
                                             const PartitionPlotOptions& options = {});

/// @brief Every state of a Lloyd (k-means) run from given starting centres.
struct LloydTrace {
  std::vector<std::vector<std::vector<double>>> centres; ///< centres[t][c][j]: centres after t updates (t = 0 is the start; the last entry is final).
  std::vector<double> wcss;                              ///< WCSS of the nearest-centre assignment to centres[t] (one per entry of centres).
  std::vector<std::size_t> labels;                       ///< Final nearest-centre assignment.
  bool converged{false};                                 ///< True if the assignment stopped changing before max_iterations.
};

/// @brief Runs Lloyd's algorithm from @p initial and records the centres and objective at every
///        iteration.
///
/// Each step assigns every row to its nearest centre (lowest index on ties) and moves each
/// centre to the mean of its rows; a centre with no rows stays where it is. The run stops when
/// an assignment repeats the previous one, or after @p max_iterations updates.
/// @param data Observations (rows).
/// @param initial Starting centres, one row of data.cols() values each.
/// @param max_iterations Largest number of centre updates.
/// @return The trace; wcss never increases.
/// @throws std::invalid_argument If data or initial is empty or widths differ.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 1, 10, 11});
/// const auto t = dm::stats::lloyd_trace(x, {{0}, {1}});
/// std::println("{} {} {}", t.centres.size(), t.wcss.back(), t.centres.back()[1][0]); // 3 1 10.5
/// @endcode
/// @par References
/// - S. P. Lloyd (1982). Least squares quantization in PCM. IEEE Transactions on Information Theory 28, 129–137. doi:10.1109/TIT.1982.1056489
/// @see plot_lloyd_trace(), KMeans
[[nodiscard]] LloydTrace lloyd_trace(const linalg::DenseMatrix<double>& data, const std::vector<std::vector<double>>& initial,
                                     std::size_t max_iterations = 100);

/// @brief Draws a Lloyd trace: the points and the path of every centre in two chosen coordinates,
///        beside the WCSS by iteration.
///
/// Points are coloured by their final cluster; each centre's path runs from a hollow start marker
/// to a cross at its final position. The left subtitle gives the number of updates and whether the
/// run converged; the right gives the first and final WCSS.
/// @param data Observations used for the trace.
/// @param trace Result of lloyd_trace() on @p data.
/// @param i Column on the x axis.
/// @param j Column on the y axis.
/// @param names Column names for the axis labels (empty: "x1", "x2", …).
/// @return The 1 × 2 layout.
/// @throws std::invalid_argument If the trace is empty, i or j is out of range, or names has the wrong size.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 2, {0, 0, 1, 1, 10, 10, 11, 11});
/// const auto l = dm::stats::plot_lloyd_trace(x, dm::stats::lloyd_trace(x, {{0, 0}, {1, 1}}), 0, 1);
/// std::println("{}", l.panel(1).subtitle_text()); // WCSS 362 → 2
/// @endcode
/// @see lloyd_trace()
[[nodiscard]] graphics::RLayout plot_lloyd_trace(const linalg::DenseMatrix<double>& data, const LloydTrace& trace, std::size_t i, std::size_t j,
                                                 const std::vector<std::string>& names = {});

/// @brief Standardised feature means by cluster.
struct ClusterProfile {
  std::vector<std::size_t> labels;        ///< Cluster labels, ascending (one row each).
  std::vector<std::size_t> sizes;         ///< Observations per cluster.
  std::vector<std::vector<double>> z;     ///< z[c][j]: (cluster mean − overall mean) / overall SD of feature j.
  std::vector<std::vector<double>> mean;  ///< mean[c][j]: cluster mean in the original units.
};

/// @brief Computes each cluster's mean of each feature, in original units and as a z-score
///        against the overall mean and standard deviation (n − 1 denominator).
/// @param data Observations (rows).
/// @param labels Cluster label per row.
/// @return The profile; a constant feature gets z = 0.
/// @throws std::invalid_argument If sizes differ or there are fewer than 2 rows.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 2, 4, 6});
/// const auto p = dm::stats::cluster_profile(x, {0, 0, 1, 1});
/// std::println("{} {:.3f}", p.mean[1][0], p.z[1][0]); // 5 0.775
/// @endcode
/// @see plot_cluster_profile()
[[nodiscard]] ClusterProfile cluster_profile(const linalg::DenseMatrix<double>& data, const std::vector<std::size_t>& labels);

/// @brief Draws a cluster profile as a diverging heatmap of z-scores (clusters by features), with
///        each cell showing the cluster mean in original units.
///
/// Row labels give the cluster and its size. The subtitle names the most distinctive cell:
/// "largest |z|: F in cluster C (z = Z)".
/// @param profile Result of cluster_profile().
/// @param feature_names One name per feature.
/// @return The plot.
/// @throws std::invalid_argument If the profile is empty or names has the wrong size.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(4, 1, {0, 2, 4, 6});
/// std::println("{}", dm::stats::plot_cluster_profile(dm::stats::cluster_profile(x, {0, 0, 1, 1}), {"x"}).subtitle_text()); // largest |z|: x in cluster 0 (z = -0.775)
/// @endcode
/// @see cluster_profile(), graphics::heatmap()
[[nodiscard]] graphics::RPlot plot_cluster_profile(const ClusterProfile& profile, const std::vector<std::string>& feature_names);

/// @brief Bootstrap Jaccard stability of each cluster (Hennig 2007).
struct ClusterStability {
  std::vector<std::size_t> labels;            ///< Partition of the full data.
  std::vector<std::size_t> sizes;             ///< Size of each original cluster.
  std::vector<std::vector<double>> jaccard;   ///< jaccard[c][b]: best Jaccard match of cluster c in bootstrap b.
  std::vector<double> mean;                   ///< Mean over bootstraps per cluster.
  std::vector<std::size_t> dissolved;         ///< Bootstraps in which the best match is at most 0.5, per cluster.
};

/// @brief Clusters the data, then reclusters @p bootstraps resamples drawn with replacement and,
///        for each original cluster, records its best Jaccard similarity with a resample cluster.
///
/// Similarities are computed on the distinct rows present in the resample: an original cluster
/// is restricted to its rows that were drawn, and each resample cluster to its distinct rows.
/// A bootstrap in which a cluster has no drawn rows is skipped for that cluster.
/// @param data Observations (rows).
/// @param k Number of clusters.
/// @param partition Clustering method.
/// @param bootstraps Number of resamples (≥ 1).
/// @param seed Seed of the resampling stream.
/// @return The stability results.
/// @throws std::invalid_argument For no rows, k of 0, or no bootstraps; anything @p partition throws.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(6, 1, {0, 0.1, 0.2, 5, 5.1, 5.2});
/// const auto split = [](const dm::linalg::DenseMatrix<double>& d, std::size_t) {
///   std::vector<std::size_t> l;
///   for (std::size_t i = 0; i < d.rows(); ++i) l.push_back(d(i, 0) > 2.5);
///   return l;
/// };
/// std::println("{}", dm::stats::cluster_bootstrap_stability(x, 2, split, 20).mean); // [1, 1]
/// @endcode
/// @par References
/// - C. Hennig (2007). Cluster-wise assessment of cluster stability. Computational Statistics & Data Analysis 52(1), 258–271.
/// @see plot_cluster_stability()
[[nodiscard]] ClusterStability cluster_bootstrap_stability(const linalg::DenseMatrix<double>& data, std::size_t k, const ClusterPartitioner& partition,
                                                           std::size_t bootstraps = 100, std::uint64_t seed = 1);

/// @brief Draws each cluster's bootstrap Jaccard values as a jittered strip with a box plot and its
///        mean, with reference lines at 0.5 (dissolved), 0.6 and 0.75 (Hennig's guide values).
///
/// The subtitle reads "mean Jaccard a, b, …; dissolved (≤ 0.5) d₁, d₂, … times; least stable: cluster C",
/// with dissolutions counted from the values.
/// @param stability Result of cluster_bootstrap_stability().
/// @return The plot.
/// @throws std::invalid_argument If there are no clusters or a cluster has no values.
/// @par Example
/// @code
/// dm::stats::ClusterStability s;
/// s.sizes = {2, 2}, s.jaccard = {{1, 1}, {0.5, 0.7}}, s.mean = {1, 0.6}, s.dissolved = {0, 1};
/// std::println("{}", dm::stats::plot_cluster_stability(s).subtitle_text()); // mean Jaccard 1, 0.6; dissolved (≤ 0.5) 0, 1 times; least stable: cluster 2
/// @endcode
/// @see cluster_bootstrap_stability()
[[nodiscard]] graphics::RPlot plot_cluster_stability(const ClusterStability& stability);

/// @brief Renames the clusters of @p labels to agree with @p reference as far as possible: pairs
///        (reference cluster, cluster) are matched greedily by decreasing overlap, each used once;
///        clusters left unmatched get new ids above the largest reference id, in order of size.
/// @param reference Reference partition.
/// @param labels Partition to rename (same length).
/// @return The renamed labels; the partition itself is unchanged.
/// @throws std::invalid_argument If the lengths differ.
/// @par Example
/// @code
/// std::println("{}", dm::stats::match_cluster_labels({0, 0, 1, 1, 1}, {1, 1, 0, 0, 2})); // [0, 0, 1, 1, 2]
/// @endcode
/// @see plot_cluster_alluvial()
[[nodiscard]] std::vector<std::size_t> match_cluster_labels(const std::vector<std::size_t>& reference, const std::vector<std::size_t>& labels);

/// @brief Draws the contingency table of clusters against known classes as a heatmap of counts.
///
/// Rows are clusters (labelled with their size; −1 is shown as "noise"), ordered by their majority
/// class and then by size; columns are classes in order of first appearance. The subtitle reads
/// "adjusted Rand A; purity P" from cluster_agreement().
/// @param labels Cluster label per observation (−1 for noise).
/// @param classes Class per observation.
/// @return The plot.
/// @throws std::invalid_argument As cluster_agreement().
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_cluster_contingency({0, 0, 1, 1}, {"a", "a", "b", "b"}).subtitle_text()); // adjusted Rand 1; purity 1
/// @endcode
/// @par References
/// - L. Hubert and P. Arabie (1985). Comparing partitions. Journal of Classification 2, 193–218.
/// @see cluster_agreement(), plot_cluster_alluvial()
[[nodiscard]] graphics::RPlot plot_cluster_contingency(const std::vector<int>& labels, const std::vector<std::string>& classes);

/// @brief Draws several clusterings of the same observations as an alluvial diagram, with each
///        solution's labels renamed by match_cluster_labels() to follow the previous one, so bands
///        keep their colour where clusters persist.
///
/// When @p classes is given it becomes the first stage. The subtitle reads "observations changing
/// cluster between solutions: a, b, …" (after matching; class stages are not counted).
/// @param solutions Cluster labels per solution (at least one; equal lengths).
/// @param titles Heading per solution.
/// @param classes Optional known classes, drawn as a first stage titled "class".
/// @return The plot.
/// @throws std::invalid_argument For mismatched lengths, a title count that differs from the number of solutions, or fewer than two stages in all.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_cluster_alluvial({{0, 0, 1, 1}, {1, 1, 0, 0}, {1, 1, 1, 0}}, {"A", "B", "C"});
/// std::println("{}", p.subtitle_text()); // observations changing cluster between solutions: 0, 1
/// @endcode
/// @see match_cluster_labels(), graphics::alluvial()
[[nodiscard]] graphics::RPlot plot_cluster_alluvial(const std::vector<std::vector<std::size_t>>& solutions, const std::vector<std::string>& titles,
                                                    const std::vector<std::string>& classes = {});

} // namespace datamunge::stats
