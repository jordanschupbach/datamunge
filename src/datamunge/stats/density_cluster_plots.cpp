/// @file density_cluster_plots.cpp
/// @brief C++ value and plot adapters for the native density diagnostics.

#include <datamunge/stats/density_cluster_plots.hpp>

#include <datamunge/stats/density_cluster_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

/// @brief Borrowing and conversion helpers for C++ fits.
namespace {

/// @brief Borrows a row-major matrix.
datamunge_cmat_f64 matrix(const linalg::DenseMatrix<double>& values) {
  return datamunge_cmat_f64_of(values.data().data(), values.rows(), values.cols());
}

/// @brief Borrows a coordinate vector.
datamunge_cvec_f64 values(const std::vector<double>& coordinates) {
  return datamunge_cvec_f64_of(coordinates.data(), coordinates.size());
}

/// @brief Keeps the spanning tree and its borrowed fit view alive during the native call.
struct NativeMst {
  std::vector<datamunge_stats_HdbscanMstEdge> edges; ///< Converted C++ spanning-tree edges.
  datamunge_stats_HdbscanFit fit{};                ///< View with the MST fields populated.

  /// @brief Converts the edge array and borrows the original labels.
  explicit NativeMst(const HdbscanFit& input) {
    edges.reserve(input.minimum_spanning_tree.size());
    for (const auto& edge : input.minimum_spanning_tree) edges.push_back({edge.first, edge.second, edge.distance});
    fit.n = input.labels.size();
    fit.labels = const_cast<std::int64_t*>(input.labels.data());
    fit.minimum_spanning_tree = edges.data();
    fit.mst_count = edges.size();
  }
};

/// @brief Keeps converted hierarchy arrays alive for the plot call.
struct NativeHierarchy {
  std::vector<datamunge_stats_HdbscanCluster> clusters;    ///< Cluster birth, stability and selection metadata.
  std::vector<datamunge_stats_HdbscanCondensedEdge> edges;  ///< Outgoing splits.
  datamunge_stats_HdbscanFit fit{};                       ///< View with the hierarchy fields populated.

  /// @brief Converts the condensed split and cluster arrays.
  explicit NativeHierarchy(const HdbscanFit& input) {
    clusters.reserve(input.clusters.size());
    edges.reserve(input.condensed_tree.size());
    for (const auto& cluster : input.clusters)
      clusters.push_back({cluster.id, cluster.birth_size, cluster.birth_lambda, cluster.stability, cluster.selected});
    for (const auto& edge : input.condensed_tree) edges.push_back({edge.parent, edge.child, edge.lambda, edge.child_size});
    fit.n = input.labels.size();
    fit.clusters = clusters.data();
    fit.cluster_count = clusters.size();
    fit.condensed_tree = edges.data();
    fit.condensed_count = edges.size();
  }
};

} // namespace

std::vector<double> k_distances(const linalg::DenseMatrix<double>& X, std::size_t k) {
  std::vector<double> result(X.rows());
  base::check(datamunge_stats_k_distances(matrix(X), k, datamunge_vec_f64_of(result.data(), result.size())));
  return result;
}

graphics::RPlot plot_k_distance(const linalg::DenseMatrix<double>& X, std::size_t k, std::optional<double> eps) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_k_distance(builder.c(), matrix(X), k, eps ? &*eps : nullptr));
  return plot;
}

std::vector<DensityPointType> dbscan_point_types(const linalg::DenseMatrix<double>& X, double eps, std::size_t min_samples) {
  std::vector<datamunge_stats_DensityPointType> native(X.rows());
  base::check(datamunge_stats_dbscan_point_types(matrix(X), eps, min_samples, native.data()));
  std::vector<DensityPointType> result;
  result.reserve(native.size());
  for (auto role : native) result.push_back(static_cast<DensityPointType>(role));
  return result;
}

graphics::RPlot plot_dbscan_point_types(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                                        const std::vector<DensityPointType>& types, double eps, std::size_t min_samples,
                                        const std::string& x_label, const std::string& y_label) {
  std::vector<datamunge_stats_DensityPointType> native;
  native.reserve(types.size());
  for (auto role : types) {
    if (role == DensityPointType::Core)
      native.push_back(DATAMUNGE_STATS_DENSITY_CORE);
    else if (role == DensityPointType::Noise)
      native.push_back(DATAMUNGE_STATS_DENSITY_NOISE);
    else
      native.push_back(DATAMUNGE_STATS_DENSITY_BORDER);
  }
  const datamunge_stats_DensityPlotSample sample{values(x), values(y), labels.data(), labels.size(), native.data(), native.size()};
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_dbscan_point_types(builder.c(), &sample, eps, min_samples,
      {x_label.data(), x_label.size()}, {y_label.data(), y_label.size()}));
  return plot;
}

graphics::RPlot plot_condensed_tree(const HdbscanFit& fit) {
  const NativeHierarchy native(fit);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_condensed_tree(builder.c(), &native.fit));
  return plot;
}

MstReachability mst_reachability(const HdbscanFit& fit) {
  const NativeMst native(fit);
  MstReachability result;
  result.order.resize(native.fit.n);
  result.distance.resize(native.fit.n);
  base::check(datamunge_stats_mst_reachability(&native.fit,
      {datamunge_vec_sz_of(result.order.data(), result.order.size()), datamunge_vec_f64_of(result.distance.data(), result.distance.size())}));
  return result;
}

graphics::RPlot plot_mst_reachability(const HdbscanFit& fit) {
  const NativeMst native(fit);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_mst_reachability(builder.c(), &native.fit));
  return plot;
}

} // namespace datamunge::stats
