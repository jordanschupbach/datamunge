/// @file knn_graph.cpp
/// @brief C++ value-type wrappers over the native nearest-neighbour graph.

#include <datamunge/stats/knn_graph.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/knn_graph.h>

namespace datamunge::stats {

/// @brief Native views borrowing the C++ graph's vectors.
namespace {

/// @brief Makes a temporary read-only C graph over the three CSR arrays.
datamunge_stats_KnnGraph graph_view(const std::vector<std::size_t>& offsets,
    const std::vector<std::size_t>& neighbors, const std::vector<double>& degree) {
  return {degree.size(), const_cast<std::size_t*>(offsets.data()), const_cast<std::size_t*>(neighbors.data()),
          const_cast<double*>(degree.data())};
}

} // namespace

KnnGraph::KnnGraph(const std::vector<std::vector<double>>& points, std::size_t k) {
  std::vector<datamunge_cvec_f64> rows;
  rows.reserve(points.size());
  for (const auto& row : points) rows.push_back(datamunge_cvec_f64_of(row.data(), row.size()));

  datamunge_stats_KnnGraph graph{};
  base::check(datamunge_stats_KnnGraph_build(rows.data(), rows.size(), k, &graph));
  base::Handle<datamunge_stats_KnnGraph, datamunge_stats_KnnGraph_clear> owner(&graph);
  row_start_.assign(graph.row_start, graph.row_start + graph.size + 1);
  neighbors_.assign(graph.neighbors, graph.neighbors + graph.row_start[graph.size]);
  degree_.assign(graph.degree, graph.degree + graph.size);
}

std::vector<std::size_t> KnnGraph::neighbors(std::size_t i) const {
  if (i >= size()) {
    (void)row_start_.at(i);
    (void)row_start_.at(i + 1);
  }
  const auto graph = graph_view(row_start_, neighbors_, degree_);
  datamunge_cvec_sz result{};
  base::check(datamunge_stats_KnnGraph_neighbors(&graph, i, &result));
  return {result.data, result.data + result.size};
}

std::size_t KnnGraph::components() const {
  const auto graph = graph_view(row_start_, neighbors_, degree_);
  std::size_t count = 0;
  base::check(datamunge_stats_KnnGraph_components(&graph, &count));
  return count;
}

std::vector<double> KnnGraph::adjacency_apply(const std::vector<double>& x) const {
  const auto graph = graph_view(row_start_, neighbors_, degree_);
  std::vector<double> result(size());
  base::check(datamunge_stats_KnnGraph_adjacency_apply(&graph, datamunge_cvec_f64_of(x.data(), x.size()),
      datamunge_vec_f64_of(result.data(), result.size())));
  return result;
}

std::vector<double> KnnGraph::random_walk_apply(const std::vector<double>& x) const {
  const auto graph = graph_view(row_start_, neighbors_, degree_);
  std::vector<double> result(size());
  base::check(datamunge_stats_KnnGraph_random_walk_apply(&graph, datamunge_cvec_f64_of(x.data(), x.size()),
      datamunge_vec_f64_of(result.data(), result.size())));
  return result;
}

std::vector<double> KnnGraph::random_walk_spectrum() const {
  const auto graph = graph_view(row_start_, neighbors_, degree_);
  std::vector<double> result(size());
  base::check(datamunge_stats_KnnGraph_random_walk_spectrum(&graph, datamunge_vec_f64_of(result.data(), result.size())));
  return result;
}

} // namespace datamunge::stats
