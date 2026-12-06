/// @file isomap.cpp
/// @brief DataFrame, value and plot adapters for the native Isomap implementation.
#include <datamunge/stats/isomap.hpp>
#include <datamunge/stats/isomap.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Borrowed C views and adapters for Isomap values.
namespace {

/// @brief Exposes a matrix as a borrowed native view.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& matrix) {
  return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

/// @brief Copies a row-major native matrix into a C++ value.
linalg::DenseMatrix<double> copy_matrix(const double* data, std::size_t rows, std::size_t cols) {
  linalg::DenseMatrix<double> result(rows, cols);
  std::copy_n(data, rows * cols, result.data().begin());
  return result;
}

/// @brief Borrows the existing C++ graph's storage for diagnostics.
datamunge_stats_IsomapGraphView view(const IsomapGraph& graph, const datamunge_cvec_sz* neighbors = nullptr) {
  return {view(graph.feature_values), view(graph.distances), view(graph.adjacency),
      datamunge_cvec_sz_of(graph.kept_rows.data(), graph.kept_rows.size()), neighbors,
      datamunge_cvec_sz_of(graph.component_labels.data(), graph.component_labels.size()),
      graph.component_sizes.size(), graph.n_neighbors};
}

/// @brief Adds one native diagnostic field as a numeric DataFrame column.
template <typename Row, typename Value>
void add_column(dstruct::DataFrame& frame, const char* name, const std::vector<Row>& rows, Value Row::*field) {
  std::vector<double> values;
  values.reserve(rows.size());
  for (const auto& row : rows) values.push_back(static_cast<double>(row.*field));
  frame.add_column(name, std::move(values));
}

/// @brief Adds a numeric scalar column to a one-row diagnostic.
void add_scalar(dstruct::DataFrame& frame, const char* name, double value) {
  frame.add_column(name, std::vector<double>{value});
}

/// @brief Generates one-based dimension labels.
std::vector<double> dimensions(std::size_t count) {
  std::vector<double> rows(count);
  std::iota(rows.begin(), rows.end(), 1.0);
  return rows;
}

} // namespace

IsomapGraph isomap_graph(const dstruct::DataFrame& data, const std::vector<std::string>& columns,
                         std::size_t n_neighbors, DistanceMetric metric) {
  if (columns.empty()) throw std::invalid_argument("Isomap: feature_columns must not be empty");
  if (n_neighbors < 2) throw std::invalid_argument("Isomap: n_neighbors must be at least two");
  if (metric != DistanceMetric::Euclidean && metric != DistanceMetric::Manhattan)
    throw std::invalid_argument("Isomap: unsupported distance metric");
  std::vector<const double*> values;
  std::vector<const std::uint8_t*> valid;
  for (const auto& name : columns) {
    if (!data.has_column(name)) throw std::invalid_argument("Isomap: column not found: " + name);
    if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("Isomap: feature column must be numeric: " + name);
    const auto& column = data.get_column(name);
    values.push_back(column.values().data());
    valid.push_back(column.validity().data());
  }
  datamunge_stats_IsomapGraph graph{};
  base::Handle<datamunge_stats_IsomapGraph, datamunge_stats_IsomapGraph_clear> owned(&graph);
  base::check(datamunge_stats_isomap_graph(values.data(), valid.data(), values.size(), data.nrows(), n_neighbors,
      static_cast<datamunge_stats_DistanceMetric>(metric), &graph));
  const std::size_t n = graph.rows, k = graph.n_neighbors;
  IsomapGraph result;
  result.feature_names = columns;
  result.n_neighbors = k;
  result.kept_rows.assign(graph.kept_rows, graph.kept_rows + n);
  result.component_labels.assign(graph.component_labels, graph.component_labels + n);
  result.component_sizes.assign(graph.component_sizes, graph.component_sizes + graph.components);
  result.feature_values = copy_matrix(graph.feature_values, n, graph.features);
  result.distances = copy_matrix(graph.distances, n, n);
  result.adjacency = copy_matrix(graph.adjacency, n, n);
  result.neighbors.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    result.neighbors[i].assign(graph.neighbors + i * k, graph.neighbors + (i + 1) * k);
  return result;
}

dstruct::DataFrame IsomapGraph::edge_table() const {
  using Row = datamunge_stats_IsomapEdge;
  std::vector<datamunge_cvec_sz> rows;
  rows.reserve(neighbors.size());
  for (const auto& row : neighbors) rows.push_back(datamunge_cvec_sz_of(row.data(), row.size()));
  const auto graph = view(*this, rows.data());
  datamunge_stats_IsomapGraphSummary counts{};
  base::check(datamunge_stats_isomap_graph_summary(&graph, &counts));
  std::vector<Row> edges(counts.edges);
  base::check(datamunge_stats_isomap_edges(&graph, edges.data(), edges.size()));
  dstruct::DataFrame out;
  add_column(out, "row_i", edges, &Row::row_i);
  add_column(out, "row_j", edges, &Row::row_j);
  add_column(out, "distance", edges, &Row::distance);
  add_column(out, "mutual", edges, &Row::mutual);
  return out;
}

dstruct::DataFrame IsomapGraph::diagnostics() const {
  const auto graph = view(*this);
  datamunge_stats_IsomapGraphSummary summary{};
  base::check(datamunge_stats_isomap_graph_summary(&graph, &summary));
  dstruct::DataFrame out;
  add_scalar(out, "n", kept_rows.size());
  add_scalar(out, "k", n_neighbors);
  add_scalar(out, "components", component_sizes.size());
  add_scalar(out, "edges", summary.edges);
  add_scalar(out, "min_degree", summary.min_degree);
  add_scalar(out, "max_degree", summary.max_degree);
  add_scalar(out, "mean_degree", summary.mean_degree);
  add_scalar(out, "longest_edge", summary.longest);
  return out;
}

graphics::RPlot IsomapGraph::plot(std::size_t feature_x, std::size_t feature_y) const {
  if (feature_x >= feature_values.cols() || feature_y >= feature_values.cols())
    throw std::out_of_range("IsomapGraph::plot: feature index out of range");
  auto result = graphics::RPlot::create();
  graphics::detail::Builder builder(result);
  const auto graph = view(*this);
  const auto& x = feature_names[feature_x];
  const auto& y = feature_names[feature_y];
  base::check(datamunge_stats_isomap_plot_graph(builder.c(), &graph, feature_x, feature_y,
      {x.data(), x.size()}, {y.data(), y.size()}));
  return result;
}

Isomap::Isomap(const dstruct::DataFrame& data, const std::vector<std::string>& columns, IsomapOptions options)
    : feature_columns_(columns), options_(options) {
  fit(data);
}

void Isomap::fit(const dstruct::DataFrame& data) {
  if (!options_.n_components) throw std::invalid_argument("Isomap: n_components must be positive");
  source_rows_ = data.nrows();
  graph_ = isomap_graph(data, feature_columns_, options_.n_neighbors, options_.metric);
  datamunge_stats_IsomapFit fit{};
  base::Handle<datamunge_stats_IsomapFit, datamunge_stats_IsomapFit_clear> owned(&fit);
  base::check(datamunge_stats_fit_isomap(view(graph_.adjacency), graph_.component_sizes.size(), options_.n_components, &fit));
  observations_ = fit.rows;
  geodesic_ = copy_matrix(fit.geodesic, fit.rows, fit.rows);
  gram_ = copy_matrix(fit.gram, fit.rows, fit.rows);
  eigenvalues_.assign(fit.eigenvalues, fit.eigenvalues + fit.rows);
  embedding_ = copy_matrix(fit.embedding, fit.rows, fit.dimensions);
  goodness_of_fit_ = fit.goodness_of_fit;
}

std::vector<double> Isomap::dimension(std::size_t index) const {
  if (index >= n_components())
    throw std::out_of_range("Isomap::dimension: index out of range");
  return embedding_.col(index);
}

std::string Isomap::summary() const {
  std::ostringstream out;
  print_summary(out);
  return out.str();
}
void Isomap::print_summary() const {
  print_summary(std::cout);
}
void Isomap::print_summary(std::ostream& os) const {
  os << "Isomap\nFeatures: ";
  for (std::size_t j = 0; j < feature_columns_.size(); ++j)
    os << (j ? ", " : "") << feature_columns_[j];
  os << "\nDistance metric: "
     << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan")
     << "\nn_neighbors: " << options_.n_neighbors << "\nNumber of obs: " << observations_
     << ", dimensions: " << n_components()
     << "\nConnected components: " << graph_.component_sizes.size() << "\n"
     << std::fixed << std::setprecision(4)
     << "Goodness of fit (positive inertia only): " << goodness_of_fit_
     << "\n\nEigenvalues used:\n";
  for (std::size_t c = 0; c < n_components(); ++c)
    os << "  Dim" << c + 1 << ": " << eigenvalues_[c] << "\n";
}

graphics::RPlot Isomap::plot_embedding(std::size_t x, std::size_t y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_isomap_plot_embedding(builder.c(), view(embedding_), x, y, nullptr, 0));
  return plot;
}

graphics::RPlot Isomap::plot_embedding(const std::vector<std::string>& labels, std::size_t x, std::size_t y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray text(labels);
  const datamunge_text empty{};
  base::check(datamunge_stats_isomap_plot_embedding(builder.c(), view(embedding_), x, y,
      text.size() ? text.data() : &empty, text.size()));
  return plot;
}

dstruct::DataFrame Isomap::spectrum() const {
  using Row = datamunge_stats_IsomapSpectrumRow;
  std::vector<Row> rows(observations_);
  base::check(datamunge_stats_isomap_spectrum(datamunge_cvec_f64_of(eigenvalues_.data(), eigenvalues_.size()), rows.data()));
  dstruct::DataFrame out;
  out.add_column("dimension", dimensions(rows.size()));
  out.add_column("eigenvalue", eigenvalues_);
  add_column(out, "positive_share", rows, &Row::positive_share);
  add_column(out, "cumulative_positive_share", rows, &Row::cumulative_share);
  add_column(out, "significant_negative", rows, &Row::significant_negative);
  return out;
}

dstruct::DataFrame Isomap::dimension_diagnostics() const {
  using Row = datamunge_stats_IsomapDimensionRow;
  std::vector<Row> rows(n_components());
  base::check(datamunge_stats_isomap_dimension_diagnostics(view(geodesic_), view(embedding_),
      datamunge_cvec_f64_of(eigenvalues_.data(), eigenvalues_.size()), rows.data()));
  dstruct::DataFrame out;
  out.add_column("dimensions", dimensions(rows.size()));
  add_column(out, "gof_positive", rows, &Row::gof_positive);
  add_column(out, "negative_mass", rows, &Row::negative_mass);
  add_column(out, "relative_strain", rows, &Row::relative_strain);
  add_column(out, "geodesic_rmse", rows, &Row::geodesic_rmse);
  add_column(out, "relative_geodesic_error", rows, &Row::relative_error);
  add_column(out, "residual_variance", rows, &Row::residual_variance);
  return out;
}

dstruct::DataFrame Isomap::pair_distances(std::size_t dimensions) const {
  using Row = datamunge_stats_IsomapPair;
  if (dimensions > n_components()) throw std::out_of_range("Isomap::pair_distances: prefix out of range");
  std::vector<Row> rows(observations_ * (observations_ - 1) / 2);
  const auto graph = view(graph_);
  base::check(datamunge_stats_isomap_pairs(&graph, view(geodesic_), view(embedding_), dimensions, rows.data(), rows.size()));
  dstruct::DataFrame out;
  add_column(out, "row_i", rows, &Row::row_i);
  add_column(out, "row_j", rows, &Row::row_j);
  add_column(out, "ambient_distance", rows, &Row::ambient);
  add_column(out, "geodesic_distance", rows, &Row::geodesic);
  add_column(out, "embedded_distance", rows, &Row::embedded);
  return out;
}

dstruct::DataFrame Isomap::reference_diagnostics(const dstruct::DataFrame& reference, const std::vector<std::string>& columns) const {
  if (reference.nrows() != source_rows_ || columns.empty())
    throw std::invalid_argument("Isomap: reference rows must match original input and columns must be nonempty");
  for (const auto& name : columns)
    if (!reference.has_column(name) || reference.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("Isomap: reference columns must be numeric and present");
  linalg::DenseMatrix<double> truth(observations_, columns.size());
  for (std::size_t i = 0; i < observations_; ++i)
    for (std::size_t j = 0; j < columns.size(); ++j) {
      const auto value = reference.optional_double_at(columns[j], graph_.kept_rows[i]);
      if (!value) throw std::invalid_argument("Isomap: retained reference coordinates must be finite and complete");
      truth(i, j) = *value;
    }
  const auto graph = view(graph_);
  datamunge_stats_IsomapReference result{};
  base::check(datamunge_stats_isomap_reference(&graph, view(geodesic_), view(embedding_), view(truth), &result));
  dstruct::DataFrame out;
  add_scalar(out, "n", observations_);
  add_scalar(out, "pairs", result.pairs);
  add_scalar(out, "geodesic_relative_error", result.geodesic_error);
  add_scalar(out, "embedding_relative_error", result.embedding_error);
  add_scalar(out, "geodesic_correlation", result.geodesic_correlation);
  add_scalar(out, "embedding_correlation", result.embedding_correlation);
  add_scalar(out, "max_edge_stretch", result.max_edge_stretch);
  return out;
}

graphics::RPlot Isomap::plot_shepard(std::size_t dimensions) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_isomap_plot_shepard(builder.c(), view(geodesic_), view(embedding_), dimensions));
  return plot;
}

} // namespace datamunge::stats
