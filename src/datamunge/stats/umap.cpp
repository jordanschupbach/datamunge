/// @file umap.cpp
/// @brief DataFrame, value, stream and plot adapters for native UMAP.

#include <datamunge/stats/umap.hpp>
#include <datamunge/stats/umap.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Conversion between native coordinates and C++ value types.
namespace {

/// @brief Copies contiguous native coordinates or affinities into an owned matrix.
/// @param data Row-major storage.
/// @param rows Number of rows.
/// @param columns Number of columns.
/// @return Owned matrix with the same shape and values.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t columns) {
  linalg::DenseMatrix<double> result(rows, columns);
  std::copy_n(data, rows * columns, result.data().begin());
  return result;
}

/// @brief Borrows contiguous embedding coordinates for native plotting.
/// @param embedding C++ matrix that owns the coordinates.
/// @return View valid for the lifetime of the source storage.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& embedding) {
  return datamunge_cmat_f64_of(embedding.data().data(), embedding.rows(), embedding.cols());
}

} // namespace

UMAP::UMAP(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, UMAPOptions options)
    : feature_columns_(feature_columns), options_(options) {
  fit(data);
}

void UMAP::fit(const dstruct::DataFrame& data) {
  // The native fit uses a fixed Cauchy similarity and visits each active edge once per epoch.
  const datamunge_stats_UMAPOptions options{options_.n_components, options_.n_neighbors, options_.min_dist,
      options_.max_iterations, options_.learning_rate, options_.negative_sample_rate,
      options_.metric == DistanceMetric::Euclidean ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN
                                                   : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN,
      options_.seed};
  base::check(datamunge_stats_umap_check(feature_columns_.size(), data.nrows(), &options));
  std::vector<const double*> values;
  std::vector<const std::uint8_t*> valid;
  values.reserve(feature_columns_.size());
  valid.reserve(feature_columns_.size());
  for (const auto& name : feature_columns_) {
    if (!data.has_column(name)) throw std::invalid_argument("UMAP: column '" + name + "' not found");
    if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("UMAP: column '" + name + "' must be numeric");
    const auto& column = data.get_column(name);
    values.push_back(column.values().data());
    valid.push_back(column.validity().data());
  }

  datamunge_stats_UMAPFit fit{};
  base::Handle<datamunge_stats_UMAPFit, datamunge_stats_UMAPFit_clear> owned(&fit);
  base::check(datamunge_stats_fit_umap(values.data(), valid.data(), values.size(), data.nrows(), &options, &fit));
  const auto n = fit.observations;
  kept_row_indices_.assign(fit.kept_rows, fit.kept_rows + n);
  rhos_.assign(fit.rhos, fit.rhos + n);
  sigmas_.assign(fit.sigmas, fit.sigmas + n);
  directed_memberships_ = matrix(fit.directed_memberships, n, n);
  fuzzy_memberships_ = matrix(fit.fuzzy_memberships, n, n);
  embedding_ = matrix(fit.embedding, n, fit.n_components);
  observations_ = n;
}

std::vector<double> UMAP::dimension(const std::size_t index) const {
  if (index >= embedding_.cols())
    throw std::out_of_range("UMAP::dimension index out of range");
  return embedding_.col(index);
}

std::string UMAP::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void UMAP::print_summary() const {
  print_summary(std::cout);
}

void UMAP::print_summary(std::ostream& os) const {
  os << "UMAP (Uniform Manifold Approximation and Projection)\n";
  os << "Features: ";
  for (std::size_t j = 0; j < feature_columns_.size(); ++j)
    os << (j ? ", " : "") << feature_columns_[j];
  os << "\n";
  os << "Distance metric: "
     << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan") << "\n";
  os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
  os << "n_neighbors: " << options_.n_neighbors << ", min_dist: " << options_.min_dist
     << ", epochs: " << options_.max_iterations << ", learning_rate: " << options_.learning_rate
     << "\n";
  if (!sigmas_.empty()) {
    double mean_sigma = 0.0;
    for (const auto s : sigmas_)
      mean_sigma += s;
    mean_sigma /= static_cast<double>(sigmas_.size());
    os << std::fixed << std::setprecision(4);
    os << "Mean calibrated sigma: " << mean_sigma << "\n";
  }
}

graphics::RPlot UMAP::plot_embedding(std::size_t dimension_x, std::size_t dimension_y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_umap_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y, nullptr, 0));
  return plot;
}

graphics::RPlot UMAP::plot_embedding(const std::vector<std::string>& group_labels,
                                     std::size_t dimension_x, std::size_t dimension_y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray labels(group_labels);
  const datamunge_text empty{};
  base::check(datamunge_stats_umap_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y,
      labels.size() ? labels.data() : &empty, labels.size()));
  return plot;
}

} // namespace datamunge::stats
