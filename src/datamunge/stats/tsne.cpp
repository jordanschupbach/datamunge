/// @file tsne.cpp
/// @brief DataFrame, value, optimization trace, stream and plot adapters for t-SNE.

#include <datamunge/stats/tsne.hpp>
#include <datamunge/stats/tsne.h>
#include <datamunge/base/alloc.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace datamunge::stats {

/// @brief Conversion between native coordinates and C++ value types.
namespace {

/// @brief Copies a native row-major matrix into an owned C++ matrix.
/// @param data Contiguous coordinates.
/// @param rows Number of rows.
/// @param columns Number of columns.
/// @return Owned matrix with the same shape and entries.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t columns) {
  linalg::DenseMatrix<double> result(rows, columns);
  std::copy_n(data, rows * columns, result.data().begin());
  return result;
}

/// @brief Borrows a row-major embedding for native plot construction.
/// @param embedding C++ matrix that owns the coordinates.
/// @return View valid for the lifetime of the source storage.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& embedding) {
  return datamunge_cmat_f64_of(embedding.data().data(), embedding.rows(), embedding.cols());
}

} // namespace

TSNE::TSNE(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, TSNEOptions options)
    : feature_columns_(feature_columns), options_(std::move(options)) {
  fit(data);
}

void TSNE::fit(const dstruct::DataFrame& data) {
  const datamunge_stats_TSNEOptions options{options_.n_components, options_.perplexity, options_.max_iterations,
      options_.learning_rate, options_.early_exaggeration, options_.early_exaggeration_iterations,
      options_.initial_momentum, options_.final_momentum, options_.momentum_switch_iteration,
      options_.metric == DistanceMetric::Euclidean ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN
                                                   : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN,
      options_.seed, options_.trace_every, options_.snapshot_iterations.data(), options_.snapshot_iterations.size()};
  base::check(datamunge_stats_tsne_check(feature_columns_.size(), data.nrows(), &options));
  std::vector<const double*> values;
  std::vector<const std::uint8_t*> valid;
  values.reserve(feature_columns_.size());
  valid.reserve(feature_columns_.size());
  for (const auto& name : feature_columns_) {
    if (!data.has_column(name)) throw std::invalid_argument("TSNE: column '" + name + "' not found");
    if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
      throw std::invalid_argument("TSNE: column '" + name + "' must be numeric");
    const auto& column = data.get_column(name);
    values.push_back(column.values().data());
    valid.push_back(column.validity().data());
  }

  datamunge_stats_TSNEFit fit{};
  base::Handle<datamunge_stats_TSNEFit, datamunge_stats_TSNEFit_clear> owned(&fit);
  base::check(datamunge_stats_fit_tsne(values.data(), valid.data(), values.size(), data.nrows(), &options, &fit));
  const auto n = fit.observations, d = fit.n_components;
  kept_row_indices_.assign(fit.kept_rows, fit.kept_rows + n);
  achieved_perplexity_.assign(fit.achieved_perplexity, fit.achieved_perplexity + n);
  conditional_probabilities_ = matrix(fit.conditional_probabilities, n, n);
  joint_probabilities_ = matrix(fit.joint_probabilities, n, n);
  embedding_ = matrix(fit.embedding, n, d);
  observations_ = n;

  trace_.loss_name = "KL(P||Q)";
  trace_.phase_change = fit.phase_change;
  trace_.phase_label = "end of early exaggeration";
  if (fit.trace_count) {
    trace_.iteration.assign(fit.trace_iterations, fit.trace_iterations + fit.trace_count);
    trace_.loss.assign(fit.loss, fit.loss + fit.trace_count);
  }
  if (fit.snapshot_count) {
    trace_.snapshot_iteration.assign(fit.snapshot_iterations, fit.snapshot_iterations + fit.snapshot_count);
    trace_.snapshots.reserve(fit.snapshot_count);
    for (std::size_t i = 0; i < fit.snapshot_count; ++i) {
      trace_.snapshots.push_back(matrix(fit.snapshots[i], n, d));
      datamunge_free(fit.snapshots[i]);
      fit.snapshots[i] = nullptr;
    }
  }
}

std::vector<double> TSNE::dimension(const std::size_t index) const {
  if (index >= embedding_.cols())
    throw std::out_of_range("TSNE::dimension index out of range");
  return embedding_.col(index);
}

std::string TSNE::summary() const {
  std::ostringstream oss;
  print_summary(oss);
  return oss.str();
}

void TSNE::print_summary() const {
  print_summary(std::cout);
}

void TSNE::print_summary(std::ostream& os) const {
  os << "t-Distributed Stochastic Neighbor Embedding\n";
  os << "Features: ";
  for (std::size_t j = 0; j < feature_columns_.size(); ++j)
    os << (j ? ", " : "") << feature_columns_[j];
  os << "\n";
  os << "Distance metric: "
     << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan") << "\n";
  os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
  os << "Target perplexity: " << options_.perplexity << ", iterations: " << options_.max_iterations
     << "\n";

  if (!achieved_perplexity_.empty()) {
    double mean_perp = 0.0;
    for (const auto v : achieved_perplexity_)
      mean_perp += v;
    mean_perp /= static_cast<double>(achieved_perplexity_.size());
    os << std::fixed << std::setprecision(4);
    os << "Mean achieved perplexity: " << mean_perp << "\n";
  }
}

graphics::RPlot TSNE::plot_embedding(std::size_t dimension_x, std::size_t dimension_y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_tsne_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y, nullptr, 0));
  return plot;
}

graphics::RPlot TSNE::plot_embedding(const std::vector<std::string>& group_labels,
                                     std::size_t dimension_x, std::size_t dimension_y) const {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  const graphics::detail::TextArray labels(group_labels);
  const datamunge_text empty{};
  base::check(datamunge_stats_tsne_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y,
      labels.size() ? labels.data() : &empty, labels.size()));
  return plot;
}

} // namespace datamunge::stats
