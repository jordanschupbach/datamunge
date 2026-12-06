/// @file lle.cpp
/// @brief DataFrame, value, stream and plot adapters for native LLE.

#include <datamunge/stats/lle.hpp>
#include <datamunge/stats/lle.h>

#include "../plot/detail/builder.hpp"
#include "detail/lle_cost.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Borrowed native views of the C++ values.
namespace {

/// @brief Borrows a vector of numeric coordinates or weights.
datamunge_cvec_f64 view(const std::vector<double>& values) {
    return datamunge_cvec_f64_of(values.data(), values.size());
}

/// @brief Borrows a row-major embedding.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& matrix) {
    return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

/// @brief Ragged C++ graph rows borrowed during a native cost call.
struct CostGraph {
    const std::vector<std::vector<std::size_t>>& neighbors; ///< Fitted-row indices.
    const std::vector<std::vector<double>>& weights; ///< Parallel reconstruction weights.
};

/// @brief Exposes a batch of contiguous index and weight vectors without allocating.
datamunge_status read_cost_rows(void* context, std::size_t first, std::size_t count,
                              const std::size_t** neighbors, const double** weights) noexcept {
    const auto& graph = *static_cast<const CostGraph*>(context);
    return base::guard([&] {
        for (std::size_t i = 0; i < count; ++i) {
            neighbors[i] = graph.neighbors[first + i].data();
            weights[i] = graph.weights[first + i].data();
        }
    });
}

} // namespace

std::vector<double> lle_reconstruction_weights(const std::vector<double>& point,
                                               const std::vector<std::vector<double>>& neighbors,
                                               double regularization) {
    std::vector<datamunge_cvec_f64> rows;
    rows.reserve(neighbors.size());
    for (const auto& row : neighbors) rows.push_back(view(row));
    std::vector<double> out(rows.size());
    base::check(datamunge_stats_lle_reconstruction_weights(view(point), rows.data(), rows.size(), regularization,
        datamunge_vec_f64_of(out.data(), out.size())));
    return out;
}

LLE::LLE(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, LLEOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void LLE::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_LLEOptions options{options_.n_components, options_.n_neighbors, options_.regularization,
        options_.metric == DistanceMetric::Euclidean ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN
                                                    : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN};
    base::check(datamunge_stats_lle_check(feature_columns_.size(), &options));
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    for (const auto& name : feature_columns_) {
        if (!data.has_column(name)) throw std::invalid_argument("LLE: column '" + name + "' not found");
        if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("LLE: column '" + name + "' must be numeric");
        const auto& column = data.get_column(name);
        values.push_back(column.values().data());
        valid.push_back(column.validity().data());
    }
    datamunge_stats_LLEFit fit{};
    base::Handle<datamunge_stats_LLEFit, datamunge_stats_LLEFit_clear> owned(&fit);
    base::check(datamunge_stats_fit_lle(values.data(), valid.data(), values.size(), data.nrows(), &options, &fit));
    const auto n = fit.observations, k = fit.n_neighbors, d = fit.n_components;
    kept_row_indices_.assign(fit.kept_rows, fit.kept_rows + n);
    reconstruction_errors_.assign(fit.reconstruction_errors, fit.reconstruction_errors + n);
    component_labels_.assign(fit.component_labels, fit.component_labels + n);
    eigenvalues_.assign(fit.eigenvalues, fit.eigenvalues + n);
    embedding_ = linalg::DenseMatrix<double>(n, d);
    std::copy_n(fit.embedding, n * d, embedding_.data().begin());
    neighbors_.resize(n);
    weights_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        neighbors_[i].assign(fit.neighbors + i * k, fit.neighbors + (i + 1) * k);
        weights_[i].assign(fit.weights + i * k, fit.weights + (i + 1) * k);
    }
    observations_ = n;
    component_count_ = fit.connected_components;
}

double LLE::cost(const std::vector<double>& values) const {
    CostGraph graph{neighbors_, weights_};
    double result{};
    base::check(datamunge_stats_lle_cost_rows(read_cost_rows, &graph, observations_, options_.n_neighbors,
        view(values), &result));
    return result;
}

std::vector<double> LLE::dimension(const std::size_t index) const {
    if (index >= embedding_.cols()) throw std::out_of_range("LLE::dimension index out of range");
    return embedding_.col(index);
}

std::string LLE::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void LLE::print_summary() const { print_summary(std::cout); }

void LLE::print_summary(std::ostream& os) const {
    os << "Locally Linear Embedding\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Distance metric: " << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan") << "\n";
    os << "n_neighbors: " << options_.n_neighbors << ", regularization: " << options_.regularization << "\n";
    os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
    os << "Neighbour-graph components: " << component_count_
       << (component_count_ > 1 ? " (each embedded separately; consider more neighbours)" : "") << "\n";
    os << std::scientific << std::setprecision(4);
    os << "Embedding eigenvalues (costs):\n";
    const std::size_t n = eigenvalues_.size();
    for (std::size_t c = 0; c < n_components(); ++c)
        os << "  Dim" << (c + 1) << ": " << eigenvalues_[n - component_count_ - 1 - c] << "\n";
    os << std::defaultfloat;
}

graphics::RPlot LLE::plot_embedding(std::size_t dimension_x, std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_lle_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y, nullptr, 0));
    return plot;
}

graphics::RPlot LLE::plot_embedding(const std::vector<std::string>& group_labels, std::size_t dimension_x,
                                   std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray labels(group_labels);
    const datamunge_text empty{};
    base::check(datamunge_stats_lle_plot_embedding(builder.c(), view(embedding_), dimension_x, dimension_y,
        labels.size() ? labels.data() : &empty, labels.size()));
    return plot;
}

} // namespace datamunge::stats
