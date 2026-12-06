/// @file mds.cpp
/// @brief DataFrame, stream and plot adapters for native classical scaling.

#include <datamunge/stats/mds.hpp>
#include <datamunge/stats/mds.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Native view and value conversions for the C++ facade.
namespace {

/// @brief Borrows a row-major matrix for a native call.
datamunge_cmat_f64 matrix(const linalg::DenseMatrix<double>& values) {
    return datamunge_cmat_f64_of(values.data().data(), values.rows(), values.cols());
}

/// @brief Copies a row-major native matrix into a C++ value.
linalg::DenseMatrix<double> copy_matrix(const double* values, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> out(rows, cols);
    std::copy_n(values, rows * cols, out.data().begin());
    return out;
}

/// @brief Copies the native fit into the existing C++ model's storage.
void assign_fit(const datamunge_stats_MDSFit& fit, std::vector<std::size_t>& kept,
                std::vector<double>& eigenvalues, linalg::DenseMatrix<double>& embedding,
                linalg::DenseMatrix<double>& distances, linalg::DenseMatrix<double>& gram,
                double& goodness, std::size_t& observations) {
    const std::size_t n = fit.observations;
    kept.assign(fit.kept_rows, fit.kept_rows + n);
    eigenvalues.assign(fit.eigenvalues, fit.eigenvalues + n);
    embedding = copy_matrix(fit.embedding, n, fit.n_components);
    distances = copy_matrix(fit.dissimilarities, n, n);
    gram = copy_matrix(fit.gram, n, n);
    goodness = fit.goodness_of_fit;
    observations = n;
}

/// @brief Adds one diagnostic record field as a numeric DataFrame column.
template <typename Row, typename Value>
void add_column(dstruct::DataFrame& table, const char* name, const std::vector<Row>& rows, Value Row::*field) {
    std::vector<double> values;
    values.reserve(rows.size());
    for (const auto& row : rows) values.push_back(static_cast<double>(row.*field));
    table.add_column(name, std::move(values));
}

/// @brief Creates one-based numeric row numbers for the diagnostic tables.
std::vector<double> row_numbers(std::size_t count) {
    std::vector<double> result(count);
    std::iota(result.begin(), result.end(), 1.0);
    return result;
}

} // namespace

MDS::MDS(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, MDSOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void MDS::fit(const dstruct::DataFrame& data) {
    if (options_.metric != DistanceMetric::Euclidean && options_.metric != DistanceMetric::Manhattan)
        throw std::invalid_argument("MDS: metric must be Euclidean or Manhattan");
    const datamunge_stats_MDSOptions options{options_.n_components,
        static_cast<datamunge_stats_DistanceMetric>(options_.metric)};
    base::check(datamunge_stats_mds_check(feature_columns_.size(), &options));
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    for (const auto& name : feature_columns_) {
        if (!data.has_column(name)) throw std::invalid_argument("MDS: column '" + name + "' not found");
        if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("MDS: column '" + name + "' must be numeric");
        const auto& column = data.get_column(name);
        values.push_back(column.values().data());
        valid.push_back(column.validity().data());
    }
    datamunge_stats_MDSFit fit{};
    base::Handle<datamunge_stats_MDSFit, datamunge_stats_MDSFit_clear> owned(&fit);
    base::check(datamunge_stats_fit_mds(values.data(), valid.data(), values.size(), data.nrows(), &options, &fit));
    assign_fit(fit, kept_row_indices_, eigenvalues_, embedding_, dissimilarities_, gram_, goodness_of_fit_, observations_);
}

MDS MDS::from_distances(const linalg::DenseMatrix<double>& dissimilarities, std::size_t n_components) {
    MDS model;
    model.options_.n_components = n_components;
    model.fit_distances(dissimilarities);
    return model;
}

void MDS::fit_distances(const linalg::DenseMatrix<double>& distances) {
    datamunge_stats_MDSFit fit{};
    base::Handle<datamunge_stats_MDSFit, datamunge_stats_MDSFit_clear> owned(&fit);
    base::check(datamunge_stats_mds_from_distances(matrix(distances), options_.n_components, &fit));
    assign_fit(fit, kept_row_indices_, eigenvalues_, embedding_, dissimilarities_, gram_, goodness_of_fit_, observations_);
}

std::vector<double> MDS::dimension(const std::size_t index) const {
    if (index >= embedding_.cols()) throw std::out_of_range("MDS::dimension index out of range");
    return embedding_.col(index);
}

std::string MDS::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void MDS::print_summary() const { print_summary(std::cout); }

void MDS::print_summary(std::ostream& os) const {
    os << "Classical (metric) Multidimensional Scaling\n";
    os << (feature_columns_.empty() ? "Input: precomputed dissimilarities" : "Features: ");
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    if (!feature_columns_.empty()) os << "Distance metric: " << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan") << "\n";
    os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
    os << std::fixed << std::setprecision(4);
    os << "Goodness of fit (positive inertia): " << goodness_of_fit_ << "\n\n";

    os << "Eigenvalues used:\n";
    for (std::size_t c = 0; c < n_components(); ++c) os << "  Dim" << (c + 1) << ": " << eigenvalues_[c] << "\n";
}

graphics::RPlot MDS::plot_embedding(std::size_t dimension_x, std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_mds_plot_embedding(builder.c(), matrix(embedding_), dimension_x, dimension_y, nullptr, 0));
    return plot;
}

graphics::RPlot MDS::plot_embedding(const std::vector<std::string>& group_labels, std::size_t dimension_x,
                                    std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray labels(group_labels);
    const datamunge_text empty{};
    base::check(datamunge_stats_mds_plot_embedding(builder.c(), matrix(embedding_), dimension_x, dimension_y,
        labels.size() ? labels.data() : &empty, labels.size()));
    return plot;
}

dstruct::DataFrame MDS::spectrum() const {
    using Row = datamunge_stats_MDSSpectrumRow;
    std::vector<Row> rows(eigenvalues_.size());
    base::check(datamunge_stats_mds_spectrum(datamunge_cvec_f64_of(eigenvalues_.data(), eigenvalues_.size()),
        n_components(), rows.data()));
    dstruct::DataFrame table;
    table.add_column("dimension", row_numbers(rows.size()));
    table.add_column("eigenvalue", eigenvalues_);
    add_column(table, "positive_share", rows, &Row::positive_share);
    add_column(table, "absolute_share", rows, &Row::absolute_share);
    add_column(table, "cumulative_positive_share", rows, &Row::cumulative_positive_share);
    add_column(table, "retained", rows, &Row::retained);
    add_column(table, "significant_negative", rows, &Row::significant_negative);
    return table;
}

dstruct::DataFrame MDS::dimension_diagnostics() const {
    using Row = datamunge_stats_MDSDimensionRow;
    std::vector<Row> rows(n_components());
    base::check(datamunge_stats_mds_dimension_diagnostics(matrix(dissimilarities_), matrix(embedding_),
        datamunge_cvec_f64_of(eigenvalues_.data(), eigenvalues_.size()), rows.data()));
    dstruct::DataFrame table;
    table.add_column("dimensions", row_numbers(rows.size()));
    add_column(table, "gof_positive", rows, &Row::gof_positive);
    add_column(table, "gof_absolute", rows, &Row::gof_absolute);
    add_column(table, "strain_squared", rows, &Row::strain_squared);
    add_column(table, "relative_strain", rows, &Row::relative_strain);
    add_column(table, "distance_rmse", rows, &Row::distance_rmse);
    add_column(table, "relative_distance_error", rows, &Row::relative_distance_error);
    return table;
}

dstruct::DataFrame MDS::pair_distances(std::size_t dimensions) const {
    using Row = datamunge_stats_MDSPair;
    if (dimensions > n_components()) throw std::out_of_range("MDS::pair_distances: too many dimensions");
    std::vector<Row> rows(observations_ * (observations_ - 1) / 2);
    base::check(datamunge_stats_mds_pair_distances(matrix(dissimilarities_), matrix(embedding_),
        datamunge_cvec_sz_of(kept_row_indices_.data(), kept_row_indices_.size()), dimensions, rows.data(), rows.size()));
    dstruct::DataFrame table;
    add_column(table, "row_i", rows, &Row::row_i);
    add_column(table, "row_j", rows, &Row::row_j);
    add_column(table, "dissimilarity", rows, &Row::dissimilarity);
    add_column(table, "embedded_distance", rows, &Row::embedded_distance);
    add_column(table, "residual", rows, &Row::residual);
    return table;
}

graphics::RPlot MDS::plot_shepard(std::size_t dimensions) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_mds_plot_shepard(builder.c(), matrix(dissimilarities_), matrix(embedding_), dimensions));
    return plot;
}

} // namespace datamunge::stats
