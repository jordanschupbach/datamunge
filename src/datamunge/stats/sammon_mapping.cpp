/// @file sammon_mapping.cpp
/// @brief DataFrame, value, stream and plot adapters for native Sammon mapping.

#include <datamunge/stats/sammon_mapping.hpp>
#include <datamunge/stats/sammon_mapping.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Borrows the C++ embedding for native plot construction.
namespace {

/// @brief Borrows a row-major coordinate matrix.
/// @param matrix Embedding that owns the coordinates.
/// @return View valid while matrix and its storage remain alive.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& matrix) {
    return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

} // namespace

SammonMapping::SammonMapping(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns,
                             SammonMappingOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void SammonMapping::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_SammonMappingOptions options{options_.n_components, options_.learning_rate,
        options_.max_iterations, options_.tolerance,
        options_.metric == DistanceMetric::Euclidean ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN
                                                    : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN,
        options_.seed};
    base::check(datamunge_stats_sammon_mapping_check(feature_columns_.size(), &options));
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    values.reserve(feature_columns_.size());
    valid.reserve(feature_columns_.size());
    for (const auto& name : feature_columns_) {
        if (!data.has_column(name)) throw std::invalid_argument("SammonMapping: column '" + name + "' not found");
        if (data.column_type(name) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("SammonMapping: column '" + name + "' must be numeric");
        const auto& column = data.get_column(name);
        values.push_back(column.values().data());
        valid.push_back(column.validity().data());
    }

    datamunge_stats_SammonMappingFit fit{};
    base::Handle<datamunge_stats_SammonMappingFit, datamunge_stats_SammonMappingFit_clear> owned(&fit);
    base::check(datamunge_stats_fit_sammon_mapping(values.data(), valid.data(), values.size(), data.nrows(), &options, &fit));
    kept_row_indices_.assign(fit.kept_rows, fit.kept_rows + fit.observations);
    embedding_ = linalg::DenseMatrix<double>(fit.observations, fit.n_components);
    std::copy_n(fit.embedding, fit.observations * fit.n_components, embedding_.data().begin());
    stress_ = fit.stress;
    iterations_run_ = fit.iterations_run;
    observations_ = fit.observations;
}

std::vector<double> SammonMapping::dimension(const std::size_t index) const {
    if (index >= embedding_.cols()) throw std::out_of_range("SammonMapping::dimension index out of range");
    return embedding_.col(index);
}

std::string SammonMapping::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void SammonMapping::print_summary() const { print_summary(std::cout); }

void SammonMapping::print_summary(std::ostream& os) const {
    os << "Sammon Mapping\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Distance metric: " << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan") << "\n";
    os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
    os << "Iterations run: " << iterations_run_ << " / " << options_.max_iterations << "\n";
    os << std::fixed << std::setprecision(6);
    os << "Final stress: " << stress_ << "\n";
}

graphics::RPlot SammonMapping::plot_embedding(std::size_t dimension_x, std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_sammon_mapping_plot_embedding(builder.c(), view(embedding_),
        dimension_x, dimension_y, nullptr, 0));
    return plot;
}

graphics::RPlot SammonMapping::plot_embedding(const std::vector<std::string>& group_labels, std::size_t dimension_x,
                                             std::size_t dimension_y) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray labels(group_labels);
    const datamunge_text empty{};
    base::check(datamunge_stats_sammon_mapping_plot_embedding(builder.c(), view(embedding_),
        dimension_x, dimension_y, labels.size() ? labels.data() : &empty, labels.size()));
    return plot;
}

} // namespace datamunge::stats
