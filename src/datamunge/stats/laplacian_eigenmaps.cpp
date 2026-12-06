/// @file laplacian_eigenmaps.cpp
/// @brief C++ wrapper over the C fit and plot (datamunge/stats/laplacian_eigenmaps.h); DataFrame
///        schema checks and summaries stay C++.
#include <datamunge/stats/laplacian_eigenmaps.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/laplacian_eigenmaps.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

namespace {
/// @brief C view of the options.
datamunge_stats_LaplacianEigenmapsOptions c_options(const LaplacianEigenmapsOptions& o) {
    return {o.n_components, o.n_neighbors, o.heat_kernel_t};
}
/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}
} // namespace

LaplacianEigenmaps::LaplacianEigenmaps(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns,
                                       LaplacianEigenmapsOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void LaplacianEigenmaps::fit(const dstruct::DataFrame& data) {
    const auto o = c_options(options_);
    base::check(datamunge_stats_laplacian_eigenmaps_check(feature_columns_.size(), &o));
    for (const auto& col : feature_columns_) {
        if (!data.has_column(col)) throw std::invalid_argument("LaplacianEigenmaps: column '" + col + "' not found");
        if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("LaplacianEigenmaps: column '" + col + "' must be numeric");
    }
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    for (const auto& col : feature_columns_) {
        const auto& c = data.get_column(col);
        values.push_back(c.values().data());
        valid.push_back(c.validity().data());
    }
    struct Guard {
        datamunge_stats_LaplacianEigenmapsResult r{};
        ~Guard() { datamunge_stats_LaplacianEigenmapsResult_free(&r); }
    } g;
    base::check(datamunge_stats_laplacian_eigenmaps_fit(values.data(), valid.data(), feature_columns_.size(),
                                                        data.nrows(), &o, &g.r));
    const std::size_t n = g.r.observations, k = g.r.n_components;
    kept_row_indices_.assign(g.r.kept_rows, g.r.kept_rows + n);
    eigenvalues_.assign(g.r.eigenvalues, g.r.eigenvalues + k);
    embedding_ = linalg::DenseMatrix<double>(n, k);
    std::copy(g.r.embedding, g.r.embedding + n * k, embedding_.data().begin());
    observations_ = n;
}

std::vector<double> LaplacianEigenmaps::dimension(const std::size_t index) const {
    if (index >= embedding_.cols()) throw std::out_of_range("LaplacianEigenmaps::dimension index out of range");
    return embedding_.col(index);
}

std::string LaplacianEigenmaps::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void LaplacianEigenmaps::print_summary() const { print_summary(std::cout); }

void LaplacianEigenmaps::print_summary(std::ostream& os) const {
    os << "Laplacian Eigenmaps\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "n_neighbors: " << options_.n_neighbors << ", heat_kernel_t: " << options_.heat_kernel_t << "\n";
    os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
    os << std::fixed << std::setprecision(6);
    os << "Non-trivial eigenvalues used (ascending):\n";
    for (std::size_t c = 0; c < n_components(); ++c) os << "  Dim" << (c + 1) << ": " << eigenvalues_[c] << "\n";
}

graphics::RPlot LaplacianEigenmaps::plot_embedding(const std::size_t dimension_x, const std::size_t dimension_y) const {
    graphics::RPlot plot;
    graphics::detail::Builder b(plot);
    base::check(datamunge_stats_laplacian_eigenmaps_plot(b.c(), cview(embedding_), dimension_x, dimension_y, nullptr, 0));
    return plot;
}

graphics::RPlot LaplacianEigenmaps::plot_embedding(const std::vector<std::string>& group_labels,
                                                   const std::size_t dimension_x, const std::size_t dimension_y) const {
    const graphics::detail::TextArray labels(group_labels);
    const datamunge_text empty{};
    graphics::RPlot plot;
    graphics::detail::Builder b(plot);
    base::check(datamunge_stats_laplacian_eigenmaps_plot(b.c(), cview(embedding_), dimension_x, dimension_y,
                                                         labels.size() ? labels.data() : &empty, labels.size()));
    return plot;
}

} // namespace datamunge::stats
