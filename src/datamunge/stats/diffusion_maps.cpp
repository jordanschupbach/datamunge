/// @file diffusion_maps.cpp
/// @brief C++ wrapper over the C fit and plot (datamunge/stats/diffusion_maps.h); DataFrame
///        schema checks, trace matrices and summaries stay C++.
#include <datamunge/stats/diffusion_maps.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/diffusion_maps.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Conversions between the C fit and the C++ results.
namespace {

/// @brief C view of the options.
datamunge_stats_DiffusionMapsOptions c_options(const DiffusionMapsOptions& o) {
    return {o.n_components, o.heat_kernel_epsilon, o.alpha, o.diffusion_time};
}

/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Owns a C fit.
struct Fit {
    datamunge_stats_DiffusionMapsResult r{}; ///< The C result.
    ~Fit() { datamunge_stats_DiffusionMapsResult_free(&r); }
};

/// @brief Copies a rows x cols row-major C array into a matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

/// @brief Validates the schema and runs the C fit.
/// @param data Borrowed input.
/// @param feature_columns Metric columns.
/// @param options Fit options.
/// @param capture Whether to retain square intermediate matrices.
/// @param cap Complete-case cap; zero disables it.
/// @param fit Receives the C result.
void compute_diffusion(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns,
                       DiffusionMapsOptions options, bool capture, std::size_t cap, Fit& fit) {
    const auto o = c_options(options);
    base::check(datamunge_stats_diffusion_maps_check(feature_columns.size(), &o));
    for (const auto& col : feature_columns) {
        if (!data.has_column(col)) throw std::invalid_argument("DiffusionMaps: column '" + col + "' not found");
        if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("DiffusionMaps: column '" + col + "' must be numeric");
    }
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    for (const auto& col : feature_columns) {
        const auto& c = data.get_column(col);
        values.push_back(c.values().data());
        valid.push_back(c.validity().data());
    }
    base::check(datamunge_stats_diffusion_maps_fit(values.data(), valid.data(), feature_columns.size(), data.nrows(),
                                                   &o, capture ? 1 : 0, cap, &fit.r));
}
} // namespace

DiffusionMapsTrace diffusion_maps_trace(const dstruct::DataFrame& data,const std::vector<std::string>& feature_columns,
    DiffusionMapsOptions options,std::size_t max_observations){
    Fit fit;
    compute_diffusion(data, feature_columns, options, true, max_observations, fit);
    const auto& r = fit.r;
    const std::size_t n = r.observations, k = r.n_components;
    DiffusionMapsTrace result;
    result.kept_row_indices.assign(r.kept_rows, r.kept_rows + n);
    result.squared_distances = matrix(r.squared_distances, n, n);
    result.kernel = matrix(r.kernel, n, n);
    result.kernel_degrees.assign(r.kernel_degrees, r.kernel_degrees + n);
    result.normalized_kernel = matrix(r.normalized_kernel, n, n);
    result.degrees.assign(r.degrees, r.degrees + n);
    result.stationary.assign(r.stationary, r.stationary + n);
    result.transition = matrix(r.transition, n, n);
    result.symmetric = matrix(r.symmetric, n, n);
    result.eigenvalues.assign(r.eigenvalues, r.eigenvalues + n);
    result.right_eigenvectors = matrix(r.right_eigenvectors, n, n);
    result.embedding = matrix(r.embedding, n, k);
    return result;
}

DiffusionMaps::DiffusionMaps(const dstruct::DataFrame& data,const std::vector<std::string>& feature_columns,
    DiffusionMapsOptions options):feature_columns_(feature_columns),options_(options){fit(data);}

void DiffusionMaps::fit(const dstruct::DataFrame& data){
    Fit fit;
    compute_diffusion(data, feature_columns_, options_, false, 0, fit);
    const auto& r = fit.r;
    const std::size_t n = r.observations, k = r.n_components;
    kept_row_indices_.assign(r.kept_rows, r.kept_rows + n);
    eigenvalues_.assign(r.eigenvalues, r.eigenvalues + n);
    embedding_ = matrix(r.embedding, n, k);
    observations_ = n;
}

std::vector<double> DiffusionMaps::dimension(const std::size_t index) const {
    if (index >= embedding_.cols()) throw std::out_of_range("DiffusionMaps::dimension index out of range");
    return embedding_.col(index);
}

std::string DiffusionMaps::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void DiffusionMaps::print_summary() const { print_summary(std::cout); }

void DiffusionMaps::print_summary(std::ostream& os) const {
    os << "Diffusion Maps\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Number of obs: " << observations_ << ", dimensions: " << n_components() << "\n";
    os << std::fixed << std::setprecision(4);
    os << "Heat kernel epsilon: " << options_.heat_kernel_epsilon << ", alpha: " << options_.alpha
       << ", diffusion time: " << options_.diffusion_time << "\n\n";

    os << "Eigenvalues of symmetrized Markov matrix (top is trivial, discarded):\n";
    for (std::size_t c = 0; c < eigenvalues_.size() && c < n_components() + 1; ++c)
        os << "  lambda" << c << ": " << eigenvalues_[c] << (c == 0 ? " (trivial, discarded)\n" : "\n");
}

graphics::RPlot DiffusionMaps::plot_embedding(const std::size_t dimension_x, const std::size_t dimension_y) const {
    graphics::RPlot plot;
    graphics::detail::Builder b(plot);
    base::check(datamunge_stats_diffusion_maps_plot(b.c(), cview(embedding_), dimension_x, dimension_y, nullptr, 0));
    return plot;
}

graphics::RPlot DiffusionMaps::plot_embedding(const std::vector<std::string>& group_labels, const std::size_t dimension_x,
                                          const std::size_t dimension_y) const {
    const graphics::detail::TextArray labels(group_labels);
    graphics::RPlot plot;
    graphics::detail::Builder b(plot);
    base::check(datamunge_stats_diffusion_maps_plot(b.c(), cview(embedding_), dimension_x, dimension_y, labels.data(),
                                                    labels.size()));
    return plot;
}

} // namespace datamunge::stats
