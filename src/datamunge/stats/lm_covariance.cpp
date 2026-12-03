/// @file lm_covariance.cpp
/// @brief Heteroscedastic, serial-correlation and cluster covariance for fitted linear models
///        (C++ wrappers over datamunge/stats/lm_covariance.h).

#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/lm_covariance.h>

#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::stats {

/// @brief Views of a model for the C covariance routines.
namespace {

/// @brief C design view of the weighted fit design (n x rank, dense or CSR).
/// @param dense Dense design (used when @p sparse is empty).
/// @param sparse Sparse design or empty.
/// @param n Fitted rows.
/// @param p Coefficients.
/// @return The borrowed view.
datamunge_stats_LmDesign covariance_design(const linalg::DenseMatrix<double>& dense,
                                           const std::optional<linalg::SparseCSR<double>>& sparse, std::size_t n,
                                           std::size_t p) {
    datamunge_stats_LmDesign d{};
    d.rows = n;
    d.cols = p;
    if (sparse) {
        d.row_ptr = sparse->row_ptr.data();
        d.col_idx = sparse->col_idx.data();
        d.values  = sparse->values.data();
    } else {
        d.dense = dense.data().data();
    }
    return d;
}

/// @brief Copies a C row-major p x p matrix.
/// @param data Row-major values.
/// @param p Order.
/// @return The matrix.
linalg::DenseMatrix<double> square_of(const std::vector<double>& data, std::size_t p) {
    linalg::DenseMatrix<double> m(p, p);
    for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) m(i, j) = data[i * p + j];
    return m;
}

} // namespace

std::vector<std::vector<long double>> LM::sandwich_scores(HcCovariance estimator) const {
    const auto d = covariance_design(design_matrix_, sparse_design_matrix_, observations(), rank());
    std::vector<long double> flat(observations() * rank());
    base::check(datamunge_stats_lm_sandwich_scores(&d, xtx_inverse_.data().data(), residuals_.data(),
                                                   weights_.empty() ? nullptr : weights_.data(),
                                                   static_cast<datamunge_stats_HcCovariance>(estimator), flat.data()));
    std::vector<std::vector<long double>> scores(observations(), std::vector<long double>(rank()));
    for (std::size_t i = 0; i < observations(); ++i)
        for (std::size_t j = 0; j < rank(); ++j) scores[i][j] = flat[i * rank() + j];
    return scores;
}

linalg::DenseMatrix<double> LM::heteroscedastic_covariance(HcCovariance estimator) const {
    const auto d = covariance_design(design_matrix_, sparse_design_matrix_, observations(), rank());
    std::vector<double> out(rank() * rank());
    base::check(datamunge_stats_lm_heteroscedastic_covariance(
        &d, xtx_inverse_.data().data(), residuals_.data(), weights_.empty() ? nullptr : weights_.data(),
        degrees_of_freedom_, static_cast<datamunge_stats_HcCovariance>(estimator), out.data()));
    return square_of(out, rank());
}

linalg::DenseMatrix<double> LM::newey_west_covariance(std::size_t max_lag, bool adjust_degrees_of_freedom) const {
    const auto d = covariance_design(design_matrix_, sparse_design_matrix_, observations(), rank());
    std::vector<double> out(rank() * rank());
    base::check(datamunge_stats_lm_newey_west_covariance(
        &d, xtx_inverse_.data().data(), residuals_.data(), weights_.empty() ? nullptr : weights_.data(),
        degrees_of_freedom_, max_lag, adjust_degrees_of_freedom ? 1 : 0, out.data()));
    return square_of(out, rank());
}

ClusterCovarianceResult LM::cluster_robust_covariance(
    const std::vector<std::vector<std::int64_t>>& labels, bool finite_sample_adjustment) const {
    for (const auto& dimension : labels)
        if (dimension.size() != observations())
            throw std::invalid_argument("LM cluster covariance: labels must match the fitted rows");
    std::vector<const std::int64_t*> label_rows;
    label_rows.reserve(labels.size());
    for (const auto& dimension : labels) label_rows.push_back(dimension.data());
    const auto d = covariance_design(design_matrix_, sparse_design_matrix_, observations(), rank());

    /// @brief Owns the C result.
    struct Owner {
        datamunge_stats_ClusterCovarianceResult r{}; ///< The result.
        ~Owner() { datamunge_stats_ClusterCovarianceResult_free(&r); }
    } owner;
    base::check(datamunge_stats_lm_cluster_robust_covariance(
        &d, xtx_inverse_.data().data(), residuals_.data(), weights_.empty() ? nullptr : weights_.data(),
        degrees_of_freedom_, label_rows.data(), labels.size(), finite_sample_adjustment ? 1 : 0, &owner.r));
    const auto& r = owner.r;
    ClusterCovarianceResult result;
    result.covariance = linalg::DenseMatrix<double>(r.rank, r.rank);
    for (std::size_t i = 0; i < r.rank; ++i)
        for (std::size_t j = 0; j < r.rank; ++j) result.covariance(i, j) = r.covariance[i * r.rank + j];
    result.components.reserve(r.ncomponents);
    for (std::size_t c = 0; c < r.ncomponents; ++c) {
        const auto& comp      = r.components[c];
        auto&       component = result.components.emplace_back();
        component.dimensions.assign(comp.dimensions, comp.dimensions + comp.ndimensions);
        component.multiplier = comp.multiplier;
        component.groups.reserve(comp.ngroups);
        for (std::size_t g = 0; g < comp.ngroups; ++g)
            component.groups.push_back({std::vector<std::int64_t>(comp.groups[g].labels,
                                                                  comp.groups[g].labels + comp.ndimensions),
                                        comp.groups[g].observations});
    }
    return result;
}

} // namespace datamunge::stats
