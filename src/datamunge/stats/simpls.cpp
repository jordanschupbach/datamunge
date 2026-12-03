/// @file simpls.cpp
/// @brief SIMPLS partial least squares (wrapper over the C API in simpls.h).

#include <datamunge/stats/simpls.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/simpls.h>

#include <cstdint>
#include <utility>

namespace datamunge::stats {
namespace {

/// @brief Public matrix type.
using PublicMatrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const PublicMatrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Borrowed mutable-typed C view (never written through).
datamunge_mat_f64 borrow(const PublicMatrix& m) {
    return datamunge_mat_f64_of(const_cast<double*>(m.data().data()), m.rows(), m.cols());
}

/// @brief Borrowed C fit over a C++ fit (the C side only reads it).
datamunge_stats_SIMPLSFit borrow(const SIMPLSFit& f) {
    return {const_cast<double*>(f.predictor_means.data()), f.predictor_means.size(),
            const_cast<double*>(f.response_means.data()), f.response_means.size(),
            borrow(f.score_weights), borrow(f.scores), borrow(f.x_loadings), borrow(f.y_loadings)};
}

/// @brief Copies a C matrix.
PublicMatrix copy(const datamunge_mat_f64& m) {
    PublicMatrix result(m.rows, m.cols);
    for (std::size_t i = 0; i < m.rows; ++i)
        for (std::size_t j = 0; j < m.cols; ++j)
            result(i, j) = m.data[i * m.row_stride + j * m.col_stride];
    return result;
}

/// @brief Converts a library-allocated C fit (left for the caller to clear).
SIMPLSFit convert(const datamunge_stats_SIMPLSFit& c) {
    return {std::vector<double>(c.predictor_means, c.predictor_means + c.predictor_count),
            std::vector<double>(c.response_means, c.response_means + c.response_count),
            copy(c.score_weights), copy(c.scores), copy(c.x_loadings), copy(c.y_loadings)};
}

/// @brief C options.
datamunge_stats_SIMPLSOptions copts(const SIMPLSOptions& o) {
    return {o.scale_predictors ? 1 : 0, o.scale_responses ? 1 : 0, o.tolerance};
}

/// @brief Whether a rows x cols working matrix exceeds the C side's storage limit.
bool exceeds_storage(std::size_t rows, std::size_t cols) {
    return cols && rows > (static_cast<std::size_t>(PTRDIFF_MAX) / sizeof(long double)) / cols;
}

/// @brief Optional count as a C pointer.
const std::size_t* cptr(const std::optional<std::size_t>& count) { return count ? &*count : nullptr; }

} // namespace

linalg::DenseMatrix<double> SIMPLSFit::coefficients(std::optional<std::size_t> count) const {
    const auto c = borrow(*this);
    const auto p = predictor_means.size(), q = response_means.size();
    if (exceeds_storage(p, q)) // report the validation or storage error before allocating
        base::check(datamunge_stats_SIMPLSFit_coefficients(&c, cptr(count), datamunge_mat_f64_of(nullptr, 0, 0)));
    PublicMatrix result(p, q);
    base::check(datamunge_stats_SIMPLSFit_coefficients(&c, cptr(count), datamunge_mat_f64_of(result.data().data(), p, q)));
    return result;
}

linalg::DenseMatrix<double> SIMPLSFit::predict(const linalg::DenseMatrix<double>& predictors,
    std::optional<std::size_t> count) const {
    const auto c = borrow(*this);
    if (exceeds_storage(predictors.rows(), response_means.size()))
        base::check(datamunge_stats_SIMPLSFit_predict(&c, cview(predictors), cptr(count),
                                                      datamunge_mat_f64_of(nullptr, 0, 0)));
    PublicMatrix result(predictors.rows(), response_means.size());
    base::check(datamunge_stats_SIMPLSFit_predict(&c, cview(predictors), cptr(count),
                                                  datamunge_mat_f64_of(result.data().data(), result.rows(), result.cols())));
    return result;
}

SIMPLSFit fit_simpls(const linalg::DenseMatrix<double>& predictors, const linalg::DenseMatrix<double>& response,
    std::size_t max_components, const SIMPLSOptions& options) {
    const auto o = copts(options);
    datamunge_stats_SIMPLSFit c{};
    base::check(datamunge_stats_fit_simpls(cview(predictors), cview(response), max_components, &o, &c));
    auto fit = convert(c);
    datamunge_stats_SIMPLSFit_clear(&c);
    return fit;
}

SIMPLSCrossValidation cross_validate_simpls(const linalg::DenseMatrix<double>& predictors,
    const linalg::DenseMatrix<double>& response, const std::vector<std::int64_t>& fold,
    std::size_t max_components, const SIMPLSOptions& options) {
    const auto o = copts(options);
    datamunge_stats_SIMPLSCrossValidation c{};
    base::check(datamunge_stats_cross_validate_simpls(cview(predictors), cview(response), fold.data(), fold.size(),
                                                      max_components, &o, &c));
    SIMPLSCrossValidation result{c.selected_components,
                                 std::vector<double>(c.mean_squared_error, c.mean_squared_error + c.mse_size),
                                 convert(c.fit)};
    datamunge_stats_SIMPLSCrossValidation_clear(&c);
    return result;
}

} // namespace datamunge::stats
