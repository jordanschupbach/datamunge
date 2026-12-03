/// @file canonical_correlation.cpp
/// @brief Canonical correlation analysis (wrapper over the C API in canonical_correlation.h).

#include <datamunge/stats/canonical_correlation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/canonical_correlation.h>

namespace datamunge::stats {
namespace {

/// @brief Copies a library-allocated row-major block into a dense matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    return linalg::DenseMatrix<double>(rows, cols, std::vector<double>(data, data + rows * cols));
}

} // namespace

CanonicalCorrelationFit canonical_correlation(const linalg::DenseMatrix<double>& x,
    const linalg::DenseMatrix<double>& y, double relative_tolerance) {
    datamunge_stats_CanonicalCorrelationFit c{};
    base::check(datamunge_stats_canonical_correlation(datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                                                     datamunge_cmat_f64_of(y.data().data(), y.rows(), y.cols()),
                                                     relative_tolerance, &c));
    struct Release {
        datamunge_stats_CanonicalCorrelationFit* p;
        ~Release() { datamunge_stats_CanonicalCorrelationFit_clear(p); }
    } release{&c};
    const auto k = c.pairs, n = c.rows, p = c.x_cols, q = c.y_cols;
    CanonicalCorrelationFit result{};
    result.correlations.assign(c.correlations, c.correlations + k);
    result.x_means.assign(c.x_means, c.x_means + p);
    result.y_means.assign(c.y_means, c.y_means + q);
    result.x_weights = matrix(c.x_weights, p, k);
    result.y_weights = matrix(c.y_weights, q, k);
    result.x_scores = matrix(c.x_scores, n, k);
    result.y_scores = matrix(c.y_scores, n, k);
    result.x_loadings = matrix(c.x_loadings, p, k);
    result.y_loadings = matrix(c.y_loadings, q, k);
    result.x_rank = c.x_rank;
    result.y_rank = c.y_rank;
    result.sequential_tests.reserve(c.test_count);
    for (std::size_t i = 0; i < c.test_count; ++i) {
        const auto& t = c.sequential_tests[i];
        result.sequential_tests.push_back({t.first_component, t.wilks_lambda, t.chi_squared, t.df, t.p_value});
    }
    return result;
}

} // namespace datamunge::stats
