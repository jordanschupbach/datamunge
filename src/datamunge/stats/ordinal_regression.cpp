/// @file ordinal_regression.cpp
/// @brief C++ wrappers over the C proportional-odds regression (datamunge/stats/ordinal_regression.h).
#include <datamunge/stats/ordinal_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/ordinal_regression.h>

namespace datamunge::stats {

linalg::DenseMatrix<double> OrdinalRegressionResult::predict(const linalg::DenseMatrix<double>& design) const {
    linalg::DenseMatrix<double> result(design.rows(), levels.size());
    base::check(datamunge_stats_ordinal_regression_predict(
        cutpoints.data(), cutpoints.size(), levels.size(), coefficients.data(), coefficients.size(),
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), result.data().data()));
    return result;
}

OrdinalRegressionResult ordinal_regression(const linalg::DenseMatrix<double>& design,
    const std::vector<std::int64_t>& labels, const OrdinalRegressionOptions& options) {
    datamunge_stats_OrdinalRegressionOptions o{};
    o.weights = options.weights.data();
    o.weights_size = options.weights.size();
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    o.test_parallel_slopes = options.test_parallel_slopes ? 1 : 0;
    datamunge_stats_OrdinalRegressionResult c{};
    base::check(datamunge_stats_ordinal_regression(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), labels.data(), labels.size(), &o,
        &c));
    const base::Handle<datamunge_stats_OrdinalRegressionResult, datamunge_stats_OrdinalRegressionResult_clear> guard(&c);
    const auto k = c.level_count, t = k - 1, p = c.p, d = t + p;
    OrdinalRegressionResult result{std::vector<std::int64_t>(c.levels, c.levels + k),
                                   std::vector<double>(c.cutpoints, c.cutpoints + t),
                                   std::vector<double>(c.coefficients, c.coefficients + p),
                                   {},
                                   linalg::DenseMatrix<double>(c.n, k, std::vector<double>(c.fitted_probabilities,
                                                                                            c.fitted_probabilities + c.n * k)),
                                   c.log_likelihood,
                                   c.iterations,
                                   static_cast<OrdinalRegressionStatus>(c.status),
                                   std::nullopt};
    if (c.covariance)
        result.covariance = linalg::DenseMatrix<double>(d, d, std::vector<double>(c.covariance, c.covariance + d * d));
    if (c.has_parallel_slopes)
        result.parallel_slopes = ParallelSlopesTest{c.parallel_slopes.statistic, c.parallel_slopes.degrees_of_freedom,
                                                    c.parallel_slopes.p_value};
    return result;
}

} // namespace datamunge::stats
