/// @file beta_regression.cpp
/// @brief C++ wrappers over the C beta regression (stats/beta_regression.h).

#include <datamunge/stats/beta_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/beta_regression.h>

namespace datamunge::stats {

namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

BetaRegressionPrediction BetaRegressionResult::predict(const linalg::DenseMatrix<double>& mean_design,
    const linalg::DenseMatrix<double>& precision_design) const {
    const auto n = mean_design.rows();
    BetaRegressionPrediction predictions{std::vector<double>(n), std::vector<double>(n)};
    base::check(datamunge_stats_beta_regression_predict(cview(mean_design), cview(precision_design),
                                                        mean_coefficients.data(), mean_coefficients.size(),
                                                        precision_coefficients.data(), precision_coefficients.size(),
                                                        predictions.mean.data(), predictions.precision.data()));
    return predictions;
}

BetaRegressionResult beta_regression(const linalg::DenseMatrix<double>& mean_design,
    const linalg::DenseMatrix<double>& precision_design, const std::vector<double>& response,
    const BetaRegressionOptions& options) {
    datamunge_stats_BetaRegressionResult r{};
    base::check(datamunge_stats_beta_regression(cview(mean_design), cview(precision_design), response.data(),
                                                response.size(), options.weights.data(), options.weights.size(),
                                                options.max_iterations, options.tolerance, &r));
    struct Release {
        datamunge_stats_BetaRegressionResult* r;
        ~Release() { datamunge_stats_BetaRegressionResult_clear(r); }
    } release{&r};
    BetaRegressionResult result{std::vector<double>(r.mean_coefficients, r.mean_coefficients + r.mean_size),
                                std::vector<double>(r.precision_coefficients,
                                                    r.precision_coefficients + r.precision_size),
                                {},
                                {std::vector<double>(r.fitted_mean, r.fitted_mean + r.n),
                                 std::vector<double>(r.fitted_precision, r.fitted_precision + r.n)},
                                r.log_likelihood,
                                r.iterations,
                                static_cast<BetaRegressionStatus>(r.status)};
    if (r.covariance) {
        const std::size_t d = r.covariance_size;
        result.covariance = linalg::DenseMatrix<double>(d, d);
        for (std::size_t i = 0; i < d; ++i)
            for (std::size_t j = 0; j < d; ++j) result.covariance(i, j) = r.covariance[i * d + j];
    }
    return result;
}

} // namespace datamunge::stats
