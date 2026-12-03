/// @file negative_binomial_regression.cpp
/// @brief C++ wrappers over the C NB2 regression (datamunge/stats/negative_binomial_regression.h).
#include <datamunge/stats/negative_binomial_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/negative_binomial_regression.h>

namespace datamunge::stats {

std::vector<double> NegativeBinomialRegressionResult::predict(const linalg::DenseMatrix<double>& design,
                                                               const std::vector<double>& offset) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_negative_binomial_regression_predict(
        coefficients.data(), coefficients.size(),
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), offset.data(), offset.size(),
        result.data()));
    return result;
}

NegativeBinomialRegressionResult negative_binomial_regression(const linalg::DenseMatrix<double>& design,
    const std::vector<std::size_t>& counts, const NegativeBinomialRegressionOptions& options) {
    datamunge_stats_NegativeBinomialRegressionOptions o{};
    o.offset = options.offset.data();
    o.offset_size = options.offset.size();
    o.weights = options.weights.data();
    o.weights_size = options.weights.size();
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    datamunge_stats_NegativeBinomialRegressionResult c{};
    base::check(datamunge_stats_negative_binomial_regression(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), counts.data(), counts.size(), &o,
        &c));
    const base::Handle<datamunge_stats_NegativeBinomialRegressionResult,
                       datamunge_stats_NegativeBinomialRegressionResult_clear>
        guard(&c);
    const auto d = c.covariance_size;
    NegativeBinomialRegressionResult result{std::vector<double>(c.coefficients, c.coefficients + c.p),
                                            c.dispersion,
                                            {},
                                            std::vector<double>(c.fitted, c.fitted + c.n),
                                            c.log_likelihood,
                                            static_cast<NegativeBinomialRegressionStatus>(c.status)};
    if (c.covariance)
        result.covariance = linalg::DenseMatrix<double>(d, d, std::vector<double>(c.covariance, c.covariance + d * d));
    return result;
}

} // namespace datamunge::stats
