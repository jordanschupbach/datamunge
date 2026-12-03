/// @file tweedie_regression.cpp
/// @brief C++ wrappers over the C Tweedie regression (datamunge/stats/tweedie_regression.h).
#include <datamunge/stats/tweedie_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tweedie_regression.h>

namespace datamunge::stats {

std::vector<double> TweedieRegressionResult::predict(const linalg::DenseMatrix<double>& design,
    const std::vector<double>& offset) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_tweedie_regression_predict(
        coefficients.data(), coefficients.size(),
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), offset.data(), offset.size(),
        result.data()));
    return result;
}

TweedieRegressionResult tweedie_regression(const linalg::DenseMatrix<double>& design,
    const std::vector<double>& response, const TweedieRegressionOptions& options) {
    datamunge_stats_TweedieRegressionOptions o{};
    o.minimum_power = options.minimum_power;
    o.maximum_power = options.maximum_power;
    o.offset = options.offset.data();
    o.offset_size = options.offset.size();
    o.weights = options.weights.data();
    o.weights_size = options.weights.size();
    datamunge_stats_TweedieRegressionResult c{};
    base::check(datamunge_stats_tweedie_regression(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), response.data(), response.size(),
        &o, &c));
    const base::Handle<datamunge_stats_TweedieRegressionResult, datamunge_stats_TweedieRegressionResult_clear> guard(&c);
    TweedieRegressionResult result{std::vector<double>(c.coefficients, c.coefficients + c.p),
                                   c.dispersion,
                                   c.power,
                                   std::vector<double>(c.fitted_mean, c.fitted_mean + c.n),
                                   c.log_likelihood,
                                   {},
                                   {},
                                   static_cast<TweedieRegressionStatus>(c.status)};
    const auto d = c.covariance_size;
    if (c.covariance)
        result.covariance = linalg::DenseMatrix<double>(d, d, std::vector<double>(c.covariance, c.covariance + d * d));
    result.profile.reserve(c.profile_size);
    for (std::size_t i = 0; i < c.profile_size; ++i)
        result.profile.push_back({c.profile[i].power, c.profile[i].dispersion, c.profile[i].log_likelihood});
    return result;
}

} // namespace datamunge::stats
