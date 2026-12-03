/// @file conditional_logistic.cpp
/// @brief C++ wrapper over the C conditional logistic regression (datamunge/stats/conditional_logistic.h).
#include <datamunge/stats/conditional_logistic.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/conditional_logistic.h>

namespace datamunge::stats {

ConditionalLogisticResult conditional_logistic(
    const linalg::DenseMatrix<double>& predictors, const std::vector<double>& cases,
    const std::vector<std::int64_t>& strata, const ConditionalLogisticOptions& options) {
    datamunge_stats_ConditionalLogisticOptions o{};
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    datamunge_stats_ConditionalLogisticResult c{};
    base::check(datamunge_stats_conditional_logistic(
        datamunge_cmat_f64_of(predictors.data().data(), predictors.rows(), predictors.cols()), cases.data(),
        cases.size(), strata.data(), strata.size(), &o, &c));
    const base::Handle<datamunge_stats_ConditionalLogisticResult, datamunge_stats_ConditionalLogisticResult_clear>
        guard(&c);
    ConditionalLogisticResult result{std::vector<double>(c.coefficients, c.coefficients + c.p),
                                     {},
                                     std::vector<double>(c.fitted_probabilities, c.fitted_probabilities + c.n),
                                     c.log_likelihood,
                                     c.null_log_likelihood,
                                     c.informative_strata,
                                     c.iterations,
                                     static_cast<ConditionalLogisticStatus>(c.status)};
    if (c.covariance)
        result.covariance = linalg::DenseMatrix<double>(c.p, c.p, std::vector<double>(c.covariance, c.covariance + c.p * c.p));
    return result;
}

} // namespace datamunge::stats
