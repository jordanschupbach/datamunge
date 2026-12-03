/// @file firth_logistic.cpp
/// @brief Firth-penalized logistic regression (wrapper over firth_logistic.h).

#include <datamunge/stats/firth_logistic.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/firth_logistic.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ types.
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief C++ endpoint from the C endpoint.
ProfileLikelihoodEndpoint endpoint(const datamunge_stats_ProfileLikelihoodEndpoint& e) {
    return {e.value, static_cast<ProfileEndpointStatus>(e.status)};
}

} // namespace

std::vector<double> FirthLogisticResult::predict(const linalg::DenseMatrix<double>& design) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_firth_logistic_predict(coefficients.data(), coefficients.size(), cview(design),
                                                       result.data()));
    return result;
}

FirthLogisticResult firth_logistic(const linalg::DenseMatrix<double>& design, const std::vector<double>& successes,
                                   const FirthLogisticOptions& options) {
    const datamunge_stats_FirthLogisticOptions o{options.trials.data(),  options.trials.size(),
                                                 options.weights.data(), options.weights.size(),
                                                 options.max_iterations, options.tolerance,
                                                 options.profile_intervals ? 1 : 0, options.confidence_level};
    datamunge_stats_FirthLogisticResult c{};
    base::check(datamunge_stats_firth_logistic(cview(design), successes.data(), successes.size(), &o, &c));
    struct Release {
        datamunge_stats_FirthLogisticResult* r;
        ~Release() { datamunge_stats_FirthLogisticResult_clear(r); }
    } release{&c};
    FirthLogisticResult result{{}, linalg::DenseMatrix<double>(c.p, c.p), {}, c.penalized_log_likelihood, {}};
    result.coefficients.assign(c.coefficients, c.coefficients + c.p);
    std::copy(c.covariance, c.covariance + c.p * c.p, result.covariance.data().begin());
    result.fitted.assign(c.fitted, c.fitted + c.n);
    result.intervals.reserve(c.interval_count);
    for (std::size_t j = 0; j < c.interval_count; ++j)
        result.intervals.push_back({endpoint(c.intervals[j].lower), endpoint(c.intervals[j].upper),
                                    c.intervals[j].likelihood_ratio_cutoff});
    return result;
}

} // namespace datamunge::stats
