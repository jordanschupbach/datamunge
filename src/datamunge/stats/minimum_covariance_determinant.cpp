/// @file minimum_covariance_determinant.cpp
/// @brief Minimum covariance determinant estimates (wrapper over minimum_covariance_determinant.h).

#include <datamunge/stats/minimum_covariance_determinant.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/minimum_covariance_determinant.h>

#include <algorithm>

namespace datamunge::stats {

MCDResult minimum_covariance_determinant(const linalg::DenseMatrix<double>& observations, const MCDOptions& options) {
    const datamunge_stats_MCDOptions o{options.support_size, options.exact_subset_limit, options.random_starts,
                                       options.max_c_steps,  options.reweight_probability, options.seed};
    datamunge_stats_MCDResult c{};
    base::check(datamunge_stats_minimum_covariance_determinant(
        datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()), &o, &c));
    struct Release {
        datamunge_stats_MCDResult* r;
        ~Release() { datamunge_stats_MCDResult_clear(r); }
    } release{&c};
    const std::size_t p = c.p, n = c.n;
    const auto matrix = [p](const double* data) {
        linalg::DenseMatrix<double> m(p, p);
        std::copy(data, data + p * p, m.data().begin());
        return m;
    };
    MCDResult result{};
    result.raw_location.assign(c.raw_location, c.raw_location + p);
    result.raw_covariance = matrix(c.raw_covariance);
    result.support.assign(c.support, c.support + c.support_count);
    result.raw_squared_distances.assign(c.raw_squared_distances, c.raw_squared_distances + n);
    result.location.assign(c.location, c.location + p);
    result.covariance = matrix(c.covariance);
    result.reweighted_rows.assign(c.reweighted_rows, c.reweighted_rows + c.reweighted_count);
    result.squared_distances.assign(c.squared_distances, c.squared_distances + n);
    result.raw_consistency_factor = c.raw_consistency_factor;
    result.reweight_consistency_factor = c.reweight_consistency_factor;
    result.reweight_cutoff = c.reweight_cutoff;
    result.exact_search = c.exact_search != 0;
    result.converged = c.converged != 0;
    return result;
}

} // namespace datamunge::stats
