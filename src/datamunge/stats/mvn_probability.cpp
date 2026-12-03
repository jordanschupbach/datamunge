/// @file mvn_probability.cpp
/// @brief Multivariate normal and t rectangle probabilities (wrappers over mvn_probability.h).

#include <datamunge/stats/mvn_probability.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/mvn_probability.h>

namespace datamunge::stats {
namespace {

datamunge_stats_MvnProbabilityOptions to_c(const MvnProbabilityOptions& o) {
    return {o.abs_tol, o.max_points, o.shifts, o.seed};
}

MvnProbability from_c(const datamunge_stats_MvnProbability& c) {
    MvnProbability r;
    r.value = c.value;
    r.error = c.error;
    r.points = c.points;
    r.converged = c.converged != 0;
    return r;
}

datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

MvnProbability mvn_rectangle_probability(const std::vector<double>& lower, const std::vector<double>& upper,
                                         const std::vector<double>& mean, const linalg::DenseMatrix<double>& covariance,
                                         const MvnProbabilityOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_MvnProbability c{};
    base::check(datamunge_stats_mvn_rectangle_probability(lower.data(), lower.size(), upper.data(), upper.size(),
                                                          mean.data(), mean.size(), view(covariance), &o, &c));
    return from_c(c);
}

MvnProbability mvt_rectangle_probability(const std::vector<double>& lower, const std::vector<double>& upper,
                                         const std::vector<double>& location, const linalg::DenseMatrix<double>& scale,
                                         double df, const MvnProbabilityOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_MvnProbability c{};
    base::check(datamunge_stats_mvt_rectangle_probability(lower.data(), lower.size(), upper.data(), upper.size(),
                                                          location.data(), location.size(), view(scale), df, &o, &c));
    return from_c(c);
}

MvnProbability mvn_cdf(const std::vector<double>& upper, const std::vector<double>& mean,
                       const linalg::DenseMatrix<double>& covariance, const MvnProbabilityOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_MvnProbability c{};
    base::check(datamunge_stats_mvn_cdf(upper.data(), upper.size(), mean.data(), mean.size(), view(covariance), &o, &c));
    return from_c(c);
}

} // namespace datamunge::stats
