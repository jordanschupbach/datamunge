/// @file distance_correlation.cpp
/// @brief Distance correlation (wrappers over the C API in distance_correlation.h).
#include <datamunge/stats/distance_correlation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/distance_correlation.h>

namespace datamunge::stats {

namespace {

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

DistanceCorrelation run(datamunge_cmat_f64 x, datamunge_cmat_f64 y, const DistanceCorrelationOptions& options) {
    const datamunge_stats_DistanceCorrelationOptions o{options.index, options.permutations, options.seed};
    datamunge_stats_DistanceCorrelation c{};
    base::check(datamunge_stats_distance_correlation(x, y, &o, &c));
    DistanceCorrelation r;
    r.n = c.n;
    r.dcov = c.dcov;
    r.dvar_x = c.dvar_x;
    r.dvar_y = c.dvar_y;
    r.dcor = c.dcor;
    r.dcov_squared_unbiased = c.dcov_squared_unbiased;
    r.dcor_bias_corrected = c.dcor_bias_corrected;
    r.t_statistic = c.t_statistic;
    r.t_df = c.t_df;
    r.t_p_value = c.t_p_value;
    r.permutation_statistic = c.permutation_statistic;
    r.permutation_p_value = c.permutation_p_value;
    r.permutations = c.permutations;
    return r;
}

} // namespace

DistanceCorrelation distance_correlation(const linalg::DenseMatrix<double>& x, const linalg::DenseMatrix<double>& y,
                                         const DistanceCorrelationOptions& options) {
    return run(cview(x), cview(y), options);
}

DistanceCorrelation distance_correlation(const std::vector<double>& x, const std::vector<double>& y,
                                         const DistanceCorrelationOptions& options) {
    return run(datamunge_cmat_f64_of(x.data(), x.size(), 1), datamunge_cmat_f64_of(y.data(), y.size(), 1), options);
}

double partial_distance_correlation(const linalg::DenseMatrix<double>& x, const linalg::DenseMatrix<double>& y,
                                    const linalg::DenseMatrix<double>& z, double index) {
    double out = 0;
    base::check(datamunge_stats_partial_distance_correlation(cview(x), cview(y), cview(z), index, &out));
    return out;
}

} // namespace datamunge::stats
