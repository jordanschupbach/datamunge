/// @file hsic.cpp
/// @brief dHSIC (wrappers over the C API in hsic.h).
#include <datamunge/stats/hsic.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/hsic.h>

namespace datamunge::stats {

namespace {

Hsic run(const std::vector<datamunge_cmat_f64>& views, const HsicOptions& options) {
    const datamunge_stats_HsicOptions o{static_cast<datamunge_stats_HsicKernel>(options.kernel), options.bandwidth,
                                        options.bandwidth_scale, options.permutations, options.seed};
    Hsic r;
    r.bandwidths.resize(views.size());
    datamunge_stats_Hsic c{};
    base::check(datamunge_stats_hsic(views.data(), views.size(), &o, r.bandwidths.data(), &c));
    r.n = c.n;
    r.statistic = c.statistic;
    r.scaled_statistic = c.scaled_statistic;
    r.gamma_shape = c.gamma_shape;
    r.gamma_scale = c.gamma_scale;
    r.gamma_p_value = c.gamma_p_value;
    r.permutation_p_value = c.permutation_p_value;
    r.permutations = c.permutations;
    return r;
}

} // namespace

Hsic hsic(const std::vector<linalg::DenseMatrix<double>>& variables, const HsicOptions& options) {
    std::vector<datamunge_cmat_f64> views;
    views.reserve(variables.size());
    for (const auto& v : variables)
        views.push_back(datamunge_cmat_f64_of(v.data().data(), v.rows(), v.cols()));
    return run(views, options);
}

Hsic hsic(const std::vector<double>& x, const std::vector<double>& y, const HsicOptions& options) {
    return run({datamunge_cmat_f64_of(x.data(), x.size(), 1), datamunge_cmat_f64_of(y.data(), y.size(), 1)}, options);
}

} // namespace datamunge::stats
