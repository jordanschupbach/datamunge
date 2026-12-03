/// @file group_lasso.cpp
/// @brief C++ wrapper over the C sparse group lasso path (group_lasso.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/group_lasso.h>
#include <datamunge/stats/group_lasso.hpp>

namespace datamunge::stats {

std::vector<double> GroupLassoFit::predict(const linalg::DenseMatrix<double>& design) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_group_lasso_predict(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), coefficients.data(),
        coefficients.size(), intercept, result.data()));
    return result;
}

std::vector<GroupLassoFit> group_lasso_path(const linalg::DenseMatrix<double>& design,
    const std::vector<double>& response, const std::vector<std::size_t>& groups, const GroupLassoOptions& options) {
    datamunge_stats_GroupLassoOptions o{};
    o.alpha              = options.alpha;
    o.lambdas            = options.lambdas.data();
    o.lambda_count       = options.lambdas.size();
    o.path_length        = options.path_length;
    o.lambda_min_ratio   = options.lambda_min_ratio;
    o.standardize        = options.standardize ? 1 : 0;
    o.weights            = options.weights.data();
    o.weight_count       = options.weights.size();
    o.group_weights      = options.group_weights.data();
    o.group_weight_count = options.group_weights.size();
    o.max_iterations     = options.max_iterations;
    o.tolerance          = options.tolerance;
    datamunge_stats_GroupLassoPath path{};
    base::check(datamunge_stats_group_lasso_path(datamunge_cmat_f64_of(design.data().data(), design.rows(),
                                                                       design.cols()),
                                                 response.data(), response.size(), groups.data(), groups.size(), &o,
                                                 &path));
    /// @brief Releases the C path when this scope ends.
    struct Release {
        datamunge_stats_GroupLassoPath* p; ///< Owned path.
        ~Release() { datamunge_stats_GroupLassoPath_clear(p); }
    } release{&path};
    std::vector<GroupLassoFit> result;
    result.reserve(path.count);
    for (std::size_t i = 0; i < path.count; ++i) {
        const auto& f = path.fits[i];
        result.push_back({f.lambda, f.intercept,
                          std::vector<double>(f.coefficients, f.coefficients + f.coefficient_count),
                          std::vector<std::size_t>(f.active_groups, f.active_groups + f.active_group_count),
                          f.objective, f.kkt_residual, f.iterations, f.converged != 0});
    }
    return result;
}

} // namespace datamunge::stats
