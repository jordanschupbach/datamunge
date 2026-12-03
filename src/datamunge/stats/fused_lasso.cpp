/// @file fused_lasso.cpp
/// @brief C++ wrapper over the C fused lasso (fused_lasso.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/fused_lasso.h>
#include <datamunge/stats/fused_lasso.hpp>

namespace datamunge::stats {

std::vector<double> FusedLassoFit::predict(const linalg::DenseMatrix<double>& design) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_fused_lasso_predict(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()), coefficients.data(),
        coefficients.size(), intercept, result.data()));
    return result;
}

FusedLassoFit fused_lasso(const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
    const FusedLassoOptions& options) {
    datamunge_stats_FusedLassoOptions o{};
    o.lambda_l1         = options.lambda_l1;
    o.lambda_difference = options.lambda_difference;
    o.weights           = options.weights.data();
    o.weight_count      = options.weights.size();
    o.max_iterations    = options.max_iterations;
    o.tolerance         = options.tolerance;
    const auto d = design.cols();
    std::vector<double> coefficients(d);
    std::vector<datamunge_stats_FusedLassoSegment> segments(d);
    datamunge_stats_FusedLassoFit f{};
    base::check(datamunge_stats_fused_lasso(datamunge_cmat_f64_of(design.data().data(), design.rows(), d),
                                            response.data(), response.size(), &o, &f, coefficients.data(),
                                            segments.data()));
    FusedLassoFit result{f.intercept, std::move(coefficients), {}, f.objective, f.kkt_residual, f.iterations,
                         f.converged != 0};
    result.segments.reserve(f.segment_count);
    for (std::size_t i = 0; i < f.segment_count; ++i)
        result.segments.push_back({segments[i].begin, segments[i].end, segments[i].level});
    return result;
}

} // namespace datamunge::stats
