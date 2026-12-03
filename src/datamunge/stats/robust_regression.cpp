/// @file robust_regression.cpp
/// @brief Robust regression by IRLS (wrapper over the C API in robust_regression.h).

#include <datamunge/stats/robust_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/robust_regression.h>

namespace datamunge::stats {

RobustRegressionResult robust_regression(const linalg::DenseMatrix<double>& design,
                                         const std::vector<double>& response,
                                         const RobustRegressionOptions& options) {
    datamunge_stats_RobustRegressionOptions copt{};
    copt.loss = static_cast<datamunge_stats_RobustRegressionLoss>(options.loss);
    copt.has_tuning_constant = options.tuning_constant.has_value();
    copt.tuning_constant = options.tuning_constant.value_or(0);
    copt.has_fixed_scale = options.fixed_scale.has_value();
    copt.fixed_scale = options.fixed_scale.value_or(0);
    copt.initial_coefficients = options.initial_coefficients.data();
    copt.initial_coefficients_size = options.initial_coefficients.size();
    copt.max_iterations = options.max_iterations;
    copt.tolerance = options.tolerance;
    datamunge_stats_RobustRegressionResult c{};
    base::check(datamunge_stats_robust_regression(
        datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols()),
        datamunge_cvec_f64_of(response.data(), response.size()), &copt, &c));
    RobustRegressionResult result{};
    result.coefficients.assign(c.coefficients, c.coefficients + c.p);
    result.residuals.assign(c.residuals, c.residuals + c.n);
    result.weights.assign(c.weights, c.weights + c.n);
    result.scale = c.scale;
    result.relative_change = c.relative_change;
    result.iterations = c.iterations;
    result.status = static_cast<RobustRegressionStatus>(c.status);
    datamunge_stats_RobustRegressionResult_clear(&c);
    return result;
}

} // namespace datamunge::stats
