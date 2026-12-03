/// @file nonlinear_least_squares.cpp
/// @brief Nonlinear least squares (wrapper over the C API in nonlinear_least_squares.h).

#include <datamunge/stats/nonlinear_least_squares.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/nonlinear_least_squares.h>

#include <algorithm>
#include <stdexcept>

namespace datamunge::stats {
namespace {

/// @brief The user's mean function.
using MeanFunction = std::function<std::vector<double>(const std::vector<double>&)>;

/// @brief Calls the mean function and checks the prediction count.
datamunge_status mean_trampoline(void* user, const double* parameters, std::size_t p, double* mean, std::size_t n) {
    return base::guard([&] {
        const auto result = (*static_cast<const MeanFunction*>(user))(std::vector<double>(parameters, parameters + p));
        if (result.size() != n)
            throw std::invalid_argument("nonlinear_least_squares: mean size differs from response size");
        std::copy(result.begin(), result.end(), mean);
    });
}

/// @brief Calls the Jacobian function and checks its shape.
datamunge_status jacobian_trampoline(void* user, const double* parameters, std::size_t p,
                                     datamunge_mat_f64 jacobian) {
    return base::guard([&] {
        const auto& f = *static_cast<const NonlinearLeastSquaresOptions*>(user);
        const auto supplied = f.jacobian(std::vector<double>(parameters, parameters + p));
        if (supplied.rows() != jacobian.rows || supplied.cols() != p)
            throw std::invalid_argument("nonlinear_least_squares: Jacobian shape differs from model shape");
        for (std::size_t i = 0; i < jacobian.rows; ++i)
            for (std::size_t j = 0; j < p; ++j)
                jacobian.data[static_cast<std::ptrdiff_t>(i) * jacobian.row_stride +
                              static_cast<std::ptrdiff_t>(j) * jacobian.col_stride] = supplied(i, j);
    });
}

/// @brief Converts one C endpoint.
ProfileLikelihoodEndpoint from_c(const datamunge_stats_ProfileLikelihoodEndpoint& e) {
    return {e.value, static_cast<ProfileEndpointStatus>(e.status)};
}

} // namespace

NonlinearLeastSquaresResult nonlinear_least_squares(const std::vector<double>& response,
    const std::vector<double>& initial,
    const std::function<std::vector<double>(const std::vector<double>&)>& mean,
    const NonlinearLeastSquaresOptions& options) {
    const std::size_t n = response.size(), p = initial.size();
    std::vector<datamunge_stats_NonlinearProfileRequest> profiles;
    profiles.reserve(options.profiles.size());
    for (const auto& r : options.profiles) {
        const auto& o = r.options;
        profiles.push_back({r.parameter, {o.confidence_level, o.lower_bound, o.upper_bound, o.initial_step,
                                          o.tolerance, o.max_expansions, o.max_bisections}});
    }
    datamunge_stats_NonlinearLeastSquaresOptions c = datamunge_stats_NonlinearLeastSquaresOptions_default();
    c.weights = options.weights.data();
    c.weights_size = options.weights.size();
    c.jacobian = options.jacobian ? jacobian_trampoline : nullptr;
    c.jacobian_user = const_cast<NonlinearLeastSquaresOptions*>(&options);
    c.profiles = profiles.data();
    c.profiles_size = profiles.size();
    c.max_iterations = options.max_iterations;
    c.gradient_tolerance = options.gradient_tolerance;
    NonlinearLeastSquaresResult result{std::vector<double>(p), linalg::DenseMatrix<double>(p, p),
        std::vector<double>(n), std::vector<double>(n), 0, 0, {}};
    std::vector<datamunge_stats_ProfileLikelihoodInterval> intervals(profiles.size());
    datamunge_stats_NonlinearLeastSquaresResult summary{};
    base::check(datamunge_stats_nonlinear_least_squares(
        response.data(), n, initial.data(), p, mean ? mean_trampoline : nullptr, const_cast<MeanFunction*>(&mean),
        &c, result.parameters.data(), datamunge_mat_f64_of(result.covariance.data().data(), p, p),
        result.fitted.data(), result.residuals.data(), intervals.data(), &summary));
    result.residual_sum_squares = summary.residual_sum_squares;
    result.residual_variance = summary.residual_variance;
    result.intervals.reserve(intervals.size());
    for (const auto& i : intervals)
        result.intervals.push_back({from_c(i.lower), from_c(i.upper), i.likelihood_ratio_cutoff});
    return result;
}

} // namespace datamunge::stats
