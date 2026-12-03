#pragma once

/// @file proximal_least_squares.hpp
/// @brief Shared preparation and accelerated proximal steps for penalized least squares
/// (wrappers over the private C API in proximal_least_squares.h).

#include "proximal_least_squares.h"

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Extended-precision vector for penalized least squares.
using ProximalVector = std::vector<long double>;

/// @brief Weighted least-squares data and the transform back to original units.
struct PenalizedLeastSquares {
    linalg::DenseMatrix<long double> x; ///< Centered, optionally scaled predictors times square-root weights.
    ProximalVector y;                   ///< Centered responses times square-root weights.
    ProximalVector centers;             ///< Weighted column means before preprocessing.
    ProximalVector scales;              ///< Weighted RMS scales, or one for unscaled or constant columns.
    long double intercept;              ///< Weighted mean of the original response.
    long double curvature;              ///< Largest squared working column norm, or zero for constant design.
};

/// @brief Smooth quadratic loss and gradient in working units.
struct QuadraticEvaluation {
    long double loss;           ///< Half the weighted mean squared error.
    ProximalVector gradient;    ///< Derivative with respect to working slopes.
};

/// @brief Final evaluation and stopping information from a proximal fit.
struct ProximalSolution {
    QuadraticEvaluation state; ///< Loss and gradient at the returned slopes.
    std::size_t iterations;    ///< Number of accepted updates.
    bool converged;            ///< Whether the caller's stopping criterion was met.
};

/// @brief Converts a finite working scalar to public precision.
inline double proximal_output(long double value) {
    double out = 0;
    base::check(datamunge_stats_proximal_output(value, &out));
    return out;
}

/// @brief Applies the scalar proximal operation for an absolute-value penalty.
inline long double soft_threshold(long double value, long double threshold) {
    return datamunge_stats_proximal_soft_threshold(value, threshold);
}

/// @brief Centers a validated design and response and applies normalized case weights.
inline PenalizedLeastSquares prepare_penalized_least_squares(const linalg::DenseMatrix<double>& design,
    const std::vector<double>& response, const std::vector<double>& case_weights, bool standardize) {
    const auto n = design.rows(), d = design.cols();
    PenalizedLeastSquares result{linalg::DenseMatrix<long double>(n, d), ProximalVector(n), ProximalVector(d),
                                  ProximalVector(d, 1), 0, 0};
    base::check(datamunge_stats_proximal_prepare(
        datamunge_cmat_f64_of(design.data().data(), n, d), response.data(), case_weights.data(), case_weights.size(),
        standardize, result.x.data().data(), result.y.data(), result.centers.data(), result.scales.data(),
        &result.intercept, &result.curvature));
    return result;
}

/// @brief Read-only C view of a prepared problem.
inline datamunge_stats_ProximalProblem proximal_problem(const PenalizedLeastSquares& problem) {
    return {problem.x.data().data(), problem.x.rows(), problem.x.cols(), problem.y.data()};
}

/// @brief C trampoline running a C++ proximal operator on a vector copy of the values.
template <typename Prox>
datamunge_status proximal_operator_trampoline(long double* values, std::size_t count, long double curvature,
                                              void* userdata) {
    return base::guard([&] {
        ProximalVector v(values, values + count);
        (*static_cast<const Prox*>(userdata))(v, curvature);
        std::copy_n(v.begin(), std::min(count, v.size()), values);
    });
}

/// @brief C trampoline running a C++ stopping rule on vector copies.
template <typename Stationary>
datamunge_status proximal_stationary_trampoline(const long double* beta, const long double* gradient,
                                                std::size_t count, bool* done, void* userdata) {
    return base::guard([&] {
        const ProximalVector b(beta, beta + count), g(gradient, gradient + count);
        *done = static_cast<bool>((*static_cast<const Stationary*>(userdata))(b, g));
    });
}

/// @brief Evaluates the smooth objective without explicitly forming a feature Gram matrix.
inline QuadraticEvaluation evaluate_quadratic(const PenalizedLeastSquares& problem, const ProximalVector& beta) {
    QuadraticEvaluation result{0, ProximalVector(beta.size())};
    const auto view = proximal_problem(problem);
    base::check(datamunge_stats_proximal_evaluate(&view, beta.data(), beta.size(), &result.loss,
                                                  result.gradient.data()));
    return result;
}

/// @brief Returns one valid proximal step by curvature backtracking for the quadratic loss.
/// @tparam Prox Callback that applies the proximal operator in place at the supplied curvature.
template <typename Prox>
ProximalVector proximal_step(const PenalizedLeastSquares& problem, const ProximalVector& origin,
    const ProximalVector& gradient, long double& curvature, const Prox& prox) {
    ProximalVector candidate(origin.size());
    const auto view = proximal_problem(problem);
    base::check(datamunge_stats_proximal_step(&view, origin.data(), gradient.data(), origin.size(), &curvature,
                                              proximal_operator_trampoline<Prox>, const_cast<Prox*>(&prox),
                                              candidate.data()));
    return candidate;
}

/// @brief Accelerates proximal descent with gradient restart and a caller-supplied stopping check.
/// @tparam Prox Callback that applies the proximal operator in place at the supplied curvature.
/// @tparam Stationary Callback that tests stationarity given current coefficients and smooth gradient.
/// @param problem Weighted quadratic objective.
/// @param beta Starting slopes, replaced with the final slopes.
/// @param curvature Current curvature estimate, updated by backtracking.
/// @param limit Cap on accepted updates.
/// @param prox Proximal operator.
/// @param stationary Numerical stopping condition.
/// @return Final loss and gradient, accepted step count and convergence flag.
template <typename Prox, typename Stationary>
ProximalSolution solve_proximal(const PenalizedLeastSquares& problem, ProximalVector& beta, long double& curvature,
    std::size_t limit, const Prox& prox, const Stationary& stationary) {
    ProximalSolution solution{{0, ProximalVector(beta.size())}, 0, false};
    const auto view = proximal_problem(problem);
    base::check(datamunge_stats_proximal_solve(
        &view, beta.data(), beta.size(), &curvature, limit, proximal_operator_trampoline<Prox>,
        const_cast<Prox*>(&prox), proximal_stationary_trampoline<Stationary>, const_cast<Stationary*>(&stationary),
        &solution.state.loss, solution.state.gradient.data(), &solution.iterations, &solution.converged));
    return solution;
}

/// @brief Predicts using restored coefficients on finite raw predictor rows.
inline std::vector<double> predict_penalized_least_squares(const linalg::DenseMatrix<double>& design,
    const std::vector<double>& coefficients, double intercept) {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_proximal_predict(datamunge_cmat_f64_of(design.data().data(), design.rows(),
                                                                       design.cols()),
                                                 coefficients.data(), coefficients.size(), intercept, result.data()));
    return result;
}

} // namespace datamunge::stats::detail
