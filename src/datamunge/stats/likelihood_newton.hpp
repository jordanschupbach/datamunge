#pragma once

/// @file likelihood_newton.hpp
/// @brief Shared safeguarded Newton and Fisher-scoring maximization.

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/cholesky.hpp>

#include "likelihood_newton.h"

#include <algorithm>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Change in model predictors and evidence of a likelihood recession direction.
struct LikelihoodStep {
    long double maximum; ///< Largest absolute identifiable predictor change.
    bool separates;      ///< The step is a numerical likelihood recession direction.
};

/// @brief Final finite iterate and its information factor.
/// @tparam Status Model-specific stopping enumeration.
template <typename Status>
struct LikelihoodFit {
    std::vector<long double> beta;                      ///< Working-scale coefficient vector.
    long double value;                                 ///< Log likelihood at beta.
    long double null_value;                            ///< Log likelihood at the starting coefficients.
    linalg::CholeskyDecomposition<long double> factor; ///< Factor of information at beta.
    std::size_t iterations;                            ///< Number of accepted updates.
    Status status;                                    ///< Numerical stopping reason.
};

/// @brief Safeguards Newton or Fisher-scoring steps in identifiable predictor units.
/// @tparam Status Model stopping enumeration with convergence, limit, and numerical-failure values. Separation is optional.
/// @tparam Evaluate Callback returning the log likelihood, score and lower triangle of observed or expected information.
/// @tparam Effect Callback returning the predictor change and a separation diagnostic.
/// @param beta Finite starting coefficients inside the model domain.
/// @param max_iterations Maximum accepted Newton updates.
/// @param tolerance Absolute predictor-change tolerance.
/// @param evaluate Likelihood callback in working coordinates.
/// @param step_effect Model-specific check of a Newton step in data coordinates.
/// @return Fit, or no value when the starting information is numerically singular.
template <typename Status, typename Evaluate, typename Effect>
std::optional<LikelihoodFit<Status>> maximize_likelihood(std::vector<long double> beta, std::size_t max_iterations,
    double tolerance, const Evaluate& evaluate, const Effect& step_effect) {
    using State = std::decay_t<decltype(evaluate(beta))>;
    struct Context {
        const Evaluate& evaluate;
        const Effect& step_effect;
        std::optional<State> slots[2];
        std::vector<long double> point;
    } context{evaluate, step_effect, {}, {}};
    datamunge_stats_NewtonObjective objective{};
    objective.evaluate = [](void* user, const long double* x, std::size_t d, int slot, long double* value,
                            const long double** score, std::size_t* score_size, datamunge_cmat_ld* info) {
        return base::guard([&] {
            auto& c = *static_cast<Context*>(user);
            c.point.assign(x, x + d);
            auto& s = c.slots[slot];
            s.reset();
            s.emplace(c.evaluate(c.point));
            *value = s->value;
            *score = s->score.data();
            *score_size = s->score.size();
            *info = datamunge_cmat_ld_of(s->info.data().data(), s->info.rows(), s->info.cols());
        });
    };
    objective.accept = [](void* user) {
        return base::guard([&] {
            auto& c = *static_cast<Context*>(user);
            std::swap(c.slots[0], c.slots[1]);
        });
    };
    objective.step_effect = [](void* user, const long double* step, std::size_t n, long double* maximum,
                               int* separates) {
        return base::guard([&] {
            auto& c = *static_cast<Context*>(user);
            c.point.assign(step, step + n);
            const LikelihoodStep effect = c.step_effect(c.point);
            *maximum = effect.maximum;
            *separates = effect.separates ? 1 : 0;
        });
    };
    objective.user = &context;
    constexpr int allow_separated = requires { Status::Separated; } ? 1 : 0;
    datamunge_stats_NewtonFit fit{};
    base::check(datamunge_stats_maximize_likelihood_newton(beta.data(), beta.size(), max_iterations, tolerance,
                                                          allow_separated, &objective, &fit));
    struct Release {
        datamunge_stats_NewtonFit* p;
        ~Release() { datamunge_stats_NewtonFit_clear(p); }
    } release{&fit};
    if (!fit.found)
        return std::nullopt;
    Status status = Status::IterationLimit;
    switch (fit.status) {
        case DATAMUNGE_STATS_NEWTON_CONVERGED: status = Status::Converged; break;
        case DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT: status = Status::IterationLimit; break;
        case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE: status = Status::NumericalFailure; break;
        case DATAMUNGE_STATS_NEWTON_SEPARATED:
            if constexpr (requires { Status::Separated; })
                status = Status::Separated;
            break;
    }
    const std::size_t k = fit.factor_size;
    linalg::CholeskyDecomposition<long double> factor;
    factor.L = linalg::DenseMatrix<long double>(k, k, std::vector<long double>(fit.factor, fit.factor + k * k));
    factor.ok = fit.factor_ok != 0;
    return LikelihoodFit<Status>{std::move(beta), fit.value, fit.null_value, std::move(factor), fit.iterations,
                                 status};
}

/// @brief Uses a zero start for a likelihood defined at zero coefficients.
template <typename Status, typename Evaluate, typename Effect>
std::optional<LikelihoodFit<Status>> maximize_likelihood(std::size_t dimension, std::size_t max_iterations,
    double tolerance, const Evaluate& evaluate, const Effect& step_effect) {
    return maximize_likelihood<Status>(std::vector<long double>(dimension), max_iterations, tolerance,
                                       evaluate, step_effect);
}

} // namespace datamunge::stats::detail
