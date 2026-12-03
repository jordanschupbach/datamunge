#pragma once

/// @file likelihood_bfgs.hpp
/// @brief Safeguarded BFGS maximization and shared inverse information updates (wraps the private C API in
///        likelihood_bfgs.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include "likelihood_bfgs.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Updates the inverse information estimate after a step with positive curvature.
inline void update_likelihood_metric(linalg::DenseMatrix<long double>& metric,
    const std::vector<long double>& old_beta, const std::vector<long double>& beta,
    const std::vector<long double>& old_score, const std::vector<long double>& score) {
    base::check(datamunge_stats_update_likelihood_metric(metric.data().data(), metric.rows(), metric.cols(),
                                                         old_beta.data(), beta.data(), old_score.data(),
                                                         score.data(), beta.size()));
}

/// @brief Result of unconstrained likelihood maximization.
template<class Evaluation, class Status>
struct LikelihoodOptimum {
    std::vector<long double> parameters; ///< Working parameters at the best iterate.
    Evaluation state;                    ///< Likelihood and score at the fitted parameters.
    Status status;                       ///< Numerical stopping reason.
};

/// @brief Maximum absolute value in a working vector.
inline long double likelihood_score_norm(const std::vector<long double>& x) {
    return datamunge_stats_likelihood_score_norm(x.data(), x.size());
}

/// @brief Safeguarded quasi-Newton maximization for one starting point.
template<class Status, class Evaluate>
auto maximize_likelihood(std::vector<long double> parameters, std::size_t max_iterations, long double tolerance,
    const Evaluate& evaluate) {
    using State = std::decay_t<decltype(evaluate(parameters))>;
    struct Context {
        const Evaluate& evaluate;
        std::optional<State> slot[2];
    } context{evaluate, {}};
    const auto eval = [](void* user, const long double* p, std::size_t d, int slot, long double* value,
                         long double* score, int* has_score) -> datamunge_status {
        return base::guard([&] {
            auto& c = *static_cast<Context*>(user);
            std::vector<long double> point(p, p + d);
            auto result = c.evaluate(point);
            if (!result.score.empty() && result.score.size() != d)
                throw std::invalid_argument("DenseMatrix::operator*(vector): x.size() != cols");
            *value = result.value;
            for (std::size_t j = 0; j < result.score.size(); ++j)
                score[j] = result.score[j];
            *has_score = result.score.empty() ? 0 : 1;
            c.slot[slot] = std::move(result);
        });
    };
    const auto accept = [](void* user) -> datamunge_status {
        return base::guard([&] {
            auto& c = *static_cast<Context*>(user);
            c.slot[0] = std::move(*c.slot[1]);
        });
    };
    const datamunge_stats_LikelihoodObjective objective{eval, accept, &context};
    datamunge_stats_LikelihoodStatus code = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
    base::check(datamunge_stats_maximize_likelihood(parameters.data(), parameters.size(), max_iterations, tolerance,
                                                    &objective, &code));
    const auto status = code == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED         ? Status::Converged
                        : code == DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT ? Status::IterationLimit
                                                                             : Status::NumericalFailure;
    return LikelihoodOptimum<State, Status>{std::move(parameters), std::move(*context.slot[0]), status};
}

} // namespace datamunge::stats::detail
