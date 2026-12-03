#pragma once

#include <datamunge/bayes/detail/leapfrog.h>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/function_types.hpp>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::bayes::detail {

struct LeapfrogState {
    std::vector<double> q;
    std::vector<double> p;
};

/// @brief One full leapfrog step (half-step momentum, full-step position, half-step
/// momentum) against an identity mass matrix. Self-contained -- recomputes the gradient at
/// both half-steps rather than caching it across calls, trading a redundant gradient
/// evaluation per step for a simpler (and, for NUTS's recursive tree building, much easier
/// to get right) implementation. Shared by HMC and NUTS.
inline LeapfrogState leapfrog_step(optim::DifferentiableFunction& log_posterior, const LeapfrogState& state,
                                    const double step_size) {
    optim::detail::FunctionBridge bridge(&state.q);
    const auto table = bridge.differentiable(log_posterior);
    LeapfrogState out{std::vector<double>(state.q.size()), std::vector<double>(state.p.size())};
    base::check(datamunge_bayes_leapfrog_step(&table, state.q.data(), state.q.size(), state.p.data(), state.p.size(),
                                              step_size, out.q.data(), out.p.data()));
    return out;
}

/// @brief H(q, p) = -log_posterior(q) + 0.5*|p|^2 (identity mass matrix).
inline double hamiltonian(optim::DifferentiableFunction& log_posterior, const std::vector<double>& q,
                           const std::vector<double>& p) {
    optim::detail::FunctionBridge bridge(&q);
    const auto table = bridge.differentiable(log_posterior);
    double h = 0.0;
    base::check(datamunge_bayes_hamiltonian(&table, q.data(), q.size(), p.data(), p.size(), &h));
    return h;
}

} // namespace datamunge::bayes::detail
