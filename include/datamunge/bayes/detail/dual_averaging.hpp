#pragma once

#include <datamunge/bayes/detail/dual_averaging.h>

#include <cmath>
#include <cstddef>

namespace datamunge::bayes::detail {

/// @brief Nesterov dual-averaging step-size adaptation (Hoffman & Gelman 2014, Algorithm 5):
///        nudges the (log) step size toward whatever value makes the observed Metropolis
///        acceptance probability match a target rate, shrinking the adjustment over time.
///        Shared by HMC and NUTS warmup.
class DualAveraging {
public:
    DualAveraging(const double initial_step_size, const double target_accept_rate) {
        datamunge_bayes_DualAveraging_init(&s_, initial_step_size, target_accept_rate);
    }

    /// @brief Call once per warmup iteration with that iteration's observed acceptance probability.
    void update(const double accept_prob) { datamunge_bayes_DualAveraging_update(&s_, accept_prob); }

    [[nodiscard]] double step_size() const { return s_.step_size; }
    /// @brief The Cesaro-averaged step size; use this (not step_size()) once warmup ends.
    [[nodiscard]] double finalized_step_size() const { return datamunge_bayes_DualAveraging_finalized_step_size(&s_); }

private:
    datamunge_bayes_DualAveraging s_{};
};

} // namespace datamunge::bayes::detail
