#pragma once

/// @file halving_search.hpp
/// @brief Resource allocation for synchronous and asynchronous model search.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/halving_search.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::nn {

namespace detail {

/// @brief Holds the C++ callbacks during one synchronous native search.
struct HalvingSearchCallbacks {
  const std::function<int(int)>& start;
  const std::function<double(int,int,int,double)>& advance;
  const std::function<double(int,int)>* duration;

  static datamunge_status start_trial(void* user, int position, int* id) noexcept {
    return base::guard([&] { *id = static_cast<HalvingSearchCallbacks*>(user)->start(position); });
  }

  static datamunge_status advance_trial(void* user, int id, int resource, int bracket,
                                        double time, double* loss) noexcept {
    return base::guard([&] { *loss = static_cast<HalvingSearchCallbacks*>(user)->advance(id, resource, bracket, time); });
  }

  static datamunge_status trial_duration(void* user, int id, int additional, double* elapsed) noexcept {
    return base::guard([&] { *elapsed = (*static_cast<HalvingSearchCallbacks*>(user)->duration)(id, additional); });
  }
};

}  // namespace detail

/// @brief Allocate resources across three Hyperband brackets with budgets 1, 2 and 4.
/// @param start Callback taking a zero-based candidate position and returning a unique trial ID.
/// @param advance Callback taking trial ID, cumulative resource, bracket and completion time
/// (-1 for synchronous runs). Returns finite validation loss. Preserve trial state across calls.
/// @throws std::invalid_argument If a returned score is nonfinite.
/// @par Example
/// @code
/// dm::nn::hyperband_search([](int i){return i;}, [](int i,int,int,double){return double(i);});
/// @endcode
/// @par References
/// - Li et al. (2018), Hyperband. https://jmlr.org/papers/v18/16-558.html
/// @see asha_search()
inline void hyperband_search(const std::function<int(int)>& start,
                             const std::function<double(int,int,int,double)>& advance) {
  using Callbacks = detail::HalvingSearchCallbacks;
  Callbacks callbacks{start, advance, nullptr};
  base::check(datamunge_nn_hyperband_search(Callbacks::start_trial, Callbacks::advance_trial, &callbacks));
}

/// @brief Simulate asynchronous successive halving with two logical workers.
/// Promote from the best half of completed observations, checking higher
/// rungs first. Ties in completion time favor the lower worker index.
/// @param starts Maximum number of fresh trials.
/// @param start Callback mapping candidate position to a unique nonnegative trial ID.
/// @param advance Callback taking trial ID, cumulative resource, bracket (zero),
/// and virtual completion time. Returns finite validation loss.
/// @param duration Callback taking trial ID and additional resource, returning finite positive virtual duration.
/// @throws std::invalid_argument For a negative start budget or nonfinite score or duration.
/// @par Example
/// @code
/// dm::nn::asha_search(10,[](int i){return i;},
///     [](int i,int,int,double){return double(i);},[](int,int units){return double(units);});
/// @endcode
/// @par References
/// - Li et al. (2020), A System for Massively Parallel Hyperparameter Tuning. https://arxiv.org/abs/1810.05934
/// @see hyperband_search()
inline void asha_search(int starts,const std::function<int(int)>& start,
    const std::function<double(int,int,int,double)>& advance,
    const std::function<double(int,int)>& duration) {
  using Callbacks = detail::HalvingSearchCallbacks;
  Callbacks callbacks{start, advance, &duration};
  base::check(datamunge_nn_asha_search(starts, Callbacks::start_trial, Callbacks::advance_trial,
                                     Callbacks::trial_duration, &callbacks));
}

}  // namespace datamunge::nn
