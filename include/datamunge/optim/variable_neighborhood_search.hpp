#pragma once

/// @file
/// @brief Budgeted variable-neighborhood descent and iterated discrete local search.

#include <datamunge/optim/neighborhood_search.hpp>
#include <datamunge/optim/variable_neighborhood_search.h>

#include <limits>
#include <numeric>
#include <type_traits>

namespace datamunge::optim {

/// @brief Choose descent, local search after shaking, or shaking alone.
/// @par Example
/// @code
/// const auto method = dm::optim::VariableNeighborhoodMethod::reduced;
/// @endcode
/// @see variable_neighborhood_search()
enum class VariableNeighborhoodMethod {
  descent,  ///< Deterministic first-improvement scans unless the callbacks or order are randomized.
  basic,    ///< Shake in a neighborhood, then descend across the local neighborhoods.
  reduced   ///< Evaluate the shake directly, without local descent.
};

/// @brief Neighborhood count, order and evaluation budget.
/// @par Example
/// @code
/// dm::optim::VariableNeighborhoodOptions options{128, 7, 3, true};
/// @endcode
/// @see variable_neighborhood_search(), iterated_local_search()
struct VariableNeighborhoodOptions {
  std::size_t evaluations{1000}; ///< Positive objective-call cap, including initialization.
  std::uint64_t seed{42}; ///< Seed of the local engine.
  std::size_t neighborhoods{1}; ///< Positive number of indexed neighborhoods.
  bool shuffle_order{false}; ///< Shuffle descent order once per descent.
};

namespace detail {

// variable_neighborhood_search(), iterated_local_search() and the descents of grasp_search() run
// in C (variable_neighborhood_search.c, grasp.c); only the option conversion below is C++.

/// @brief The C controls of @p options.
inline datamunge_optim_VariableNeighborhoodOptions variable_neighborhood_options(
    const VariableNeighborhoodOptions& options) {
  return {options.evaluations, options.seed, options.neighborhoods, options.shuffle_order ? 1 : 0};
}

} // namespace detail

/// @brief Run variable-neighborhood descent, basic VNS or reduced VNS.
///
/// Descent scans ordered neighborhoods until none improves the current state.
/// Basic VNS descends after each shake; reduced VNS scores only the shake.
/// Both shaking modes return to the first neighborhood on strict improvement
/// and start another pass after scanning the last index. If a full pass yields
/// no shake, the search stops. Every score call, including initialization,
/// rejected and duplicate trials, counts against one shared cap. The accepted
/// counter includes local descent steps and accepted outer moves.
/// Feasibility is the caller's responsibility and callback exceptions propagate.
/// Replay holds within a build for deterministic callbacks.
/// @tparam State Copyable complete state type.
/// @tparam Score Callable returning finite loss for const State&.
/// @tparam Enumerate Callable returning an ordered finite range of moves for state, index and engine.
/// @tparam Shake Callable returning an optional move for state, index and engine.
/// @tparam Apply Callable applying either move type to State&.
/// @param initial Feasible starting state, taken by value.
/// @param score Objective to minimize.
/// @param enumerate Local move range for the supplied neighborhood index.
/// @param shake Generator of a shaking move, unused in descent mode.
/// @param apply Move applicator responsible for preserving feasibility.
/// @param method Descent, basic or reduced mode.
/// @param options Budget, seed and neighborhood count and order.
/// @return Best state and work counts, with no_move for completed descent or no available shakes.
/// @throws std::invalid_argument Invalid mode, budget or neighborhood count.
/// @throws std::domain_error Objective returns a nonfinite value.
/// @par Example
/// @code
/// const auto result = dm::optim::variable_neighborhood_search(
///     4, [](int x) { return x*x; },
///     [](int x, std::size_t, auto&) { return x > 0 ? std::vector{-1} : std::vector<int>{}; },
///     [](int, std::size_t, auto&) -> std::optional<int> { return -1; },
///     [](int& x, int m) { x += m; },
///     dm::optim::VariableNeighborhoodMethod::descent);
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Hansen and Mladenović (2001). https://doi.org/10.1016/S0377-2217(00)00100-4
/// @see iterated_local_search(), neighborhood_search()
template <class State, class Score, class Enumerate, class Shake, class Apply>
NeighborhoodResult<State> variable_neighborhood_search(
    State initial, Score&& score, Enumerate&& enumerate, Shake&& shake, Apply&& apply,
    VariableNeighborhoodMethod method, const VariableNeighborhoodOptions& options = {}) {
  using Scan = detail::NeighborhoodScanBridge<State, std::remove_reference_t<Enumerate>,
                                              std::remove_reference_t<Apply>, true>; ///< Local moves.
  using Shakes = detail::NeighborhoodProposalBridge<State, std::remove_reference_t<Shake>,
                                                    std::remove_reference_t<Apply>, true>; ///< Shaking moves.
  std::mt19937_64 rng(options.seed);
  Scan scan{enumerate, apply, rng};
  Shakes shakes{shake, apply, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_scan = scan.c();
  const auto c_shake = shakes.c();
  const auto c_options = detail::variable_neighborhood_options(options);
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_variable_neighborhood_search(
      &type, &initial, &objective, &c_scan, &c_shake, static_cast<datamunge_optim_VariableNeighborhoodMethod>(method),
      &c_options, &source, &c));
  return detail::neighborhood_take<State>(c);
}

/// @brief Alternate perturbation with first-improvement local descent.
///
/// Descends from the initial state, then repeatedly perturbs the current
/// local optimum and descends again. The outer search accepts strictly better
/// local optima. An empty perturbation ends the search. Inner and outer
/// score calls count against a shared cap and update one incumbent.
/// The accepted count includes inner improvement steps and outer improvements.
/// Callbacks determine feasibility. Their exceptions propagate, and
/// deterministic callbacks replay within the same build for a fixed seed.
/// @tparam State Copyable feasible state type.
/// @tparam Score Callable returning finite loss for const State&.
/// @tparam Enumerate Callable yielding an ordered finite range of moves for state, index and engine.
/// @tparam Perturb Callable returning an optional move for state and engine.
/// @tparam Apply Callable applying either move type to State&.
/// @param initial Feasible starting state, taken by value.
/// @param score Objective to minimize.
/// @param enumerate Local neighborhood generator.
/// @param perturb Generator of a feasible perturbation.
/// @param apply Move applicator responsible for preserving feasibility.
/// @param options Evaluation budget, seed and local descent order.
/// @return Best state and observed work counts.
/// @throws std::invalid_argument Zero budget or neighborhood count.
/// @throws std::domain_error Objective returns a nonfinite value.
/// @par Example
/// @code
/// const auto result = dm::optim::iterated_local_search(
///     4, [](int x) { return x*x; },
///     [](int x, std::size_t, auto&) { return x > 0 ? std::vector{-1} : std::vector<int>{}; },
///     [](int, auto&) -> std::optional<int> { return {}; },
///     [](int& x, int m) { x += m; });
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Lourenço, Martin and Stützle (2019), Iterated Local Search.
///   https://doi.org/10.1007/978-3-319-91086-4_5
/// @see variable_neighborhood_search(), neighborhood_search()
template <class State, class Score, class Enumerate, class Perturb, class Apply>
NeighborhoodResult<State> iterated_local_search(
    State initial, Score&& score, Enumerate&& enumerate, Perturb&& perturb, Apply&& apply,
    const VariableNeighborhoodOptions& options = {}) {
  using Scan = detail::NeighborhoodScanBridge<State, std::remove_reference_t<Enumerate>,
                                              std::remove_reference_t<Apply>, true>; ///< Local moves.
  using Perturbations = detail::NeighborhoodProposalBridge<State, std::remove_reference_t<Perturb>,
                                                           std::remove_reference_t<Apply>, false>; ///< Kicks.
  std::mt19937_64 rng(options.seed);
  Scan scan{enumerate, apply, rng};
  Perturbations kicks{perturb, apply, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_scan = scan.c();
  const auto c_perturb = kicks.c();
  const auto c_options = detail::variable_neighborhood_options(options);
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_iterated_local_search(&type, &initial, &objective, &c_scan, &c_perturb, &c_options,
                                                    &source, &c));
  return detail::neighborhood_take<State>(c);
}

} // namespace datamunge::optim
