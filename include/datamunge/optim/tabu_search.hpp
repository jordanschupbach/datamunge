#pragma once

/// @file
/// @brief Budgeted discrete tabu search with aspiration by best observed loss.

#include <datamunge/optim/neighborhood_search.hpp>
#include <datamunge/optim/tabu_search.h>

#include <deque>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <unordered_map>

namespace datamunge::optim {

/// @brief Work cap, local random seed and tabu tenure.
/// @par Example
/// @code
/// const dm::optim::TabuOptions options{100, 7, 4};
/// @endcode
/// @see tabu_search()
struct TabuOptions {
  std::size_t evaluations{1000}; ///< Positive objective-call cap, including initialization.
  std::uint64_t seed{42}; ///< Seed of the candidate enumerator's local engine.
  std::size_t tenure{5}; ///< Keep the inverse key tabu for this many accepted moves.
};

namespace detail {

/// @brief The C controls of @p options.
inline datamunge_optim_TabuOptions tabu_options(const TabuOptions& options) {
  return {options.evaluations, options.seed, options.tenure};
}

/// @brief C tabu keys over a typed key callable (borrowed).
/// @tparam State Copyable feasible state.
/// @tparam Move Scanned move type.
/// @tparam Keys Callable returning a pair of forward and inverse keys.
template <class State, class Move, class Keys>
struct TabuKeysBridge {
  using Pair = std::remove_cvref_t<std::invoke_result_t<Keys&, const State&, const Move&>>; ///< Key pair.
  using Forward = std::remove_cvref_t<std::tuple_element_t<0, Pair>>; ///< Forward key.
  using Inverse = std::remove_cvref_t<std::tuple_element_t<1, Pair>>; ///< Remembered inverse key.
  Keys& keys; ///< Key callable.

  /// @brief Constructs both keys of a move in C storage.
  static datamunge_status keys_of(void* user, const void* state, const void* move, void* forward, void* inverse) {
    auto& b = *static_cast<TabuKeysBridge*>(user);
    return base::guard([&] {
      auto pair = std::invoke(b.keys, *static_cast<const State*>(state), *static_cast<const Move*>(move));
      auto* key = ::new (forward) Forward(std::get<0>(std::move(pair)));
      try {
        ::new (inverse) Inverse(std::get<1>(std::move(pair)));
      } catch (...) {
        key->~Forward();
        throw;
      }
    });
  }
  /// @brief Compares a remembered inverse key with a forward key.
  static datamunge_status equal(void*, const void* remembered, const void* forward, int* out) {
    return base::guard([&] {
      *out = *static_cast<const Inverse*>(remembered) == *static_cast<const Forward*>(forward) ? 1 : 0;
    });
  }
  /// @brief The C keys over this bridge.
  datamunge_optim_TabuKeys c() {
    return {neighborhood_type<Forward>(), neighborhood_type<Inverse>(), &keys_of, &equal, this};
  }
};

/// @brief C state identity over a typed identifier callable (borrowed), hashed by std::hash.
/// @tparam State Copyable feasible state.
/// @tparam StateKey Callable returning a hashable, equality-comparable identifier.
template <class State, class StateKey>
struct TabuStateKeyBridge {
  using Identifier = std::remove_cvref_t<std::invoke_result_t<StateKey&, const State&>>; ///< State identity.
  StateKey& state_key; ///< Identifier callable.

  /// @brief Constructs the identifier of a state in C storage.
  static datamunge_status key(void* user, const void* state, void* id) {
    auto& b = *static_cast<TabuStateKeyBridge*>(user);
    return base::guard([&] { ::new (id) Identifier(std::invoke(b.state_key, *static_cast<const State*>(state))); });
  }
  /// @brief Hashes an identifier.
  static datamunge_status hash(void*, const void* id, std::uint64_t* out) {
    return base::guard([&] {
      *out = static_cast<std::uint64_t>(std::hash<Identifier>{}(*static_cast<const Identifier*>(id)));
    });
  }
  /// @brief Compares two identifiers.
  static datamunge_status equal(void*, const void* x, const void* y, int* out) {
    return base::guard([&] {
      *out = std::equal_to<Identifier>{}(*static_cast<const Identifier*>(x), *static_cast<const Identifier*>(y)) ? 1 : 0;
    });
  }
  /// @brief The C identity over this bridge.
  datamunge_optim_TabuStateKey c() { return {neighborhood_type<Identifier>(), &key, &hash, &equal, this}; }
};

} // namespace detail

/// @brief Search typed neighborhoods with short-term inverse-move memory.
///
/// Scores the start followed by each enumerated neighbor, including tabu and
/// duplicate moves, through the budget limit. Accepts the lowest-loss admissible
/// candidate in callback order, even if it worsens the current state.
/// A tabu move is admissible if it strictly improves the best observed loss.
/// If the budget ends inside a scan, the selected move uses the scanned prefix.
/// Search stops without an admissible move. Callbacks define feasibility and
/// propagate any exceptions. Replay holds within a build for deterministic callbacks.
/// @tparam State Copyable type representing a complete feasible state.
/// @tparam Score Callable returning a finite loss for const State&.
/// @tparam Enumerate Callable returning a finite range of moves for const State& and std::mt19937_64&.
/// @tparam Apply Callable applying const Move& to State&.
/// @tparam Keys Callable returning a pair of forward and inverse keys, comparable by equality.
/// @param initial Feasible starting state, taken by value.
/// @param score Objective to minimize.
/// @param enumerate Ordered neighborhood generator with a borrowed local engine.
/// @param apply Move applicator responsible for preserving feasibility.
/// @param keys Map a state and a feasible move to its forward and inverse tabu keys.
/// @param options Budget, seed and tenure; zero tenure disables tabu memory.
/// @return Best observed state and observed work counts.
/// @throws std::invalid_argument Zero evaluation budget.
/// @throws std::domain_error Callback returns a nonfinite loss.
/// @par Example
/// @code
/// const auto result = dm::optim::tabu_search(
///     3, [](int x) { return x*x; },
///     [](int x, auto&) { return x > 0 ? std::vector{-1, 1} : std::vector<int>{}; },
///     [](int& x, int move) { x += move; },
///     [](int, int move) { return std::pair{move, -move}; });
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Glover (1989). Tabu Search, Part I. https://doi.org/10.1287/ijoc.1.3.190
/// @see neighborhood_search(), TabuOptions
template <class State, class Score, class Enumerate, class Apply, class Keys>
NeighborhoodResult<State> tabu_search(State initial, Score&& score, Enumerate&& enumerate,
                                      Apply&& apply, Keys&& keys, const TabuOptions& options = {}) {
  using Scan = detail::NeighborhoodScanBridge<State, std::remove_reference_t<Enumerate>,
                                              std::remove_reference_t<Apply>, false>; ///< Moves.
  using KeyBridge = detail::TabuKeysBridge<State, typename Scan::Move, std::remove_reference_t<Keys>>; ///< Keys.
  std::mt19937_64 rng(options.seed);
  Scan scan{enumerate, apply, rng};
  KeyBridge key_bridge{keys};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_scan = scan.c();
  const auto c_keys = key_bridge.c();
  const auto c_options = detail::tabu_options(options);
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_tabu_search(&type, &initial, &objective, &c_scan, &c_keys, &c_options, &source, &c));
  return detail::neighborhood_take<State>(c);
}

/// @brief Reactive tabu tenure bounds and recurrence settings.
/// @par Example
/// @code
/// dm::optim::ReactiveTabuOptions options;
/// options.maximum_tenure = 16;
/// @endcode
/// @see reactive_tabu_search()
struct ReactiveTabuOptions {
  TabuOptions tabu; ///< Objective budget, seed and initial tenure.
  std::size_t minimum_tenure{1}; ///< Lower bound on learned tabu tenure.
  std::size_t maximum_tenure{20}; ///< Upper bound and maximum tracked move history.
  std::size_t quiet_period{10}; ///< Accepted moves without a revisit before decreasing tenure.
  std::size_t repeats_before_escape{3}; ///< Positive revisit count at one state before diversification.
};

/// @brief Run reactive tabu search using explicit state recurrence and random diversification.
///
/// Each repeated state increases tenure by at least one, up to the maximum.
/// Each quiet period decreases tenure by one, down to the minimum. Excessive
/// repeats trigger a random walk whose length is the rounded moving average
/// of observed cycle lengths. During escape, scanned candidates are scored
/// normally and one is selected uniformly from the available prefix.
/// The historical best includes all scored trials. Move histories are bounded
/// by maximum tenure; state keys occupy O(number of visited states).
/// See tabu_search() for aspiration, budget and callback semantics.
/// @tparam State Copyable complete state type.
/// @tparam Score Finite-return objective callable.
/// @tparam Enumerate Ordered neighborhood generator.
/// @tparam Apply Feasible move applicator.
/// @tparam Keys Callable returning forward and inverse tabu keys.
/// @tparam StateKey Callable returning a hashable, equality-comparable state identifier.
/// @param initial Feasible start, taken by value.
/// @param score Objective to minimize.
/// @param enumerate Ordered move generator.
/// @param apply Feasible move applicator.
/// @param keys Map each move to a forward and inverse key.
/// @param state_key Stable identifier with equal values for states considered identical.
/// @param options Caps, recurrence parameters and initial tenure.
/// @return Best scored state and observed work counts.
/// @throws std::invalid_argument Invalid budget or reactive controls.
/// @throws std::domain_error Objective returns a nonfinite loss.
/// @par Example
/// @code
/// const auto result = dm::optim::reactive_tabu_search(
///     3, [](int x) { return x*x; },
///     [](int x, auto&) { return x > 0 ? std::vector{-1, 1} : std::vector<int>{}; },
///     [](int& x, int move) { x += move; },
///     [](int, int move) { return std::pair{move, -move}; },
///     [](int x) { return x; });
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Battiti and Tecchiolli (1994). https://doi.org/10.1287/ijoc.6.2.126
/// @see tabu_search()
template <class State, class Score, class Enumerate, class Apply, class Keys, class StateKey>
NeighborhoodResult<State> reactive_tabu_search(
    State initial, Score&& score, Enumerate&& enumerate, Apply&& apply, Keys&& keys, StateKey&& state_key,
    const ReactiveTabuOptions& options = {}) {
  using Scan = detail::NeighborhoodScanBridge<State, std::remove_reference_t<Enumerate>,
                                              std::remove_reference_t<Apply>, false>; ///< Moves.
  using KeyBridge = detail::TabuKeysBridge<State, typename Scan::Move, std::remove_reference_t<Keys>>; ///< Keys.
  using IdBridge = detail::TabuStateKeyBridge<State, std::remove_reference_t<StateKey>>; ///< State identity.
  std::mt19937_64 rng(options.tabu.seed);
  Scan scan{enumerate, apply, rng};
  KeyBridge key_bridge{keys};
  IdBridge id_bridge{state_key};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_scan = scan.c();
  const auto c_keys = key_bridge.c();
  const auto c_ids = id_bridge.c();
  const datamunge_optim_ReactiveTabuOptions c_options{detail::tabu_options(options.tabu), options.minimum_tenure,
                                                     options.maximum_tenure, options.quiet_period,
                                                     options.repeats_before_escape};
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_reactive_tabu_search(&type, &initial, &objective, &c_scan, &c_keys, &c_ids, &c_options,
                                                   &source, &c));
  return detail::neighborhood_take<State>(c);
}

} // namespace datamunge::optim
