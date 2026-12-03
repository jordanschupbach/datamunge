#pragma once

/// @file
/// @brief Randomized destroy-and-repair search with optional operator adaptation.

#include <datamunge/optim/large_neighborhood_search.h>
#include <datamunge/optim/neighborhood_search.hpp>

#include <limits>

namespace datamunge::optim {

/// @brief Controls for large neighborhood search and adaptive large neighborhood search.
/// @par Example
/// @code
/// dm::optim::LargeNeighborhoodOptions options;
/// options.destroy_operators = 2;
/// options.reaction = 0.2;
/// @endcode
/// @see large_neighborhood_search()
struct LargeNeighborhoodOptions {
  std::size_t evaluations{1000}; ///< Positive score-call cap including the start.
  std::uint64_t seed{42}; ///< Seed of the local engine.
  std::size_t destroy_operators{1}; ///< Positive number of indexed destroy policies.
  std::size_t repair_operators{1}; ///< Positive number of indexed repair policies.
  double temperature{}; ///< Nonnegative finite acceptance temperature; zero is greedy.
  double cooling{1}; ///< Temperature multiplier per attempted repair, in (0, 1].
  double reaction{}; ///< Smoothing weight of operator rewards in [0, 1]; zero gives LNS.
  std::size_t reaction_interval{32}; ///< Positive adaptation period, measured in attempts.
  std::size_t empty_attempt_limit{32}; ///< Maximum positive streak of unsuccessful constructions.
};

/// @brief Owned incumbent with search work and final operator weights.
/// @tparam State Type representing a complete feasible state.
/// @par Example
/// @code
/// const dm::optim::LargeNeighborhoodResult<int> result{
///     {0, 0.0, 1, 0, dm::optim::NeighborhoodStop::budget}, {1}, {1}, 0};
/// @endcode
/// @see large_neighborhood_search()
template <class State>
struct LargeNeighborhoodResult {
  NeighborhoodResult<State> search; ///< Scored incumbent, call count and termination status.
  std::vector<double> destroy_weights; ///< Final learned destroy-operator weights.
  std::vector<double> repair_weights; ///< Final learned repair-operator weights.
  std::size_t attempts; ///< Number of operator selection and construction attempts.
};

namespace detail {

/// @brief C destroy and repair operators over typed callables (borrowing them and the engine).
template <class State, class Destroy, class Repair>
struct LargeNeighborhoodBridge {
  using Destroyed = std::invoke_result_t<Destroy&, const State&, std::size_t, std::mt19937_64&>; ///< Optional partial.
  using Partial = std::remove_cvref_t<decltype(*std::declval<Destroyed&>())>; ///< Partial solution.
  Destroy& destroy; ///< Partial-solution generator.
  Repair& repair; ///< Complete-solution constructor.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs the partial solution, if any, in C storage.
  static datamunge_status destroy_state(void* user, const void* state, std::size_t index, datamunge_random_Source*,
                                        void* partial, int* has) {
    auto& b = *static_cast<LargeNeighborhoodBridge*>(user);
    return base::guard([&] {
      auto produced = std::invoke(b.destroy, *static_cast<const State*>(state), index, b.rng);
      *has = 0;
      if (produced) {
        ::new (partial) Partial(std::move(*produced));
        *has = 1;
      }
    });
  }
  /// @brief Repairs an rvalue partial solution into C storage.
  static datamunge_status repair_state(void* user, void* partial, std::size_t index, datamunge_random_Source*,
                                       void* state, int* has) {
    auto& b = *static_cast<LargeNeighborhoodBridge*>(user);
    return base::guard([&] {
      auto produced = std::invoke(b.repair, std::move(*static_cast<Partial*>(partial)), index, b.rng);
      *has = 0;
      if (produced) {
        ::new (state) State(std::move(*produced));
        *has = 1;
      }
    });
  }
  /// @brief The C operators over this bridge.
  datamunge_optim_LargeNeighborhoodOperators c() {
    return {neighborhood_type<Partial>(), &destroy_state, &repair_state, this};
  }
};

} // namespace detail

/// @brief Search feasible states by repeatedly destroying and repairing the incumbent.
///
/// Two distinct roulette selections choose indexed destroy and repair policies.
/// With reaction zero their weights stay uniform. Otherwise a period updates
/// the weights toward mean rewards: 8 for a new best, 4 for another improving
/// acceptance, 2 for a non-improving acceptance, and 1 otherwise. The same
/// reward applies to the pair. Optional empty partials or repairs do not score
/// a state; a run of empty attempts ends the search. A repair that returns a
/// feasible complete state uses one objective call even if duplicated. Use a
/// greedy repair and a single ruin policy for iterated greedy search.
/// Callback exceptions propagate. Seeded deterministic callbacks replay within
/// a build. Callbacks control feasibility and may use inexpensive construction
/// heuristics. Only calls to the supplied score made by the driver are counted.
/// @tparam State Copyable feasible state type.
/// @tparam Score Callable returning a finite loss on const State&.
/// @tparam Destroy Callable returning std::optional<Partial> for state, operator index and engine.
/// @tparam Repair Callable returning std::optional<State> for partial state, operator index and engine.
/// @param initial Feasible initial state, taken by value.
/// @param score Objective to minimize.
/// @param destroy Generator of a partial solution or empty optional.
/// @param repair Constructor of a feasible solution or empty optional, accepting an rvalue Partial.
/// @param options Budget, seed, construction limits and adaptation controls.
/// @return Best feasible state, work counts and final weights.
/// @throws std::invalid_argument Invalid options.
/// @throws std::domain_error Objective returns a nonfinite loss.
/// @throws std::overflow_error Attempt counter exceeds its representable range.
/// @par Example
/// @code
/// const auto result = dm::optim::large_neighborhood_search(
///     4, [](int x) { return x*x; },
///     [](int x, std::size_t, auto&) -> std::optional<int> { return x-1; },
///     [](int x, std::size_t, auto&) -> std::optional<int> { return std::max(0, x); },
///     {8});
/// std::print("{}\n", result.search.best); // 0
/// @endcode
/// @par References
/// - Røpke and Pisinger (2006). https://doi.org/10.1287/trsc.1050.0135
/// @see LargeNeighborhoodOptions, neighborhood_search()
template <class State, class Score, class Destroy, class Repair>
LargeNeighborhoodResult<State> large_neighborhood_search(
    State initial, Score&& score, Destroy&& destroy, Repair&& repair,
    const LargeNeighborhoodOptions& options = {}) {
  using Bridge = detail::LargeNeighborhoodBridge<State, std::remove_reference_t<Destroy>,
                                                 std::remove_reference_t<Repair>>; ///< Operators.
  std::mt19937_64 rng(options.seed);
  Bridge bridge{destroy, repair, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto operators = bridge.c();
  const datamunge_optim_LargeNeighborhoodOptions c_options{
      options.evaluations, options.seed,        options.destroy_operators, options.repair_operators,
      options.temperature, options.cooling,     options.reaction,          options.reaction_interval,
      options.empty_attempt_limit};
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_LargeNeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_LargeNeighborhoodResult,
                                  &datamunge_optim_LargeNeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_large_neighborhood_search(&type, &initial, &objective, &operators, &c_options,
                                                        &source, &c));
  return LargeNeighborhoodResult<State>{detail::neighborhood_take<State>(c.search),
                                        std::vector<double>(c.destroy_weights, c.destroy_weights + c.destroy_count),
                                        std::vector<double>(c.repair_weights, c.repair_weights + c.repair_count),
                                        c.attempts};
}

} // namespace datamunge::optim
