#pragma once

/// @file
/// @brief Greedy randomized adaptive construction and budgeted multistart descent.

#include <datamunge/optim/grasp.h>
#include <datamunge/optim/path_relink.hpp>

namespace datamunge::optim {

/// @brief Select uniformly from a threshold-based restricted candidate list.
///
/// A move is eligible when its heuristic cost is at most
/// lerp(minimum heuristic, maximum heuristic, alpha). Costs can have either sign.
/// @tparam Move Copyable typed move.
/// @param candidates Ordered feasible moves paired with finite heuristic costs.
/// @param alpha Greediness control in [0, 1]; zero restricts selection to tied best moves.
/// @param rng Borrowed local engine.
/// @return Selected move, or an empty optional for an empty candidate list.
/// @throws std::invalid_argument Invalid alpha or nonfinite heuristic.
/// @par Example
/// @code
/// std::mt19937_64 rng(42);
/// const auto move = dm::optim::grasp_choose(std::vector{std::pair{2, 1.0}, std::pair{3, 2.0}}, 0, rng);
/// std::print("{}\n", *move); // 2
/// @endcode
/// @par References
/// - Resende and Ribeiro (2016). Optimization by GRASP. https://doi.org/10.1007/978-1-4939-6530-4
/// @see grasp_search()
template <class Move>
std::optional<Move> grasp_choose(const std::vector<std::pair<Move, double>>& candidates,
                                 double alpha, std::mt19937_64& rng) {
  std::vector<double> costs;
  costs.reserve(candidates.size());
  for (const auto& candidate : candidates) costs.push_back(candidate.second);
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  std::size_t index = 0;
  int has_index = 0;
  base::check(datamunge_optim_grasp_choose(costs.data(), costs.size(), alpha, &source, &index, &has_index));
  if (!has_index) return {};
  return candidates[index].first;
}

/// @brief Budget, construction randomness and adaptive alpha controls.
/// @par Example
/// @code
/// dm::optim::GraspOptions options;
/// options.alphas = {0.1, 0.3, 0.6};
/// @endcode
/// @see grasp_search()
struct GraspOptions {
  VariableNeighborhoodOptions local; ///< Global budget, seed and descent order.
  std::vector<double> alphas{0.3}; ///< Positive-size list of construction controls in [0, 1].
  std::size_t adaptation_interval{8}; ///< Number of completed starts between probability updates; zero disables.
};

/// @brief Owned results from randomized construction and local descent.
/// @tparam State Type representing a feasible state.
/// @par Example
/// @code
/// const dm::optim::GraspResult<int> result{{0, 0, 1, 0, dm::optim::NeighborhoodStop::budget}, {1}, 0};
/// @endcode
/// @see grasp_search()
template <class State>
struct GraspResult {
  NeighborhoodResult<State> search; ///< Best scored state and work counts.
  std::vector<double> alpha_probabilities; ///< Normalized final probabilities per alpha.
  std::size_t constructions; ///< Successful constructions scored.
};

namespace detail {

/// @brief C constructor over a typed construction callable (borrowing it and the engine).
template <class State, class Construct>
struct GraspConstructBridge {
  Construct& construct; ///< Randomized greedy constructor.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs the state, if any, in C storage.
  static datamunge_status make(void* user, double alpha, datamunge_random_Source*, void* state, int* has_state) {
    auto& b = *static_cast<GraspConstructBridge*>(user);
    return base::guard([&] {
      auto constructed = std::invoke(b.construct, alpha, b.rng);
      *has_state = 0;
      if (constructed) {
        ::new (state) State(std::move(*constructed));
        *has_state = 1;
      }
    });
  }
  /// @brief The C constructor over this bridge.
  datamunge_optim_GraspConstruct c() { return {&make, this}; }
};

/// @brief Run GRASP in C with the typed callbacks already bridged.
/// @tparam State Complete feasible state.
/// @tparam Score Original objective.
/// @tparam Construct Randomized greedy constructor.
/// @tparam Enumerate Local move enumerator.
/// @tparam Apply Feasible move applicator.
/// @param initial Feasible starting state.
/// @param score Objective to minimize.
/// @param construct Randomized greedy constructor.
/// @param enumerate Local move enumerator.
/// @param apply Feasible move applicator.
/// @param relink C path relinking, or nullptr.
/// @param options GRASP budget, seed, alpha and adaptation controls.
/// @param rng The search engine, borrowed by the callbacks.
/// @return Best scored state and work and alpha selection counts.
template <class State, class Score, class Construct, class Enumerate, class Apply>
GraspResult<State> grasp_run(const State& initial, Score& score, Construct& construct, Enumerate& enumerate,
                             Apply& apply, const datamunge_optim_GraspRelink* relink, const GraspOptions& options,
                             std::mt19937_64& rng) {
  using Scan = NeighborhoodScanBridge<State, Enumerate, Apply, true>; ///< Local moves.
  using Constructor = GraspConstructBridge<State, Construct>; ///< Constructions.
  Scan scan{enumerate, apply, rng};
  Constructor constructor{construct, rng};
  const auto type = neighborhood_type<State>();
  const auto objective = NeighborhoodObjectiveBridge<State, Score>::make(score);
  const auto c_scan = scan.c();
  const auto c_construct = constructor.c();
  const datamunge_optim_GraspOptions c_options{variable_neighborhood_options(options.local), options.alphas.data(),
                                              options.alphas.size(), options.adaptation_interval};
  datamunge_random_Source source = datamunge_random_source(&neighborhood_engine_next, &rng);
  datamunge_optim_GraspResult c{};
  const NeighborhoodGuard<datamunge_optim_GraspResult, &datamunge_optim_GraspResult_free> guard{&c};
  base::check(datamunge_optim_grasp_search(&type, &initial, &objective, &c_construct, &c_scan, relink, &c_options,
                                           &source, &c));
  std::vector<double> probabilities(c.alpha_probabilities, c.alpha_probabilities + c.alpha_count);
  return {neighborhood_take<State>(c.search), std::move(probabilities), c.constructions};
}

} // namespace detail

/// @brief Run GRASP with optional reactive construction probabilities.
///
/// The initial feasible state is scored once and locally improved. Subsequent
/// iterations construct a new state using the chosen alpha and descend from it.
/// Multiple alpha values with a positive adaptation interval enable reactive
/// GRASP. Selection weights are inverse powers of losses above the best
/// historical mean across used choices, scaled by their observed mean spread.
/// Unused alphas retain unit weight so they remain available. The interval uses
/// completed starts. Duplicate states consume budget. An empty construction
/// terminates the search. Callback exceptions propagate. Deterministic
/// callbacks replay within a build for a fixed seed.
/// @tparam State Copyable feasible state type.
/// @tparam Score Callable returning finite loss for const State&.
/// @tparam Construct Callable returning optional<State> from alpha and a local engine.
/// @tparam Enumerate Callable returning finite ordered moves from state, index and engine.
/// @tparam Apply Callable applying a typed move while preserving feasibility.
/// @param initial Feasible starting state, taken by value.
/// @param score Objective to minimize.
/// @param construct Randomized greedy constructor; grasp_choose() can select partial moves.
/// @param enumerate Local neighborhood generator.
/// @param apply Feasible move applicator.
/// @param options Budget, seed, neighborhood order and reactive controls.
/// @return Observed incumbent, call counts and final construction probabilities.
/// @throws std::invalid_argument Invalid budget, neighborhood count or alphas.
/// @throws std::domain_error Objective result is nonfinite.
/// @par Example
/// @code
/// const auto result = dm::optim::grasp_search(
///     2, [](int x) { return x*x; },
///     [](double, auto&) -> std::optional<int> { return 0; },
///     [](int, std::size_t, auto&) { return std::vector<int>{}; },
///     [](int& x, int m) { x += m; }, {{4}});
/// std::print("{}\n", result.search.best); // 0
/// @endcode
/// @par References
/// - Resende and Ribeiro (2016). Optimization by GRASP. https://doi.org/10.1007/978-1-4939-6530-4
/// @see grasp_choose(), path_relink(), iterated_local_search()
template <class State, class Score, class Construct, class Enumerate, class Apply>
GraspResult<State> grasp_search(State initial, Score&& score, Construct&& construct,
                               Enumerate&& enumerate, Apply&& apply, const GraspOptions& options = {}) {
  std::mt19937_64 rng(options.local.seed);
  return detail::grasp_run<State, std::remove_reference_t<Score>>(initial, score, construct, enumerate, apply,
                                                                  nullptr, options, rng);
}

/// @brief Run GRASP with forward path relinking into the best point from prior starts.
///
/// After each constructed state is locally optimized, a greedy path moves it
/// toward the previous incumbent. The same cap counts construction, descent,
/// and every scored path trial. Strictly distance-reducing moves are scored;
/// the descent endpoint is already scored and reused. The returned incumbent
/// can be on an intermediate path. Callbacks are responsible for feasibility
/// and their exceptions propagate. See grasp_search() for reactive alpha semantics.
/// @tparam State Copyable feasible state.
/// @tparam Score Objective accepting const State& and returning finite loss.
/// @tparam Construct Randomized greedy constructor returning optional<State>.
/// @tparam Enumerate Local move enumerator.
/// @tparam Apply Local move applicator.
/// @tparam Distance Nonnegative integral distance, with zero meaning equivalent.
/// @tparam Forward Generator of feasible toward-guide moves.
/// @tparam ApplyForward Path move applicator.
/// @param initial Feasible starting point.
/// @param score Objective to minimize.
/// @param construct Constructor forwarded alpha and engine.
/// @param enumerate Ordered local neighborhood generator.
/// @param apply Feasible local move applicator.
/// @param distance Distance to the guiding state.
/// @param forward Ordered path move generator given current state, guiding state and engine.
/// @param apply_forward Feasible path move applicator.
/// @param options Overall budget, seed and construction settings.
/// @return Best scored state and work counts.
/// @throws std::invalid_argument Invalid GRASP options.
/// @throws std::domain_error Objective returns nonfinite loss.
/// @par Example
/// @code
/// const auto result = dm::optim::grasp_path_relink(
///     0, [](int x) { return (x-1)*(x-1); },
///     [](double, auto&) -> std::optional<int> { return 2; },
///     [](int, std::size_t, auto&) { return std::vector<int>{}; },
///     [](int& x, int move) { x += move; },
///     [](int x, int y) { return std::size_t(std::abs(x-y)); },
///     [](int, int, auto&) { return std::vector{-1}; },
///     [](int& x, int move) { x += move; }, {{5}});
/// std::print("{}\n", result.search.best); // 1
/// @endcode
/// @par References
/// - Resende and Ribeiro (2016). Optimization by GRASP. https://doi.org/10.1007/978-1-4939-6530-4
/// @see grasp_search(), path_relink()
template <class State, class Score, class Construct, class Enumerate, class Apply,
          class Distance, class Forward, class ApplyForward>
GraspResult<State> grasp_path_relink(
    State initial, Score&& score, Construct&& construct, Enumerate&& enumerate, Apply&& apply,
    Distance&& distance, Forward&& forward, ApplyForward&& apply_forward, const GraspOptions& options = {}) {
  using D = std::remove_cvref_t<std::invoke_result_t<Distance&, const State&, const State&>>; ///< Distance type.
  static_assert(std::is_integral_v<D> && sizeof(D) <= sizeof(std::uint64_t),
                "grasp_path_relink requires an integral distance of at most 64 bits");
  using Follow = detail::PathRelinkFollow<State, std::remove_reference_t<Forward>>; ///< Moves toward a guide.
  using PathScan = detail::NeighborhoodScanBridge<State, Follow, std::remove_reference_t<ApplyForward>,
                                                  false>; ///< C path scan.
  using Metric = detail::PathRelinkDistanceBridge<State, std::remove_reference_t<Distance>>; ///< C distance.
  std::mt19937_64 rng(options.local.seed);
  Follow follow{forward};
  PathScan path{follow, apply_forward, rng};
  const datamunge_optim_GraspRelink relink{Metric::make(distance), path.c(),
                                           &detail::path_relink_set_guide<State, PathScan>};
  return detail::grasp_run<State, std::remove_reference_t<Score>>(initial, score, construct, enumerate, apply,
                                                                  &relink, options, rng);
}

} // namespace datamunge::optim
