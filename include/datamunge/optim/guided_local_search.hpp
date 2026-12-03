#pragma once

/// @file
/// @brief Budgeted guided local search with feature penalties.

#include <datamunge/optim/guided_local_search.h>
#include <datamunge/optim/variable_neighborhood_search.hpp>

#include <datamunge/base/alloc.h>

#include <cstddef>
#include <new>
#include <ranges>
#include <vector>

namespace datamunge::optim {

/// @brief Objective-call budget, seed and feature penalty strength.
/// @par Example
/// @code
/// const dm::optim::GuidedLocalOptions options{100, 7, 1.5};
/// @endcode
/// @see guided_local_search()
struct GuidedLocalOptions {
  std::size_t evaluations{1000}; ///< Positive call cap, including the start.
  std::uint64_t seed{42}; ///< Seed of the local engine provided to the move generator.
  double penalty_strength{1}; ///< Finite positive multiplier of the sum of active penalties.
};

/// @brief Best original objective value and final feature penalties.
/// @tparam State Copyable complete feasible state.
/// @par Example
/// @code
/// const dm::optim::GuidedLocalResult<int> result{{0, 0, 1, 0, dm::optim::NeighborhoodStop::budget}, {0}};
/// @endcode
/// @see guided_local_search()
template <class State>
struct GuidedLocalResult {
  NeighborhoodResult<State> search; ///< Best state under the original objective and work counts.
  std::vector<std::size_t> penalties; ///< Integer penalty count for each feature.
};

namespace detail {

/// @brief C features callback over a typed callable returning a range of feature indices (borrowed).
template <class State, class Features>
struct GuidedLocalFeaturesBridge {
  /// @brief Copies the active feature indices of a state into a datamunge_alloc() array.
  static datamunge_status active(void* user, const void* state, std::size_t** indices, std::size_t* count) {
    *indices = nullptr;
    *count = 0;
    return base::guard([&] {
      const auto found = std::invoke(*static_cast<Features*>(user), *static_cast<const State*>(state));
      const std::size_t n = static_cast<std::size_t>(std::ranges::size(found));
      if (n == 0) return;
      auto* out = static_cast<std::size_t*>(datamunge_alloc(n * sizeof(std::size_t)));
      if (!out) throw std::bad_alloc();
      std::size_t i = 0;
      for (const auto& index : found) out[i++] = static_cast<std::size_t>(index);
      *indices = out;
      *count = n;
    });
  }
  /// @brief The C features callback over @p fn.
  static datamunge_optim_GuidedLocalFeatures make(Features& fn) {
    return {&active, const_cast<void*>(static_cast<const void*>(std::addressof(fn)))};
  }
};

} // namespace detail

/// @brief Escape discrete local optima using penalties on costly active features.
///
/// Scan for first improvement in the augmented loss f + strength × sum of
/// active penalties. After a scan without improvement, increment the penalty
/// of every active feature tied for largest cost divided by one plus penalty.
/// Then rescan the same neighborhood. Empty neighborhoods or absent positive
/// utilities end the search. Each original objective callback counts once,
/// including repeated states. The returned incumbent minimizes the original
/// scored values. Callbacks own feasibility and propagate exceptions. Seeded
/// replay holds within a build for deterministic callbacks.
/// @tparam State Copyable complete state.
/// @tparam Score Callable returning finite loss for const State&.
/// @tparam Features Callable returning vector of unique zero-based feature indices for const State&.
/// @tparam Enumerate Callable returning finite ordered moves for state and engine.
/// @tparam Apply Callable applying a feasible typed move.
/// @param initial Feasible starting state, taken by value.
/// @param score Original loss to minimize.
/// @param costs Feature costs, each finite and nonnegative.
/// @param features Active features for a given state.
/// @param enumerate Ordered neighborhood generator.
/// @param apply Feasible move applicator.
/// @param options Budget, seed and penalty strength.
/// @return Incumbent and counts, plus final feature penalties.
/// @throws std::invalid_argument Invalid controls or duplicated/out-of-range feature indices.
/// @throws std::domain_error Objective returns a nonfinite value.
/// @par Example
/// @code
/// const auto result = dm::optim::guided_local_search(
///     1, [](int x) { return x*x; }, {1},
///     [](int x) { return x ? std::vector<std::size_t>{0} : std::vector<std::size_t>{}; },
///     [](int x, auto&) { return x ? std::vector{-1} : std::vector<int>{}; },
///     [](int& x, int m) { x += m; });
/// std::print("{}\n", result.search.best); // 0
/// @endcode
/// @par References
/// - Voudouris and Tsang (1999). https://doi.org/10.1016/S0377-2217(98)00099-X
/// @see neighborhood_search(), variable_neighborhood_search()
template <class State, class Score, class Features, class Enumerate, class Apply>
GuidedLocalResult<State> guided_local_search(
    State initial, Score&& score, const std::vector<double>& costs, Features&& features,
    Enumerate&& enumerate, Apply&& apply, const GuidedLocalOptions& options = {}) {
  using Scan = detail::NeighborhoodScanBridge<State, std::remove_reference_t<Enumerate>,
                                              std::remove_reference_t<Apply>, false>; ///< Ordered moves.
  using Active = detail::GuidedLocalFeaturesBridge<State, std::remove_reference_t<Features>>; ///< Features.
  std::mt19937_64 rng(options.seed);
  Scan scan{enumerate, apply, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_scan = scan.c();
  const auto c_features = Active::make(features);
  const datamunge_optim_GuidedLocalOptions c_options{options.evaluations, options.seed, options.penalty_strength};
  std::vector<std::size_t> penalties(costs.size());
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_guided_local_search(&type, &initial, &objective, costs.data(), costs.size(),
                                                  &c_features, &c_scan, &c_options, &source, &c,
                                                  penalties.data()));
  return {detail::neighborhood_take<State>(c), std::move(penalties)};
}

} // namespace datamunge::optim
