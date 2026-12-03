#pragma once

/// @file
/// @brief Stochastic diversification and quality-diversity reference-set relinking.

#include <datamunge/optim/path_relink.hpp>
#include <datamunge/optim/scatter_search.h>

namespace datamunge::optim {

/// @brief Reference-set sizes and work controls.
/// @par Example
/// @code
/// const dm::optim::ScatterSearchOptions options{200, 7, 8, 4, 6};
/// @endcode
/// @see scatter_search()
struct ScatterSearchOptions {
  std::size_t evaluations{1000}; ///< Positive cap counting diversification and relinking.
  std::uint64_t seed{42}; ///< Seed of the local engine.
  std::size_t reference_size{8}; ///< Positive total capacity of the reference set.
  std::size_t quality_size{4}; ///< Number of slots selected by loss, at least one.
  std::size_t diversification_batch{12}; ///< Positive random candidates generated per reference update.
};

namespace detail {

/// @brief C distance over a typed integral distance callable (borrowed): the magnitude is the distance
/// converted to std::uint64_t (the reference-set separation) and the flag marks negative distances.
template <class State, class Distance>
struct ScatterDistanceBridge {
  /// @brief Reports the distance as its unsigned conversion and sign.
  static datamunge_status measure(void* user, const void* from, const void* to, std::uint64_t* magnitude,
                                  int* negative) {
    return base::guard([&] {
      const auto d = std::invoke(*static_cast<Distance*>(user), *static_cast<const State*>(from),
                                 *static_cast<const State*>(to));
      using D = std::remove_cvref_t<decltype(d)>;
      *magnitude = static_cast<std::uint64_t>(d);
      if constexpr (std::is_signed_v<D>) *negative = d < 0 ? 1 : 0;
      else *negative = 0;
    });
  }
  /// @brief The C distance over @p fn.
  static datamunge_optim_PathRelinkDistance make(Distance& fn) {
    return {&measure, const_cast<void*>(static_cast<const void*>(std::addressof(fn)))};
  }
};

/// @brief C generator over a typed diversification callable (borrowing it and the engine).
template <class State, class Diversify>
struct ScatterDiversifyBridge {
  Diversify& diversify; ///< Stochastic generator.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs the generated state, if any, in C storage.
  static datamunge_status make(void* user, datamunge_random_Source*, void* state, int* has_state) {
    auto& b = *static_cast<ScatterDiversifyBridge*>(user);
    return base::guard([&] {
      auto point = std::invoke(b.diversify, b.rng);
      *has_state = 0;
      if (point) {
        ::new (state) State(std::move(*point));
        *has_state = 1;
      }
    });
  }
  /// @brief The C generator over this bridge.
  datamunge_optim_ScatterDiversify c() { return {&make, this}; }
};

} // namespace detail

/// @brief Combine quality and diversity references with forward relinking.
///
/// Each round generates feasible random candidates and refreshes the reference
/// set. Quality slots keep the smallest losses. Remaining slots maximize
/// minimum distance to the references already selected. Distinct reference
/// pairs then relink from the worse member toward the better one. The best
/// trial on each path competes for the next set. Duplicate states may be
/// evaluated and count against the common cap. If an entire round consumes
/// no evaluations, the search stops. The accepted count records path steps.
/// Callbacks are responsible for feasibility and propagate exceptions.
/// Deterministic callbacks replay within a build using the same seed.
/// @tparam State Copyable complete feasible state.
/// @tparam Score Callable returning finite loss for const State&.
/// @tparam Diversify Callable returning optional<State> from a local engine.
/// @tparam Distance Callable returning a nonnegative distance representable as size_t.
/// @tparam Enumerate Callable returning ordered forward moves for state, guide and engine.
/// @tparam Apply Callable applying a feasible move in place.
/// @param initial Feasible starting solution.
/// @param score Objective to minimize.
/// @param diversify Stochastic generator of new feasible solutions.
/// @param distance Integer distance, zero meaning equivalent members.
/// @param enumerate Forward move generator.
/// @param apply Feasible move applicator.
/// @param options Global evaluation cap, seed and reference-set sizes.
/// @return Best scored state and work counts.
/// @throws std::invalid_argument Invalid budget or reference-set sizes.
/// @throws std::domain_error Objective result is nonfinite.
/// @par Example
/// @code
/// const auto result = dm::optim::scatter_search(
///     2, [](int x) { return x*x; },
///     [](auto&) -> std::optional<int> { return 0; },
///     [](int x, int y) { return std::size_t(std::abs(x-y)); },
///     [](int, int, auto&) { return std::vector{-1}; },
///     [](int& x, int move) { x += move; }, {20});
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Glover, Laguna and Martí (2005), Principles of scatter search.
///   https://www.sciencedirect.com/science/article/pii/S0377221704005430
/// @see path_relink(), grasp_path_relink()
template <class State, class Score, class Diversify, class Distance, class Enumerate, class Apply>
NeighborhoodResult<State> scatter_search(State initial, Score&& score, Diversify&& diversify,
    Distance&& distance, Enumerate&& enumerate, Apply&& apply, const ScatterSearchOptions& options = {}) {
  using D = std::remove_cvref_t<std::invoke_result_t<Distance&, const State&, const State&>>; ///< Distance type.
  static_assert(std::is_integral_v<D> && sizeof(D) <= sizeof(std::uint64_t),
                "scatter_search requires an integral distance of at most 64 bits");
  using Follow = detail::PathRelinkFollow<State, std::remove_reference_t<Enumerate>>; ///< Moves toward a guide.
  using Forward = detail::NeighborhoodScanBridge<State, Follow, std::remove_reference_t<Apply>,
                                                 false>; ///< C path scan.
  using Metric = detail::ScatterDistanceBridge<State, std::remove_reference_t<Distance>>; ///< C distance.
  using Generator = detail::ScatterDiversifyBridge<State, std::remove_reference_t<Diversify>>; ///< C generator.
  std::mt19937_64 rng(options.seed);
  Follow follow{enumerate};
  Forward path{follow, apply, rng};
  Generator generator{diversify, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, std::remove_reference_t<Score>>::make(score);
  const auto c_distance = Metric::make(distance);
  const auto c_path = path.c();
  const auto c_diversify = generator.c();
  const datamunge_optim_ScatterSearchOptions c_options{options.evaluations, options.seed, options.reference_size,
                                                       options.quality_size, options.diversification_batch};
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_scatter_search(&type, &initial, &objective, &c_diversify, &c_distance, &c_path,
                                             &detail::path_relink_set_guide<State, Forward>, &c_options, &source,
                                             &c));
  return detail::neighborhood_take<State>(c);
}

} // namespace datamunge::optim
