#pragma once

/// @file
/// @brief Typed MAP-Elites and novelty search with optional local competition.

#include <datamunge/optim/nsga2.hpp>
#include <datamunge/optim/quality_diversity_search.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <type_traits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::optim {

/// @brief Budget and behavior-cell count for typed MAP-Elites.
/// @par Example
/// @code
/// const dm::optim::MapElitesOptions options{100, 7, 12, 8};
/// @endcode
/// @see map_elites_search()
struct MapElitesOptions {
  std::size_t evaluations{1000}; ///< Positive budget, counting all scored candidates.
  std::uint64_t seed{42}; ///< Local seed for generation, parent choice and mutation.
  std::size_t cells{64}; ///< Number of behavior cells, at least one.
  std::size_t initial_samples{16}; ///< Positive count of initial random states.
};

/// @brief One occupied behavior cell and its earliest best candidate.
/// @tparam State Copyable complete state.
/// @par Example
/// @code
/// const dm::optim::MapElite<int> elite{2, 1, 0};
/// @endcode
/// @see MapElitesResult
template <class State>
struct MapElite {
  State state; ///< Retained candidate.
  double loss; ///< Finite objective loss at the candidate.
  std::size_t evaluation; ///< Zero-based evaluation index.
};

/// @brief Typed behavior grid and best observed cell.
/// @tparam State Copyable feasible state.
/// @par Example
/// @code
/// const dm::optim::MapElitesResult<int> run;
/// std::print("{}\n", run.evaluations); // 0
/// @endcode
/// @see map_elites_search()
template <class State>
struct MapElitesResult {
  std::vector<std::optional<MapElite<State>>> cells; ///< Owned elites in behavior-cell order.
  std::size_t evaluations{}; ///< Actual score calls.
  std::size_t best_cell{}; ///< Index of the cell holding the overall incumbent.
};

namespace detail {

/// @brief Raw words of the search's std::mt19937_64 for the C samplers (same engine, same stream).
inline datamunge_status qd_engine_next(void* engine, std::uint64_t* out) {
  *out = (*static_cast<std::mt19937_64*>(engine))();
  return DATAMUNGE_OK;
}

/// @brief Copy-constructs a T into raw C storage (exceptions cross via base::guard).
template <class T>
datamunge_status qd_copy(void*, void* dst, const void* src) {
  return base::guard([&] { ::new (dst) T(*static_cast<const T*>(src)); });
}

/// @brief Destroys a T in C storage.
template <class T>
void qd_destroy(void*, void* object) {
  static_cast<T*>(object)->~T();
}

/// @brief The C type description of T.
template <class T>
datamunge_optim_QDType qd_type() {
  return {sizeof(T), alignof(T), &qd_copy<T>, &qd_destroy<T>, nullptr};
}

/// @brief Releases a C result on scope exit.
template <class R, void (*Free)(R*)>
struct QDGuard {
  R* result; ///< The owned result.
  ~QDGuard() { Free(result); }
};

/// @brief C callbacks over the typed MAP-Elites callables (borrowing them and the engine).
template <class State, class Generate, class Mutate, class Score, class Cell>
struct MapElitesBridge {
  Generate& generate; ///< Initial-state generator.
  Mutate& mutate; ///< In-place mutation.
  Score& score; ///< Loss.
  Cell& cell; ///< Behavior cell.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs a generated state in C storage.
  static datamunge_status generate_state(void* user, datamunge_random_Source*, void* state) {
    auto& b = *static_cast<MapElitesBridge*>(user);
    return base::guard([&] { ::new (state) State(std::invoke(b.generate, b.rng)); });
  }
  /// @brief Mutates a state in place.
  static datamunge_status mutate_state(void* user, void* state, datamunge_random_Source*) {
    auto& b = *static_cast<MapElitesBridge*>(user);
    return base::guard([&] { std::invoke(b.mutate, *static_cast<State*>(state), b.rng); });
  }
  /// @brief Scores a state.
  static datamunge_status score_state(void* user, const void* state, double* loss) {
    auto& b = *static_cast<MapElitesBridge*>(user);
    return base::guard([&] {
      const double value = std::invoke(b.score, *static_cast<const State*>(state));
      *loss = value;
    });
  }
  /// @brief The behavior cell of a state.
  static datamunge_status cell_of(void* user, const void* state, std::size_t* index) {
    auto& b = *static_cast<MapElitesBridge*>(user);
    return base::guard([&] { *index = static_cast<std::size_t>(std::invoke(b.cell, *static_cast<const State*>(state))); });
  }
};

/// @brief C callbacks over the typed novelty-search callables (borrowing them and the engine).
template <class State, class Behavior, class Generate, class Mutate, class Score, class Describe, class Distance>
struct NoveltyBridge {
  Generate& generate; ///< Initial-state generator.
  Mutate& mutate; ///< In-place mutation.
  Score& score; ///< Loss.
  Describe& describe; ///< Behavior descriptor.
  Distance& distance; ///< Behavioral distance.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs a generated state in C storage.
  static datamunge_status generate_state(void* user, datamunge_random_Source*, void* state) {
    auto& b = *static_cast<NoveltyBridge*>(user);
    return base::guard([&] { ::new (state) State(std::invoke(b.generate, b.rng)); });
  }
  /// @brief Mutates a state in place.
  static datamunge_status mutate_state(void* user, void* state, datamunge_random_Source*) {
    auto& b = *static_cast<NoveltyBridge*>(user);
    return base::guard([&] { std::invoke(b.mutate, *static_cast<State*>(state), b.rng); });
  }
  /// @brief Scores a state.
  static datamunge_status score_state(void* user, const void* state, double* loss) {
    auto& b = *static_cast<NoveltyBridge*>(user);
    return base::guard([&] {
      const double value = std::invoke(b.score, *static_cast<const State*>(state));
      *loss = value;
    });
  }
  /// @brief Constructs the descriptor of a state in C storage.
  static datamunge_status describe_state(void* user, const void* state, void* behavior) {
    auto& b = *static_cast<NoveltyBridge*>(user);
    return base::guard([&] { ::new (behavior) Behavior(std::invoke(b.describe, *static_cast<const State*>(state))); });
  }
  /// @brief Distance between two descriptors.
  static datamunge_status distance_between(void* user, const void* x, const void* y, double* out) {
    auto& b = *static_cast<NoveltyBridge*>(user);
    return base::guard([&] {
      const double value =
          std::invoke(b.distance, *static_cast<const Behavior*>(x), *static_cast<const Behavior*>(y));
      *out = value;
    });
  }
};

} // namespace detail

/// @brief Fill behavior cells by mutation of uniformly chosen occupied elites.
///
/// The generator supplies the initial population. Thereafter choose one
/// occupied cell uniformly, copy its elite and mutate the copy. A candidate
/// displaces an incumbent only on strict improvement in the same cell.
/// Every valid trial counts, including repeated states. The caller is
/// responsible for feasibility and behavioral discretization. Exceptions
/// propagate. Seeded replay holds for deterministic callbacks within a build.
/// @tparam Generate Callable returning a complete feasible state from a local engine.
/// @tparam Mutate Callable updating a state in place using the local engine.
/// @tparam Score Callable returning a finite loss for const State&.
/// @tparam Cell Callable returning a zero-based integer cell for const State&.
/// @param generate Feasible state generator.
/// @param mutate Mutation callback preserving feasibility.
/// @param score Quality to minimize within each cell.
/// @param cell Behavior callback mapping a state to a cell in the configured grid.
/// @param options Budget, seed and behavior grid limits.
/// @return Owned cells, overall incumbent cell and exact objective-call count.
/// @throws std::invalid_argument Invalid controls or out-of-range cell.
/// @throws std::domain_error Objective result is nonfinite.
/// @par Example
/// @code
/// const auto run = dm::optim::map_elites_search(
///     [](auto&) { return 1; }, [](int& x, auto&) { x = 0; },
///     [](int x) { return x*x; }, [](int x) { return std::size_t(x); },
///     {4, 7, 2, 1});
/// std::print("{}\n", run.best_cell); // 0
/// @endcode
/// @par References
/// - Mouret and Clune (2015), Illuminating search spaces by mapping elites.
///   https://arxiv.org/abs/1504.04909
/// @see novelty_search(), dm::rl::MapElites
template <class Generate, class Mutate, class Score, class Cell>
auto map_elites_search(Generate&& generate, Mutate&& mutate, Score&& score, Cell&& cell,
                       const MapElitesOptions& options = {}) {
  using State = std::remove_cvref_t<std::invoke_result_t<Generate&, std::mt19937_64&>>; ///< Candidate type.
  if (options.evaluations == 0 || options.cells == 0 || options.initial_samples == 0) {
    throw std::invalid_argument("Invalid MAP-Elites options");
  }

  std::mt19937_64 rng(options.seed);
  detail::MapElitesBridge<State, Generate, Mutate, Score, Cell> bridge{generate, mutate, score, cell, rng};
  const auto type = detail::qd_type<State>();
  const datamunge_optim_MapElitesCallbacks callbacks{&decltype(bridge)::generate_state, &decltype(bridge)::mutate_state,
                                                     &decltype(bridge)::score_state, &decltype(bridge)::cell_of,
                                                     &bridge};
  const datamunge_optim_MapElitesOptions c_options{options.evaluations, options.seed, options.cells,
                                                   options.initial_samples};
  datamunge_random_Source source = datamunge_random_source(&detail::qd_engine_next, &rng);
  MapElitesResult<State> result;
  result.cells.resize(options.cells);
  datamunge_optim_MapElitesResult c{};
  const detail::QDGuard<datamunge_optim_MapElitesResult, &datamunge_optim_MapElitesResult_free> guard{&c};
  base::check(datamunge_optim_map_elites_search(&type, &callbacks, &c_options, &source, &c));
  for (std::size_t i = 0; i < c.cells; ++i)
    if (c.states[i])
      result.cells[i].emplace(MapElite<State>{std::move(*static_cast<State*>(c.states[i])), c.losses[i], c.evaluation[i]});
  result.evaluations = c.evaluations;
  result.best_cell = c.best_cell;
  return result;
}

/// @brief Budget, neighbor count and novelty archive admission settings.
/// @par Example
/// @code
/// dm::optim::NoveltyOptions options;
/// options.local_competition = true;
/// @endcode
/// @see novelty_search()
struct NoveltyOptions {
  std::size_t evaluations{1000}; ///< Positive call budget, including initialization and repeats.
  std::uint64_t seed{42}; ///< Local seed for mutation and archive admission.
  std::size_t population{24}; ///< Number of surviving parents, at least two.
  std::size_t neighbors{8}; ///< Positive number of nearest behavioral references.
  std::size_t archive_capacity{256}; ///< Maximum archive entries; zero disables the archive.
  double archive_probability{0.1}; ///< Independent admission probability per trial in [0,1].
  bool local_competition{false}; ///< Select by Pareto rank on novelty and fraction of local wins.
};

/// @brief Objective incumbent and observed archive size.
/// @tparam State Copyable feasible state.
/// @par Example
/// @code
/// const dm::optim::NoveltyResult<int> result{0, 0, 100, 20};
/// @endcode
/// @see novelty_search()
template <class State>
struct NoveltyResult {
  State best; ///< Earliest highest-quality scored state.
  double loss; ///< Original observed loss of best.
  std::size_t evaluations; ///< Actual quality evaluations.
  std::size_t archive_size; ///< Number of retained behavioral records.
};



/// @brief Evolve toward behavioral novelty, optionally competing on local quality.
///
/// Novelty is the mean distance to the nearest active or archived behavioral
/// references, excluding a candidate's own record. The bounded archive admits
/// candidates randomly and evicts oldest first. Ordinary novelty selection
/// compares only novelty. Local competition uses nondominated sorting on
/// novelty and the fraction of neighbors beaten on quality. Both modes
/// retain a separate best observed quality. Mutations are applied to owned
/// copies. Every generated state is scored once and counted, including
/// duplicates or an incomplete last cohort. Callback exceptions propagate.
/// @tparam Generate Callable generating a complete feasible state from the local engine.
/// @tparam Mutate Callable mutating a state in place.
/// @tparam Score Callable scoring an immutable state.
/// @tparam Describe Callable returning a copyable behavior descriptor.
/// @tparam Distance Callable returning finite nonnegative distance between descriptors.
/// @param generate Feasible initial-state generator.
/// @param mutate Feasible typed mutation, borrowing the engine.
/// @param score Finite quality objective, minimized.
/// @param describe Map a state to an owned descriptor.
/// @param distance Behavioral dissimilarity, zero for identical behaviors.
/// @param options Work, seed, archive and competition settings.
/// @return Owned quality incumbent and observed work, including archive size.
/// @throws std::invalid_argument Invalid controls.
/// @throws std::domain_error Nonfinite loss or invalid behavioral distance.
/// @par Example
/// @code
/// const auto run = dm::optim::novelty_search(
///     [](auto&) { return 1; }, [](int& x, auto&) { x = 0; },
///     [](int x) { return x*x; }, [](int x) { return x; },
///     [](int a, int b) { return std::abs(a-b); }, {8, 7, 3});
/// std::print("{}\n", run.best); // 0
/// @endcode
/// @par References
/// - Lehman and Stanley (2011). https://doi.org/10.1162/EVCO_a_00025
/// - Lehman and Stanley (2011), Evolving a diversity of virtual creatures through novelty search and local competition.
/// @see map_elites_search(), NSGA2
template <class Generate, class Mutate, class Score, class Describe, class Distance>
auto novelty_search(Generate&& generate, Mutate&& mutate, Score&& score,
                    Describe&& describe, Distance&& distance, const NoveltyOptions& options = {}) {
  using State = std::remove_cvref_t<std::invoke_result_t<Generate&, std::mt19937_64&>>; ///< Candidate type.
  using Behavior = std::remove_cvref_t<std::invoke_result_t<Describe&, const State&>>; ///< Descriptor type.
  if (options.evaluations == 0 || options.population < 2 || options.neighbors == 0 ||
      !(options.archive_probability >= 0 && options.archive_probability <= 1)) {
    throw std::invalid_argument("Invalid novelty search controls");
  }

  std::mt19937_64 rng(options.seed);
  detail::NoveltyBridge<State, Behavior, Generate, Mutate, Score, Describe, Distance> bridge{
      generate, mutate, score, describe, distance, rng};
  using Bridge = decltype(bridge);
  const auto state_type = detail::qd_type<State>();
  const auto behavior_type = detail::qd_type<Behavior>();
  const datamunge_optim_NoveltyCallbacks callbacks{&Bridge::generate_state, &Bridge::mutate_state,
                                                   &Bridge::score_state, &Bridge::describe_state,
                                                   &Bridge::distance_between, &bridge};
  const datamunge_optim_NoveltyOptions c_options{options.evaluations, options.seed, options.population,
                                                 options.neighbors, options.archive_capacity,
                                                 options.archive_probability, options.local_competition ? 1 : 0};
  datamunge_random_Source source = datamunge_random_source(&detail::qd_engine_next, &rng);
  datamunge_optim_NoveltyResult c{};
  const detail::QDGuard<datamunge_optim_NoveltyResult, &datamunge_optim_NoveltyResult_free> guard{&c};
  base::check(datamunge_optim_novelty_search(&state_type, &behavior_type, &callbacks, &c_options, &source, &c));
  return NoveltyResult<State>{std::move(*static_cast<State*>(c.best)), c.loss, c.evaluations, c.archive_size};
}

} // namespace datamunge::optim
