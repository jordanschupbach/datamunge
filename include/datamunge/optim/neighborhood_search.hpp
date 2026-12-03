#pragma once

/// @file
/// @brief Typed, budgeted single-trajectory search over discrete neighborhoods.

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/neighborhood_search.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace datamunge::optim {

/// @brief Acceptance rules for discrete neighborhood search.
/// @par Example
/// @code
/// const auto rule = dm::optim::NeighborhoodAcceptance::annealing;
/// @endcode
/// @see neighborhood_search()
enum class NeighborhoodAcceptance {
  improving,  ///< Accept strictly improving moves.
  annealing,  ///< Metropolis acceptance with geometric cooling.
  threshold,  ///< Accept losses within a decreasing threshold of the current loss.
  record,     ///< Accept losses within a fixed tolerance of the best loss.
  deluge,     ///< Accept losses at or below a linearly decreasing water level.
  extended_deluge, ///< Accept improvements or losses under a level scheduled to a target.
  late        ///< Accept non-worsening moves or moves below the older loss in a ring buffer.
};

/// @brief Reason a discrete search stops.
/// @par Example
/// @code
/// const auto reason = dm::optim::NeighborhoodStop::budget;
/// @endcode
/// @see NeighborhoodResult
enum class NeighborhoodStop {
  budget,          ///< The objective-call budget, including the start, was exhausted.
  no_move          ///< No proposal, admissible move, or local improvement remained.
};

/// @brief Controls for the selected discrete acceptance rule.
/// @par Example
/// @code
/// dm::optim::NeighborhoodSearchOptions options;
/// options.acceptance = dm::optim::NeighborhoodAcceptance::late;
/// options.history_length = 20;
/// @endcode
/// @see neighborhood_search()
struct NeighborhoodSearchOptions {
  std::size_t evaluations{1000}; ///< Positive objective-call cap, including initialization.
  std::uint64_t seed{42}; ///< Seed of the local mt19937_64 used by proposals and acceptance.
  NeighborhoodAcceptance acceptance{NeighborhoodAcceptance::improving}; ///< Acceptance rule.
  double initial_temperature{1}; ///< Positive initial Metropolis temperature, in loss units.
  double cooling{0.99}; ///< Multiplicative temperature or threshold factor in (0, 1].
  double tolerance{0}; ///< Nonnegative initial threshold or constant record tolerance.
  double initial_level{0}; ///< Initial water level for classical deluge, in loss units.
  double target_level{0}; ///< Extended deluge target; must be finite and at most the start loss.
  double rain_speed{0.01}; ///< Nonnegative reduction of the water level per proposal.
  std::size_t history_length{16}; ///< Positive late-acceptance window in objective calls.
};

/// @brief Owned summary of a discrete neighborhood search.
/// @tparam State Type representing a complete feasible state.
/// @par Example
/// @code
/// const dm::optim::NeighborhoodResult<int> result{0, 0.0, 1, 0,
///     dm::optim::NeighborhoodStop::budget};
/// @endcode
/// @see neighborhood_search()
template <class State>
struct NeighborhoodResult {
  State best; ///< Earliest state having the lowest observed loss.
  double value; ///< Objective value already evaluated at best.
  std::size_t evaluations; ///< Actual score calls, including the start and duplicates.
  std::size_t accepted; ///< Number of accepted proposals.
  NeighborhoodStop stop; ///< Observed stop reason.
};

namespace detail {

/// @brief The C controls of @p options.
/// @param options Search configuration.
/// @return The same controls for the C API.
inline datamunge_optim_NeighborhoodSearchOptions neighborhood_options(const NeighborhoodSearchOptions& options) {
  return {options.evaluations, options.seed,
          static_cast<datamunge_optim_NeighborhoodAcceptance>(options.acceptance), options.initial_temperature,
          options.cooling, options.tolerance, options.initial_level, options.target_level, options.rain_speed,
          options.history_length};
}

/// @brief Validate the common budget and selected rule's controls.
/// @param options Search configuration.
/// @throws std::invalid_argument Invalid controls or unknown acceptance rule.
inline void validate_neighborhood(const NeighborhoodSearchOptions& options) {
  const auto c_options = neighborhood_options(options);
  base::check(datamunge_optim_neighborhood_validate(&c_options));
}

/// @brief Raw words of a search's std::mt19937_64 for the C samplers (same engine, same stream).
inline datamunge_status neighborhood_engine_next(void* engine, std::uint64_t* out) {
  *out = (*static_cast<std::mt19937_64*>(engine))();
  return DATAMUNGE_OK;
}

/// @brief Copy-constructs a T into raw C storage (exceptions cross via base::guard).
template <class T>
datamunge_status neighborhood_copy(void*, void* dst, const void* src) {
  return base::guard([&] { ::new (dst) T(*static_cast<const T*>(src)); });
}

/// @brief Destroys a T in C storage.
template <class T>
void neighborhood_destroy(void*, void* object) {
  static_cast<T*>(object)->~T();
}

/// @brief The C object type of T.
template <class T>
datamunge_optim_ObjectType neighborhood_type() {
  return {sizeof(T), alignof(T), &neighborhood_copy<T>, &neighborhood_destroy<T>, nullptr};
}

/// @brief Releases a C result on scope exit.
template <class R, void (*Free)(R*)>
struct NeighborhoodGuard {
  R* result; ///< The owned result.
  ~NeighborhoodGuard() { Free(result); }
};

/// @brief The C objective over a typed loss callable (borrowed).
template <class State, class Score>
struct NeighborhoodObjectiveBridge {
  /// @brief Scores a state.
  static datamunge_status score_state(void* user, const void* state, double* loss) {
    return base::guard([&] {
      const double value = std::invoke(*static_cast<Score*>(user), *static_cast<const State*>(state));
      *loss = value;
    });
  }
  /// @brief The C objective over @p fn.
  static datamunge_optim_NeighborhoodObjective make(Score& fn) {
    return {&score_state, const_cast<void*>(static_cast<const void*>(std::addressof(fn)))};
  }
};

/// @brief Result type of a proposal callable, with or without a neighborhood index.
template <class State, class Propose, bool Indexed>
struct NeighborhoodProposed {
  using type = std::invoke_result_t<Propose&, const State&, std::mt19937_64&>; ///< Optional-like move.
};

/// @brief Result type of an indexed proposal callable.
template <class State, class Propose>
struct NeighborhoodProposed<State, Propose, true> {
  using type = std::invoke_result_t<Propose&, const State&, std::size_t, std::mt19937_64&>; ///< Optional-like move.
};

/// @brief C proposal over typed propose and apply callables (borrowing them and the engine).
template <class State, class Propose, class Apply, bool Indexed>
struct NeighborhoodProposalBridge {
  using Proposed = typename NeighborhoodProposed<State, Propose, Indexed>::type; ///< Optional-like result.
  using Move = std::remove_cvref_t<decltype(*std::declval<Proposed&>())>; ///< Typed move.
  Propose& propose; ///< Proposal generator.
  Apply& apply; ///< Move applicator.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Constructs the proposed move, if any, in C storage.
  static datamunge_status propose_move(void* user, const void* state, std::size_t index, datamunge_random_Source*,
                                       void* move, int* has_move) {
    auto& b = *static_cast<NeighborhoodProposalBridge*>(user);
    return base::guard([&] {
      const State& s = *static_cast<const State*>(state);
      auto proposed = [&]() -> Proposed {
        if constexpr (Indexed) return std::invoke(b.propose, s, index, b.rng);
        else return std::invoke(b.propose, s, b.rng);
      }();
      *has_move = 0;
      if (proposed) {
        ::new (move) Move(std::move(*proposed));
        *has_move = 1;
      }
    });
  }
  /// @brief Applies a proposed move (owned by the search) to a state.
  static datamunge_status apply_move(void* user, void* state, const void* move) {
    auto& b = *static_cast<NeighborhoodProposalBridge*>(user);
    return base::guard([&] { std::invoke(b.apply, *static_cast<State*>(state), *static_cast<Move*>(const_cast<void*>(move))); });
  }
  /// @brief The C proposal over this bridge.
  datamunge_optim_NeighborhoodProposal c() {
    return {neighborhood_type<Move>(), &propose_move, &apply_move, this};
  }
};

/// @brief begin() of a range as a range-based for statement finds it.
template <class R>
auto neighborhood_begin(R& range) {
  using std::begin;
  return begin(range);
}

/// @brief end() of a range as a range-based for statement finds it.
template <class R>
auto neighborhood_end(R& range) {
  using std::end;
  return end(range);
}

/// @brief An open scan: the enumerated range, kept alive, and its position.
template <class Range>
struct NeighborhoodCursor {
  Range range; ///< The enumerated range (or a reference to it).
  decltype(neighborhood_begin(std::declval<std::remove_reference_t<Range>&>())) it; ///< Current position.
  decltype(neighborhood_end(std::declval<std::remove_reference_t<Range>&>())) last; ///< End.
  bool started{false}; ///< Whether the first element was reached.
  using Reference = decltype(*it); ///< Dereferenced element.
  using Move = std::remove_cvref_t<Reference>; ///< Typed move.
  std::optional<Move> held; ///< The current element when dereferencing yields a temporary.

  /// @brief Opens the range produced by @p make.
  template <class F>
  explicit NeighborhoodCursor(F&& make)
      : range(std::forward<F>(make)()), it(neighborhood_begin(range)), last(neighborhood_end(range)) {}
};

/// @brief Result type of an enumeration callable, with or without a neighborhood index.
template <class State, class Enumerate, bool Indexed>
struct NeighborhoodEnumerated {
  using type = std::invoke_result_t<Enumerate&, const State&, std::mt19937_64&>; ///< Move range.
};

/// @brief Result type of an indexed enumeration callable.
template <class State, class Enumerate>
struct NeighborhoodEnumerated<State, Enumerate, true> {
  using type = std::invoke_result_t<Enumerate&, const State&, std::size_t, std::mt19937_64&>; ///< Move range.
};

/// @brief C scan over typed enumerate and apply callables (borrowing them and the engine).
template <class State, class Enumerate, class Apply, bool Indexed>
struct NeighborhoodScanBridge {
  using Range = typename NeighborhoodEnumerated<State, Enumerate, Indexed>::type; ///< Enumerated range.
  using Cursor = NeighborhoodCursor<Range>; ///< Open scan.
  using Move = typename Cursor::Move; ///< Typed move.
  Enumerate& enumerate; ///< Ordered move generator.
  Apply& apply; ///< Move applicator.
  std::mt19937_64& rng; ///< The search engine.

  /// @brief Enumerates the moves of a state.
  static datamunge_status open(void* user, const void* state, std::size_t index, datamunge_random_Source*,
                               void** cursor) {
    auto& b = *static_cast<NeighborhoodScanBridge*>(user);
    *cursor = nullptr;
    return base::guard([&] {
      const State& s = *static_cast<const State*>(state);
      *cursor = new Cursor([&]() -> Range {
        if constexpr (Indexed) return std::invoke(b.enumerate, s, index, b.rng);
        else return std::invoke(b.enumerate, s, b.rng);
      });
    });
  }
  /// @brief Advances like a range-based for statement and lends the current move.
  static datamunge_status next(void*, void* cursor, const void** move) {
    return base::guard([&] {
      auto& c = *static_cast<Cursor*>(cursor);
      if (c.started) ++c.it;
      c.started = true;
      if (!(c.it != c.last)) {
        *move = nullptr;
        return;
      }
      if constexpr (std::is_lvalue_reference_v<typename Cursor::Reference>) {
        *move = std::addressof(*c.it);
      } else {
        c.held.reset();
        c.held.emplace(*c.it);
        *move = std::addressof(*c.held);
      }
    });
  }
  /// @brief Destroys an open scan.
  static void close(void*, void* cursor) { delete static_cast<Cursor*>(cursor); }
  /// @brief Applies a lent move to a state.
  static datamunge_status apply_move(void* user, void* state, const void* move) {
    auto& b = *static_cast<NeighborhoodScanBridge*>(user);
    return base::guard([&] { std::invoke(b.apply, *static_cast<State*>(state), *static_cast<const Move*>(move)); });
  }
  /// @brief The C scan over this bridge.
  datamunge_optim_NeighborhoodScan c() { return {&open, &next, &close, &apply_move, this}; }
};

/// @brief Moves the C result into a typed result.
template <class State>
NeighborhoodResult<State> neighborhood_take(datamunge_optim_NeighborhoodResult& c) {
  return {std::move(*static_cast<State*>(c.best)), c.value, c.evaluations, c.accepted,
          static_cast<NeighborhoodStop>(c.stop)};
}

} // namespace detail

/// @brief Minimize a discrete objective using typed feasible moves.
///
/// The initial state is scored once. Each proposed move is applied to a copy
/// of the current state and scored once, including duplicates. The optional
/// move may be empty to terminate. Improving-only search accepts strict
/// improvements. The other policies also support sideways or worsening moves.
/// Callbacks are responsible for feasibility and their exceptions propagate.
/// Seeded replay holds within a build for deterministic callbacks.
/// @tparam State Copyable complete state type.
/// @tparam Score Callable returning a finite loss for const State&.
/// @tparam Propose Callable returning std::optional<Move> from const State& and std::mt19937_64&.
/// @tparam Apply Callable applying const Move& to State& in place.
/// @param initial Valid starting state, taken by value.
/// @param score Objective to minimize, invoked for feasible const states.
/// @param propose Proposal generator with borrowed state and engine.
/// @param apply Move applicator responsible for preserving feasibility.
/// @param options Evaluation cap and acceptance controls (defaults to strict improvement).
/// @return Owned best state, observed loss and work counts.
/// @throws std::invalid_argument Invalid controls or extended deluge target above the starting loss.
/// @throws std::domain_error The score callback returns a nonfinite loss.
/// @par Example
/// @code
/// const auto result = dm::optim::neighborhood_search(
///     4, [](int x) { return x * x; },
///     [](int x, auto&) -> std::optional<int> { if (x > 0) return -1; return {}; },
///     [](int& x, int move) { x += move; });
/// std::print("{}\n", result.best); // 0
/// @endcode
/// @par References
/// - Kirkpatrick, Gelatt and Vecchi (1983). https://doi.org/10.1126/science.220.4598.671
/// - Dueck and Scheuer (1990). https://doi.org/10.1016/0021-9991(90)90201-B
/// - Dueck (1993). https://doi.org/10.1006/jcph.1993.1010
/// - Burke, Bykov, Newall and Petrović (2003). https://doi.org/10.2298/YJOR0302139B
/// - Burke and Bykov (2017). https://doi.org/10.1016/j.ejor.2016.07.012
/// @see NeighborhoodSearchOptions, NeighborhoodResult
template <class State, class Score, class Propose, class Apply>
NeighborhoodResult<State> neighborhood_search(
    State initial, Score&& score, Propose&& propose, Apply&& apply,
    const NeighborhoodSearchOptions& options = {}) {
  using ScoreT = std::remove_reference_t<Score>; ///< Borrowed objective.
  using Bridge = detail::NeighborhoodProposalBridge<State, std::remove_reference_t<Propose>,
                                                    std::remove_reference_t<Apply>, false>; ///< Moves.
  std::mt19937_64 rng(options.seed);
  Bridge bridge{propose, apply, rng};
  const auto type = detail::neighborhood_type<State>();
  const auto objective = detail::NeighborhoodObjectiveBridge<State, ScoreT>::make(score);
  const auto proposal = bridge.c();
  const auto c_options = detail::neighborhood_options(options);
  datamunge_random_Source source = datamunge_random_source(&detail::neighborhood_engine_next, &rng);
  datamunge_optim_NeighborhoodResult c{};
  const detail::NeighborhoodGuard<datamunge_optim_NeighborhoodResult, &datamunge_optim_NeighborhoodResult_free> guard{&c};
  base::check(datamunge_optim_neighborhood_search(&type, &initial, &objective, &proposal, &c_options, &source, &c));
  return detail::neighborhood_take<State>(c);
}

} // namespace datamunge::optim
