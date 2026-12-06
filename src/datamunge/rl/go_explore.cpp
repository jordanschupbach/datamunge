/// @file go_explore.cpp
/// @brief Adapt the C++ random engine, caller callbacks and result containers to native Go-Explore.
#include <datamunge/rl/go_explore.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/go_explore.hpp>
#include <limits>

namespace datamunge::rl {

/// @brief Borrowed C++ callbacks and native-result conversion.
namespace {

/// @brief Adapt the original standard library distributions and caller environment.
struct Runtime {
  std::mt19937&                       rng;  ///< Original caller-owned random engine.
  const std::function<int(int, int)>& move; ///< Borrowed successor callback.

  /// @brief Preserve the original discrete distribution and its engine consumption.
  static datamunge_status select(void* user, datamunge_cvec_f64 weights, int32_t* state) {
    auto& runtime = *static_cast<Runtime*>(user);
#if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE == 15
    // Match this libstdc++ implementation's double adaptor and ordered cumulative sums.
    const double unit =
        std::generate_canonical<double, std::numeric_limits<double>::digits>(runtime.rng);
    *state = datamunge_rl_go_explore_select_unit(weights, unit);
    return DATAMUNGE_OK;
#else
    return base::guard([&] {
      *state =
          std::discrete_distribution<int>(weights.data, weights.data + weights.size)(runtime.rng);
    });
#endif
  }

  /// @brief Advance the raw engine once for an exploratory action.
  static std::uint32_t draw(void* user) {
    return static_cast<std::uint32_t>(static_cast<Runtime*>(user)->rng());
  }

  /// @brief Invoke the original environment callback and preserve any exception.
  static datamunge_status transition(void* user, int32_t state, int32_t action, int32_t* next) {
    return base::guard([&] { *next = static_cast<Runtime*>(user)->move(state, action); });
  }
};

/// @brief Release a native archive even when a C++ result allocation throws.
struct Archive {
  datamunge_rl_GoExploreResult result{}; ///< Owned native archive.

  /// @brief Release native archive storage.
  ~Archive() { datamunge_rl_GoExploreResult_free(&result); }
};

/// @brief Split a packed native result into the C++ API's owning rows.
std::vector<std::vector<int>> rows(const int32_t* data, std::size_t count, std::size_t columns) {
  std::vector<std::vector<int>> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    result.emplace_back(data + i * columns, data + (i + 1) * columns);
  return result;
}

} // namespace

GoExploreResult go_explore(
    int                                 states,
    int                                 actions,
    int                                 start,
    int                                 goal,
    int                                 rounds,
    int                                 burst,
    std::mt19937&                       rng,
    const std::function<int(int, int)>& move) {
  Runtime                               runtime{rng, move};
  const datamunge_rl_GoExploreCallbacks callbacks{
      &runtime, Runtime::select, Runtime::draw, move ? Runtime::transition : nullptr};
  Archive archive;
  base::check(datamunge_rl_go_explore(
      {states, actions, start, goal, rounds, burst}, &callbacks, &archive.result));

  const auto&     native = archive.result;
  GoExploreResult result;
  result.paths.resize(native.states);
  for (std::size_t i = 0; i < native.states; ++i) {
    const auto& path = native.paths[i];
    if (path.occupied) {
      auto& copy = result.paths[i].emplace();
      if (path.length)
        copy.assign(path.actions, path.actions + path.length);
    }
  }
  result.edges = rows(native.edges, native.states, static_cast<std::size_t>(actions));
  result.trace =
      rows(native.trace, static_cast<std::size_t>(rounds), static_cast<std::size_t>(burst) + 1);
  result.coverage.assign(native.coverage, native.coverage + rounds);
  result.first_goal_round = native.first_goal_round;
  return result;
}

std::vector<int> observed_recovery_actions(std::span<const std::vector<int>> edges, int goal) {
  std::vector<datamunge_cvec_i32> rows;
  rows.reserve(edges.size());
  for (const auto& row : edges)
    rows.push_back(base::cview(row));
  std::vector<int> labels(edges.size());
  base::check(
      datamunge_rl_observed_recovery_actions(rows.data(), rows.size(), goal, base::view(labels)));
  return labels;
}

} // namespace datamunge::rl
