/// @file search_more.cpp
/// @brief C++ adapter for native corridor-jump A*.
#include <datamunge/algorithms/search_more.h>

#include <datamunge/algorithms/jump_point_search.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

namespace datamunge::algorithms {
GridPathResult jump_point_search(
    const std::vector<std::vector<bool>>& blocked,
    std::pair<int, int>                   start,
    std::pair<int, int>                   goal) {
  const auto  rows = blocked.size();
  const auto  cols = blocked.empty() ? 0 : blocked.front().size();
  std::size_t count{};
  if (cols != 0)
    for (const auto& row : blocked)
      if (row.size() != cols)
        throw std::invalid_argument("jump search: ragged grid");
  base::check(datamunge_algorithms_jump_point_dimensions(rows, cols, &count));
  std::vector<std::uint8_t> cells;
  cells.reserve(count);
  for (const auto& row : blocked)
    for (bool occupied : row)
      cells.push_back(occupied);
  datamunge_algorithms_DStarRoute native{};
  base::check(datamunge_algorithms_jump_point_search(
      cells.data(), rows, cols, start.first, start.second, goal.first, goal.second, &native));
  const base::Handle<datamunge_algorithms_DStarRoute, datamunge_algorithms_DStarRoute_free> owner(
      &native);
  GridPathResult result;
  result.found = native.found != 0;
  result.cost  = native.cost;
  result.path.reserve(native.length);
  for (std::size_t i = 0; i < native.length; ++i)
    result.path.emplace_back(native.cells[2 * i], native.cells[2 * i + 1]);
  return result;
}
} // namespace datamunge::algorithms
