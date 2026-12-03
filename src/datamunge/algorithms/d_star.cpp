/// @file d_star.cpp
/// @brief C++ API over the C D* Lite planner (datamunge/algorithms/d_star.h).
#include <datamunge/algorithms/d_star.h>
#include <datamunge/algorithms/d_star.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace datamunge::algorithms {
static_assert(sizeof(DStarWork) == sizeof(datamunge_algorithms_DStarWork) && std::is_standard_layout_v<DStarWork>);
static_assert(sizeof(DStarKey) == sizeof(datamunge_algorithms_DStarKey) && std::is_standard_layout_v<DStarKey>);
static_assert(offsetof(DStarKey, first) == offsetof(datamunge_algorithms_DStarKey, first) &&
              offsetof(DStarKey, second) == offsetof(datamunge_algorithms_DStarKey, second));
static_assert(sizeof(DStarAction) == sizeof(datamunge_algorithms_DStarAction));
static_assert(sizeof(DStarStep) == sizeof(datamunge_algorithms_DStarStep) && std::is_standard_layout_v<DStarStep>);
static_assert(offsetof(DStarStep, old_key) == offsetof(datamunge_algorithms_DStarStep, old_key) &&
              offsetof(DStarStep, current_key) == offsetof(datamunge_algorithms_DStarStep, current_key) &&
              offsetof(DStarStep, g_before) == offsetof(datamunge_algorithms_DStarStep, g_before) &&
              offsetof(DStarStep, rhs_after) == offsetof(datamunge_algorithms_DStarStep, rhs_after) &&
              offsetof(DStarStep, action) == offsetof(datamunge_algorithms_DStarStep, action));
static_assert(static_cast<int>(DStarAction::rekey) == DATAMUNGE_D_STAR_REKEY &&
              static_cast<int>(DStarAction::lower) == DATAMUNGE_D_STAR_LOWER &&
              static_cast<int>(DStarAction::raise) == DATAMUNGE_D_STAR_RAISE);

namespace {
using Grid = std::vector<std::vector<bool>>;

/// @brief Validates container shape (empty, int range, ragged), then the C dimension rules.
std::size_t shape(const Grid& grid, std::size_t limit) {
  if (grid.empty() || grid[0].empty())
    throw std::invalid_argument("D* Lite grid is empty");
  if (grid.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      grid[0].size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("D* Lite dimensions exceed int");
  for (const auto& row : grid)
    if (row.size() != grid[0].size())
      throw std::invalid_argument("D* Lite grid is ragged");
  std::size_t count = 0;
  base::check(datamunge_algorithms_d_star_dimensions(static_cast<int>(grid.size()), static_cast<int>(grid[0].size()),
                                                     limit, &count));
  return count;
}

/// @brief Occupancy read callback over a vector grid.
int read_cell(void* ctx, int row, int column) { return (*static_cast<Grid*>(ctx))[row][column] ? 1 : 0; }
/// @brief Occupancy write callback over a vector grid.
void write_cell(void* ctx, int row, int column, int blocked) { (*static_cast<Grid*>(ctx))[row][column] = blocked != 0; }

/// @brief C++ counters of C counters.
DStarWork to_cpp(const datamunge_algorithms_DStarWork& w) {
  return {w.changed_cells, w.start_moves, w.vertex_updates, w.neighbor_checks, w.queue_inserts, w.queue_removals,
          w.pops,          w.lowerings,   w.raisings,       w.key_refreshes,   w.queue_peak};
}
/// @brief C counters of C++ counters.
datamunge_algorithms_DStarWork to_c(const DStarWork& w) {
  return {w.changed_cells, w.start_moves, w.vertex_updates, w.neighbor_checks, w.queue_inserts, w.queue_removals,
          w.pops,          w.lowerings,   w.raisings,       w.key_refreshes,   w.queue_peak};
}

/// @brief Heap append callback (capacity is reserved, so the storage never moves).
void heap_push(void* ctx, std::size_t v) { static_cast<std::vector<std::size_t>*>(ctx)->push_back(v); }
/// @brief Heap removal callback.
void heap_pop(void* ctx) { static_cast<std::vector<std::size_t>*>(ctx)->pop_back(); }

/// @brief Route cell callback appending to a C++ path.
void route_push(void* ctx, int row, int column) {
  static_cast<std::vector<std::pair<int, int>>*>(ctx)->emplace_back(row, column);
}

/// @brief Borrowed C state over a planner's members; writes the scalars back on destruction.
struct Bridge {
  std::pair<int, int>&           start;
  std::uint64_t&                 modifier;
  std::vector<std::size_t>&      heap;
  DStarWork&                     pending;
  datamunge_algorithms_DStarLite s{};
  Bridge(int rows, int columns, std::size_t count, Grid& blocked, std::pair<int, int>& start_,
         std::pair<int, int> goal, std::uint64_t& modifier_, std::vector<std::uint64_t>& g,
         std::vector<std::uint64_t>& rhs, std::vector<std::size_t>& heap_, std::vector<std::size_t>& position,
         std::vector<DStarKey>& keys, DStarWork& pending_)
      : start(start_), modifier(modifier_), heap(heap_), pending(pending_) {
    s.rows         = rows;
    s.columns      = columns;
    s.count        = count;
    s.ctx          = &blocked;
    s.blocked      = read_cell;
    s.set_blocked  = write_cell;
    s.start_row    = start.first;
    s.start_column = start.second;
    s.goal_row     = goal.first;
    s.goal_column  = goal.second;
    s.modifier     = modifier;
    s.g            = g.data();
    s.rhs          = rhs.data();
    s.heap         = heap.data();
    s.heap_size    = heap.size();
    s.heap_ctx     = &heap;
    s.heap_push    = heap_push;
    s.heap_pop     = heap_pop;
    s.position     = position.data();
    s.keys         = reinterpret_cast<datamunge_algorithms_DStarKey*>(keys.data());
    s.pending = to_c(pending);
  }
  ~Bridge() {
    start    = {s.start_row, s.start_column};
    modifier = s.modifier;
    pending = to_cpp(s.pending);
  }
  Bridge(const Bridge&)            = delete;
  Bridge& operator=(const Bridge&) = delete;
};

} // namespace

#define DSTAR_BRIDGE                                                                                    \
  Bridge bridge(rows_, columns_, count_, blocked_, start_, goal_, modifier_, g_, rhs_, heap_, position_, \
                keys_, pending_)

DStarLiteGrid::DStarLiteGrid(const std::vector<std::vector<bool>>& blocked, std::pair<int, int> start,
                             std::pair<int, int> goal, std::size_t max_cells) {
  const auto count = shape(blocked, max_cells);
  const int  rows = static_cast<int>(blocked.size()), columns = static_cast<int>(blocked[0].size());
  base::check(datamunge_algorithms_d_star_coordinate(start.first, start.second, rows, columns));
  base::check(datamunge_algorithms_d_star_coordinate(goal.first, goal.second, rows, columns));
  rows_    = rows;
  columns_ = columns;
  count_   = count;
  start_   = start;
  goal_    = goal;
  blocked_ = blocked;
  g_.assign(count_, d_star_infinity);
  rhs_ = g_;
  heap_.reserve(count_);
  position_.assign(count_, std::numeric_limits<std::size_t>::max());
  keys_.assign(count_, {d_star_infinity, d_star_infinity});
  DSTAR_BRIDGE;
  base::check(datamunge_algorithms_DStarLite_init(&bridge.s));
}

void DStarLiteGrid::update_cells(const std::vector<GridCellUpdate>& changes) {
  std::vector<int>           cells;
  std::vector<unsigned char> flags;
  cells.reserve(2 * changes.size());
  flags.reserve(changes.size());
  for (const auto& c : changes) {
    cells.push_back(c.cell.first);
    cells.push_back(c.cell.second);
    flags.push_back(c.blocked ? 1 : 0);
  }
  DSTAR_BRIDGE;
  base::check(datamunge_algorithms_DStarLite_update_cells(&bridge.s, cells.data(), flags.data(), changes.size()));
}

void DStarLiteGrid::move_start(std::pair<int, int> start) {
  DSTAR_BRIDGE;
  base::check(datamunge_algorithms_DStarLite_move_start(&bridge.s, start.first, start.second));
}

DStarRepair DStarLiteGrid::run(DStarTrace* trace, std::size_t limit) {
  datamunge_algorithms_DStarTrace t{};
  datamunge_algorithms_DStarRoute r{};
  datamunge_algorithms_DStarWork  w{};
  DStarRepair                     result;
  {
    DSTAR_BRIDGE;
    bridge.s.route_ctx  = &result.route.path;
    bridge.s.route_push = route_push;
    base::check(datamunge_algorithms_DStarLite_repair(&bridge.s, trace ? &t : nullptr, limit, &r, &w));
  }
  struct Owner {
    datamunge_algorithms_DStarTrace* t;
    datamunge_algorithms_DStarRoute* r;
    ~Owner() {
      datamunge_algorithms_DStarTrace_free(t);
      datamunge_algorithms_DStarRoute_free(r);
    }
  } owner{&t, &r};
  result.route.cost  = r.cost;
  result.route.found = r.found != 0;
  result.work = to_cpp(w);
  if (trace) {
    trace->captured_entries = t.captured_entries;
    trace->blocked          = blocked_;
    trace->start            = start_;
    trace->goal             = goal_;
    trace->key_modifier     = t.key_modifier;
    trace->work_before = to_cpp(t.work_before);
    trace->initial_g.assign(t.initial_g, t.initial_g + count_);
    trace->initial_rhs.assign(t.initial_rhs, t.initial_rhs + count_);
    trace->initial_open.reserve(t.nopen);
    for (std::size_t i = 0; i < t.nopen; ++i)
      trace->initial_open.push_back({t.open_vertex[i], {t.open_key[i].first, t.open_key[i].second}});
    const auto* steps = reinterpret_cast<const DStarStep*>(t.steps);
    trace->steps.assign(steps, steps + t.nsteps);
    trace->final_g.assign(t.final_g, t.final_g + count_);
    trace->final_rhs.assign(t.final_rhs, t.final_rhs + count_);
    trace->final_top = {t.final_top.first, t.final_top.second};
  }
  return result;
}

DStarRepair DStarLiteGrid::repair() { return run(nullptr, 0); }

DStarTrace DStarLiteGrid::repair_trace(std::size_t limit) {
  DStarTrace trace;
  trace.repair = run(&trace, limit);
  return trace;
}

#undef DSTAR_BRIDGE

GridPathResult d_star_replan(const std::vector<std::vector<bool>>& blocked, std::pair<int, int> start,
                             std::pair<int, int> goal) {
  shape(blocked, 0);
  const int rows = static_cast<int>(blocked.size()), columns = static_cast<int>(blocked[0].size());
  if (datamunge_algorithms_d_star_coordinate(start.first, start.second, rows, columns) != DATAMUNGE_OK ||
      datamunge_algorithms_d_star_coordinate(goal.first, goal.second, rows, columns) != DATAMUNGE_OK)
    return {};
  return DStarLiteGrid(blocked, start, goal, 0).repair().route;
}

std::vector<std::vector<bool>> grid_obstacle_mask(int rows, int columns, const std::vector<std::pair<int, int>>& obstacles,
                                                  std::size_t max_cells) {
  std::size_t count = 0;
  base::check(datamunge_algorithms_d_star_dimensions(rows, columns, max_cells, &count));
  for (auto p : obstacles)
    base::check(datamunge_algorithms_d_star_coordinate(p.first, p.second, rows, columns));
  std::vector<std::vector<bool>> grid(rows, std::vector<bool>(columns, false));
  for (auto p : obstacles)
    grid[p.first][p.second] = true;
  return grid;
}

graphics::RPlot plot_grid_route(const std::vector<std::vector<bool>>& blocked, const GridPathResult& path,
                                std::pair<int, int> start, std::pair<int, int> goal, std::size_t max_cells) {
  const auto count = shape(blocked, max_cells);
  std::vector<unsigned char> flat;
  flat.reserve(count);
  for (const auto& row : blocked)
    for (bool b : row)
      flat.push_back(b ? 1 : 0);
  std::vector<int> cells;
  cells.reserve(2 * path.path.size());
  for (auto [r, c] : path.path) {
    cells.push_back(r);
    cells.push_back(c);
  }
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_algorithms_plot_grid_route(
        b.c(), flat.data(), static_cast<int>(blocked.size()), static_cast<int>(blocked[0].size()), max_cells,
        cells.data(), path.path.size(), path.cost, path.found ? 1 : 0, start.first, start.second, goal.first,
        goal.second));
  }
  return plot;
}
} // namespace datamunge::algorithms
