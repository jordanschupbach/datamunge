/** @file warnsdorff.c
 *  @brief Greedy knight tours, board geometry, and rectangular-grid readout. */
#include <datamunge/algorithms/warnsdorff.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../base/u64map.h"

typedef datamunge_algorithms_KnightCell        Cell;
typedef datamunge_algorithms_KnightPath        Path;
typedef datamunge_algorithms_WarnsdorffStep    Step;
typedef datamunge_algorithms_WarnsdorffStats   Stats;
typedef datamunge_algorithms_WarnsdorffAttempt Attempt;

/** @brief Displacements of a knight; coordinate comparison breaks ties. */
static const Cell moves[] =
    {{2, 1}, {2, -1}, {1, 2}, {1, -2}, {-1, 2}, {-1, -2}, {-2, 1}, {-2, -1}};

/** @brief Check the complete board policy before accessing or allocating cells. */
static datamunge_status board_cells(int rows, int columns, size_t limit, size_t* out) {
  if (rows <= 0 || columns <= 0 || !limit)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Warnsdorff: invalid board or cell limit");
  if ((size_t)rows > SIZE_MAX / (size_t)columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Warnsdorff: cell product overflow");
  const size_t cells = (size_t)rows * (size_t)columns;
  if (cells > limit || cells > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Warnsdorff: board cell limit exceeded");
  *out = cells;
  return DATAMUNGE_OK;
}

/** @brief Allocate a bounded array for a board or path. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Warnsdorff: storage capacity");
  if (!count)
    return DATAMUNGE_OK;
  *out = datamunge_alloc(count * unit);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

size_t datamunge_algorithms_knight_cell_index(int columns, Cell cell) {
  return (size_t)cell.row * (size_t)columns + (size_t)cell.column;
}

/** @brief Checkerboard colour, avoiding a potentially overflowing sum of coordinates. */
static bool cell_colour(Cell p) {
  return ((p.row & 1) ^ (p.column & 1)) != 0;
}

/** @brief Geometry test on valid nonnegative board coordinates. */
static bool knight_edge(Cell a, Cell b) {
  const int row = abs(a.row - b.row), column = abs(a.column - b.column);
  return (row == 1 && column == 2) || (row == 2 && column == 1);
}

typedef struct {
  int            rows, columns;
  size_t         cells;
  unsigned char* seen;
} Board;

/** @brief Check a possibly widely displaced coordinate without narrowing it first. */
static bool in_bounds(Board board, int64_t row, int64_t column) {
  return row >= 0 && row < board.rows && column >= 0 && column < board.columns;
}

/** @brief Test one candidate or onward probe against the current board. */
static bool unvisited(Board board, int64_t row, int64_t column) {
  return in_bounds(board, row, column) &&
         !board.seen[(size_t)row * (size_t)board.columns + (size_t)column];
}

/** @brief Inspect actual candidates, selecting the lexicographically lowest degree/coordinate. */
static Step choose(Board board, Cell current, Stats* stats) {
  Step step = {
      .step           = stats->visited_cells - 1,
      .current        = current,
      .selected       = {-1, -1},
      .minimum_degree = -1};
  for (size_t i = 0; i < sizeof moves / sizeof *moves; ++i) {
    ++stats->candidate_probes;
    const int64_t row    = (int64_t)current.row + moves[i].row;
    const int64_t column = (int64_t)current.column + moves[i].column;
    if (!unvisited(board, row, column))
      continue;
    ++step.legal_moves;
    int degree = 0;
    for (size_t j = 0; j < sizeof moves / sizeof *moves; ++j) {
      ++stats->degree_probes;
      degree += unvisited(board, row + moves[j].row, column + moves[j].column);
    }
    if (step.minimum_degree < 0 || degree < step.minimum_degree) {
      step.minimum_degree = degree;
      step.ties           = 1;
      step.selected       = (Cell){(int)row, (int)column};
    } else if (degree == step.minimum_degree) {
      ++step.ties;
      if (row < step.selected.row || (row == step.selected.row && column < step.selected.column))
        step.selected = (Cell){(int)row, (int)column};
    }
  }
  return step;
}

/** @brief Append to the retained path only when requested, with geometric growth. */
static datamunge_status record_cell(Cell** path, size_t* capacity, size_t index, Cell cell) {
  if (!path)
    return DATAMUNGE_OK;
  if (index == *capacity) {
    const size_t max = (size_t)PTRDIFF_MAX / sizeof **path;
    if (index >= max)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Warnsdorff: storage capacity");
    const size_t next  = !index ? 1 : index > max / 2 ? max : index * 2;
    Cell*        grown = datamunge_realloc(*path, next * sizeof *grown);
    if (!grown)
      return DATAMUNGE_NO_MEMORY;
    *path     = grown;
    *capacity = next;
  }
  (*path)[index] = cell;
  return DATAMUNGE_OK;
}

/** @brief Reuse the same search for a recorded attempt or for one start's profile row. */
static datamunge_status search(
    Board                                   board,
    Cell                                    start,
    datamunge_algorithms_WarnsdorffObserver observe,
    void*                                   user,
    Cell**                                  path,
    Stats*                                  out) {
  memset(board.seen, 0, board.cells);
  Cell   current  = start;
  Stats  stats    = {.start = start, .colour = cell_colour(start), .visited_cells = 1};
  size_t capacity = 0;
  DATAMUNGE_TRY(record_cell(path, &capacity, 0, start));
  board.seen[datamunge_algorithms_knight_cell_index(board.columns, current)] = 1;
  while (stats.visited_cells < board.cells) {
    const Step step = choose(board, current, &stats);
    if (observe)
      DATAMUNGE_TRY(observe(user, &step));
    if (step.selected.row < 0)
      break;
    current = step.selected;
    DATAMUNGE_TRY(record_cell(path, &capacity, stats.visited_cells, current));
    ++stats.visited_cells;
    board.seen[datamunge_algorithms_knight_cell_index(board.columns, current)] = 1;
  }
  stats.completed = stats.visited_cells == board.cells;
  stats.closed    = stats.completed && stats.visited_cells > 1 && knight_edge(start, current);
  *out            = stats;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_warnsdorff_attempt(
    int                                     rows,
    int                                     columns,
    Cell                                    start,
    size_t                                  max_cells,
    datamunge_algorithms_WarnsdorffObserver observe,
    void*                                   user,
    Attempt*                                out) {
  Board board = {.rows = rows, .columns = columns};
  DATAMUNGE_TRY(board_cells(rows, columns, max_cells, &board.cells));
  if (!in_bounds(board, start.row, start.column))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Warnsdorff: invalid starting coordinate");
  board.seen = datamunge_alloc(board.cells);
  if (!board.seen)
    return DATAMUNGE_NO_MEMORY;
  Attempt                result = {0};
  const datamunge_status status = search(board, start, observe, user, &result.path, &result.stats);
  datamunge_free(board.seen);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_algorithms_WarnsdorffAttempt_free(&result);
  return status;
}

void datamunge_algorithms_WarnsdorffAttempt_free(Attempt* attempt) {
  if (attempt) {
    datamunge_free(attempt->path);
    *attempt = (Attempt){0};
  }
}

datamunge_status datamunge_algorithms_warnsdorff_start_profile(
    int                                    rows,
    int                                    columns,
    size_t                                 max_starts,
    datamunge_algorithms_WarnsdorffProfile observe,
    void*                                  user) {
  Board board = {.rows = rows, .columns = columns};
  DATAMUNGE_TRY(board_cells(rows, columns, max_starts, &board.cells));
  if (!observe)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Warnsdorff: missing start observer");
  board.seen = datamunge_alloc(board.cells);
  if (!board.seen)
    return DATAMUNGE_NO_MEMORY;
  datamunge_status status = DATAMUNGE_OK;
  for (int r = 0; r < rows && status == DATAMUNGE_OK; ++r)
    for (int c = 0; c < columns && status == DATAMUNGE_OK; ++c) {
      Stats stats = {0};
      status      = search(board, (Cell){r, c}, NULL, NULL, NULL, &stats);
      if (status == DATAMUNGE_OK)
        status = observe(user, &stats);
    }
  datamunge_free(board.seen);
  return status;
}

/** @brief Check bounds, uniqueness, and every edge in original path order. */
static datamunge_status validate_moves(Path path, datamunge_u64map* seen) {
  const Board board = {.rows = path.rows, .columns = path.columns};
  for (size_t i = 0; i < path.count; ++i) {
    const Cell p = path.cells[i];
    if (!in_bounds(board, p.row, p.column))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "knight path: out-of-board or repeated cell");
    size_t       stored;
    int          inserted;
    const size_t index = datamunge_algorithms_knight_cell_index(path.columns, p);
    DATAMUNGE_TRY(datamunge_u64map_emplace(seen, (uint64_t)index, i, &stored, &inserted));
    if (!inserted)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "knight path: out-of-board or repeated cell");
    if (i && !knight_edge(path.cells[i - 1], p))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knight path: illegal edge");
  }
  return DATAMUNGE_OK;
}

/** @brief Verify coverage from the path itself, independently of attempt metadata. */
static datamunge_status validate_path(Path path, bool complete, size_t max_cells, size_t* cells) {
  DATAMUNGE_TRY(board_cells(path.rows, path.columns, max_cells, cells));
  if (!path.count || path.count > *cells || (complete && path.count != *cells))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "knight path: invalid or incomplete coverage");
  datamunge_u64map       seen   = {0};
  const datamunge_status status = validate_moves(path, &seen);
  datamunge_u64map_free(&seen);
  return status;
}

/** @brief Build the board polygons in row-major order, before adding the path. */
static datamunge_status
draw_board(Path path, const unsigned char* visited, datamunge_plot_PlotBuilder* plot) {
  for (int r = 0; r < path.rows; ++r)
    for (int c = 0; c < path.columns; ++c) {
      const Cell               cell  = {r, c};
      const int                shade = cell_colour(cell) ? 230 : 250;
      const datamunge_plot_RGB colour =
          visited[datamunge_algorithms_knight_cell_index(path.columns, cell)]
              ? (datamunge_plot_RGB){shade, shade, shade, 1}
              : (datamunge_plot_RGB){254, 240, 138, 1};
      const double x[] = {c - 0.5, c + 0.5, c + 0.5, c - 0.5};
      const double y[] = {r - 0.5, r - 0.5, r + 0.5, r + 0.5};
      DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, y, 4, colour, true));
    }
  return DATAMUNGE_OK;
}

/** @brief Draw the path, endpoints, and optional visits using the same scene verbs as C++. */
static datamunge_status draw_path(
    Path                        path,
    bool                        annotate,
    datamunge_plot_PlotBuilder* plot,
    const double*               x,
    const double*               y) {
  const datamunge_text label = datamunge_text_n("", 0);
  DATAMUNGE_TRY(datamunge_plot_line(
      plot, x, path.count, y, path.count, label, (datamunge_plot_RGB){37, 99, 235, 1}, 1));
  DATAMUNGE_TRY(
      datamunge_plot_points(plot, x, 1, y, 1, label, (datamunge_plot_RGB){74, 222, 128, 1}, 8));
  DATAMUNGE_TRY(datamunge_plot_points(
      plot,
      x + path.count - 1,
      1,
      y + path.count - 1,
      1,
      label,
      (datamunge_plot_RGB){248, 113, 113, 1},
      8));
  if (annotate)
    for (size_t i = 0; i < path.count; ++i) {
      char text[sizeof(size_t) * CHAR_BIT + 1];
      datamunge_text_snprintf(text, sizeof text, "%zu", i);
      DATAMUNGE_TRY(datamunge_plot_text(
          plot, x[i], y[i], datamunge_text_of(text), (datamunge_plot_RGB){15, 15, 15, 1}, 11, 0.5));
    }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -0.5, path.columns - 0.5));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -0.5, path.rows - 0.5));
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("column")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("row"));
}

datamunge_status datamunge_algorithms_plot_knight_tour(
    Path                        path,
    bool                        annotate,
    size_t                      max_cells,
    datamunge_plot_PlotBuilder* plot) {
  size_t count = 0;
  DATAMUNGE_TRY(validate_path(path, false, max_cells, &count));
  void* coords = NULL;
  DATAMUNGE_TRY(array(path.count, 2 * sizeof(double), &coords));
  double*          x       = coords;
  double*          y       = x + path.count;
  unsigned char*   visited = datamunge_alloc(count);
  datamunge_status status  = DATAMUNGE_NO_MEMORY;
  if (visited) {
    memset(visited, 0, count);
    for (size_t i = 0; i < path.count; ++i) {
      const Cell p                                                     = path.cells[i];
      visited[datamunge_algorithms_knight_cell_index(path.columns, p)] = 1;
      x[i]                                                             = p.column;
      y[i]                                                             = p.row;
    }
    status = draw_board(path, visited, plot);
    if (status == DATAMUNGE_OK)
      status = draw_path(path, annotate, plot, x, y);
  }
  datamunge_free(visited);
  datamunge_free(coords);
  return status;
}

/** @brief Sort borrowed names bytewise, including embedded NUL characters. */
static int text_order(const void* lhs, const void* rhs) {
  const datamunge_text a = *(const datamunge_text*)lhs, b = *(const datamunge_text*)rhs;
  const size_t         n      = a.size < b.size ? a.size : b.size;
  const int            common = n ? memcmp(a.data, b.data, n) : 0;
  return common ? common : (a.size > b.size) - (a.size < b.size);
}

/** @brief Reject duplicate or missing grid slots before inspecting frame columns. */
static datamunge_status grid_schema(const datamunge_text* names, size_t count, size_t cells) {
  const char* error = "knight grid: wrong number of unique row-major columns";
  if (count != cells)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof *names, &storage));
  datamunge_text* sorted = storage;
  memcpy(sorted, names, count * sizeof *sorted);
  qsort(sorted, count, sizeof *sorted, text_order);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 1; i < count; ++i)
    if (!text_order(sorted + i - 1, sorted + i)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
      break;
    }
  datamunge_free(sorted);
  return status;
}

datamunge_status datamunge_algorithms_knight_grid_permutation(
    Path                  path,
    const datamunge_text* names,
    size_t                count,
    size_t**              order) {
  size_t cells = 0;
  DATAMUNGE_TRY(validate_path(path, true, SIZE_MAX, &cells));
  DATAMUNGE_TRY(grid_schema(names, count, cells));
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof(size_t), &storage));
  size_t* result = storage;
  for (size_t i = 0; i < count; ++i)
    result[i] = datamunge_algorithms_knight_cell_index(path.columns, path.cells[i]);
  *order = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_knight_grid_read_row(
    const datamunge_dstruct_ColumnView* columns,
    size_t                              count,
    size_t                              image_row,
    size_t                              rows,
    double*                             out) {
  if (image_row >= rows)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "knight grid: image row is absent");
  for (size_t i = 0; i < count; ++i) {
    const datamunge_dstruct_ColumnView col = columns[i];
    if (col.is_string)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knight grid: numeric column required");
    if (image_row >= col.size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
    if (col.valid && !col.valid[image_row])
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    const double value = col.numbers[image_row];
    if (!isfinite(value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knight grid: non-finite value");
    out[i] = value;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_knight_grid_tour_values(
    const double* values,
    const size_t* order,
    size_t        count,
    double*       out) {
  for (size_t i = 0; i < count; ++i)
    out[i] = values[order[i]];
}

datamunge_status datamunge_algorithms_knight_grid_summary(
    const double*                           values,
    const size_t*                           order,
    size_t                                  count,
    datamunge_algorithms_KnightGridSummary* out) {
  datamunge_algorithms_KnightGridSummary result = {0};
  for (size_t i = 0; i < count; ++i) {
    result.sum += values[i];
    result.tour_sum += values[order[i]];
    if (i) {
      result.variation += fabs(values[i] - values[i - 1]);
      result.tour_variation += fabs(values[order[i]] - values[order[i - 1]]);
    }
  }
  result.difference = result.tour_sum - result.sum;
  if (!isfinite(result.sum) || !isfinite(result.tour_sum) || !isfinite(result.difference) ||
      !isfinite(result.variation) || !isfinite(result.tour_variation))
    return datamunge_error(DATAMUNGE_OVERFLOW, "knight grid: non-finite sum or variation");
  *out = result;
  return DATAMUNGE_OK;
}
