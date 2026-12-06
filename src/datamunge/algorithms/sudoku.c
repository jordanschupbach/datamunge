/** @file sudoku.c
 *  @brief Native Sudoku encodings, propagation, exact solving, and board geometry. */
#include <datamunge/algorithms/sudoku.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

enum { SIDE = 9, CELLS = SIDE * SIDE, CHOICES = CELLS * SIDE, PEERS = 20 };

/** @brief Parse exactly one row-major puzzle, using zero for blanks. */
static datamunge_status givens(datamunge_text puzzle, int out[CELLS]) {
  if (puzzle.size != CELLS)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sudoku puzzle must have 81 characters, got %zu", puzzle.size);
  for (size_t c = 0; c < CELLS; ++c) {
    const char ch = puzzle.data[c];
    if (ch >= '1' && ch <= '9')
      out[c] = ch - '0';
    else if (ch == '.' || ch == '0')
      out[c] = 0;
    else
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "sudoku puzzle has invalid character '%c'", ch);
  }
  return DATAMUNGE_OK;
}

/** @brief The row-major 3 by 3 box containing this cell. */
static int box_of(int cell) {
  return (cell / SIDE) / 3 * 3 + (cell % SIDE) / 3;
}

/** @brief Validate that a domain table covers exactly the board cells. */
static datamunge_status require_board(size_t count) {
  if (count != CELLS)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sudoku domains must have 81 entries, got %zu", count);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_algorithms_sudoku_domains(datamunge_text puzzle, int values[729], size_t offsets[82]) {
  int digits[CELLS];
  DATAMUNGE_TRY(givens(puzzle, digits));
  size_t used = 0;
  offsets[0]  = 0;
  for (size_t c = 0; c < CELLS; ++c) {
    if (digits[c])
      values[used++] = digits[c];
    else
      for (int d = 1; d <= SIDE; ++d)
        values[used++] = d;
    offsets[c + 1] = used;
  }
  return DATAMUNGE_OK;
}

/** @brief Enumerate the sorted peer indices for an already validated cell. */
static void peers(int cell, int out[PEERS]) {
  size_t n = 0;
  for (int other = 0; other < CELLS; ++other)
    if (other != cell && (other / SIDE == cell / SIDE || other % SIDE == cell % SIDE ||
                          box_of(other) == box_of(cell)))
      out[n++] = other;
}

datamunge_status datamunge_algorithms_sudoku_peers(int cell, int out[20]) {
  if (cell < 0 || cell >= CELLS)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "sudoku cell must be in [0, 81)");
  peers(cell, out);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_sudoku_arcs(datamunge_algorithms_Ac3Arc out[1620]) {
  size_t index = 0;
  for (int i = 0; i < CELLS; ++i) {
    int others[PEERS];
    peers(i, others);
    for (size_t j = 0; j < PEERS; ++j)
      out[index++] = (datamunge_algorithms_Ac3Arc){i, others[j]};
  }
}

bool datamunge_algorithms_sudoku_compatible(int a, int b) {
  return a != b;
}

/** @brief Apply the same digit constraint on every peer arc. */
static datamunge_status compatible(int i, int a, int j, int b, void* user, bool* out) {
  (void)i;
  (void)j;
  (void)user;
  *out = datamunge_algorithms_sudoku_compatible(a, b);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sudoku_propagate(
    datamunge_text                  puzzle,
    datamunge_algorithms_Ac3Result* out) {
  int    values[CHOICES];
  size_t offsets[CELLS + 1];
  DATAMUNGE_TRY(datamunge_algorithms_sudoku_domains(puzzle, values, offsets));
  datamunge_algorithms_Ac3Arc arcs[CELLS * PEERS];
  datamunge_algorithms_sudoku_arcs(arcs);
  return datamunge_algorithms_ac3(
      values, offsets, CELLS, arcs, CELLS * PEERS, compatible, NULL, out);
}

datamunge_status datamunge_algorithms_sudoku_to_string(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    char                                      out[82]) {
  DATAMUNGE_TRY(require_board(count));
  for (size_t c = 0; c < CELLS; ++c)
    out[c] = domains[c].count == 1 ? (char)('0' + (unsigned char)domains[c].data[0]) : '.';
  out[CELLS] = '\0';
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sudoku_domain_counts(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    long long*                                candidates,
    int*                                      solved) {
  long long total   = 0;
  int       singles = 0;
  for (size_t c = 0; c < count; ++c) {
    const size_t size = domains[c].count;
    if (candidates) {
      if ((uintmax_t)size > (uintmax_t)(LLONG_MAX - total))
        return datamunge_error(DATAMUNGE_OVERFLOW, "sudoku candidate count overflow");
      total += (long long)size;
    }
    if (solved && size == 1) {
      if (singles == INT_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "sudoku solved-cell count overflow");
      ++singles;
    }
  }
  if (candidates)
    *candidates = total;
  if (solved)
    *solved = singles;
  return DATAMUNGE_OK;
}

/** @brief Validate all candidate digits and the unit bitsets against the givens. */
static bool is_solution(const int given[CELLS], datamunge_text grid) {
  if (grid.size != CELLS)
    return false;
  unsigned rows[SIDE] = {0}, columns[SIDE] = {0}, boxes[SIDE] = {0};
  for (int c = 0; c < CELLS; ++c) {
    const int d = grid.data[c] - '0';
    if (d < 1 || d > SIDE || (given[c] && given[c] != d))
      return false;
    const unsigned bit = 1u << d;
    rows[c / SIDE] |= bit;
    columns[c % SIDE] |= bit;
    boxes[box_of(c)] |= bit;
  }
  for (size_t i = 0; i < SIDE; ++i)
    if (rows[i] != 0x3FEu || columns[i] != 0x3FEu || boxes[i] != 0x3FEu)
      return false;
  return true;
}

datamunge_status
datamunge_algorithms_sudoku_is_solution(datamunge_text puzzle, datamunge_text grid, bool* out) {
  int given[CELLS];
  DATAMUNGE_TRY(givens(puzzle, given));
  *out = is_solution(given, grid);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_algorithms_sudoku_solve(datamunge_text puzzle, bool* solved, char out[82]) {
  int given[CELLS];
  DATAMUNGE_TRY(givens(puzzle, given));
  int                                memberships[CHOICES][4];
  datamunge_algorithms_ExactCoverRow rows[CHOICES];
  int                                digits[CHOICES];
  size_t                             count = 0;
  for (int c = 0; c < CELLS; ++c)
    for (int d = 1; d <= SIDE; ++d) {
      if (given[c] && given[c] != d)
        continue;
      int* row        = memberships[count];
      row[0]          = c;
      row[1]          = CELLS + SIDE * (c / SIDE) + d - 1;
      row[2]          = 2 * CELLS + SIDE * (c % SIDE) + d - 1;
      row[3]          = 3 * CELLS + SIDE * box_of(c) + d - 1;
      rows[count]     = (datamunge_algorithms_ExactCoverRow){row, 4};
      digits[count++] = d;
    }
  datamunge_algorithms_ExactCoverOutcome cover = {0};
  DATAMUNGE_TRY(datamunge_algorithms_exact_cover(4 * CELLS, rows, count, NULL, &cover));
  *solved = cover.solved;
  if (cover.solved) {
    memset(out, '.', CELLS);
    out[CELLS] = '\0';
    for (size_t i = 0; i < cover.row_count; ++i) {
      const int row            = cover.rows[i];
      out[memberships[row][0]] = (char)('0' + digits[row]);
    }
  }
  datamunge_algorithms_ExactCoverOutcome_free(&cover);
  return DATAMUNGE_OK;
}

/** @brief Colour a cell polygon in Cartesian board coordinates. */
static datamunge_status
shade(datamunge_plot_PlotBuilder* plot, int cell, datamunge_plot_RGB color) {
  const double x = cell % SIDE, y = (double)8 - cell / SIDE;
  const double xs[] = {x, x + 1, x + 1, x}, ys[] = {y, y, y + 1, y + 1};
  return datamunge_plot_polygon(plot, xs, 4, ys, 4, color, true);
}

/** @brief Draw either the thin cell grid or the thick box grid, preserving line order. */
static datamunge_status draw_grid(datamunge_plot_PlotBuilder* plot, bool boxes) {
  double x0[20], y0[20], x1[20], y1[20];
  size_t n = 0;
  for (int k = 0; k <= SIDE; ++k) {
    if ((k % 3 == 0) != boxes)
      continue;
    x0[n]   = k;
    y0[n]   = 0;
    x1[n]   = k;
    y1[n++] = SIDE;
    x0[n]   = 0;
    y0[n]   = k;
    x1[n]   = SIDE;
    y1[n++] = k;
  }
  const datamunge_plot_RGB color =
      boxes ? (datamunge_plot_RGB){17, 24, 39, 1} : (datamunge_plot_RGB){148, 163, 184, 1};
  return datamunge_plot_segments(plot, x0, n, y0, n, x1, n, y1, n, color, boxes ? 3 : 1);
}

/** @brief Draw one decimal label, with the same centred text setting as RPlot. */
static datamunge_status draw_value(
    datamunge_plot_PlotBuilder* plot,
    double                      x,
    double                      y,
    int                         value,
    datamunge_plot_RGB          color,
    double                      pixels) {
  char text[sizeof(int) * CHAR_BIT + 2];
  datamunge_text_snprintf(text, sizeof text, "%d", value);
  return datamunge_plot_text(plot, x, y, datamunge_text_of(text), color, pixels, 0.5);
}

/** @brief Add large solved digits and small pencil marks in supplied domain order. */
static datamunge_status draw_domains(
    const datamunge_algorithms_ExactCoverRow* domains,
    const int                                 given[CELLS],
    double                                    cell_px,
    datamunge_plot_PlotBuilder*               plot) {
  for (int c = 0; c < CELLS; ++c) {
    const datamunge_algorithms_ExactCoverRow row = domains[c];
    const double                             x = c % SIDE, y = 8 - c / SIDE;
    if (row.count == 1) {
      const datamunge_plot_RGB color =
          given[c] ? (datamunge_plot_RGB){17, 24, 39, 1} : (datamunge_plot_RGB){37, 99, 235, 1};
      DATAMUNGE_TRY(draw_value(plot, x + .5, y + .5, row.data[0], color, .58 * cell_px));
    } else {
      for (size_t j = 0; j < row.count; ++j) {
        const int     v   = row.data[j];
        const int64_t pos = (int64_t)v - 1;
        DATAMUNGE_TRY(draw_value(
            plot,
            x + (pos % 3 + .5) / 3.,
            y + 1 - ((double)(pos / 3) + .5) / 3.,
            v,
            (datamunge_plot_RGB){100, 116, 139, 1},
            .27 * cell_px));
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sudoku_board(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    datamunge_text                            puzzle,
    const int*                                highlight,
    size_t                                    highlight_count,
    int                                       pixels,
    datamunge_plot_PlotBuilder*               plot) {
  DATAMUNGE_TRY(require_board(count));
  int given[CELLS] = {0};
  if (puzzle.size)
    DATAMUNGE_TRY(givens(puzzle, given));
  const double                 margin = 16, top = 52;
  const double                 cell_px  = (pixels - 2 * margin) / SIDE;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  datamunge_plot_PlotSettings_set_size(settings, (size_t)pixels, (size_t)((int64_t)pixels + 36));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(settings, margin, margin, top, margin));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, SIDE));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, SIDE));
  settings->hide_axes        = true;
  settings->show_grid        = false;
  settings->background       = (datamunge_plot_RGB){255, 255, 255, 1};
  const datamunge_text empty = datamunge_text_n("", 0);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, empty));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, empty));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, empty));
  for (size_t k = 0; k < highlight_count; ++k)
    DATAMUNGE_TRY(shade(plot, highlight[k], (datamunge_plot_RGB){37, 99, 235, k ? .16 : .45}));
  for (int c = 0; c < CELLS; ++c)
    if (!domains[c].count)
      DATAMUNGE_TRY(shade(plot, c, (datamunge_plot_RGB){220, 38, 38, .35}));
  DATAMUNGE_TRY(draw_grid(plot, false));
  DATAMUNGE_TRY(draw_grid(plot, true));
  return draw_domains(domains, given, cell_px, plot);
}
