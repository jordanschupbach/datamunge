/** @file flood_fill.c
 *  @brief Shared checked exact-value iterative flood-fill kernel and owned evidence.
 */
#include <datamunge/algorithms/flood_fill.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status ff_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flood fill: entry sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status ff_product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flood fill: entry product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status ff_increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "flood fill: counter overflow");
  ++*n;
  return DATAMUNGE_OK;
}

static datamunge_status ff_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "flood fill: out of memory"); }

static datamunge_status ff_prepare(const int* const* grid, const size_t* widths, size_t rows, size_t sr, size_t sc,
                                   int value, datamunge_algorithms_FloodFillWork* w) {
  memset(w, 0, sizeof *w);
  w->stop = DATAMUNGE_ALGORITHMS_FLOOD_FILL_EMPTY_GRID;
  w->rows = rows;
  w->cols = rows ? widths[0] : 0;
  for (size_t i = 0; i < rows; ++i)
    if (widths[i] != w->cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flood fill: ragged grid");
  DATAMUNGE_TRY(ff_product(w->rows, w->cols, &w->cells));
  w->seed_row = sr;
  w->seed_col = sc;
  w->new_value = value;
  if (!w->cells) return DATAMUNGE_OK;
  if (sr >= w->rows || sc >= w->cols) {
    w->stop = DATAMUNGE_ALGORITHMS_FLOOD_FILL_SEED_OUTSIDE;
    return DATAMUNGE_OK;
  }
  w->has_target = true;
  w->target = grid[sr][sc];
  w->stop = w->target == value ? DATAMUNGE_ALGORITHMS_FLOOD_FILL_SAME_VALUE : DATAMUNGE_ALGORITHMS_FLOOD_FILL_FILLED;
  return DATAMUNGE_OK;
}

/** @brief Growable array: ensures room for @p used + 1 elements of @p size bytes. */
static datamunge_status ff_reserve(void** data, size_t* capacity, size_t used, size_t size) {
  if (used < *capacity) return DATAMUNGE_OK;
  size_t next = *capacity ? *capacity * 2 : 16;
  if (next > (size_t)PTRDIFF_MAX / size) next = (size_t)PTRDIFF_MAX / size;
  if (next <= used) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flood fill: container limit");
  void* p = datamunge_realloc(*data, next * size);
  if (!p) return ff_oom();
  *data = p;
  *capacity = next;
  return DATAMUNGE_OK;
}

typedef struct ff_cell {
  size_t r, c;
} ff_cell;

/** @brief Traversal on mutable rows; @p trace (may be NULL) receives visits and probes. */
static datamunge_status ff_traverse_rows(int* const* grid, datamunge_algorithms_FloodFillWork* w, bool eight,
                                         datamunge_algorithms_FloodFillTrace* trace) {
  if (w->stop != DATAMUNGE_ALGORITHMS_FLOOD_FILL_FILLED) return DATAMUNGE_OK;
  size_t cap = 0, size = 0, visit_cap = 0, probe_cap = 0;
  ff_cell* stack = NULL;
  datamunge_status st = ff_reserve((void**)&stack, &cap, size, sizeof *stack);
  if (st != DATAMUNGE_OK) return st;
  stack[size].r = w->seed_row;
  stack[size].c = w->seed_col;
  ++size;
  grid[w->seed_row][w->seed_col] = w->new_value;
  w->discovered = 1;
  w->peak_stack = 1;
  while (size) {
    const ff_cell cell = stack[--size];
    if ((st = ff_increment(&w->filled)) != DATAMUNGE_OK) goto done;
    datamunge_algorithms_FloodFillVisit visit;
    visit.row = cell.r;
    visit.col = cell.c;
    visit.stack_after_pop = size;
    visit.stack_after_scan = 0;
    visit.probe_begin = trace ? trace->probe_count : 0;
    visit.probe_end = 0;
    const datamunge_algorithms_FloodFillNeighborhood nb =
        datamunge_algorithms_flood_fill_neighborhood(w->rows, w->cols, cell.r, cell.c, eight);
    for (size_t k = 0; k < nb.count; ++k) {
      const datamunge_algorithms_FloodFillNeighbor p = nb.candidates[k];
      if ((st = ff_increment(&w->neighbor_slots)) != DATAMUNGE_OK) goto done;
      datamunge_algorithms_FloodFillProbe probe;
      probe.location = p;
      probe.value_before = 0;
      probe.accepted = false;
      if (p.in_bounds) {
        if ((st = ff_increment(&w->in_bounds_neighbors)) != DATAMUNGE_OK) goto done;
        probe.value_before = grid[p.row][p.col];
        probe.accepted = probe.value_before == w->target;
        if (probe.accepted) {
          if ((st = ff_increment(&w->accepted_neighbors)) != DATAMUNGE_OK) goto done;
          if ((st = ff_increment(&w->discovered)) != DATAMUNGE_OK) goto done;
          grid[p.row][p.col] = w->new_value;
          if ((st = ff_reserve((void**)&stack, &cap, size, sizeof *stack)) != DATAMUNGE_OK) goto done;
          stack[size].r = p.row;
          stack[size].c = p.col;
          ++size;
          if (w->peak_stack < size) w->peak_stack = size;
        }
      }
      if (trace) {
        if ((st = ff_reserve((void**)&trace->probes, &probe_cap, trace->probe_count, sizeof *trace->probes)) !=
            DATAMUNGE_OK)
          goto done;
        trace->probes[trace->probe_count++] = probe;
      }
    }
    if (trace) {
      visit.stack_after_scan = size;
      visit.probe_end = trace->probe_count;
      if ((st = ff_reserve((void**)&trace->visits, &visit_cap, trace->visit_count, sizeof *trace->visits)) !=
          DATAMUNGE_OK)
        goto done;
      trace->visits[trace->visit_count++] = visit;
    }
  }
done:
  datamunge_free(stack);
  return st;
}

void datamunge_algorithms_FloodFillTrace_free(datamunge_algorithms_FloodFillTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->output);
  datamunge_free(trace->visits);
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}

datamunge_algorithms_FloodFillNeighborhood datamunge_algorithms_flood_fill_neighborhood(size_t rows, size_t cols,
                                                                                        size_t row, size_t col,
                                                                                        bool eight) {
  datamunge_algorithms_FloodFillNeighborhood n;
  memset(&n, 0, sizeof n);
  if (row >= rows || col >= cols) return n;
  static const int dr4[8] = {-1, 1, 0, 0}, dr8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
  static const int dc4[8] = {0, 0, -1, 1}, dc8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
  const int* dr = eight ? dr8 : dr4;
  const int* dc = eight ? dc8 : dc4;
  n.count = eight ? 8 : 4;
  for (size_t k = 0; k < n.count; ++k) {
    datamunge_algorithms_FloodFillNeighbor* p = &n.candidates[k];
    p->direction = k;
    if ((dr[k] < 0 && row == 0) || (dr[k] > 0 && row == rows - 1) || (dc[k] < 0 && col == 0) ||
        (dc[k] > 0 && col == cols - 1))
      continue;
    p->in_bounds = true;
    p->row = dr[k] < 0 ? row - 1 : dr[k] > 0 ? row + 1 : row;
    p->col = dc[k] < 0 ? col - 1 : dc[k] > 0 ? col + 1 : col;
  }
  return n;
}

datamunge_status datamunge_algorithms_flood_fill_work(int* const* grid, const size_t* widths, size_t rows, size_t sr,
                                                      size_t sc, int value, bool eight,
                                                      datamunge_algorithms_FloodFillWork* out) {
  datamunge_algorithms_FloodFillWork w;
  DATAMUNGE_TRY(ff_prepare((const int* const*)grid, widths, rows, sr, sc, value, &w));
  DATAMUNGE_TRY(ff_traverse_rows(grid, &w, eight, NULL));
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_flood_fill_trace(const int* const* grid, const size_t* widths, size_t rows,
                                                       size_t sr, size_t sc, int value, bool eight, size_t cap,
                                                       datamunge_algorithms_FloodFillTrace* out) {
  datamunge_algorithms_FloodFillWork w;
  DATAMUNGE_TRY(ff_prepare(grid, widths, rows, sr, sc, value, &w));
  const bool active = w.stop == DATAMUNGE_ALGORITHMS_FLOOD_FILL_FILLED;
  size_t slots = 0, twice_rows = 0, cell_entries = 0, bound = 0;
  if (active) DATAMUNGE_TRY(ff_product(eight ? 8 : 4, w.cells, &slots));
  DATAMUNGE_TRY(ff_product(2, w.rows, &twice_rows));
  DATAMUNGE_TRY(ff_product(active ? (eight ? 11 : 7) : 2, w.cells, &cell_entries));
  DATAMUNGE_TRY(ff_add(twice_rows, cell_entries, &bound));
  if ((cap && bound > cap) ||
      (active && (w.cells > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FloodFillVisit) ||
                  slots > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FloodFillProbe))))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flood fill: complete trace entry cap or container limit");
  datamunge_algorithms_FloodFillTrace t;
  memset(&t, 0, sizeof t);
  t.work = w;
  const size_t bytes = w.cells ? w.cells * sizeof(int) : 1;
  t.input = (int*)datamunge_alloc(bytes);
  t.output = (int*)datamunge_alloc(bytes);
  int** out_rows = (int**)datamunge_alloc(rows ? rows * sizeof(int*) : 1);
  if (!t.input || !t.output || !out_rows) {
    datamunge_free(out_rows);
    datamunge_algorithms_FloodFillTrace_free(&t);
    return ff_oom();
  }
  for (size_t i = 0; i < rows; ++i) {
    if (w.cols) {
      memcpy(t.input + i * w.cols, grid[i], w.cols * sizeof(int));
      memcpy(t.output + i * w.cols, grid[i], w.cols * sizeof(int));
    }
    out_rows[i] = t.output + i * w.cols;
  }
  const datamunge_status st = ff_traverse_rows(out_rows, &t.work, eight, &t);
  datamunge_free(out_rows);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FloodFillTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_flood_fill_example(int* out) {
  static const int example[DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_ROWS * DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_COLS] =
      {1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0};
  memcpy(out, example, sizeof example);
}
