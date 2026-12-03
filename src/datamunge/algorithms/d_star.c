/** @file d_star.c
 *  @brief Exact bounded-label D* Lite with a preallocated indexed heap and repair capture. */
#include <datamunge/algorithms/d_star.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef datamunge_algorithms_DStarLite State;
typedef datamunge_algorithms_DStarKey Key;

static const Key infinite_key = {DATAMUNGE_D_STAR_INFINITY, DATAMUNGE_D_STAR_INFINITY};

/** @brief Lexicographic a < b. */
static int key_less(Key a, Key b) { return a.first < b.first || (a.first == b.first && a.second < b.second); }

/** @brief Whether a cell lies inside. */
static int inside(int row, int column, int rows, int columns) {
  return row >= 0 && column >= 0 && row < rows && column < columns;
}

/** @brief Exact widened Manhattan distance. */
static uint64_t manhattan(int ar, int ac, int br, int bc) {
  const int64_t dr = (int64_t)ar - br, dc = (int64_t)ac - bc;
  return (uint64_t)(dr < 0 ? -dr : dr) + (uint64_t)(dc < 0 ? -dc : dc);
}

datamunge_status datamunge_algorithms_d_star_dimensions(int rows, int columns, size_t limit, size_t* count) {
  if (rows <= 0 || columns <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "D* Lite grid dimensions must be positive");
  if (rows > INT_MAX / columns) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite cell count exceeds INT_MAX");
  const size_t n = (size_t)rows * (size_t)columns;
  if (limit && n > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite grid cell cap exceeded");
  *count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_d_star_coordinate(int row, int column, int rows, int columns) {
  if (!inside(row, column, rows, columns))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "D* Lite coordinate outside grid");
  return DATAMUNGE_OK;
}

/** @brief Row-major index. */
static size_t index_of(const State* s, int row, int column) { return (size_t)row * (size_t)s->columns + (size_t)column; }

/** @brief Whether vertex @p v at (@p r, @p c) is open. A blocked cell always has rhs = infinity
 *         (update_vertex() gives it no finite rhs, and occupancy only changes through
 *         update_cells(), which re-evaluates the cell), so a finite rhs proves the cell open
 *         without reading the occupancy callback. */
#define OPEN(s, v, r, c) ((s)->rhs[(v)] != DATAMUNGE_D_STAR_INFINITY || !(s)->blocked((s)->ctx, (int)(r), (int)(c)))

/** @brief In-bounds neighbours (down, up, right, left). */
static size_t neighbors(const State* s, size_t u, size_t out[4]) {
  const size_t columns = (size_t)s->columns, row = u / columns, column = u % columns;
  size_t count = 0;
  if (row + 1 < (size_t)s->rows) out[count++] = u + columns;
  if (row > 0) out[count++] = u - columns;
  if (column + 1 < columns) out[count++] = u + 1;
  if (column > 0) out[count++] = u - 1;
  return count;
}

/** @brief Current priority of @p u. */
static Key key(const State* s, size_t u) {
  const uint64_t m = s->rhs[u] < s->g[u] ? s->rhs[u] : s->g[u];
  if (m == DATAMUNGE_D_STAR_INFINITY) return infinite_key;
  const Key k = {m + manhattan(s->start_row, s->start_column, (int)(u / (size_t)s->columns),
                               (int)(u % (size_t)s->columns)) +
                     s->modifier,
                 m};
  return k;
}

/** @brief Heap order: key, then vertex id. */
static int before(const State* s, size_t a, size_t b) {
  return key_less(s->keys[a], s->keys[b]) ||
         (s->keys[a].first == s->keys[b].first && s->keys[a].second == s->keys[b].second && a < b);
}

static void swap_heap(State* s, size_t a, size_t b) {
  const size_t t = s->heap[a];
  s->heap[a] = s->heap[b];
  s->heap[b] = t;
  s->position[s->heap[a]] = a;
  s->position[s->heap[b]] = b;
}

static void sift_up(State* s, size_t p) {
  while (p > 0) {
    const size_t parent = (p - 1) / 2;
    if (!before(s, s->heap[p], s->heap[parent])) break;
    swap_heap(s, p, parent);
    p = parent;
  }
}

static void sift_down(State* s, size_t p) {
  for (;;) {
    size_t child = 2 * p + 1;
    if (child >= s->heap_size) return;
    if (child + 1 < s->heap_size && before(s, s->heap[child + 1], s->heap[child])) ++child;
    if (!before(s, s->heap[child], s->heap[p])) return;
    swap_heap(s, p, child);
    p = child;
  }
}

static void erase(State* s, size_t u) {
  const size_t p = s->position[u];
  if (p == SIZE_MAX) return;
  swap_heap(s, p, s->heap_size - 1);
  --s->heap_size;
  if (s->heap_pop) s->heap_pop(s->heap_ctx);
  s->position[u] = SIZE_MAX;
  ++s->pending.queue_removals;
  if (p < s->heap_size) {
    if (p > 0 && before(s, s->heap[p], s->heap[(p - 1) / 2]))
      sift_up(s, p);
    else
      sift_down(s, p);
  }
}

static datamunge_status insert(State* s, size_t u, Key priority) {
  if (s->position[u] != SIZE_MAX) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "D* Lite duplicate indexed entry");
  s->keys[u] = priority;
  s->position[u] = s->heap_size;
  if (s->heap_push)
    s->heap_push(s->heap_ctx, u);
  else
    s->heap[s->heap_size] = u;
  ++s->heap_size;
  sift_up(s, s->heap_size - 1);
  ++s->pending.queue_inserts;
  if (s->pending.queue_peak < s->heap_size) s->pending.queue_peak = s->heap_size;
  return DATAMUNGE_OK;
}

static datamunge_status update_vertex(State* s, size_t u) {
  ++s->pending.vertex_updates;
  const size_t columns = (size_t)s->columns, ur = u / columns, uc = u % columns;
  uint64_t rhs = DATAMUNGE_D_STAR_INFINITY;
  if (ur == (size_t)s->goal_row && uc == (size_t)s->goal_column) {
    if (!s->blocked(s->ctx, (int)ur, (int)uc)) rhs = 0;
  } else if (!s->blocked(s->ctx, (int)ur, (int)uc)) {
    /* Neighbours in down/up/right/left order; rhs is the smallest g + 1 (< count) over unblocked
       finite ones, so occupancy is read from the smallest candidate up until one is open. */
    size_t nr[4], nc[4], count = 0;
    if (ur + 1 < (size_t)s->rows) { nr[count] = ur + 1; nc[count++] = uc; }
    if (ur > 0) { nr[count] = ur - 1; nc[count++] = uc; }
    if (uc + 1 < columns) { nr[count] = ur; nc[count++] = uc + 1; }
    if (uc > 0) { nr[count] = ur; nc[count++] = uc - 1; }
    uint64_t cost[4];
    size_t pick[4], m = 0;
    for (size_t i = 0; i < count; ++i) {
      ++s->pending.neighbor_checks;
      const uint64_t gv = s->g[nr[i] * columns + nc[i]];
      if (gv == DATAMUNGE_D_STAR_INFINITY || !(gv + 1 < s->count)) continue;
      size_t k = m++;
      while (k > 0 && gv + 1 < cost[k - 1]) {
        cost[k] = cost[k - 1];
        pick[k] = pick[k - 1];
        --k;
      }
      cost[k] = gv + 1;
      pick[k] = i;
    }
    for (size_t k = 0; k < m; ++k)
      if (OPEN(s, nr[pick[k]] * columns + nc[pick[k]], nr[pick[k]], nc[pick[k]])) {
        rhs = cost[k];
        break;
      }
  }
  s->rhs[u] = rhs;
  erase(s, u);
  if (s->g[u] != s->rhs[u]) return insert(s, u, key(s, u));
  return DATAMUNGE_OK;
}

/** @brief Ensures every counter has room for @p units more operations. */
static datamunge_status work_room(const State* s, size_t units) {
  const size_t max = SIZE_MAX;
  if (units >= max / 128) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite work bound overflow");
  const size_t room = 128 * (units + 1);
  const datamunge_algorithms_DStarWork* w = &s->pending;
  const size_t values[11] = {w->changed_cells, w->start_moves,    w->vertex_updates, w->neighbor_checks,
                             w->queue_inserts, w->queue_removals, w->pops,           w->lowerings,
                             w->raisings,      w->key_refreshes,  w->queue_peak};
  for (int i = 0; i < 11; ++i)
    if (values[i] > max - room)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite work counter headroom exhausted");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_DStarLite_init(State* s) {
  memset(&s->pending, 0, sizeof s->pending);
  s->modifier = 0;
  s->heap_size = 0;
  for (size_t i = 0; i < s->count; ++i) {
    s->g[i] = DATAMUNGE_D_STAR_INFINITY;
    s->rhs[i] = DATAMUNGE_D_STAR_INFINITY;
    s->position[i] = SIZE_MAX;
    s->keys[i] = infinite_key;
  }
  if (!s->blocked(s->ctx, s->goal_row, s->goal_column)) {
    const size_t target = index_of(s, s->goal_row, s->goal_column);
    s->rhs[target] = 0;
    return insert(s, target, key(s, target));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_DStarLite_update_cells(State* s, const int* cells, const unsigned char* blocked,
                                                             size_t n) {
  for (size_t i = 0; i < n; ++i)
    DATAMUNGE_TRY(datamunge_algorithms_d_star_coordinate(cells[2 * i], cells[2 * i + 1], s->rows, s->columns));
  DATAMUNGE_TRY(work_room(s, n));
  for (size_t i = 0; i < n; ++i) {
    const int row = cells[2 * i], column = cells[2 * i + 1], want = blocked[i] != 0;
    if ((s->blocked(s->ctx, row, column) != 0) == want) continue;
    s->set_blocked(s->ctx, row, column, want);
    ++s->pending.changed_cells;
    const size_t u = index_of(s, row, column);
    DATAMUNGE_TRY(update_vertex(s, u));
    size_t next[4];
    const size_t count = neighbors(s, u, next);
    for (size_t k = 0; k < count; ++k) DATAMUNGE_TRY(update_vertex(s, next[k]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_DStarLite_move_start(State* s, int row, int column) {
  DATAMUNGE_TRY(datamunge_algorithms_d_star_coordinate(row, column, s->rows, s->columns));
  if (row == s->start_row && column == s->start_column) return DATAMUNGE_OK;
  DATAMUNGE_TRY(work_room(s, 1));
  const uint64_t delta = manhattan(s->start_row, s->start_column, row, column),
                 limit = DATAMUNGE_D_STAR_INFINITY - 4 * (uint64_t)s->count;
  if (s->modifier > limit - delta)
    return datamunge_error(DATAMUNGE_OVERFLOW, "D* Lite movement key headroom exhausted");
  s->modifier += delta;
  s->start_row = row;
  s->start_column = column;
  ++s->pending.start_moves;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DStarRoute_free(datamunge_algorithms_DStarRoute* r) {
  if (!r) return;
  datamunge_free(r->cells);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_DStarTrace_free(datamunge_algorithms_DStarTrace* t) {
  if (!t) return;
  datamunge_free(t->initial_g);
  datamunge_free(t->initial_rhs);
  datamunge_free(t->final_g);
  datamunge_free(t->final_rhs);
  datamunge_free(t->open_vertex);
  datamunge_free(t->open_key);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

/** @brief Appends one route cell (to route_push or the library buffer). */
static datamunge_status route_cell(const State* s, datamunge_algorithms_DStarRoute* r, size_t* cap, int row,
                                   int column) {
  if (s->route_push) {
    s->route_push(s->route_ctx, row, column);
  } else {
    if (r->length == *cap) {
      const size_t next = *cap ? 2 * *cap : 64;
      int* c = (int*)datamunge_realloc(r->cells, 2 * next * sizeof(int));
      if (!c) return DATAMUNGE_NO_MEMORY;
      r->cells = c;
      *cap = next;
    }
    r->cells[2 * r->length] = row;
    r->cells[2 * r->length + 1] = column;
  }
  ++r->length;
  return DATAMUNGE_OK;
}

/** @brief Greedy descent along g from the start. */
static datamunge_status route(const State* s, datamunge_algorithms_DStarRoute* r) {
  memset(r, 0, sizeof *r);
  const size_t source = index_of(s, s->start_row, s->start_column), target = index_of(s, s->goal_row, s->goal_column);
  if (s->blocked(s->ctx, s->start_row, s->start_column) || s->blocked(s->ctx, s->goal_row, s->goal_column) ||
      s->g[source] == DATAMUNGE_D_STAR_INFINITY)
    return DATAMUNGE_OK;
  const uint64_t* g = s->g;
  const size_t columns = (size_t)s->columns, rows = (size_t)s->rows, count_cells = s->count;
  size_t cap = 0, u = source, ur = (size_t)s->start_row, uc = (size_t)s->start_column;
  datamunge_status st = route_cell(s, r, &cap, s->start_row, s->start_column);
  while (st == DATAMUNGE_OK && u != target) {
    /* Neighbours in down/up/right/left order with their coordinates (no division). */
    size_t nv[4], nr[4], nc[4], count = 0;
    if (ur + 1 < rows) { nv[count] = u + columns; nr[count] = ur + 1; nc[count++] = uc; }
    if (ur > 0) { nv[count] = u - columns; nr[count] = ur - 1; nc[count++] = uc; }
    if (uc + 1 < columns) { nv[count] = u + 1; nr[count] = ur; nc[count++] = uc + 1; }
    if (uc > 0) { nv[count] = u - 1; nr[count] = ur; nc[count++] = uc - 1; }
    /* The smallest (g + 1, id) over unblocked finite neighbours: order the finite candidates,
       then read occupancy from the front until one is open (usually the first). */
    uint64_t cost[4];
    size_t pick[4], m = 0;
    for (size_t i = 0; i < count; ++i) {
      const size_t v = nv[i];
      if (g[v] == DATAMUNGE_D_STAR_INFINITY) continue;
      const uint64_t c = g[v] + 1;
      size_t k = m++;
      while (k > 0 && (c < cost[k - 1] || (c == cost[k - 1] && v < nv[pick[k - 1]]))) {
        cost[k] = cost[k - 1];
        pick[k] = pick[k - 1];
        --k;
      }
      cost[k] = c;
      pick[k] = i;
    }
    uint64_t best = DATAMUNGE_D_STAR_INFINITY;
    size_t winner = count_cells, wi = 0;
    for (size_t k = 0; k < m; ++k)
      if (OPEN(s, nv[pick[k]], nr[pick[k]], nc[pick[k]])) {
        best = cost[k];
        wi = pick[k];
        winner = nv[wi];
        break;
      }
    if (winner == count_cells || best != g[u] || g[winner] >= g[u] || r->length >= count_cells) {
      st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "D* Lite route descent invariant failed");
      break;
    }
    u = winner;
    ur = nr[wi];
    uc = nc[wi];
    st = route_cell(s, r, &cap, (int)ur, (int)uc);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_DStarRoute_free(r);
    return st;
  }
  r->found = 1;
  r->cost = (double)(r->length - 1);
  return DATAMUNGE_OK;
}

/** @brief Copies @p n labels into a new array. */
static uint64_t* copy_labels(const uint64_t* v, size_t n) {
  uint64_t* c = (uint64_t*)datamunge_alloc((n ? n : 1) * sizeof *c);
  if (c && n) memcpy(c, v, n * sizeof *c);
  return c;
}

/** @brief The repair loop. */
static datamunge_status run(State* s, datamunge_algorithms_DStarTrace* trace, size_t limit, size_t* step_cap) {
  DATAMUNGE_TRY(work_room(s, s->count));
  if (trace) {
    if (s->count > (SIZE_MAX - s->heap_size) / 5)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite trace count overflow");
    const size_t base = 5 * s->count + s->heap_size;
    if (limit && base > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite trace base cap exceeded");
    trace->captured_entries = base;
    trace->key_modifier = s->modifier;
    trace->work_before = s->pending;
    trace->initial_g = copy_labels(s->g, s->count);
    trace->initial_rhs = copy_labels(s->rhs, s->count);
    trace->nopen = s->heap_size;
    trace->open_vertex = (size_t*)datamunge_alloc((s->heap_size + 1) * sizeof(size_t));
    trace->open_key = (Key*)datamunge_alloc((s->heap_size + 1) * sizeof(Key));
    if (!trace->initial_g || !trace->initial_rhs || !trace->open_vertex || !trace->open_key) return DATAMUNGE_NO_MEMORY;
    for (size_t i = 0; i < s->heap_size; ++i) {
      trace->open_vertex[i] = s->heap[i];
      trace->open_key[i] = s->keys[s->heap[i]];
    }
  }
  const size_t source = index_of(s, s->start_row, s->start_column);
  for (;;) {
    const Key top = s->heap_size == 0 ? infinite_key : s->keys[s->heap[0]];
    if (!key_less(top, key(s, source)) && s->g[source] == s->rhs[source]) break;
    if (s->heap_size == 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "D* Lite inconsistent start without queue entry");
    const size_t u = s->heap[0];
    datamunge_algorithms_DStarStep step;
    step.vertex = u;
    step.old_key = s->keys[u];
    step.current_key = key(s, u);
    step.g_before = s->g[u];
    step.rhs_before = s->rhs[u];
    step.g_after = DATAMUNGE_D_STAR_INFINITY;
    step.rhs_after = DATAMUNGE_D_STAR_INFINITY;
    step.action = DATAMUNGE_D_STAR_REKEY;
    if (trace) {
      if (trace->captured_entries == SIZE_MAX || (limit && trace->captured_entries >= limit))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "D* Lite trace pop cap exceeded");
      if (trace->nsteps == *step_cap) {
        const size_t cap = *step_cap ? 2 * *step_cap : 64;
        datamunge_algorithms_DStarStep* st =
            (datamunge_algorithms_DStarStep*)datamunge_realloc(trace->steps, cap * sizeof *st);
        if (!st) return DATAMUNGE_NO_MEMORY;
        trace->steps = st;
        *step_cap = cap;
      }
      trace->steps[trace->nsteps++] = step;
      ++trace->captured_entries;
    }
    erase(s, u);
    ++s->pending.pops;
    size_t next[4], count;
    if (key_less(step.old_key, step.current_key)) {
      step.action = DATAMUNGE_D_STAR_REKEY;
      DATAMUNGE_TRY(insert(s, u, step.current_key));
      ++s->pending.key_refreshes;
    } else if (s->g[u] > s->rhs[u]) {
      step.action = DATAMUNGE_D_STAR_LOWER;
      s->g[u] = s->rhs[u];
      ++s->pending.lowerings;
      count = neighbors(s, u, next);
      for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(update_vertex(s, next[i]));
    } else {
      step.action = DATAMUNGE_D_STAR_RAISE;
      s->g[u] = DATAMUNGE_D_STAR_INFINITY;
      ++s->pending.raisings;
      DATAMUNGE_TRY(update_vertex(s, u));
      count = neighbors(s, u, next);
      for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(update_vertex(s, next[i]));
    }
    step.g_after = s->g[u];
    step.rhs_after = s->rhs[u];
    if (trace) trace->steps[trace->nsteps - 1] = step;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_DStarLite_repair(State* s, datamunge_algorithms_DStarTrace* trace, size_t limit,
                                                       datamunge_algorithms_DStarRoute* r,
                                                       datamunge_algorithms_DStarWork* work) {
  memset(r, 0, sizeof *r);
  if (trace) memset(trace, 0, sizeof *trace);
  size_t step_cap = 0;
  datamunge_status st = run(s, trace, limit, &step_cap);
  if (st == DATAMUNGE_OK) st = route(s, r);
  if (st == DATAMUNGE_OK && trace) {
    trace->final_g = copy_labels(s->g, s->count);
    trace->final_rhs = copy_labels(s->rhs, s->count);
    trace->final_top = s->heap_size == 0 ? infinite_key : s->keys[s->heap[0]];
    if (!trace->final_g || !trace->final_rhs) st = DATAMUNGE_NO_MEMORY;
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_DStarRoute_free(r);
    datamunge_algorithms_DStarTrace_free(trace);
    return st;
  }
  *work = s->pending;
  memset(&s->pending, 0, sizeof s->pending);
  s->pending.queue_peak = s->heap_size;
  return DATAMUNGE_OK;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

/** @brief Single-point layer. */
static datamunge_status point(datamunge_plot_PlotBuilder* p, int row, int column, datamunge_plot_RGB colour) {
  const double x = (double)column, y = -(double)row;
  return datamunge_plot_points(p, &x, 1, &y, 1, datamunge_text_of(""), colour, 10);
}

datamunge_status datamunge_algorithms_plot_grid_route(datamunge_plot_PlotBuilder* p, const unsigned char* blocked,
                                                      int rows, int columns, size_t max_cells, const int* cells,
                                                      size_t length, double cost, int found, int start_row,
                                                      int start_column, int goal_row, int goal_column) {
  size_t count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_d_star_dimensions(rows, columns, max_cells, &count));
  DATAMUNGE_TRY(datamunge_algorithms_d_star_coordinate(start_row, start_column, rows, columns));
  DATAMUNGE_TRY(datamunge_algorithms_d_star_coordinate(goal_row, goal_column, rows, columns));
  if (!found) {
    if (length != 0 || cost != 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid route failure record must be empty/zero");
  } else {
    if (length == 0 || cells[0] != start_row || cells[1] != start_column || cells[2 * length - 2] != goal_row ||
        cells[2 * length - 1] != goal_column || !isfinite(cost) || cost != (double)(length - 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid route endpoints/cost malformed");
    for (size_t i = 0; i < length; ++i) {
      const int r = cells[2 * i], c = cells[2 * i + 1];
      DATAMUNGE_TRY(datamunge_algorithms_d_star_coordinate(r, c, rows, columns));
      if (blocked[(size_t)r * (size_t)columns + (size_t)c] ||
          (i && manhattan(r, c, cells[2 * i - 2], cells[2 * i - 1]) != 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "grid route crosses blocked/nonadjacent cell");
    }
  }
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < columns; ++c) {
      const double x[4] = {c - .5, c + .5, c + .5, c - .5}, y[4] = {-r - .5, -r - .5, -r + .5, -r + .5};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, x, 4, y, 4,
                                           blocked[(size_t)r * (size_t)columns + (size_t)c] ? rgb(30, 41, 59)
                                                                                           : rgb(241, 245, 249),
                                           1));
    }
  const size_t most = (size_t)(rows > columns ? rows : columns);
  const size_t words = (found && length > most ? length : most) + 1;
  double* x = (double*)datamunge_alloc(2 * words * sizeof(double));
  datamunge_text* labels = (datamunge_text*)datamunge_alloc(most * sizeof(datamunge_text));
  char* digits = (char*)datamunge_alloc(most * 12);
  datamunge_status st = DATAMUNGE_OK;
  if (!x || !labels || !digits) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  {
    double* y = x + words;
    if (found) {
      for (size_t i = 0; i < length; ++i) {
        x[i] = cells[2 * i + 1];
        y[i] = -cells[2 * i];
      }
      st = datamunge_plot_line(p, x, length, y, length, datamunge_text_of("route"), rgb(37, 99, 235), 3);
      if (st == DATAMUNGE_OK)
        st = datamunge_plot_points(p, x, length, y, length, datamunge_text_of(""), rgb(37, 99, 235), 4);
      if (st != DATAMUNGE_OK) goto done;
    }
    const int same = start_row == goal_row && start_column == goal_column;
    st = point(p, start_row, start_column, rgb(134, 239, 172));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_text(p, start_column, -start_row - .12, datamunge_text_of(same ? "S=G" : "S"),
                               rgb(15, 23, 42), 16, 0.5);
    if (st == DATAMUNGE_OK && !same) {
      st = point(p, goal_row, goal_column, rgb(253, 186, 116));
      if (st == DATAMUNGE_OK)
        st = datamunge_plot_text(p, goal_column, -goal_row - .12, datamunge_text_of("G"), rgb(15, 23, 42), 16, 0.5);
    }
    if (st != DATAMUNGE_OK) goto done;
    for (int c = 0; c < columns; ++c) {
      char* d = digits + 12 * (size_t)c;
      const int len = snprintf(d, 12, "%d", c);
      x[c] = c;
      labels[c] = datamunge_text_n(d, (size_t)len);
    }
    st = datamunge_plot_x_ticks(p, x, (size_t)columns, labels, (size_t)columns);
    if (st != DATAMUNGE_OK) goto done;
    for (int r = rows - 1, k = 0; r >= 0; --r, ++k) {
      char* d = digits + 12 * (size_t)k;
      const int len = snprintf(d, 12, "%d", r);
      y[k] = -r;
      labels[k] = datamunge_text_n(d, (size_t)len);
    }
    st = datamunge_plot_y_ticks(p, y, (size_t)rows, labels, (size_t)rows);
    if (st != DATAMUNGE_OK) goto done;
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("column"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("row"));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -.5, columns - .5);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -rows + .5, 2.5);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Four-neighbor unit-grid route"));
  }
done:
  datamunge_free(x);
  datamunge_free(labels);
  datamunge_free(digits);
  return st;
}
