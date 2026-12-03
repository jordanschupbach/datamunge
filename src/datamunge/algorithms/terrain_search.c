/** @file terrain_search.c
 *  @brief A*, beam, beam-stack and Dijkstra searches on 8-connected elevation grids, and energy
 *         edges for Bellman-Ford, behind datamunge/algorithms/terrain_search.h. */
#include <datamunge/algorithms/terrain_search.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "terrain search: out of memory"); }

/* ------------------------------------------------------------------ growable arrays */

/** @brief Growable size_t array. */
typedef struct svec {
  size_t* d;
  size_t n, cap;
} svec;

static datamunge_status svec_push(svec* v, size_t x) {
  if (v->n == v->cap) {
    const size_t cap = v->cap ? 2 * v->cap : 16;
    if (cap > SIZE_MAX / sizeof(size_t)) return no_memory();
    size_t* p = (size_t*)datamunge_realloc(v->d, cap * sizeof(size_t));
    if (!p) return no_memory();
    v->d = p;
    v->cap = cap;
  }
  v->d[v->n++] = x;
  return DATAMUNGE_OK;
}

/** @brief Growable double array. */
typedef struct dvec {
  double* d;
  size_t n, cap;
} dvec;

static datamunge_status dvec_push(dvec* v, double x) {
  if (v->n == v->cap) {
    const size_t cap = v->cap ? 2 * v->cap : 16;
    if (cap > SIZE_MAX / sizeof(double)) return no_memory();
    double* p = (double*)datamunge_realloc(v->d, cap * sizeof(double));
    if (!p) return no_memory();
    v->d = p;
    v->cap = cap;
  }
  v->d[v->n++] = x;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ min-heap over tuples */

/** @brief Heap entry: up to three double keys, then the cell (std::tuple order). */
typedef struct hentry {
  double k[3];
  size_t cell;
} hentry;

/** @brief Binary min-heap with lexicographic (operator<) entry order over nkeys keys. */
typedef struct heap {
  hentry* d;
  size_t n, cap;
  int nkeys;
} heap;

/** @brief std::tuple operator< over the first nkeys doubles and the cell. */
static int entry_less(const hentry* a, const hentry* b, int nkeys) {
  for (int i = 0; i < nkeys; ++i) {
    if (a->k[i] < b->k[i]) return 1;
    if (b->k[i] < a->k[i]) return 0;
  }
  return a->cell < b->cell;
}

static datamunge_status heap_push(heap* h, hentry e) {
  if (h->n == h->cap) {
    const size_t cap = h->cap ? 2 * h->cap : 64;
    if (cap > SIZE_MAX / sizeof(hentry)) return no_memory();
    hentry* p = (hentry*)datamunge_realloc(h->d, cap * sizeof(hentry));
    if (!p) return no_memory();
    h->d = p;
    h->cap = cap;
  }
  size_t i = h->n++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    if (!entry_less(&e, &h->d[parent], h->nkeys)) break;
    h->d[i] = h->d[parent];
    i = parent;
  }
  h->d[i] = e;
  return DATAMUNGE_OK;
}

static hentry heap_pop(heap* h) {
  const hentry top = h->d[0];
  const hentry last = h->d[--h->n];
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= h->n) break;
    if (c + 1 < h->n && entry_less(&h->d[c + 1], &h->d[c], h->nkeys)) ++c;
    if (!entry_less(&h->d[c], &last, h->nkeys)) break;
    h->d[i] = h->d[c];
    i = c;
  }
  if (h->n) h->d[i] = last;
  return top;
}

/* ------------------------------------------------------------------ grid helpers */

static const int kDr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
static const int kDc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

/** @brief In-grid neighbours of @p cell in kDr/kDc order; returns their number. */
static int neighbours(const datamunge_algorithms_TerrainGrid* g, size_t cell, size_t out[8]) {
  const long r = (long)(cell / g->cols), c = (long)(cell % g->cols);
  int k = 0;
  for (int i = 0; i < 8; ++i) {
    const long rr = r + kDr[i], cc = c + kDc[i];
    if (rr < 0 || cc < 0 || rr >= (long)g->rows || cc >= (long)g->cols) continue;
    out[k++] = (size_t)rr * g->cols + (size_t)cc;
  }
  return k;
}

/** @brief True when @p candidate beats @p current by more than rounding noise. */
static int improves(double candidate, double current) {
  return candidate < current - 1e-12 * (1.0 + fabs(candidate));
}

/** @brief Grid consistency and cell range check. */
static datamunge_status check(const datamunge_algorithms_TerrainGrid* g, size_t cell, const char* what) {
  if (g->rows == 0 || g->cols == 0 || g->elevation_size != g->rows * g->cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain search: elevation must have rows * cols values");
  if (cell >= g->elevation_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain search: %s out of range", what);
  return DATAMUNGE_OK;
}

/** @brief Step cost between neighbours (no checks). */
static double step_cost(const datamunge_algorithms_TerrainGrid* g, size_t from, size_t to) {
  const long dr = labs((long)(from / g->cols) - (long)(to / g->cols));
  const long dc = labs((long)(from % g->cols) - (long)(to % g->cols));
  const double horizontal = g->cell_size * (dr + dc == 2 ? sqrt(2.0) : 1.0);
  const double rise = g->elevation[to] - g->elevation[from];
  return horizontal + g->climb_cost * (0.0 < rise ? rise : 0.0);
}

/** @brief Heuristic (no checks). */
static double heuristic(const datamunge_algorithms_TerrainGrid* g, size_t cell, size_t goal,
                        datamunge_algorithms_TerrainHeuristic kind) {
  const double dr = fabs((double)(cell / g->cols) - (double)(goal / g->cols));
  const double dc = fabs((double)(cell % g->cols) - (double)(goal % g->cols));
  const double mx = dr < dc ? dc : dr, mn = dc < dr ? dc : dr;
  switch (kind) {
    case DATAMUNGE_ALGORITHMS_TERRAIN_ZERO: return 0.0;
    case DATAMUNGE_ALGORITHMS_TERRAIN_EUCLIDEAN: return g->cell_size * hypot(dr, dc);
    case DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE: return g->cell_size * (mx + (sqrt(2.0) - 1.0) * mn);
    case DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE_CLIMB: {
      const double rise = g->elevation[goal] - g->elevation[cell];
      return g->cell_size * (mx + (sqrt(2.0) - 1.0) * mn) + g->climb_cost * (0.0 < rise ? rise : 0.0);
    }
  }
  return 0.0;
}

datamunge_status datamunge_algorithms_terrain_step_cost(const datamunge_algorithms_TerrainGrid* g, size_t from,
                                                        size_t to, double* out) {
  DATAMUNGE_TRY(check(g, from, "from"));
  DATAMUNGE_TRY(check(g, to, "to"));
  const long dr = labs((long)(from / g->cols) - (long)(to / g->cols));
  const long dc = labs((long)(from % g->cols) - (long)(to % g->cols));
  if (dr > 1 || dc > 1 || dr + dc == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_step_cost: cells are not neighbours");
  *out = step_cost(g, from, to);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_terrain_heuristic(const datamunge_algorithms_TerrainGrid* g, size_t cell,
                                                        size_t goal, datamunge_algorithms_TerrainHeuristic kind,
                                                        double* out) {
  DATAMUNGE_TRY(check(g, cell, "cell"));
  DATAMUNGE_TRY(check(g, goal, "goal"));
  *out = heuristic(g, cell, goal, kind);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_TerrainPath_free(datamunge_algorithms_TerrainPath* p) {
  if (!p) return;
  datamunge_free(p->path);
  datamunge_free(p->expansion_order);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_TerrainBeamResult_free(datamunge_algorithms_TerrainBeamResult* r) {
  if (!r) return;
  datamunge_algorithms_TerrainPath_free(&r->best);
  datamunge_free(r->layer_start);
  datamunge_free(r->incumbent_costs);
  datamunge_free(r->incumbent_layers);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_TerrainBeamStackResult_free(datamunge_algorithms_TerrainBeamStackResult* r) {
  if (!r) return;
  datamunge_algorithms_TerrainPath_free(&r->best);
  datamunge_free(r->incumbent_costs);
  datamunge_free(r->incumbent_expansions);
  memset(r, 0, sizeof *r);
}

/** @brief Adds one step's length, ascent and descent to @p out. */
static void add_step_geometry(const datamunge_algorithms_TerrainGrid* g, size_t a, size_t b,
                              datamunge_algorithms_TerrainPath* out) {
  const int diagonal = (a / g->cols != b / g->cols) && (a % g->cols != b % g->cols);
  out->length += g->cell_size * (diagonal ? sqrt(2.0) : 1.0);
  const double dz = g->elevation[b] - g->elevation[a];
  if (dz > 0) out->ascent += fabs(dz);
  else out->descent += fabs(dz);
}

/** @brief Fills the path from @p parent (n = none) and its length, ascent and descent. */
static datamunge_status trace_path(const datamunge_algorithms_TerrainGrid* g, const size_t* parent, size_t end,
                                   datamunge_algorithms_TerrainPath* out) {
  const size_t n = g->elevation_size;
  size_t len = 0;
  for (size_t v = end; v != n; v = parent[v]) ++len;
  datamunge_free(out->path);
  out->path = (size_t*)datamunge_alloc((len ? len : 1) * sizeof(size_t));
  out->path_size = 0;
  if (!out->path) return no_memory();
  out->path_size = len;
  size_t k = len;
  for (size_t v = end; v != n; v = parent[v]) out->path[--k] = v;
  out->length = out->ascent = out->descent = 0.0;
  for (size_t i = 1; i < len; ++i) add_step_geometry(g, out->path[i - 1], out->path[i], out);
  return DATAMUNGE_OK;
}

/** @brief Moves a growable array into a path's expansion order. */
static void take_expansions(svec* order, datamunge_algorithms_TerrainPath* out) {
  out->expansion_order = order->d;
  out->expansion_count = order->n;
  order->d = NULL;
  order->n = order->cap = 0;
}

/* ------------------------------------------------------------------ table conversion */

/** @brief Merge sort of doubles (no NaN). */
static void sort_doubles(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_doubles(a, tmp, h);
  sort_doubles(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Sorted distinct values (std::map key order; the first-sorted of equivalent zeros kept). */
static size_t distinct(double* a, double* tmp, size_t n) {
  sort_doubles(a, tmp, n);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (k == 0 || a[k - 1] < a[i]) a[k++] = a[i];
  return k;
}

/** @brief Index of @p v among sorted distinct @p a. */
static size_t index_of(const double* a, size_t n, double v) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (a[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Uniform spacing of sorted distinct values. */
static datamunge_status uniform_step(const double* a, size_t n, double* step) {
  double prev = 0.0;
  *step = 0.0;
  for (size_t k = 0; k < n; ++k) {
    const double v = a[k];
    if (k == 1) *step = v - prev;
    if (k > 1 && fabs((v - prev) - *step) > 1e-9 * fabs(*step))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_from_frame: grid spacing must be uniform");
    prev = v;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_terrain_frame_axes(const double* x, const uint8_t* x_valid, const double* y,
                                                         const uint8_t* y_valid, size_t n, size_t* rows, size_t* cols,
                                                         double* cell_size, size_t* cells) {
  static const char* grid_msg = "terrain_from_frame: the table must hold one row per cell of a full grid";
  for (size_t i = 0; i < n; ++i)
    if ((x_valid && !x_valid[i]) || (y_valid && !y_valid[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
  /* NaN keys made the original std::map ordering undefined; they are rejected. */
  for (size_t i = 0; i < n; ++i)
    if (isnan(x[i]) || isnan(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", grid_msg);
  datamunge_status st = DATAMUNGE_OK;
  double* xs = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  double* ys = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  double* tmp = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!xs || !ys || !tmp) {
    st = no_memory();
    goto done;
  }
  if (n) {
    memcpy(xs, x, n * sizeof(double));
    memcpy(ys, y, n * sizeof(double));
  }
  const size_t nx = distinct(xs, tmp, n), ny = distinct(ys, tmp, n);
  if (nx < 2 || ny < 2 || nx * ny != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", grid_msg);
    goto done;
  }
  double dx = 0, dy = 0;
  if ((st = uniform_step(xs, nx, &dx)) != DATAMUNGE_OK) goto done;
  if ((st = uniform_step(ys, ny, &dy)) != DATAMUNGE_OK) goto done;
  if (fabs(dx - dy) > 1e-9 * fabs(dx)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_from_frame: x and y spacing must be equal");
    goto done;
  }
  *rows = nx;
  *cols = ny;
  *cell_size = dx;
  for (size_t i = 0; i < n; ++i) cells[i] = index_of(xs, nx, x[i]) * ny + index_of(ys, ny, y[i]);
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_algorithms_terrain_frame_fill(const size_t* cells, const double* elevation,
                                                         const uint8_t* valid, size_t n, double* out) {
  for (size_t i = 0; i < n; ++i) out[i] = NAN;
  for (size_t i = 0; i < n; ++i) {
    if (!isnan(out[cells[i]])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_from_frame: repeated cell");
    if (valid && !valid[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    out[cells[i]] = elevation[i];
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ A* and best-first */

datamunge_status datamunge_algorithms_terrain_a_star(const datamunge_algorithms_TerrainGrid* g, size_t start,
                                                     size_t goal, datamunge_algorithms_TerrainHeuristic kind,
                                                     double weight, int reopen,
                                                     datamunge_algorithms_TerrainPath* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check(g, start, "start"));
  DATAMUNGE_TRY(check(g, goal, "goal"));
  if (!(weight >= 1.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_a_star: weight must be at least 1");
  const size_t n = g->elevation_size;
  datamunge_status st = DATAMUNGE_OK;
  double* best = (double*)datamunge_alloc(n * sizeof(double));
  double* h = (double*)datamunge_alloc(n * sizeof(double));
  size_t* parent = (size_t*)datamunge_alloc(n * sizeof(size_t));
  char* closed = (char*)datamunge_calloc(n, 1);
  heap open = {NULL, 0, 0, 2};
  svec order = {NULL, 0, 0};
  if (!best || !h || !parent || !closed) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    best[i] = INFINITY;
    h[i] = -1.0;
    parent[i] = n;
  }
#define HEUR(c) (h[(c)] < 0.0 ? (h[(c)] = heuristic(g, (c), goal, kind)) : h[(c)])
  best[start] = 0.0;
  {
    hentry e = {{weight * HEUR(start), 0.0, 0.0}, start};
    if ((st = heap_push(&open, e)) != DATAMUNGE_OK) goto done;
  }
  out->pushes = 1;
  while (open.n) {
    const hentry top = heap_pop(&open);
    const size_t u = top.cell;
    if (-top.k[1] > best[u] || (!reopen && closed[u])) continue;
    closed[u] = 1;
    if ((st = svec_push(&order, u)) != DATAMUNGE_OK) goto done;
    if (u == goal) {
      out->found = 1;
      out->cost = best[u];
      if ((st = trace_path(g, parent, u, out)) != DATAMUNGE_OK) goto done;
      goto done;
    }
    size_t nb[8];
    const int k = neighbours(g, u, nb);
    for (int i = 0; i < k; ++i) {
      const size_t v = nb[i];
      if (!reopen && closed[v]) continue;
      const double cand = best[u] + step_cost(g, u, v);
      if (improves(cand, best[v])) {
        best[v] = cand;
        parent[v] = u;
        hentry e = {{cand + weight * HEUR(v), -cand, 0.0}, v};
        if ((st = heap_push(&open, e)) != DATAMUNGE_OK) goto done;
        ++out->pushes;
      }
    }
  }
#undef HEUR
done:
  take_expansions(&order, out);
  datamunge_free(best);
  datamunge_free(h);
  datamunge_free(parent);
  datamunge_free(closed);
  datamunge_free(open.d);
  if (st != DATAMUNGE_OK) datamunge_algorithms_TerrainPath_free(out);
  return st;
}

datamunge_status datamunge_algorithms_terrain_best_first(const datamunge_algorithms_TerrainGrid* g, size_t start,
                                                         size_t goal, const double* hv, size_t hsize, double g_weight,
                                                         datamunge_algorithms_TerrainPath* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check(g, start, "start"));
  DATAMUNGE_TRY(check(g, goal, "goal"));
  const size_t n = g->elevation_size;
  if (hsize != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_best_first: one heuristic value per cell");
  if (!(g_weight >= 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_best_first: g_weight must be non-negative");
  datamunge_status st = DATAMUNGE_OK;
  double* best = (double*)datamunge_alloc(n * sizeof(double));
  size_t* parent = (size_t*)datamunge_alloc(n * sizeof(size_t));
  char* closed = (char*)datamunge_calloc(n, 1);
  heap open = {NULL, 0, 0, 3};
  svec order = {NULL, 0, 0};
  if (!best || !parent || !closed) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    best[i] = INFINITY;
    parent[i] = n;
  }
  best[start] = 0.0;
  {
    hentry e = {{hv[start], hv[start], 0.0}, start};
    if ((st = heap_push(&open, e)) != DATAMUNGE_OK) goto done;
  }
  out->pushes = 1;
  while (open.n) {
    const hentry top = heap_pop(&open);
    const size_t u = top.cell;
    if (closed[u] || top.k[2] > best[u]) continue;
    closed[u] = 1;
    if ((st = svec_push(&order, u)) != DATAMUNGE_OK) goto done;
    if (u == goal) {
      out->found = 1;
      out->cost = best[u];
      st = trace_path(g, parent, u, out);
      goto done;
    }
    size_t nb[8];
    const int k = neighbours(g, u, nb);
    for (int i = 0; i < k; ++i) {
      const size_t v = nb[i];
      if (closed[v]) continue;
      const double cand = best[u] + step_cost(g, u, v);
      if (improves(cand, best[v])) {
        best[v] = cand;
        parent[v] = u;
        hentry e = {{g_weight * cand + hv[v], hv[v], cand}, v};
        if ((st = heap_push(&open, e)) != DATAMUNGE_OK) goto done;
        ++out->pushes;
      }
    }
  }
done:
  take_expansions(&order, out);
  datamunge_free(best);
  datamunge_free(parent);
  datamunge_free(closed);
  datamunge_free(open.d);
  if (st != DATAMUNGE_OK) datamunge_algorithms_TerrainPath_free(out);
  return st;
}

/* ------------------------------------------------------------------ beam search */

/** @brief Beam ranking context for the merge sort. */
typedef struct beam_ctx {
  const double* best;
  const double* h;
  int heuristic_only;
} beam_ctx;

static int beam_less(const beam_ctx* c, size_t a, size_t b) {
  const double ka = c->heuristic_only ? c->h[a] : c->best[a] + c->h[a];
  const double kb = c->heuristic_only ? c->h[b] : c->best[b] + c->h[b];
  if (ka != kb) return ka < kb;
  if (c->best[a] != c->best[b]) return c->best[a] < c->best[b];
  return a < b;
}

static void beam_sort(const beam_ctx* c, size_t* a, size_t* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  beam_sort(c, a, tmp, h);
  beam_sort(c, a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = beam_less(c, a[j], a[i]) ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_algorithms_terrain_beam_search(const datamunge_algorithms_TerrainGrid* g, size_t start,
                                                          size_t goal, datamunge_algorithms_TerrainHeuristic kind,
                                                          size_t width, datamunge_algorithms_BeamRanking ranking,
                                                          int stop_at_first,
                                                          datamunge_algorithms_TerrainBeamResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check(g, start, "start"));
  DATAMUNGE_TRY(check(g, goal, "goal"));
  if (width == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_beam_search: width must be at least 1");
  const size_t n = g->elevation_size;
  datamunge_status st = DATAMUNGE_OK;
  double* best = (double*)datamunge_alloc(n * sizeof(double));
  double* h = (double*)datamunge_alloc(n * sizeof(double));
  size_t* parent = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* stamp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  svec beam = {NULL, 0, 0}, next = {NULL, 0, 0}, order = {NULL, 0, 0}, layer_start = {NULL, 0, 0},
       inc_layers = {NULL, 0, 0};
  dvec inc_costs = {NULL, 0, 0};
  if (!best || !h || !parent || !stamp || !tmp) {
    st = no_memory();
    goto done;
  }
  for (size_t c = 0; c < n; ++c) {
    best[c] = INFINITY;
    parent[c] = n;
    h[c] = heuristic(g, c, goal, kind);
  }
  double incumbent = INFINITY;
  best[start] = 0.0;
  if (start == goal) {
    incumbent = 0.0;
    if ((st = dvec_push(&inc_costs, 0.0)) != DATAMUNGE_OK) goto done;
    if ((st = svec_push(&inc_layers, 0)) != DATAMUNGE_OK) goto done;
  } else if ((st = svec_push(&beam, start)) != DATAMUNGE_OK) {
    goto done;
  }
  const beam_ctx ctx = {best, h, ranking == DATAMUNGE_ALGORITHMS_BEAM_HEURISTIC};
  while (beam.n) {
    ++out->layers;
    out->max_beam = out->max_beam < beam.n ? beam.n : out->max_beam;
    if ((st = svec_push(&layer_start, order.n)) != DATAMUNGE_OK) goto done;
    next.n = 0;
    for (size_t b = 0; b < beam.n; ++b) {
      const size_t u = beam.d[b];
      if ((st = svec_push(&order, u)) != DATAMUNGE_OK) goto done;
      size_t nb[8];
      const int k = neighbours(g, u, nb);
      for (int i = 0; i < k; ++i) {
        const size_t v = nb[i];
        const double cand = best[u] + step_cost(g, u, v);
        if (!improves(cand, best[v])) continue;
        if (!improves(cand + h[v], incumbent)) {
          ++out->bound_pruned;
          continue;
        }
        best[v] = cand;
        parent[v] = u;
        if (v == goal) {
          incumbent = cand;
          if ((st = dvec_push(&inc_costs, cand)) != DATAMUNGE_OK) goto done;
          if ((st = svec_push(&inc_layers, out->layers)) != DATAMUNGE_OK) goto done;
          if (inc_costs.n == 1) out->first_layer = out->layers;
          continue;
        }
        if (stamp[v] != out->layers) {
          stamp[v] = out->layers;
          if ((st = svec_push(&next, v)) != DATAMUNGE_OK) goto done;
        }
      }
    }
    if (out->first_layer == out->layers) out->first_cost = incumbent;
    if (stop_at_first && inc_costs.n) break;
    {
      size_t kept = 0;
      for (size_t i = 0; i < next.n; ++i)
        if (improves(best[next.d[i]] + h[next.d[i]], incumbent)) next.d[kept++] = next.d[i];
      out->bound_pruned += next.n - kept;
      next.n = kept;
    }
    beam_sort(&ctx, next.d, tmp, next.n);
    if (next.n > width) {
      out->width_pruned += next.n - width;
      next.n = width;
    }
    const svec swap = beam;
    beam = next;
    next = swap;
  }
  if (inc_costs.n) {
    out->best.found = 1;
    if ((st = trace_path(g, parent, goal, &out->best)) != DATAMUNGE_OK) goto done;
    out->best.cost = 0.0;
    for (size_t k = 1; k < out->best.path_size; ++k)
      out->best.cost += step_cost(g, out->best.path[k - 1], out->best.path[k]);
  }
done:
  take_expansions(&order, &out->best);
  out->layer_start = layer_start.d;
  out->incumbent_costs = inc_costs.d;
  out->incumbent_layers = inc_layers.d;
  out->incumbent_count = inc_costs.n;
  datamunge_free(best);
  datamunge_free(h);
  datamunge_free(parent);
  datamunge_free(stamp);
  datamunge_free(tmp);
  datamunge_free(beam.d);
  datamunge_free(next.d);
  if (st != DATAMUNGE_OK) datamunge_algorithms_TerrainBeamResult_free(out);
  return st;
}

/* ------------------------------------------------------------------ beam-stack search */

/** @brief (f, cell): a total order on a layer's nodes (std::pair operator<). */
typedef struct key2 {
  double f;
  size_t cell;
} key2;

static int key_less(key2 a, key2 b) { return a.f < b.f || (!(b.f < a.f) && a.cell < b.cell); }
static int key_eq(key2 a, key2 b) { return a.f == b.f && a.cell == b.cell; }

/** @brief A stored node: cell, cost and parent index in the previous layer. */
typedef struct bnode {
  size_t cell;
  double g;
  size_t parent;
} bnode;

/** @brief A layer: nodes and the f-range [lo, hi) of its current slice. */
typedef struct blayer {
  bnode* nodes;
  size_t count;
  key2 lo, hi;
} blayer;

/** @brief A per-cell duplicate-check record (global stack, linked per cell). */
typedef struct sentry {
  double g;
  size_t prev;
} sentry;

/** @brief Beam-stack state. */
typedef struct bstack {
  const datamunge_algorithms_TerrainGrid* g;
  size_t n, goal, width;
  const double* h;
  blayer* layers;
  size_t nlayers, layer_cap;
  sentry* stored;
  size_t stored_n, stored_cap;
  size_t* head; /* top stored entry per cell, or SIZE_MAX */
  size_t stored_count;
  double* finished; /* NULL unless remember_finished */
  double* cand_g;
  size_t* cand_parent;
  size_t* cand_stamp;
  size_t stamp;
  size_t* cells;
  double bound;
  svec order;
  svec path;
  dvec inc_costs;
  svec inc_exp;
  datamunge_algorithms_TerrainBeamStackResult* out;
} bstack;

static double best_stored(const bstack* s, size_t c) {
  return s->head[c] == SIZE_MAX ? INFINITY : s->stored[s->head[c]].g;
}

static datamunge_status stored_push(bstack* s, size_t cell, double g) {
  if (s->stored_n == s->stored_cap) {
    const size_t cap = s->stored_cap ? 2 * s->stored_cap : 64;
    if (cap > SIZE_MAX / sizeof(sentry)) return no_memory();
    sentry* p = (sentry*)datamunge_realloc(s->stored, cap * sizeof(sentry));
    if (!p) return no_memory();
    s->stored = p;
    s->stored_cap = cap;
  }
  s->stored[s->stored_n].g = g;
  s->stored[s->stored_n].prev = s->head[cell];
  s->head[cell] = s->stored_n++;
  return DATAMUNGE_OK;
}

/** @brief Drops the top layer (its stored entries are the most recent ones). */
static void drop_top_layer(bstack* s) {
  blayer* top = &s->layers[s->nlayers - 1];
  for (size_t i = top->count; i-- > 0;) {
    const bnode* nd = &top->nodes[i];
    s->head[nd->cell] = s->stored[s->head[nd->cell]].prev;
    --s->stored_n;
  }
  if (s->finished)
    for (size_t i = 0; i < top->count; ++i) {
      const bnode* nd = &top->nodes[i];
      s->finished[nd->cell] = nd->g < s->finished[nd->cell] ? nd->g : s->finished[nd->cell];
    }
  s->stored_count -= top->count;
  datamunge_free(top->nodes);
  --s->nlayers;
}

static void sort_nodes(const bstack* s, bnode* a, bnode* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_nodes(s, a, tmp, h);
  sort_nodes(s, a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    const key2 kj = {a[j].g + s->h[a[j].cell], a[j].cell}, ki = {a[i].g + s->h[a[i].cell], a[i].cell};
    tmp[k++] = key_less(kj, ki) ? a[j++] : a[i++];
  }
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Builds layer l + 1 within [lo, hi) from layer l; narrows *hi if cut. */
static datamunge_status generate(bstack* s, size_t l, key2 lo, key2* hi, bnode** nodes_out, size_t* count_out) {
  *nodes_out = NULL;
  *count_out = 0;
  ++s->stamp;
  size_t ncells = 0;
  const blayer* above = &s->layers[l];
  for (size_t i = 0; i < above->count; ++i) {
    const bnode u = above->nodes[i];
    DATAMUNGE_TRY(svec_push(&s->order, u.cell));
    size_t nb[8];
    const int k = neighbours(s->g, u.cell, nb);
    for (int j = 0; j < k; ++j) {
      const size_t v = nb[j];
      const double cand = u.g + step_cost(s->g, u.cell, v);
      const key2 key = {cand + s->h[v], v};
      if (key_less(key, lo) || !key_less(key, *hi) || !improves(cand + s->h[v], s->bound)) continue;
      if (!improves(cand, best_stored(s, v))) continue;
      if (s->finished && !improves(cand, s->finished[v])) continue;
      if (v == s->goal) {
        s->bound = cand;
        DATAMUNGE_TRY(dvec_push(&s->inc_costs, cand));
        DATAMUNGE_TRY(svec_push(&s->inc_exp, s->order.n));
        s->path.n = 0;
        DATAMUNGE_TRY(svec_push(&s->path, v));
        size_t idx = i;
        for (size_t kk = l + 1; kk-- > 0;) {
          DATAMUNGE_TRY(svec_push(&s->path, s->layers[kk].nodes[idx].cell));
          idx = s->layers[kk].nodes[idx].parent;
        }
        for (size_t a = 0, b = s->path.n - 1; a < b; ++a, --b) {
          const size_t t = s->path.d[a];
          s->path.d[a] = s->path.d[b];
          s->path.d[b] = t;
        }
        continue;
      }
      if (s->cand_stamp[v] != s->stamp) {
        s->cand_stamp[v] = s->stamp;
        s->cand_g[v] = INFINITY;
        s->cells[ncells++] = v;
      }
      if (improves(cand, s->cand_g[v])) {
        s->cand_g[v] = cand;
        s->cand_parent[v] = i;
      }
    }
  }
  bnode* nodes = (bnode*)datamunge_alloc((ncells ? ncells : 1) * sizeof(bnode));
  bnode* tmp = (bnode*)datamunge_alloc((ncells ? ncells : 1) * sizeof(bnode));
  if (!nodes || !tmp) {
    datamunge_free(nodes);
    datamunge_free(tmp);
    return no_memory();
  }
  size_t count = 0;
  for (size_t i = 0; i < ncells; ++i) {
    const size_t v = s->cells[i];
    if (improves(s->cand_g[v] + s->h[v], s->bound)) {
      nodes[count].cell = v;
      nodes[count].g = s->cand_g[v];
      nodes[count].parent = s->cand_parent[v];
      ++count;
    }
  }
  sort_nodes(s, nodes, tmp, count);
  datamunge_free(tmp);
  if (count > s->width) {
    hi->f = nodes[s->width].g + s->h[nodes[s->width].cell];
    hi->cell = nodes[s->width].cell;
    count = s->width;
  }
  *nodes_out = nodes;
  *count_out = count;
  return DATAMUNGE_OK;
}

/** @brief Pushes a layer (takes ownership of @p nodes). */
static datamunge_status push_layer(bstack* s, bnode* nodes, size_t count, key2 lo, key2 hi) {
  if (s->nlayers == s->layer_cap) {
    const size_t cap = s->layer_cap ? 2 * s->layer_cap : 16;
    blayer* p = cap > SIZE_MAX / sizeof(blayer) ? NULL : (blayer*)datamunge_realloc(s->layers, cap * sizeof(blayer));
    if (!p) {
      datamunge_free(nodes);
      return no_memory();
    }
    s->layers = p;
    s->layer_cap = cap;
  }
  const size_t l = s->nlayers;
  for (size_t i = 0; i < count; ++i) {
    const double b = best_stored(s, nodes[i].cell);
    datamunge_status st = stored_push(s, nodes[i].cell, nodes[i].g < b ? nodes[i].g : b);
    if (st != DATAMUNGE_OK) {
      /* Roll back the entries pushed for this layer. */
      for (size_t k = i; k-- > 0;) {
        s->head[nodes[k].cell] = s->stored[s->head[nodes[k].cell]].prev;
        --s->stored_n;
      }
      datamunge_free(nodes);
      return st;
    }
  }
  s->stored_count += count;
  s->layers[l].nodes = nodes;
  s->layers[l].count = count;
  s->layers[l].lo = lo;
  s->layers[l].hi = hi;
  ++s->nlayers;
  s->out->max_stored = s->out->max_stored < s->stored_count ? s->stored_count : s->out->max_stored;
  s->out->max_depth = s->out->max_depth < l ? l : s->out->max_depth;
  return DATAMUNGE_OK;
}

static int over_budget(const bstack* s, size_t max_expansions) {
  return max_expansions != 0 && s->order.n >= max_expansions;
}

datamunge_status datamunge_algorithms_terrain_beam_stack_search(const datamunge_algorithms_TerrainGrid* g,
                                                                size_t start, size_t goal,
                                                                datamunge_algorithms_TerrainHeuristic kind,
                                                                size_t width, double upper_bound,
                                                                int remember_finished, size_t max_expansions,
                                                                datamunge_algorithms_TerrainBeamStackResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check(g, start, "start"));
  DATAMUNGE_TRY(check(g, goal, "goal"));
  if (width == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_beam_stack_search: width must be at least 1");
  const size_t n = g->elevation_size;
  datamunge_status st = DATAMUNGE_OK;
  bstack s;
  memset(&s, 0, sizeof s);
  s.g = g;
  s.n = n;
  s.goal = goal;
  s.width = width;
  s.out = out;
  s.bound = upper_bound;
  double* h = (double*)datamunge_alloc(n * sizeof(double));
  s.h = h;
  s.head = (size_t*)datamunge_alloc(n * sizeof(size_t));
  s.cand_g = (double*)datamunge_alloc(n * sizeof(double));
  s.cand_parent = (size_t*)datamunge_calloc(n, sizeof(size_t));
  s.cand_stamp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  s.cells = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (remember_finished) s.finished = (double*)datamunge_alloc(n * sizeof(double));
  if (!h || !s.head || !s.cand_g || !s.cand_parent || !s.cand_stamp || !s.cells || (remember_finished && !s.finished)) {
    st = no_memory();
    goto done;
  }
  for (size_t c = 0; c < n; ++c) {
    h[c] = heuristic(g, c, goal, kind);
    s.head[c] = SIZE_MAX;
    s.cand_g[c] = INFINITY;
    if (s.finished) s.finished[c] = INFINITY;
  }
  const key2 lowest = {-INFINITY, 0}, highest = {INFINITY, n};
  {
    bnode* first = (bnode*)datamunge_alloc(sizeof(bnode));
    if (!first) {
      st = no_memory();
      goto done;
    }
    first->cell = start;
    first->g = 0.0;
    first->parent = 0;
    s.layers = (blayer*)datamunge_alloc(16 * sizeof(blayer));
    if (!s.layers) {
      datamunge_free(first);
      st = no_memory();
      goto done;
    }
    s.layer_cap = 16;
    s.layers[0].nodes = first;
    s.layers[0].count = 1;
    s.layers[0].lo = lowest;
    s.layers[0].hi = highest;
    s.nlayers = 1;
    s.stored_count = 1;
    if ((st = stored_push(&s, start, 0.0)) != DATAMUNGE_OK) goto done;
  }
  if (start == goal) {
    s.bound = 0.0;
    if ((st = dvec_push(&s.inc_costs, 0.0)) != DATAMUNGE_OK) goto done;
    if ((st = svec_push(&s.inc_exp, 0)) != DATAMUNGE_OK) goto done;
    s.path.n = 0;
    if ((st = svec_push(&s.path, start)) != DATAMUNGE_OK) goto done;
  }
  int budget_hit = 0;
  while (s.bound > 0.0) {
    if (over_budget(&s, max_expansions)) {
      budget_hit = 1;
      break;
    }
    key2 hi = highest;
    bnode* nodes = NULL;
    size_t count = 0;
    if ((st = generate(&s, s.nlayers - 1, lowest, &hi, &nodes, &count)) != DATAMUNGE_OK) goto done;
    if (count) {
      if ((st = push_layer(&s, nodes, count, lowest, hi)) != DATAMUNGE_OK) goto done;
      continue;
    }
    datamunge_free(nodes);
    int resumed = 0;
    while (s.nlayers > 1 && !resumed) {
      const blayer* top = &s.layers[s.nlayers - 1];
      if (key_eq(top->hi, highest) || !improves(top->hi.f, s.bound)) {
        drop_top_layer(&s);
        continue;
      }
      if (over_budget(&s, max_expansions)) break;
      const key2 lo = top->hi;
      drop_top_layer(&s);
      ++out->backtracks;
      key2 next_hi = highest;
      bnode* regen = NULL;
      size_t rcount = 0;
      if ((st = generate(&s, s.nlayers - 1, lo, &next_hi, &regen, &rcount)) != DATAMUNGE_OK) goto done;
      if (rcount) {
        if ((st = push_layer(&s, regen, rcount, lo, next_hi)) != DATAMUNGE_OK) goto done;
        resumed = 1;
      } else {
        datamunge_free(regen);
      }
    }
    if (!resumed) {
      budget_hit = over_budget(&s, max_expansions) && s.nlayers > 1;
      break;
    }
  }
  out->exhausted = !budget_hit;
  if (s.inc_costs.n) {
    out->best.found = 1;
    out->best.cost = 0.0;
    for (size_t k = 1; k < s.path.n; ++k) {
      const size_t a = s.path.d[k - 1], b = s.path.d[k];
      out->best.cost += step_cost(g, a, b);
      add_step_geometry(g, a, b, &out->best);
    }
  }
done:
  take_expansions(&s.order, &out->best);
  out->best.path = s.path.d;
  out->best.path_size = s.path.n;
  out->incumbent_costs = s.inc_costs.d;
  out->incumbent_expansions = s.inc_exp.d;
  out->incumbent_count = s.inc_costs.n;
  for (size_t l = 0; l < s.nlayers; ++l) datamunge_free(s.layers[l].nodes);
  datamunge_free(s.layers);
  datamunge_free(s.stored);
  datamunge_free(h);
  datamunge_free(s.head);
  datamunge_free(s.cand_g);
  datamunge_free(s.cand_parent);
  datamunge_free(s.cand_stamp);
  datamunge_free(s.cells);
  datamunge_free(s.finished);
  if (st != DATAMUNGE_OK) datamunge_algorithms_TerrainBeamStackResult_free(out);
  return st;
}

/* ------------------------------------------------------------------ Dijkstra and edges */

/** @brief Dijkstra over forward (reverse = 0) or reversed steps. */
static datamunge_status dijkstra(const datamunge_algorithms_TerrainGrid* g, size_t source, int reverse, double* dist) {
  const size_t n = g->elevation_size;
  for (size_t i = 0; i < n; ++i) dist[i] = INFINITY;
  heap open = {NULL, 0, 0, 1};
  datamunge_status st = DATAMUNGE_OK;
  dist[source] = 0.0;
  hentry e0 = {{0.0, 0.0, 0.0}, source};
  if ((st = heap_push(&open, e0)) != DATAMUNGE_OK) goto done;
  while (open.n) {
    const hentry top = heap_pop(&open);
    const double d = top.k[0];
    const size_t v = top.cell;
    if (d > dist[v]) continue;
    size_t nb[8];
    const int k = neighbours(g, v, nb);
    for (int i = 0; i < k; ++i) {
      const size_t u = nb[i];
      const double cand = d + (reverse ? step_cost(g, u, v) : step_cost(g, v, u));
      if (improves(cand, dist[u])) {
        dist[u] = cand;
        hentry e = {{cand, 0.0, 0.0}, u};
        if ((st = heap_push(&open, e)) != DATAMUNGE_OK) goto done;
      }
    }
  }
done:
  datamunge_free(open.d);
  return st;
}

datamunge_status datamunge_algorithms_terrain_cost_to_go(const datamunge_algorithms_TerrainGrid* g, size_t goal,
                                                         double* out) {
  DATAMUNGE_TRY(check(g, goal, "goal"));
  return dijkstra(g, goal, 1, out);
}

datamunge_status datamunge_algorithms_terrain_cost_from(const datamunge_algorithms_TerrainGrid* g, size_t start,
                                                        double* out) {
  DATAMUNGE_TRY(check(g, start, "start"));
  return dijkstra(g, start, 0, out);
}

datamunge_status datamunge_algorithms_terrain_edges(const datamunge_algorithms_TerrainGrid* g,
                                                    datamunge_algorithms_TerrainEdge** edges, size_t* count) {
  *edges = NULL;
  *count = 0;
  DATAMUNGE_TRY(check(g, 0, "grid"));
  const size_t n = g->elevation_size;
  if (n > SIZE_MAX / 8 / sizeof(datamunge_algorithms_TerrainEdge)) return no_memory();
  datamunge_algorithms_TerrainEdge* e =
      (datamunge_algorithms_TerrainEdge*)datamunge_alloc(n * 8 * sizeof(datamunge_algorithms_TerrainEdge));
  if (!e) return no_memory();
  size_t m = 0;
  for (size_t u = 0; u < n; ++u) {
    size_t nb[8];
    const int k = neighbours(g, u, nb);
    for (int i = 0; i < k; ++i) {
      e[m].from = u;
      e[m].to = nb[i];
      e[m].cost = step_cost(g, u, nb[i]);
      ++m;
    }
  }
  *edges = e;
  *count = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_terrain_energy_edges(const datamunge_algorithms_TerrainGrid* g,
                                                           double descent_credit,
                                                           datamunge_algorithms_TerrainEdge** edges, size_t* count) {
  DATAMUNGE_TRY(datamunge_algorithms_terrain_edges(g, edges, count));
  for (size_t i = 0; i < *count; ++i) {
    datamunge_algorithms_TerrainEdge* e = &(*edges)[i];
    const double drop = g->elevation[e->from] - g->elevation[e->to];
    e->cost -= descent_credit * (0.0 < drop ? drop : 0.0);
  }
  return DATAMUNGE_OK;
}
