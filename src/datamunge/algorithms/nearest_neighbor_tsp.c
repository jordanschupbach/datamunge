/** @file nearest_neighbor_tsp.c
 *  @brief Nearest-city scan, captured histories and bounded permutation reference (see
 *         nearest_neighbor_tsp.h).
 */
#include <datamunge/algorithms/nearest_neighbor_tsp.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "nearest TSP: out of memory"); }

void datamunge_algorithms_NearestTSPTrace_free(datamunge_algorithms_NearestTSPTrace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_algorithms_TourResult_free(&t->analysis.result);
  datamunge_free(t->trials);
  datamunge_free(t->choices);
  datamunge_free(t->edges);
  memset(t, 0, sizeof *t);
}

static datamunge_status validate(const double* const* d, const size_t* w, size_t n, size_t start) {
  for (size_t i = 0; i < n; ++i)
    if (w[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest TSP: square matrix required");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(d[i][j]) || d[i][j] < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest TSP: finite nonnegative distances required");
  if (n && start >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest TSP: invalid start");
  if (n && n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest TSP: matrix/scan geometry overflow");
  return DATAMUNGE_OK;
}

/* Admits amount new owned units against the quota (no-op without a trace). */
static datamunge_status admit(datamunge_algorithms_NearestTSPTrace* out, size_t cap, size_t amount) {
  if (!out) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - out->captured_entries ||
      (cap && (out->captured_entries > cap || amount > cap - out->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest TSP: capture quota exceeded");
  out->captured_entries += amount;
  return DATAMUNGE_OK;
}

/* Makes room for one more element of size bytes in a growable array. */
static datamunge_status reserve(void** data, size_t count, size_t* capacity, size_t size) {
  if (count < *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  if (cap > SIZE_MAX / 2 / size) return no_memory();
  cap = *capacity ? 2 * cap : cap;
  void* grown = datamunge_realloc(*data, cap * size);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

typedef struct capacities {
  size_t trials, choices, edges;
} capacities;

/* Sequential route cost; saturate returns +inf on overflow instead of failing. */
static datamunge_status cost(const size_t* route, size_t size, const double* const* d,
                             datamunge_algorithms_NearestTSPTrace* out, capacities* caps, size_t cap, bool saturate,
                             double* result) {
  double sum = 0;
  for (size_t i = 1; i < size; ++i) {
    const size_t from = route[i - 1], to = route[i];
    const double weight = d[from][to];
    sum += weight;
    if (!isfinite(sum)) {
      if (saturate) {
        *result = INFINITY;
        return DATAMUNGE_OK;
      }
      return datamunge_error(DATAMUNGE_OVERFLOW, "nearest TSP: nonfinite accumulated cost");
    }
    if (out) {
      DATAMUNGE_TRY(admit(out, cap, 1));
      DATAMUNGE_TRY(reserve((void**)&out->edges, out->edge_count, &caps->edges, sizeof *out->edges));
      datamunge_algorithms_NearestTSPEdge e = {from, to, weight, sum};
      out->edges[out->edge_count++] = e;
    }
  }
  *result = sum;
  return DATAMUNGE_OK;
}

/* The greedy selection; a is zeroed first. On failure a's tour is released by the caller. */
static datamunge_status run(const double* const* d, size_t n, size_t start, datamunge_algorithms_NearestTSPTrace* out,
                            size_t cap, datamunge_algorithms_NearestTSPAnalysis* a) {
  memset(a, 0, sizeof *a);
  if (!n) return DATAMUNGE_OK;
  capacities caps = {0, 0, 0};
  bool* used = datamunge_calloc(n, sizeof *used);
  a->result.tour = datamunge_calloc(n + 1, sizeof *a->result.tour);
  datamunge_status st = DATAMUNGE_OK;
  if (!used || !a->result.tour || n == SIZE_MAX) {
    st = no_memory();
    goto done;
  }
  if ((st = admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
  a->result.tour[a->result.tour_size++] = start;
  used[start] = true;
  while (a->result.tour_size < n) {
    const size_t from = a->result.tour[a->result.tour_size - 1];
    size_t best = n;
    const size_t first = out ? out->trial_count : 0;
    size_t count = 0;
    for (size_t v = 0; v < n; ++v) {
      ++a->candidate_checks;
      if (used[v]) continue;
      const bool initial = best == n;
      bool improved = initial;
      if (!initial) {
        ++a->distance_comparisons;
        improved = d[from][v] < d[from][best];
      }
      if (improved) best = v;
      if (out) {
        if ((st = admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
        if ((st = reserve((void**)&out->trials, out->trial_count, &caps.trials, sizeof *out->trials)) != DATAMUNGE_OK)
          goto done;
        datamunge_algorithms_NearestTSPTrial t = {from, v, d[from][v], initial, improved};
        out->trials[out->trial_count++] = t;
      }
      ++count;
    }
    if (out) {
      if ((st = admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
      if ((st = reserve((void**)&out->choices, out->choice_count, &caps.choices, sizeof *out->choices)) !=
          DATAMUNGE_OK)
        goto done;
      datamunge_algorithms_NearestTSPChoice c = {from, best, d[from][best], first, count};
      out->choices[out->choice_count++] = c;
    }
    used[best] = true;
    if ((st = admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
    a->result.tour[a->result.tour_size++] = best;
  }
  if ((st = admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
  a->result.tour[a->result.tour_size++] = start;
  if ((st = cost(a->result.tour, a->result.tour_size, d, out, &caps, cap, false, &a->result.cost)) != DATAMUNGE_OK)
    goto done;
  a->edges_summed = n;
done:
  datamunge_free(used);
  return st;
}

datamunge_status datamunge_algorithms_nearest_neighbor_tsp_analyze(const double* const* rows, const size_t* widths,
                                                                   size_t n, size_t start,
                                                                   datamunge_algorithms_NearestTSPAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(rows, widths, n, start));
  const datamunge_status st = run(rows, n, start, NULL, 0, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_TourResult_free(&out->result);
  return st;
}

datamunge_status datamunge_algorithms_nearest_neighbor_tsp(const double* const* rows, const size_t* widths, size_t n,
                                                           size_t start, datamunge_algorithms_TourResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_NearestTSPAnalysis a;
  DATAMUNGE_TRY(datamunge_algorithms_nearest_neighbor_tsp_analyze(rows, widths, n, start, &a));
  *out = a.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nearest_neighbor_tsp_trace(const double* const* rows, const size_t* widths,
                                                                 size_t n, size_t start, size_t max_entries,
                                                                 datamunge_algorithms_NearestTSPTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(rows, widths, n, start));
  datamunge_status st = admit(out, max_entries, 1);
  if (st == DATAMUNGE_OK) st = admit(out, max_entries, n);
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) st = admit(out, max_entries, widths[i]);
  if (st == DATAMUNGE_OK && n) {
    out->input = datamunge_calloc(n * n, sizeof *out->input);
    if (!out->input) st = no_memory();
    for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) memcpy(out->input + i * n, rows[i], n * sizeof *out->input);
  }
  if (st == DATAMUNGE_OK) {
    out->input_size = n;
    out->start = start;
    st = run(rows, n, start, out, max_entries, &out->analysis);
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_NearestTSPTrace_free(out);
  return st;
}

/* Lexicographic next permutation of distinct values; false after the last one. */
static bool next_permutation(size_t* a, size_t n) {
  if (n < 2) return false;
  size_t i = n - 1;
  while (i > 0 && !(a[i - 1] < a[i])) --i;
  if (i == 0) return false;
  size_t j = n - 1;
  while (!(a[i - 1] < a[j])) --j;
  size_t tmp = a[i - 1];
  a[i - 1] = a[j];
  a[j] = tmp;
  for (size_t lo = i, hi = n - 1; lo < hi; ++lo, --hi) {
    tmp = a[lo];
    a[lo] = a[hi];
    a[hi] = tmp;
  }
  return true;
}

datamunge_status datamunge_algorithms_enumerate_tsp(const double* const* rows, const size_t* widths, size_t n,
                                                    size_t start, size_t max_vertices,
                                                    datamunge_algorithms_TourResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(rows, widths, n, start));
  if (max_vertices && n > max_vertices)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "enumerate_tsp: vertex cap exceeded");
  if (!n) return DATAMUNGE_OK;
  if (n == SIZE_MAX) return no_memory();
  size_t* route = datamunge_calloc(n + 1, sizeof *route);
  size_t* best = datamunge_calloc(n + 1, sizeof *best);
  if (!route || !best) {
    datamunge_free(route);
    datamunge_free(best);
    return no_memory();
  }
  /* route = start, rest..., start; rest occupies route[1 .. n - 1]. */
  size_t* rest = route + 1;
  for (size_t i = 0, k = 0; i < n; ++i)
    if (i != start) rest[k++] = i;
  route[0] = route[n] = start;
  bool found = false;
  double best_cost = INFINITY;
  do {
    double value;
    (void)cost(route, n + 1, rows, NULL, NULL, 0, true, &value);
    if (value < best_cost) {
      memcpy(best, route, (n + 1) * sizeof *best);
      best_cost = value;
      found = true;
    }
  } while (next_permutation(rest, n - 1));
  datamunge_free(route);
  if (!found) {
    datamunge_free(best);
    return datamunge_error(DATAMUNGE_OVERFLOW, "enumerate_tsp: every tour sum overflowed");
  }
  out->tour = best;
  out->tour_size = n + 1;
  out->cost = best_cost;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nearest_neighbor_tsp_adversary(double m, double out[9]) {
  if (!isfinite(m) || m < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest_neighbor_tsp_adversary: finite M>=2 required");
  const double v[9] = {0, 1, 2, 1, 0, m, 1, 1, 0};
  memcpy(out, v, sizeof v);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_nearest_neighbor_tsp_demo_points(double xy[12]) {
  static const double v[12] = {0, 0, 4, 0, 4, 3, 0, 3, 1, 1, 3, 2};
  memcpy(xy, v, sizeof v);
}
