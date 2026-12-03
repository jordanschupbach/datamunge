/** @file laplacian_smoothing.c
 *  @brief Reciprocal-graph checks and the shared Jacobi/energy producer with optional history. */
#include <datamunge/geometry/laplacian_smoothing.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_geometry_Point2D lap_pt;

typedef struct lap_graph {
  const int* const* rows;
  const size_t* sizes;
} lap_graph;

static datamunge_status lap_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

typedef struct lap_pair {
  int a, b;
} lap_pair;

static int lap_pair_cmp(const void* x, const void* y) {
  const lap_pair* p = (const lap_pair*)x;
  const lap_pair* q = (const lap_pair*)y;
  if (p->a != q->a) return p->a < q->a ? -1 : 1;
  if (p->b != q->b) return p->b < q->b ? -1 : 1;
  return 0;
}

/* Complete validation; returns the entry count E and free nonisolated count R. */
static datamunge_status lap_validate(const lap_pt* v, size_t n, lap_graph g, size_t rows, size_t fixed_count,
                                     const char* fixed, double lambda, int iterations, size_t* entries,
                                     size_t* updates) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian vertex ids");
  if (rows != n || fixed_count > n || !isfinite(lambda) || lambda < 0 || lambda > 1 || iterations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian shape/parameters");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i].x) || !isfinite(v[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian finite vertices");
  size_t e = 0, r = 0;
  for (size_t i = 0; i < n; ++i) {
    DATAMUNGE_TRY(lap_add(&e, g.sizes[i]));
    if ((i >= fixed_count || !fixed[i]) && g.sizes[i] != 0) ++r;
    for (size_t k = 0; k < g.sizes[i]; ++k) {
      const int j = g.rows[i][k];
      if (j < 0 || (size_t)j >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian neighbor id");
    }
  }
  /* Every directed multiplicity must equal its reverse: the multiset of (i, j) equals that of (j, i). */
  if (e) {
    lap_pair* fwd = (lap_pair*)datamunge_calloc(e, sizeof(lap_pair));
    lap_pair* rev = (lap_pair*)datamunge_calloc(e, sizeof(lap_pair));
    if (!fwd || !rev) {
      datamunge_free(fwd);
      datamunge_free(rev);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Laplacian: out of memory");
    }
    size_t k = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t t = 0; t < g.sizes[i]; ++t, ++k) {
        fwd[k].a = (int)i;
        fwd[k].b = g.rows[i][t];
        rev[k].a = g.rows[i][t];
        rev[k].b = (int)i;
      }
    qsort(fwd, e, sizeof(lap_pair), lap_pair_cmp);
    qsort(rev, e, sizeof(lap_pair), lap_pair_cmp);
    const int same = memcmp(fwd, rev, e * sizeof(lap_pair)) == 0;
    datamunge_free(fwd);
    datamunge_free(rev);
    if (!same) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian reciprocal multiplicity");
  }
  if (entries) *entries = e;
  if (updates) *updates = r;
  return DATAMUNGE_OK;
}

static datamunge_status lap_coordinate(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Laplacian finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status lap_energy(const lap_pt* v, size_t n, lap_graph g, datamunge_geometry_LaplacianWork* work,
                                   long double* out) {
  long double sum = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < g.sizes[i]; ++k) {
      const int j = g.rows[i][k];
      if ((size_t)j > i) {
        const long double dx = (long double)v[i].x - v[j].x, dy = (long double)v[i].y - v[j].y;
        sum += dx * dx + dy * dy;
        if (!isfinite(sum)) return datamunge_error(DATAMUNGE_OVERFLOW, "Laplacian energy range");
        if (work) DATAMUNGE_TRY(lap_add(&work->energy_edges, 1));
      }
    }
  *out = sum;
  return DATAMUNGE_OK;
}

static datamunge_status lap_blend(double before, double mean, double lambda, bool* widened, double* out) {
  const double delta = mean - before, step = lambda * delta, value = before + step;
  if (isfinite(delta) && isfinite(step) && isfinite(value)) {
    *out = value;
    return DATAMUNGE_OK;
  }
  *widened = true;
  return lap_coordinate((1 - (long double)lambda) * before + (long double)lambda * mean, out);
}

/* Old-state-read/new-state-write sweeps; v holds the input on entry and the result on exit. */
static datamunge_status lap_run(lap_pt** vp, lap_pt** nextp, size_t n, lap_graph g, const char* fixed,
                                size_t fixed_count, double lambda, int iterations,
                                datamunge_geometry_LaplacianWork* work, datamunge_geometry_LaplacianTrace* trace) {
  if (trace) {
    memcpy(trace->states, *vp, n * sizeof(lap_pt));
    DATAMUNGE_TRY(lap_energy(*vp, n, g, work, &trace->energies[0]));
    trace->state_count = 1;
  }
  for (int it = 0; it < iterations; ++it) {
    lap_pt* v = *vp;
    lap_pt* next = *nextp;
    if (n) memcpy(next, v, n * sizeof(lap_pt));
    for (size_t i = 0; i < n; ++i) {
      if (i < fixed_count && fixed[i]) {
        DATAMUNGE_TRY(lap_add(&work->pinned_skips, 1));
        continue;
      }
      if (g.sizes[i] == 0) {
        DATAMUNGE_TRY(lap_add(&work->isolated_skips, 1));
        continue;
      }
      double cx = 0, cy = 0;
      long double wx = 0, wy = 0;
      for (size_t k = 0; k < g.sizes[i]; ++k) {
        const int j = g.rows[i][k];
        cx += v[j].x;
        cy += v[j].y;
        wx += (long double)v[j].x;
        wy += (long double)v[j].y;
        DATAMUNGE_TRY(lap_add(&work->neighbor_reads, 1));
      }
      const bool wide = !isfinite(cx) || !isfinite(cy);
      const double inv = 1. / (double)g.sizes[i];
      lap_pt center;
      if (isfinite(cx))
        center.x = cx * inv;
      else
        DATAMUNGE_TRY(lap_coordinate(wx / g.sizes[i], &center.x));
      if (isfinite(cy))
        center.y = cy * inv;
      else
        DATAMUNGE_TRY(lap_coordinate(wy / g.sizes[i], &center.y));
      bool wide_update = false;
      lap_pt after;
      DATAMUNGE_TRY(lap_blend(v[i].x, center.x, lambda, &wide_update, &after.x));
      DATAMUNGE_TRY(lap_blend(v[i].y, center.y, lambda, &wide_update, &after.y));
      next[i] = after;
      DATAMUNGE_TRY(lap_add(&work->updated_vertices, 1));
      if (trace) {
        datamunge_geometry_LaplacianUpdate* u = &trace->updates[trace->update_count++];
        u->iteration = (size_t)it;
        u->vertex = i;
        u->neighbor_count = g.sizes[i];
        u->before = v[i];
        u->centroid = center;
        u->after = after;
        u->widened_centroid = wide;
        u->widened_update = wide_update;
      }
    }
    *vp = next;
    *nextp = v;
    DATAMUNGE_TRY(lap_add(&work->sweeps, 1));
    if (trace) {
      memcpy(trace->states + trace->state_count * n, *vp, n * sizeof(lap_pt));
      DATAMUNGE_TRY(lap_energy(*vp, n, g, work, &trace->energies[trace->state_count]));
      ++trace->state_count;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_geometry_LaplacianAnalysis_free(datamunge_geometry_LaplacianAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->vertices);
  analysis->vertices = NULL;
  analysis->vertex_count = 0;
}

void datamunge_geometry_LaplacianTrace_free(datamunge_geometry_LaplacianTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->states);
  datamunge_free(trace->energies);
  datamunge_free(trace->updates);
  datamunge_free(trace->result);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_geometry_laplacian_smooth_analyze(const datamunge_geometry_Point2D* vertices, size_t n,
                                                             const int* const* neighbors, const size_t* neighbor_sizes,
                                                             size_t neighbor_rows, const char* fixed,
                                                             size_t fixed_count, double lambda, int iterations,
                                                             datamunge_geometry_LaplacianAnalysis* out) {
  memset(out, 0, sizeof *out);
  const lap_graph g = {neighbors, neighbor_sizes};
  DATAMUNGE_TRY(lap_validate(vertices, n, g, neighbor_rows, fixed_count, fixed, lambda, iterations, NULL, NULL));
  lap_pt* v = (lap_pt*)datamunge_calloc(n ? n : 1, sizeof(lap_pt));
  lap_pt* next = (lap_pt*)datamunge_calloc(n ? n : 1, sizeof(lap_pt));
  if (!v || !next) {
    datamunge_free(v);
    datamunge_free(next);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Laplacian: out of memory");
  }
  if (n) memcpy(v, vertices, n * sizeof(lap_pt));
  const datamunge_status st = lap_run(&v, &next, n, g, fixed, fixed_count, lambda, iterations, &out->work, NULL);
  datamunge_free(next);
  if (st != DATAMUNGE_OK) {
    datamunge_free(v);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->vertices = v;
  out->vertex_count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_dirichlet_energy(const datamunge_geometry_Point2D* vertices, size_t n,
                                                     const int* const* neighbors, const size_t* neighbor_sizes,
                                                     size_t neighbor_rows, double* out) {
  const lap_graph g = {neighbors, neighbor_sizes};
  DATAMUNGE_TRY(lap_validate(vertices, n, g, neighbor_rows, 0, NULL, .5, 0, NULL, NULL));
  long double e = 0;
  DATAMUNGE_TRY(lap_energy(vertices, n, g, NULL, &e));
  return lap_coordinate(e, out);
}

datamunge_status datamunge_geometry_laplacian_smooth_trace(const datamunge_geometry_Point2D* vertices, size_t n,
                                                           const int* const* neighbors, const size_t* neighbor_sizes,
                                                           size_t neighbor_rows, const char* fixed, size_t fixed_count,
                                                           double lambda, int iterations, size_t max_entries,
                                                           datamunge_geometry_LaplacianTrace* out) {
  memset(out, 0, sizeof *out);
  const lap_graph g = {neighbors, neighbor_sizes};
  size_t entries = 0, updates = 0;
  DATAMUNGE_TRY(
      lap_validate(vertices, n, g, neighbor_rows, fixed_count, fixed, lambda, iterations, &entries, &updates));
  size_t initial = n;
  DATAMUNGE_TRY(lap_add(&initial, n));
  DATAMUNGE_TRY(lap_add(&initial, entries));
  DATAMUNGE_TRY(lap_add(&initial, 1));
  size_t per = n;
  DATAMUNGE_TRY(lap_add(&per, 1));
  DATAMUNGE_TRY(lap_add(&per, updates));
  if ((size_t)iterations > SIZE_MAX / per)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian complete trajectory geometry");
  size_t capture = initial;
  DATAMUNGE_TRY(lap_add(&capture, (size_t)iterations * per));
  if (max_entries && capture > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Laplacian trace quota");
  out->captured_entries = capture;
  const size_t states = (size_t)iterations + 1;
  const size_t update_total = (size_t)iterations * updates; /* <= capture, so no overflow */
  lap_pt* v = NULL;
  lap_pt* next = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n && states > SIZE_MAX / n) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Laplacian: out of memory");
    goto done;
  }
  out->states = (lap_pt*)datamunge_calloc((n * states) != 0 ? n * states : 1, sizeof(lap_pt));
  out->energies = (long double*)datamunge_calloc(states, sizeof(long double));
  out->updates = (datamunge_geometry_LaplacianUpdate*)datamunge_calloc(update_total ? update_total : 1,
                                                                      sizeof(datamunge_geometry_LaplacianUpdate));
  v = (lap_pt*)datamunge_calloc(n ? n : 1, sizeof(lap_pt));
  next = (lap_pt*)datamunge_calloc(n ? n : 1, sizeof(lap_pt));
  if (!out->states || !out->energies || !out->updates || !v || !next) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Laplacian: out of memory");
    goto done;
  }
  if (n) memcpy(v, vertices, n * sizeof(lap_pt));
  st = lap_run(&v, &next, n, g, fixed, fixed_count, lambda, iterations, &out->work, out);
  if (st == DATAMUNGE_OK) {
    out->result = v;
    out->vertex_count = n;
    v = NULL;
  }
done:
  datamunge_free(v);
  datamunge_free(next);
  if (st != DATAMUNGE_OK) datamunge_geometry_LaplacianTrace_free(out);
  return st;
}
