/** @file dtw.c
 *  @brief Rolling-row absolute-loss DTW, original tie witnesses and actual cell capture. */
#include <datamunge/geometry/dtw.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

/** @brief Checked geometry. */
typedef struct Shape {
  size_t n, m, cells, entries; /**< Lengths, n*m and n+m+2nm. */
} Shape;

/** @brief Checks lengths and capture arithmetic. */
static datamunge_status geometry(size_t n, size_t m, Shape* s) {
  if (!n || !m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW inputs must be nonempty");
  const size_t max = SIZE_MAX;
  if (n > (size_t)INT_MAX || m > (size_t)INT_MAX || n > max / m || n > max - m)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DTW index or product bounds exceeded");
  const size_t cells = n * m;
  if (cells > (max - n - m) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DTW capture geometry overflow");
  s->n = n;
  s->m = m;
  s->cells = cells;
  s->entries = n + m + 2 * cells;
  return DATAMUNGE_OK;
}

/** @brief Checks geometry, then finiteness of both inputs. */
static datamunge_status validate(const double* a, size_t n, const double* b, size_t m, Shape* s) {
  DATAMUNGE_TRY(geometry(n, m, s));
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(a[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW inputs must be finite");
  for (size_t j = 0; j < m; ++j)
    if (!isfinite(b[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW inputs must be finite");
  return DATAMUNGE_OK;
}

void datamunge_geometry_DTWResult_free(datamunge_geometry_DTWResult* r) {
  if (!r) return;
  datamunge_free(r->path_a);
  datamunge_free(r->path_b);
  memset(r, 0, sizeof *r);
}

void datamunge_geometry_DTWComputation_free(datamunge_geometry_DTWComputation* c) {
  if (!c) return;
  datamunge_geometry_DTWResult_free(&c->result);
  memset(c, 0, sizeof *c);
}

void datamunge_geometry_DTWTrace_free(datamunge_geometry_DTWTrace* t) {
  if (!t) return;
  datamunge_free(t->cumulative);
  datamunge_free(t->predecessors);
  datamunge_geometry_DTWResult_free(&t->result);
  memset(t, 0, sizeof *t);
}

/** @brief One recurrence; @p directions has s->cells entries, @p cumulative is optional. */
static datamunge_status run(const double* a, const double* b, const Shape* s, uint8_t* directions,
                            double* cumulative, datamunge_geometry_DTWComputation* out) {
  const size_t n = s->n, m = s->m;
  memset(directions, DATAMUNGE_GEOMETRY_DTW_UNREPRESENTABLE, s->cells);
  if (m + 1 > SIZE_MAX / (2 * sizeof(double))) return DATAMUNGE_NO_MEMORY;
  double* rows = (double*)datamunge_alloc(2 * (m + 1) * sizeof(double));
  if (!rows) return DATAMUNGE_NO_MEMORY;
  double* previous = rows;
  double* current = rows + m + 1;
  for (size_t j = 0; j <= m; ++j) previous[j] = current[j] = INFINITY;
  previous[0] = 0;
  for (size_t i = 1; i <= n; ++i) {
    current[0] = INFINITY;
    for (size_t j = 1; j <= m; ++j) {
      const size_t k = (i - 1) * m + j - 1;
      const double diagonal = previous[j - 1], up = previous[j], left = current[j - 1];
      double least = up;
      if (left < least) least = left;
      if (diagonal < least) least = diagonal;
      const double value = fabs(a[i - 1] - b[j - 1]) + least;
      current[j] = value;
      ++out->work.cells;
      out->work.predecessor_reads += 3;
      if (isfinite(value))
        directions[k] = (uint8_t)((i == 1 && j == 1)                     ? DATAMUNGE_GEOMETRY_DTW_ORIGIN
                                  : diagonal <= up && diagonal <= left ? DATAMUNGE_GEOMETRY_DTW_DIAGONAL
                                  : up <= left                         ? DATAMUNGE_GEOMETRY_DTW_ADVANCE_A
                                                                       : DATAMUNGE_GEOMETRY_DTW_ADVANCE_B);
      if (cumulative) cumulative[k] = value;
    }
    double* t = previous;
    previous = current;
    current = t;
  }
  const double final_cost = previous[m];
  datamunge_free(rows);
  if (!isfinite(final_cost))
    return datamunge_error(DATAMUNGE_OVERFLOW, "DTW optimal cost exceeds finite double range");
  out->result.distance = final_cost;
  const size_t cap = n + m - 1;
  if (cap > SIZE_MAX / sizeof(int)) return DATAMUNGE_NO_MEMORY;
  out->result.path_a = (int*)datamunge_alloc(cap * sizeof(int));
  out->result.path_b = (int*)datamunge_alloc(cap * sizeof(int));
  if (!out->result.path_a || !out->result.path_b) return DATAMUNGE_NO_MEMORY;
  size_t i = n - 1, j = m - 1, len = 0;
  for (;;) {
    if (len == cap) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "DTW finite traceback invariant failed");
    out->result.path_a[len] = (int)i;
    out->result.path_b[len] = (int)j;
    ++len;
    ++out->work.traceback_steps;
    if (i == 0 && j == 0) break;
    const uint8_t p = directions[i * m + j];
    if (p == DATAMUNGE_GEOMETRY_DTW_DIAGONAL && i && j) {
      --i;
      --j;
    } else if (p == DATAMUNGE_GEOMETRY_DTW_ADVANCE_A && i) {
      --i;
    } else if (p == DATAMUNGE_GEOMETRY_DTW_ADVANCE_B && j) {
      --j;
    } else {
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "DTW finite traceback invariant failed");
    }
  }
  for (size_t lo = 0, hi = len - 1; lo < hi; ++lo, --hi) {
    int t = out->result.path_a[lo];
    out->result.path_a[lo] = out->result.path_a[hi];
    out->result.path_a[hi] = t;
    t = out->result.path_b[lo];
    out->result.path_b[lo] = out->result.path_b[hi];
    out->result.path_b[hi] = t;
  }
  out->result.length = len;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_dtw_trace_entries(size_t n, size_t m, size_t* out) {
  Shape s = {0, 0, 0, 0};
  DATAMUNGE_TRY(geometry(n, m, &s));
  *out = s.entries;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_dynamic_time_warping_work(const double* a, size_t n, const double* b, size_t m,
                                                              datamunge_geometry_DTWComputation* out) {
  memset(out, 0, sizeof *out);
  Shape s = {0, 0, 0, 0};
  DATAMUNGE_TRY(validate(a, n, b, m, &s));
  uint8_t* directions = (uint8_t*)datamunge_alloc(s.cells);
  if (!directions) return DATAMUNGE_NO_MEMORY;
  const datamunge_status st = run(a, b, &s, directions, NULL, out);
  datamunge_free(directions);
  if (st != DATAMUNGE_OK) datamunge_geometry_DTWComputation_free(out);
  return st;
}

datamunge_status datamunge_geometry_dynamic_time_warping_trace(const double* a, size_t n, const double* b, size_t m,
                                                               size_t max_entries, datamunge_geometry_DTWTrace* out) {
  memset(out, 0, sizeof *out);
  Shape s = {0, 0, 0, 0};
  DATAMUNGE_TRY(validate(a, n, b, m, &s));
  if (max_entries && s.entries > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DTW complete capture cap exceeded");
  out->captured_entries = s.entries;
  out->cells = s.cells;
  out->predecessors = (uint8_t*)datamunge_alloc(s.cells);
  out->cumulative = s.cells <= SIZE_MAX / sizeof(double) ? (double*)datamunge_alloc(s.cells * sizeof(double)) : NULL;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->predecessors && out->cumulative) {
    datamunge_geometry_DTWComputation c;
    memset(&c, 0, sizeof c);
    st = run(a, b, &s, out->predecessors, out->cumulative, &c);
    out->result = c.result;
    out->work = c.work;
  }
  if (st != DATAMUNGE_OK) datamunge_geometry_DTWTrace_free(out);
  return st;
}

datamunge_status datamunge_geometry_dtw_path_cost(const double* a, size_t n, const double* b, size_t m,
                                                  const int* pa, size_t na, const int* pb, size_t nb, double* out) {
  Shape s = {0, 0, 0, 0};
  DATAMUNGE_TRY(validate(a, n, b, m, &s));
  if (na == 0 || na != nb)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW witness paths must be nonempty and parallel");
  for (size_t k = 0; k < na; ++k) {
    if (pa[k] < 0 || pb[k] < 0 || (size_t)pa[k] >= s.n || (size_t)pb[k] >= s.m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW witness index outside input");
    if (k) {
      const int64_t di = (int64_t)pa[k] - pa[k - 1], dj = (int64_t)pb[k] - pb[k - 1];
      if (di < 0 || dj < 0 || di > 1 || dj > 1 || di + dj == 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW witness step must advance one or both axes by one");
    }
  }
  if (pa[0] != 0 || pb[0] != 0 || pa[na - 1] != (int)(s.n - 1) || pb[na - 1] != (int)(s.m - 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTW witness endpoints must cover both complete inputs");
  double cost = 0;
  for (size_t k = 0; k < na; ++k) {
    cost += fabs(a[pa[k]] - b[pb[k]]);
    if (!isfinite(cost)) return datamunge_error(DATAMUNGE_OVERFLOW, "DTW witness cost exceeds finite double range");
  }
  *out = cost;
  return DATAMUNGE_OK;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_geometry_plot_dtw_alignment(datamunge_plot_PlotBuilder* p, const double* a, size_t n,
                                                       const double* b, size_t m, double distance, const int* pa,
                                                       size_t na, const int* pb, size_t nb, double offset,
                                                       size_t max_pairs) {
  double cost = 0;
  DATAMUNGE_TRY(datamunge_geometry_dtw_path_cost(a, n, b, m, pa, na, pb, nb, &cost));
  if (!isfinite(distance) || distance != cost || !isfinite(offset) || offset < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DTW drawing requires exact witness cost and finite nonnegative offset");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(a[i] + offset)) return datamunge_error(DATAMUNGE_OVERFLOW, "DTW first display offset overflows");
  for (size_t j = 0; j < m; ++j)
    if (!isfinite(b[j] - offset)) return datamunge_error(DATAMUNGE_OVERFLOW, "DTW second display offset overflows");
  if (max_pairs && na > max_pairs) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DTW complete drawing pair cap exceeded");
  if (na > (SIZE_MAX / sizeof(double) - 2 * n - 2 * m) / 4) return DATAMUNGE_NO_MEMORY;
  const size_t total = 2 * n + 2 * m + 4 * na;
  double* buf = (double*)datamunge_alloc(total * sizeof(double));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  double *xa = buf, *ya = xa + n, *xb = ya + n, *yb = xb + m, *x0 = yb + m, *y0 = x0 + na, *x1 = y0 + na,
         *y1 = x1 + na;
  for (size_t i = 0; i < n; ++i) {
    xa[i] = (double)i;
    ya[i] = a[i] + offset;
  }
  for (size_t j = 0; j < m; ++j) {
    xb[j] = (double)j;
    yb[j] = b[j] - offset;
  }
  for (size_t k = 0; k < na; ++k) {
    x0[k] = pa[k];
    y0[k] = ya[pa[k]];
    x1[k] = pb[k];
    y1[k] = yb[pb[k]];
  }
  datamunge_status st = datamunge_plot_segments(p, x0, na, y0, na, x1, na, y1, na, rgb(203, 213, 225), 1);
  if (st == DATAMUNGE_OK)
    st = datamunge_plot_line(p, xa, n, ya, n, datamunge_text_of("series a"), rgb(37, 99, 235), 2);
  if (st == DATAMUNGE_OK)
    st = datamunge_plot_line(p, xb, m, yb, m, datamunge_text_of("series b"), rgb(220, 38, 38), 2);
  datamunge_free(buf);
  if (st != DATAMUNGE_OK) return st;
  const datamunge_text labels[3] = {datamunge_text_of("series a"), datamunge_text_of("series b"),
                                    datamunge_text_of("alignment")};
  const datamunge_plot_RGB colors[3] = {rgb(37, 99, 235), rgb(220, 38, 38), rgb(203, 213, 225)};
  DATAMUNGE_TRY(datamunge_plot_legend(p, labels, 3, colors, 3));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("sample index")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("value (display offset only)")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("DTW scalar alignment"));
}
