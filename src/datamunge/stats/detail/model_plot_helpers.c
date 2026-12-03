/** @file model_plot_helpers.c
 *  @brief Private numeric and plot-building helpers of the model figures (model_plot_helpers.h).
 */
#include "model_plot_helpers.h"

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const double kPi = 3.141592653589793238462643383279502884;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* std::max as libstdc++ defines its result. */
static double max_d(double a, double b) { return a < b ? b : a; }

static void* alloc_n(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

static double at(const datamunge_cvec_f64* r, size_t j) { return r->data[(ptrdiff_t)j * r->stride]; }

datamunge_status datamunge_stats_detail_least_squares(const datamunge_cvec_f64* x, size_t n, const double* y,
                                                      size_t ny, double* coefficients, double* residuals) {
  const size_t p = n ? x[0].size : 0;
  bool shaped = ny >= n;
  for (size_t i = 0; shaped && i < n; ++i) shaped = x[i].size >= p;
  if (!shaped) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "least_squares: rows shorter than the first or response shorter than the design");
  }
  if (p != 0 && (n > SIZE_MAX / p || p > SIZE_MAX / p)) return no_memory();
  double* q = (double*)alloc_n(p * n, sizeof *q); /* q[j * n + i]: column j */
  double* r = (double*)alloc_n(p * p, sizeof *r); /* r[k * p + j] */
  double* qty = (double*)alloc_n(p, sizeof *qty);
  bool* ok = (bool*)alloc_n(p, sizeof *ok);
  if (!q || !r || !qty || !ok) {
    datamunge_free(q);
    datamunge_free(r);
    datamunge_free(qty);
    datamunge_free(ok);
    return no_memory();
  }
  for (size_t k = 0; k < p * p; ++k) r[k] = 0.0;
  for (size_t j = 0; j < p; ++j) ok[j] = true;
  for (size_t j = 0; j < p; ++j) {
    double* qj = q + j * n;
    for (size_t i = 0; i < n; ++i) qj[i] = at(&x[i], j);
    double norm0 = 0;
    for (size_t i = 0; i < n; ++i) norm0 += qj[i] * qj[i];
    for (size_t k = 0; k < j; ++k) {
      if (!ok[k]) continue;
      const double* qk = q + k * n;
      double d = 0;
      for (size_t i = 0; i < n; ++i) d += qk[i] * qj[i];
      r[k * p + j] = d;
      for (size_t i = 0; i < n; ++i) qj[i] -= d * qk[i];
    }
    double norm = 0;
    for (size_t i = 0; i < n; ++i) norm += qj[i] * qj[i];
    if (norm <= 1e-20 * max_d(norm0, 1e-300)) {
      ok[j] = false;
      continue;
    }
    norm = sqrt(norm);
    r[j * p + j] = norm;
    for (size_t i = 0; i < n; ++i) qj[i] /= norm;
  }
  for (size_t j = 0; j < p; ++j) {
    qty[j] = 0.0;
    coefficients[j] = 0.0;
  }
  for (size_t j = 0; j < p; ++j) {
    if (ok[j]) {
      for (size_t i = 0; i < n; ++i) qty[j] += q[j * n + i] * y[i];
    }
  }
  for (size_t j = p; j-- > 0;) {
    if (!ok[j]) continue;
    double s = qty[j];
    for (size_t k = j + 1; k < p; ++k) s -= r[j * p + k] * coefficients[k];
    coefficients[j] = s / r[j * p + j];
  }
  for (size_t i = 0; i < ny; ++i) residuals[i] = y[i];
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < p; ++j) residuals[i] -= at(&x[i], j) * coefficients[j];
  }
  datamunge_free(q);
  datamunge_free(r);
  datamunge_free(qty);
  datamunge_free(ok);
  return DATAMUNGE_OK;
}

static void swap_rows(double* m, size_t p, size_t a, size_t b) {
  if (a == b) return;
  for (size_t k = 0; k < p; ++k) {
    const double t = m[a * p + k];
    m[a * p + k] = m[b * p + k];
    m[b * p + k] = t;
  }
}

datamunge_status datamunge_stats_detail_inverse(const datamunge_cvec_f64* a, size_t p, const char* who, double* out) {
  for (size_t i = 0; i < p; ++i) {
    if (a[i].size < p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse: rows shorter than the order");
  }
  if (p != 0 && p > SIZE_MAX / p) return no_memory();
  double small[64];
  double* m = p * p <= 64 ? small : (double*)alloc_n(p * p, sizeof *m);
  if (!m) return no_memory();
  double* inv = out;
  for (size_t i = 0; i < p; ++i) {
    double* restrict mi = m + i * p;
    double* restrict ii = inv + i * p;
    const double* restrict ai = a[i].data;
    if (a[i].stride == 1) {
      for (size_t k = 0; k < p; ++k) mi[k] = ai[k];
    } else {
      for (size_t k = 0; k < p; ++k) mi[k] = at(&a[i], k);
    }
    for (size_t k = 0; k < p; ++k) ii[k] = 0.0;
    ii[i] = 1;
  }
  for (size_t c = 0; c < p; ++c) {
    size_t piv = c;
    double best = fabs(m[c * p + c]);
    for (size_t r = c + 1; r < p; ++r) {
      const double v = fabs(m[r * p + c]);
      if (v > best) piv = r, best = v;
    }
    if (best < 1e-12) {
      if (m != small) datamunge_free(m);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: singular information matrix", who ? who : "");
    }
    swap_rows(m, p, c, piv);
    swap_rows(inv, p, c, piv);
    double* restrict mcw = m + c * p;
    double* restrict icw = inv + c * p;
    const double d = mcw[c];
    for (size_t k = 0; k < p; ++k) {
      mcw[k] /= d;
      icw[k] /= d;
    }
    const double* restrict mc = m + c * p;
    const double* restrict ic = inv + c * p;
    for (size_t r = 0; r < p; ++r) {
      if (r == c) continue;
      double* restrict mr = m + r * p; /* rows r != c do not overlap row c */
      double* restrict ir = inv + r * p;
      const double f = mr[c];
      for (size_t k = 0; k < p; ++k) {
        mr[k] -= f * mc[k];
        ir[k] -= f * ic[k];
      }
    }
  }
  if (m != small) datamunge_free(m);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_crossprod(const datamunge_cvec_f64* x, size_t n, double* out) {
  const size_t p = n ? x[0].size : 0;
  for (size_t i = 0; i < n; ++i) {
    if (x[i].size < p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "crossprod: rows shorter than the first");
  }
  for (size_t k = 0; k < p * p; ++k) out[k] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double* r = x[i].data;
    const ptrdiff_t st = x[i].stride;
    for (size_t a = 0; a < p; ++a) {
      const double ra = r[(ptrdiff_t)a * st];
      for (size_t b = 0; b < p; ++b) out[a * p + b] += ra * r[(ptrdiff_t)b * st];
    }
  }
  return DATAMUNGE_OK;
}

double datamunge_stats_detail_quad(const datamunge_cvec_f64* a, const double* v, size_t n) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) s += v[i] * at(&a[i], j) * v[j];
  }
  return s;
}

double datamunge_stats_detail_finite_mean(const double* v, size_t n) {
  double s = 0;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (isfinite(v[i])) {
      s += v[i];
      ++count;
    }
  }
  return count ? s / (double)count : NAN;
}

size_t datamunge_stats_detail_ellipse_points(double cx, double cy, double s11, double s12, double s22, double r,
                                             int n, double* x, double* y) {
  const double tr = s11 + s22, det = s11 * s22 - s12 * s12;
  const double disc = sqrt(max_d(0.0, 0.25 * tr * tr - det));
  const double l1 = max_d(0.0, 0.5 * tr + disc), l2 = max_d(0.0, 0.5 * tr - disc);
  double vx = 1, vy = 0;
  if (fabs(s12) > 1e-300) {
    vx = l1 - s22;
    vy = s12;
  } else if (s22 > s11) {
    vx = 0;
    vy = 1;
  }
  const double norm = hypot(vx, vy);
  vx /= norm;
  vy /= norm;
  size_t count = 0;
  for (int k = 0; k <= n; ++k) {
    const double t = 2 * kPi * k / n;
    const double a = r * sqrt(l1) * cos(t), b = r * sqrt(l2) * sin(t);
    x[count] = cx + a * vx - b * vy;
    y[count] = cy + a * vy + b * vx;
    ++count;
  }
  return count;
}

void datamunge_stats_detail_linspace(double a, double b, size_t n, double* out) {
  for (size_t i = 0; i < n; ++i) out[i] = n == 1 ? a : a + (b - a) * (double)i / (double)(n - 1);
}

size_t datamunge_stats_detail_grid_cols(size_t panels) {
  return panels <= 3 ? (panels < 1 ? 1 : panels) : panels == 4 ? 2 : 3;
}

double datamunge_stats_detail_label_offset(const double* x, size_t n) {
  if (n == 0) return 0.0;
  /* std::ranges::minmax: the first smallest and the last largest element. */
  double lo = x[0], hi = x[0];
  for (size_t i = 1; i < n; ++i) {
    if (x[i] < lo) lo = x[i];
    if (!(x[i] < hi)) hi = x[i];
  }
  return 0.035 * max_d(hi - lo, 1e-12);
}

datamunge_status datamunge_stats_detail_spread_labels(const double* x, size_t n, double* y, size_t ny, double w,
                                                      double h) {
  if (ny < n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spread_labels: fewer y than x positions");
  for (int sweep = 0; sweep < 100; ++sweep) {
    bool moved = false;
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) {
        const double dy = y[j] - y[i];
        if (fabs(x[j] - x[i]) >= w || fabs(dy) >= h) continue;
        const double push = 0.5 * (h - fabs(dy)) + 1e-9;
        const double dir = dy > 0 || (dy == 0 && j > i) ? 1.0 : -1.0;
        y[j] += dir * push;
        y[i] -= dir * push;
        moved = true;
      }
    }
    if (!moved) break;
  }
  return DATAMUNGE_OK;
}

/* Byte-order comparison of two texts (std::string::compare). */
static int text_cmp(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  if (c != 0) return c;
  return a.size < b.size ? -1 : a.size > b.size ? 1 : 0;
}

static void text_sort(size_t* a, size_t* tmp, size_t n, const datamunge_text* labels) {
  if (n < 2) return;
  const size_t h = n / 2;
  text_sort(a, tmp, h, labels);
  text_sort(a + h, tmp, n - h, labels);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = text_cmp(labels[a[j]], labels[a[i]]) < 0 ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_stats_detail_sorted_levels(const datamunge_text* labels, size_t n, size_t* order,
                                                      size_t* count) {
  size_t* tmp = (size_t*)alloc_n(n, sizeof *tmp);
  if (!tmp) return no_memory();
  for (size_t i = 0; i < n; ++i) order[i] = i;
  text_sort(order, tmp, n, labels);
  datamunge_free(tmp);
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) {
    if (m == 0 || text_cmp(labels[order[m - 1]], labels[order[i]]) != 0) order[m++] = order[i];
  }
  *count = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_fit_row_labels(datamunge_plot_PlotBuilder* p, const datamunge_text* labels,
                                                       size_t n, bool subtitle) {
  size_t longest = 0;
  for (size_t k = 0; k < n; ++k) {
    size_t chars = 0;
    for (size_t i = 0; i < labels[k].size; ++i) chars += ((unsigned char)labels[k].data[i] & 0xC0) != 0x80;
    longest = longest < chars ? chars : longest;
  }
  const double left = max_d(90.0, 6.5 * (double)longest + 40.0);
  if (left > 90.0) {
    return datamunge_plot_PlotSettings_set_margins(datamunge_plot_settings(p), left, 24, subtitle ? 96 : 72, 84);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_hbars(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                              const datamunge_plot_RGB* colors, size_t ncolors) {
  if (n != 0 && ncolors == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hbars: colors must not be empty");
  for (size_t i = 0; i < n; ++i) {
    const double y = (double)i, v = values[i];
    const double xs[4] = {0, v, v, 0};
    const double ys[4] = {y - 0.35, y - 0.35, y + 0.35, y + 0.35};
    DATAMUNGE_TRY(datamunge_plot_polygon(p, xs, 4, ys, 4, colors[i % ncolors], true));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_label_rows(datamunge_plot_PlotBuilder* p, const datamunge_text* labels,
                                                   size_t n) {
  double* at_rows = (double*)alloc_n(n, sizeof *at_rows);
  if (!at_rows) return no_memory();
  for (size_t i = 0; i < n; ++i) at_rows[i] = (double)i; /* std::iota from 0.0 */
  const datamunge_status st = datamunge_plot_y_ticks(p, at_rows, n, labels, n);
  datamunge_free(at_rows);
  DATAMUNGE_TRY(st);
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.7, (double)n - 0.3);
}

/* |y[i]| when two-sided, else y[i]. */
static double label_size(const double* y, size_t i, bool two_sided) { return two_sided ? fabs(y[i]) : y[i]; }

typedef struct {
  double key;
  size_t index;
} keyed;

datamunge_status datamunge_stats_detail_label_beyond(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                     const double* y, size_t ny, double cut,
                                                     const datamunge_text* labels, size_t nlabels, bool two_sided,
                                                     size_t most) {
  const double dx = datamunge_stats_detail_label_offset(x, nx);
  size_t m = 0;
  for (size_t i = 0; i < ny; ++i) m += label_size(y, i, two_sided) > cut;
  /* Candidates with their (never NaN) sizes, and merge scratch: one block of 2m. */
  keyed* idx = (keyed*)alloc_n(m, 2 * sizeof *idx);
  if (!idx && m) return no_memory();
  keyed* tmp = idx + m;
  for (size_t i = 0, k = 0; i < ny; ++i) {
    const double size = label_size(y, i, two_sided);
    if (size > cut) idx[k++] = (keyed){size, i};
  }
  /* Stable merge sort by descending size (equal sizes keep index order). */
  for (size_t width = 1; width < m; width *= 2) {
    for (size_t lo = 0; lo + width < m; lo += 2 * width) {
      const size_t mid = lo + width, hi = mid + width < m ? mid + width : m;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = idx[j].key > idx[i].key ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
      memcpy(idx + lo, tmp + lo, (hi - lo) * sizeof *idx);
    }
  }
  if (m > most) m = most;
  datamunge_status st = DATAMUNGE_OK;
  const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
  for (size_t k = 0; k < m && st == DATAMUNGE_OK; ++k) {
    const size_t i = idx[k].index;
    if (i >= nx || i >= nlabels) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "label_beyond: a labelled point has no x or label");
      break;
    }
    st = datamunge_plot_text(p, x[i] + dx, y[i], labels[i], ink, 10, 0.5);
  }
  datamunge_free(idx);
  return st;
}
