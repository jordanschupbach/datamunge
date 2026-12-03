/** @file linear_model_plots.c
 *  @brief Numeric kernels and single-panel figures of linear-model diagnostics
 *         (linear_model_plots.h; C port of part of linear_model_plots.cpp).
 *
 *  Sorting uses private stable merge sorts: the Passing-Bablok slopes and the factorial medians
 *  give the same values as std::sort (only the sign of tied zeros can differ), and the influence
 *  plot labels the top three cases of each measure with ties in case order (comparisons changed,
 *  std::sort).
 */
#include <datamunge/stats/linear_model_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/lm.h>
#include <datamunge/stats/minimum_covariance_determinant.h>
#include <datamunge/stats/nonlinear_least_squares.h>
#include <datamunge/stats/time_series.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = DATAMUNGE_STATS_PLOT_BLUE;
static const datamunge_plot_RGB kPoint = DATAMUNGE_STATS_PLOT_POINT;
static const datamunge_plot_RGB kRed = DATAMUNGE_STATS_PLOT_RED;
static const datamunge_plot_RGB kGrey = DATAMUNGE_STATS_PLOT_GREY;
static const datamunge_plot_RGB kInk = DATAMUNGE_STATS_PLOT_INK;
static const datamunge_text kEmpty = {"", 0};

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "linear_model_plots: out of memory");
}

/** @brief Allocates @p count elements of @p size bytes (one byte for zero; NULL on overflow). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

/** @brief Sets a text field from a C string. */
static datamunge_status set_str(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

/** @brief Sets a text field from a buffer and releases the buffer. */
static datamunge_status set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f,
                                   datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

/** @brief Title, subtitle (NULL: unchanged), x and y labels. */
static datamunge_status set_texts(datamunge_plot_PlotBuilder* p, const char* title, const char* sub,
                                  const char* x_label, const char* y_label) {
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_TITLE, title));
  if (sub) DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_SUBTITLE, sub));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, x_label));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, y_label);
}

/** @brief Stable bottom-up merge sort of @p n doubles by `<` (@p tmp holds n more). */
static void sort_values(double* a, double* tmp, size_t n) {
  size_t width, lo, i, j, k, mid, hi;
  double *src = a, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = src[j] < src[i] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != a) memcpy(a, src, n * sizeof *a);
}

/** @brief First largest element of @p v (std::max_element value). */
static size_t argmax(const double* v, size_t n) {
  size_t i, k = 0;
  for (i = 1; i < n; ++i)
    if (v[k] < v[i]) k = i;
  return k;
}

/** @brief std::ranges::minmax: first smallest and last largest. */
static void minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

/** @brief Row views over a row-major p x p matrix. */
static void square_views(const double* a, size_t p, datamunge_cvec_f64* views) {
  size_t i;
  for (i = 0; i < p; ++i) views[i] = datamunge_cvec_f64_of(a + i * p, p);
}

/* ------------------------------------------------------------------ Passing-Bablok */

datamunge_status datamunge_stats_passing_bablok_regression(const double* x, size_t nx, const double* y, size_t ny,
                                                           datamunge_stats_LineCoefficients* out) {
  size_t i, j, n = 0, below = 0, m, pairs;
  double *s, *r, slope;
  int any_finite = 0;
  if (nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "passing_bablok_regression: sizes differ");
  pairs = nx < 2 ? 0 : (nx % 2 ? nx * ((nx - 1) / 2) : (nx / 2) * (nx - 1));
  s = (double*)alloc_array(pairs, 2 * sizeof *s);
  r = (double*)alloc_array(nx, 2 * sizeof *r);
  if (!s || !r || (nx > 1 && pairs / (nx - 1) * 2 < nx - 1)) {
    datamunge_free(s);
    datamunge_free(r);
    return no_memory();
  }
  for (i = 0; i < nx; ++i)
    for (j = i + 1; j < nx; ++j) {
      const double dx = x[j] - x[i], dy = y[j] - y[i];
      double v;
      if (dx == 0) {
        if (dy != 0) s[n++] = dy > 0 ? INFINITY : -INFINITY, below += dy < 0;
        continue;
      }
      v = dy / dx;
      if (v == -1) continue;
      s[n++] = v;
      below += v < -1;
    }
  for (i = 0; i < n; ++i) any_finite |= isfinite(s[i]) != 0;
  if (!any_finite) {
    datamunge_free(s);
    datamunge_free(r);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "passing_bablok_regression: no pair with distinct x");
  }
  sort_values(s, s + n, n);
  if (n % 2) {
    const size_t k = (n - 1) / 2 + below;
    slope = s[n - 1 < k ? n - 1 : k];
  } else {
    const size_t ka = n / 2 - 1 + below, kb = n / 2 + below;
    const size_t a = n - 1 < ka ? n - 1 : ka, b = n - 1 < kb ? n - 1 : kb;
    slope = (s[a] + s[b]) / 2;
  }
  for (i = 0; i < nx; ++i) r[i] = y[i] - slope * x[i];
  sort_values(r, r + nx, nx);
  m = nx;
  out->intercept = m % 2 ? r[m / 2] : (r[m / 2 - 1] + r[m / 2]) / 2;
  out->slope = slope;
  datamunge_free(s);
  datamunge_free(r);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ design variance */

/** @brief Number of terms of the expansion of @p k factors. */
static size_t expand_size(size_t k, datamunge_stats_DesignModel model) {
  size_t size = 1 + k;
  if (model != DATAMUNGE_STATS_DESIGN_FIRST_ORDER) size += k * (k ? k - 1 : 0) / 2;
  if (model == DATAMUNGE_STATS_DESIGN_SECOND_ORDER) size += k;
  return size;
}

/** @brief Polynomial model expansion f(x) (room for expand_size()). */
static void expand(const double* x, size_t k, datamunge_stats_DesignModel model, double* f) {
  size_t i, j, m = 0;
  f[m++] = 1.0;
  for (i = 0; i < k; ++i) f[m++] = x[i];
  if (model != DATAMUNGE_STATS_DESIGN_FIRST_ORDER)
    for (i = 0; i < k; ++i)
      for (j = i + 1; j < k; ++j) f[m++] = x[i] * x[j];
  if (model == DATAMUNGE_STATS_DESIGN_SECOND_ORDER)
    for (i = 0; i < k; ++i) f[m++] = x[i] * x[i];
}

datamunge_status datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64 runs, datamunge_stats_DesignModel model,
                                                            const double* point, size_t n_point, double* out) {
  const size_t k = runs.cols, n = runs.rows;
  size_t q, r, c;
  double *f = NULL, *x = NULL, *g = NULL, *inv = NULL, *fp = NULL;
  datamunge_cvec_f64 *views = NULL, *inv_views = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n_point != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scaled_prediction_variance: one coordinate per factor");
  q = expand_size(k, model);
  if (n == 0 || n < q)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scaled_prediction_variance: fewer runs than model terms");
  f = (double*)(q <= SIZE_MAX / n ? alloc_array(n * q, sizeof *f) : NULL);
  x = (double*)alloc_array(k, sizeof *x);
  g = (double*)(q <= SIZE_MAX / q ? alloc_array(q * q, sizeof *g) : NULL);
  inv = (double*)(g ? alloc_array(q * q, sizeof *inv) : NULL);
  fp = (double*)alloc_array(q, sizeof *fp);
  views = (datamunge_cvec_f64*)alloc_array(n, sizeof *views);
  inv_views = (datamunge_cvec_f64*)alloc_array(q, sizeof *inv_views);
  if (!f || !x || !g || !inv || !fp || !views || !inv_views) {
    st = no_memory();
    goto done;
  }
  for (r = 0; r < n; ++r) {
    for (c = 0; c < k; ++c) x[c] = datamunge_cmat_f64_get(runs, r, c);
    expand(x, k, model, f + r * q);
    views[r] = datamunge_cvec_f64_of(f + r * q, q);
  }
  TRY_GOTO(datamunge_stats_detail_crossprod(views, n, g));
  square_views(g, q, inv_views);
  TRY_GOTO(datamunge_stats_detail_inverse(inv_views, q, "scaled_prediction_variance", inv));
  square_views(inv, q, inv_views);
  expand(point, k, model, fp);
  *out = (double)n * datamunge_stats_detail_quad(inv_views, fp, q);
done:
  datamunge_free(f);
  datamunge_free(x);
  datamunge_free(g);
  datamunge_free(inv);
  datamunge_free(fp);
  datamunge_free(views);
  datamunge_free(inv_views);
  return st;
}

/* ------------------------------------------------------------------ spread-level */

void datamunge_stats_SpreadLevel_clear(datamunge_stats_SpreadLevel* s) {
  if (!s) return;
  datamunge_free(s->log_fitted);
  datamunge_free(s->log_abs_residual);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_stats_spread_level(const double* fitted, const double* studentized, size_t n,
                                              datamunge_stats_SpreadLevel* out) {
  datamunge_stats_SpreadLevel s;
  size_t i, m = 0;
  double mx, my, sxy = 0, sxx = 0;
  memset(&s, 0, sizeof s);
  s.log_fitted = (double*)alloc_array(n, sizeof(double));
  s.log_abs_residual = (double*)alloc_array(n, sizeof(double));
  if (!s.log_fitted || !s.log_abs_residual) {
    datamunge_stats_SpreadLevel_clear(&s);
    return no_memory();
  }
  for (i = 0; i < n; ++i)
    if (fitted[i] > 0 && fabs(studentized[i]) > 0 && isfinite(studentized[i])) {
      s.log_fitted[m] = log(fitted[i]);
      s.log_abs_residual[m++] = log(fabs(studentized[i]));
    }
  if (m < 3) {
    datamunge_stats_SpreadLevel_clear(&s);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spread_level: fewer than three usable cases");
  }
  s.count = m;
  mx = datamunge_stats_detail_finite_mean(s.log_fitted, m);
  my = datamunge_stats_detail_finite_mean(s.log_abs_residual, m);
  for (i = 0; i < m; ++i) {
    sxy += (s.log_fitted[i] - mx) * (s.log_abs_residual[i] - my);
    sxx += (s.log_fitted[i] - mx) * (s.log_fitted[i] - mx);
  }
  s.slope = sxx > 0 ? sxy / sxx : 0.0;
  s.intercept = my - s.slope * mx;
  s.power = 1 - s.slope;
  datamunge_stats_SpreadLevel_clear(out);
  *out = s;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ influence */

void datamunge_stats_InfluenceMeasures_clear(datamunge_stats_InfluenceMeasures* m) {
  if (!m) return;
  datamunge_free(m->leverage);
  datamunge_free(m->studentized);
  datamunge_free(m->cooks);
  datamunge_free(m->dffits);
  datamunge_free(m->dfbetas);
  memset(m, 0, sizeof *m);
}

datamunge_status datamunge_stats_influence_measures(const datamunge_cvec_f64* rows, size_t n, size_t p,
                                                    const double* residuals, size_t n_labels,
                                                    datamunge_stats_InfluenceMeasures* out) {
  datamunge_stats_InfluenceMeasures m;
  datamunge_cvec_f64* views = NULL;
  double *g = NULL, *a = NULL, *x = NULL, rss = 0, s2;
  size_t i, j, k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&m, 0, sizeof m);
  if (n <= p + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "influence_measures: too few residual degrees of freedom");
  if (n_labels != 0 && n_labels != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "influence_measures: one label per fitted row");
  g = (double*)(p <= SIZE_MAX / (p ? p : 1) ? alloc_array(p * p, sizeof *g) : NULL);
  a = (double*)(g ? alloc_array(p * p, sizeof *a) : NULL);
  x = (double*)alloc_array(p, sizeof *x);
  views = (datamunge_cvec_f64*)alloc_array(p, sizeof *views);
  m.leverage = (double*)alloc_array(n, sizeof(double));
  m.studentized = (double*)alloc_array(n, sizeof(double));
  m.cooks = (double*)alloc_array(n, sizeof(double));
  m.dffits = (double*)alloc_array(n, sizeof(double));
  m.dfbetas = (double*)(p <= SIZE_MAX / n ? alloc_array(n * p, sizeof(double)) : NULL);
  if (!g || !a || !x || !views || !m.leverage || !m.studentized || !m.cooks || !m.dffits || !m.dfbetas) {
    st = no_memory();
    goto done;
  }
  m.n = n, m.p = p;
  TRY_GOTO(datamunge_stats_detail_crossprod(rows, n, g));
  square_views(g, p, views);
  TRY_GOTO(datamunge_stats_detail_inverse(views, p, "influence_measures", a));
  square_views(a, p, views);
  for (i = 0; i < n; ++i) rss += residuals[i] * residuals[i];
  s2 = rss / (double)(n - p);
  for (i = 0; i < n; ++i) {
    double h, ei, s2i, t;
    for (j = 0; j < p; ++j) x[j] = datamunge_cvec_f64_get(rows[i], j);
    h = datamunge_stats_detail_quad(views, x, p);
    ei = residuals[i];
    s2i = ((double)(n - p) * s2 - ei * ei / (1 - h)) / (double)(n - p - 1);
    t = ei / sqrt(s2i * (1 - h));
    m.leverage[i] = h, m.studentized[i] = t;
    m.cooks[i] = ei * ei * h / ((double)p * s2 * (1 - h) * (1 - h));
    m.dffits[i] = t * sqrt(h / (1 - h));
    for (j = 0; j < p; ++j) {
      double ax = 0;
      for (k = 0; k < p; ++k) ax += a[j * p + k] * x[k];
      m.dfbetas[i * p + j] = ax * ei / (1 - h) / (sqrt(s2i) * sqrt(a[j * p + j]));
    }
  }
  datamunge_stats_InfluenceMeasures_clear(out);
  *out = m;
  memset(&m, 0, sizeof m);
done:
  datamunge_stats_InfluenceMeasures_clear(&m);
  datamunge_free(g);
  datamunge_free(a);
  datamunge_free(x);
  datamunge_free(views);
  return st;
}

/* ------------------------------------------------------------------ Box-Cox */

void datamunge_stats_BoxCoxProfile_clear(datamunge_stats_BoxCoxProfile* b) {
  if (!b) return;
  datamunge_free(b->lambda);
  datamunge_free(b->log_likelihood);
  memset(b, 0, sizeof *b);
}

datamunge_status datamunge_stats_box_cox_check_grid(double low, double high, size_t points) {
  if (!(high > low) || points < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "box_cox_profile: invalid grid");
  return DATAMUNGE_OK;
}

/** @brief Box-Cox profile evaluation state. */
typedef struct box_cox_state {
  const datamunge_cvec_f64* rows; /**< Design rows. */
  size_t n;                       /**< Rows. */
  const double* response;         /**< Positive responses. */
  double sum_log;                 /**< Sum of log responses. */
  double* z;                      /**< Transformed response (n). */
  double* coefficients;           /**< Least-squares scratch (p). */
  double* residuals;              /**< Least-squares residuals (n). */
} box_cox_state;

/** @brief Profile log-likelihood at @p lam. */
static datamunge_status box_cox_ll(box_cox_state* s, double lam, double* out) {
  const double n = (double)s->n;
  double rss = 0;
  size_t i;
  for (i = 0; i < s->n; ++i)
    s->z[i] = fabs(lam) < 1e-10 ? log(s->response[i]) : (pow(s->response[i], lam) - 1) / lam;
  DATAMUNGE_TRY(datamunge_stats_detail_least_squares(s->rows, s->n, s->z, s->n, s->coefficients, s->residuals));
  for (i = 0; i < s->n; ++i) rss += s->residuals[i] * s->residuals[i];
  *out = -n / 2 * log(rss / n) + (lam - 1) * s->sum_log;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_box_cox_profile(const datamunge_cvec_f64* rows, size_t n, const double* response,
                                                 double low, double high, size_t points, double level,
                                                 datamunge_stats_BoxCoxProfile* out) {
  datamunge_stats_BoxCoxProfile b;
  box_cox_state s;
  size_t i, best, p = n ? rows[0].size : 0;
  double top, chi, target;
  datamunge_status st = DATAMUNGE_OK;
  memset(&b, 0, sizeof b);
  DATAMUNGE_TRY(datamunge_stats_box_cox_check_grid(low, high, points));
  s.rows = rows, s.n = n, s.response = response, s.sum_log = 0;
  for (i = 0; i < n; ++i) {
    if (!(response[i] > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "box_cox_profile: the response must be positive");
    s.sum_log += log(response[i]);
  }
  s.z = (double*)alloc_array(n, sizeof(double));
  s.residuals = (double*)alloc_array(n, sizeof(double));
  s.coefficients = (double*)alloc_array(p, sizeof(double));
  b.lambda = (double*)alloc_array(points, sizeof(double));
  b.log_likelihood = (double*)alloc_array(points, sizeof(double));
  if (!s.z || !s.residuals || !s.coefficients || !b.lambda || !b.log_likelihood) {
    st = no_memory();
    goto done;
  }
  b.count = points;
  datamunge_stats_detail_linspace(low, high, points, b.lambda);
  for (i = 0; i < points; ++i) TRY_GOTO(box_cox_ll(&s, b.lambda[i], &b.log_likelihood[i]));
  best = argmax(b.log_likelihood, points);
  b.estimate = b.lambda[best];
  top = b.log_likelihood[best];
  if (best > 0 && best + 1 < points) {
    const double h = b.lambda[1] - b.lambda[0], f0 = b.log_likelihood[best - 1], f1 = top,
                 f2 = b.log_likelihood[best + 1];
    const double den = f0 - 2 * f1 + f2;
    if (den < 0) {
      b.estimate += h * 0.5 * (f0 - f2) / den;
      TRY_GOTO(box_cox_ll(&s, b.estimate, &top));
    }
  }
  TRY_GOTO(datamunge_random_chi_squared_quantile(level, 1, &chi));
  b.cutoff = chi / 2;
  target = top - b.cutoff;
  b.lower = b.upper = NAN;
  for (i = best; i > 0; --i)
    if (b.log_likelihood[i - 1] < target) {
      const double t = (target - b.log_likelihood[i - 1]) / (b.log_likelihood[i] - b.log_likelihood[i - 1]);
      b.lower = b.lambda[i - 1] + t * (b.lambda[i] - b.lambda[i - 1]);
      break;
    }
  for (i = best; i + 1 < points; ++i)
    if (b.log_likelihood[i + 1] < target) {
      const double t = (b.log_likelihood[i] - target) / (b.log_likelihood[i] - b.log_likelihood[i + 1]);
      b.upper = b.lambda[i] + t * (b.lambda[i + 1] - b.lambda[i]);
      break;
    }
  datamunge_stats_BoxCoxProfile_clear(out);
  *out = b;
  memset(&b, 0, sizeof b);
done:
  datamunge_stats_BoxCoxProfile_clear(&b);
  datamunge_free(s.z);
  datamunge_free(s.residuals);
  datamunge_free(s.coefficients);
  return st;
}

/* ------------------------------------------------------------------ factorial effects */

void datamunge_stats_FactorialEffects_clear(datamunge_stats_FactorialEffects* e) {
  size_t i;
  if (!e) return;
  if (e->labels)
    for (i = 0; i < e->count; ++i) datamunge_free(e->labels[i]);
  datamunge_free(e->labels);
  datamunge_free(e->effects);
  memset(e, 0, sizeof *e);
}

/** @brief Number of set bits. */
static size_t popcount(size_t v) {
  size_t c = 0;
  for (; v; v &= v - 1) ++c;
  return c;
}

/** @brief Stable merge sort of the indices @p idx by @p key (@p tmp holds n more). */
static void sort_by_key(size_t* idx, size_t* tmp, size_t n, const size_t* key) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = idx, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = key[src[j]] < key[src[i]] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != idx) memcpy(idx, src, n * sizeof *idx);
}

/** @brief Median of @p v (sorted in place; @p tmp holds m scratch values); 0 when empty. */
static double median_of(double* v, double* tmp, size_t m) {
  sort_values(v, tmp, m);
  return m == 0 ? 0.0 : m % 2 ? v[m / 2] : (v[m / 2 - 1] + v[m / 2]) / 2;
}

datamunge_status datamunge_stats_factorial_effects(datamunge_cmat_f64 runs, const double* y, size_t ny,
                                                   const datamunge_text* names, size_t n_names, size_t max_order,
                                                   datamunge_stats_FactorialEffects* out) {
  const size_t n = runs.rows, k = runs.cols;
  datamunge_stats_FactorialEffects e;
  char default_names[20][2];
  datamunge_text names_used[20];
  double *seen = NULL, *col, *abs_v = NULL, *trim = NULL, *tmp = NULL, s0, m, d, q;
  size_t n_seen = 0, order, mask, r, c, i, n_trim = 0, full, *kept_mask = NULL;
  int single = 1;
  datamunge_status st = DATAMUNGE_OK;
  memset(&e, 0, sizeof e);
  if (n != ny || n < 2 || k == 0 || k > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factorial_effects: design shape");
  for (r = 0; r < n; ++r)
    for (c = 0; c < k; ++c) {
      const double v = datamunge_cmat_f64_get(runs, r, c);
      if (v != 1 && v != -1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factorial_effects: entries must be ±1");
    }
  for (c = 0; c < k; ++c) {
    if (n_names == k) {
      names_used[c] = names[c];
    } else {
      default_names[c][0] = (char)('A' + c), default_names[c][1] = '\0';
      names_used[c] = datamunge_text_n(default_names[c], 1);
    }
    single &= names_used[c].size == 1;
  }
  if (max_order == 0) max_order = k;
  full = (size_t)1 << k;
  /* At most one kept effect per distinct column, so fewer than 2^k. */
  e.labels = (char**)alloc_array(full, sizeof *e.labels);
  e.effects = (double*)alloc_array(full, sizeof *e.effects);
  kept_mask = (size_t*)alloc_array(full, sizeof *kept_mask);
  seen = (double*)(n <= SIZE_MAX / full ? alloc_array(full * n, sizeof *seen) : NULL);
  if (!e.labels || !e.effects || !kept_mask || !seen) {
    st = no_memory();
    goto done;
  }
  /* Masks by order, then ascending (std::stable_sort by popcount), keeping each alias set's
   * lowest-order member; kept effects are reported in mask order. */
  for (order = 1; order <= max_order && order <= k; ++order)
    for (mask = 1; mask < full; ++mask) {
      double plus = 0, minus = 0;
      size_t np = 0, nm = 0, s;
      int dup = 0;
      if (popcount(mask) != order) continue;
      col = seen + n_seen * n;
      for (r = 0; r < n; ++r) {
        col[r] = 1.0;
        for (c = 0; c < k; ++c)
          if (mask >> c & 1) col[r] *= datamunge_cmat_f64_get(runs, r, c);
      }
      for (s = 0; s < n_seen && !dup; ++s) {
        int same = 1, opposite = 1;
        for (r = 0; r < n; ++r) {
          same &= seen[s * n + r] == col[r];
          opposite &= seen[s * n + r] == -col[r];
        }
        dup = same || opposite;
      }
      if (dup) continue;
      ++n_seen;
      for (r = 0; r < n; ++r) {
        if (col[r] > 0)
          plus += y[r], ++np;
        else
          minus += y[r], ++nm;
      }
      if (!np || !nm) continue;
      {
        datamunge_text_buffer label = {0};
        for (c = 0; c < k; ++c)
          if (mask >> c & 1) {
            if (!(label.size == 0 || single)) datamunge_text_append(&label, datamunge_text_of(":"));
            datamunge_text_append(&label, names_used[c]);
          }
        if (label.failed) {
          datamunge_text_buffer_free(&label);
          st = no_memory();
          goto done;
        }
        TRY_GOTO(datamunge_text_take(&label, &e.labels[e.count]));
        e.effects[e.count] = plus / (double)np - minus / (double)nm;
        kept_mask[e.count++] = mask;
      }
    }
  /* Report the kept effects in mask (Yates) order; masks are distinct. */
  {
    size_t* idx = (size_t*)alloc_array(e.count, 2 * sizeof *idx);
    char** labels = (char**)alloc_array(e.count, sizeof *labels);
    double* effects = (double*)alloc_array(e.count, sizeof *effects);
    if (!idx || !labels || !effects) {
      datamunge_free(idx);
      datamunge_free(labels);
      datamunge_free(effects);
      st = no_memory();
      goto done;
    }
    for (i = 0; i < e.count; ++i) idx[i] = i;
    sort_by_key(idx, idx + e.count, e.count, kept_mask);
    for (i = 0; i < e.count; ++i) labels[i] = e.labels[idx[i]], effects[i] = e.effects[idx[i]];
    memcpy(e.labels, labels, e.count * sizeof *labels);
    memcpy(e.effects, effects, e.count * sizeof *effects);
    datamunge_free(idx);
    datamunge_free(labels);
    datamunge_free(effects);
  }
  abs_v = (double*)alloc_array(e.count, sizeof *abs_v);
  trim = (double*)alloc_array(e.count, sizeof *trim);
  tmp = (double*)alloc_array(e.count, sizeof *tmp);
  if (!abs_v || !trim || !tmp) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < e.count; ++i) abs_v[i] = fabs(e.effects[i]);
  for (i = 0; i < e.count; ++i) trim[i] = abs_v[i];
  s0 = 1.5 * median_of(trim, tmp, e.count);
  for (i = 0; i < e.count; ++i)
    if (abs_v[i] < 2.5 * s0) trim[n_trim++] = abs_v[i];
  e.pse = 1.5 * median_of(trim, tmp, n_trim);
  m = (double)e.count, d = m / 3;
  TRY_GOTO(datamunge_random_student_t_quantile(0.975, d, &q));
  e.margin = q * e.pse;
  TRY_GOTO(datamunge_random_student_t_quantile((1 + pow(0.95, 1 / m)) / 2, d, &q));
  e.simultaneous_margin = q * e.pse;
  datamunge_stats_FactorialEffects_clear(out);
  *out = e;
  memset(&e, 0, sizeof e);
done:
  datamunge_stats_FactorialEffects_clear(&e);
  datamunge_free(seen);
  datamunge_free(kept_mask);
  datamunge_free(abs_v);
  datamunge_free(trim);
  datamunge_free(tmp);
  return st;
}

/* ------------------------------------------------------------------ plots */

/** @brief Whether two texts hold the same bytes. */
static int text_eq(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

datamunge_status datamunge_stats_plot_coefficients(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_stats_CoefficientSetView* models, size_t n_models) {
  datamunge_text *terms = NULL, *rev = NULL, *labels = NULL;
  datamunge_plot_RGB* colors = NULL;
  double *x = NULL, *y = NULL, *x0 = NULL, *x1 = NULL;
  size_t n_terms = 0, total = 0, m, t, i, most = 0;
  double k;
  datamunge_status st = DATAMUNGE_OK;
  for (m = 0; m < n_models; ++m) {
    if (models[m].count > SIZE_MAX / sizeof(datamunge_text) - total) return no_memory();
    total += models[m].count;
    if (most < models[m].count) most = models[m].count;
  }
  terms = (datamunge_text*)alloc_array(total, sizeof *terms);
  rev = (datamunge_text*)alloc_array(total, sizeof *rev);
  labels = (datamunge_text*)alloc_array(n_models, sizeof *labels);
  colors = (datamunge_plot_RGB*)alloc_array(n_models, sizeof *colors);
  x = (double*)alloc_array(most, sizeof *x);
  y = (double*)alloc_array(most, sizeof *y);
  x0 = (double*)alloc_array(most, sizeof *x0);
  x1 = (double*)alloc_array(most, sizeof *x1);
  if (!terms || !rev || !labels || !colors || !x || !y || !x0 || !x1) {
    st = no_memory();
    goto done;
  }
  for (m = 0; m < n_models; ++m)
    for (t = 0; t < models[m].count; ++t) {
      for (i = 0; i < n_terms && !text_eq(terms[i], models[m].terms[t].term); ++i) {
      }
      if (i == n_terms) terms[n_terms++] = models[m].terms[t].term;
    }
  if (n_terms == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_coefficients: no coefficients");
    goto done;
  }
  k = (double)n_models;
  for (m = 0; m < n_models; ++m) {
    const double offset = k > 1 ? 0.5 * (((double)m / (k - 1)) - 0.5) : 0.0;
    const datamunge_plot_RGB col = n_models > 1 ? datamunge_plot_class_color(m) : kBlue;
    const size_t count = models[m].count;
    for (t = 0; t < count; ++t) {
      const datamunge_stats_CoefficientEstimateView* e = &models[m].terms[t];
      double row;
      for (i = 0; !text_eq(terms[i], e->term); ++i) {
      }
      row = (double)(n_terms - 1 - i);
      x[t] = e->estimate, y[t] = row - offset, x0[t] = e->lower, x1[t] = e->upper;
    }
    TRY_GOTO(datamunge_plot_segments(p, x0, count, y, count, x1, count, y, count, col, 2.0));
    TRY_GOTO(datamunge_plot_points(p, x, count, y, count, kEmpty, col, 6.0));
    labels[m] = models[m].model, colors[m] = col;
  }
  TRY_GOTO(datamunge_plot_abline_v(p, 0.0, kGrey, 1.0));
  for (i = 0; i < n_terms; ++i) rev[i] = terms[n_terms - 1 - i];
  TRY_GOTO(datamunge_stats_detail_label_rows(p, rev, n_terms));
  if (n_models > 1) TRY_GOTO(datamunge_plot_legend(p, labels, n_models, colors, n_models));
  TRY_GOTO(set_texts(p, "Coefficient estimates", NULL, "Estimate with confidence interval", ""));
  st = datamunge_stats_detail_fit_row_labels(p, terms, n_terms, false);
done:
  datamunge_free(terms);
  datamunge_free(rev);
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(x0);
  datamunge_free(x1);
  return st;
}

/** @brief Stable merge sort of the indices @p idx by descending |v| (@p tmp holds n more). */
static void sort_by_abs_desc(size_t* idx, size_t* tmp, size_t n, const double* v) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = idx, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = fabs(v[src[j]]) > fabs(v[src[i]]) ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != idx) memcpy(idx, src, n * sizeof *idx);
}

datamunge_status datamunge_stats_plot_influence_bubble(datamunge_plot_PlotBuilder* p, const double* leverage,
                                                       const double* studentized, const double* cooks, size_t n,
                                                       size_t n_coefficients, const datamunge_text* labels,
                                                       size_t n_labels) {
  static const datamunge_plot_RGB bubble = {37, 99, 235, 0.45};
  const double* measures[3];
  size_t *idx = NULL, i, mi, top;
  unsigned char* marked = NULL;
  double cmax, nn, pp, dx;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_influence_bubble: no cases");
  if (n_labels < n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_influence_bubble: one label per case");
  idx = (size_t*)alloc_array(n, 2 * sizeof *idx);
  marked = (unsigned char*)alloc_array(n, 1);
  if (!idx || !marked) {
    st = no_memory();
    goto done;
  }
  cmax = cooks[argmax(cooks, n)];
  cmax = cmax < 1e-12 ? 1e-12 : cmax;
  for (i = 0; i < n; ++i)
    TRY_GOTO(datamunge_plot_points(p, &leverage[i], 1, &studentized[i], 1, kEmpty, bubble,
                                   3.0 + 22.0 * sqrt(cooks[i] / cmax)));
  nn = (double)n, pp = (double)n_coefficients;
  TRY_GOTO(datamunge_plot_abline(p, 2.0, 0.0, kRed, 1.0));
  TRY_GOTO(datamunge_plot_abline(p, -2.0, 0.0, kRed, 1.0));
  TRY_GOTO(datamunge_plot_abline(p, 0.0, 0.0, kGrey, 0.8));
  TRY_GOTO(datamunge_plot_abline_v(p, 2 * pp / nn, kGrey, 1.0));
  TRY_GOTO(datamunge_plot_abline_v(p, 3 * pp / nn, kRed, 1.0));
  dx = datamunge_stats_detail_label_offset(leverage, n);
  memset(marked, 0, n);
  measures[0] = cooks, measures[1] = leverage, measures[2] = studentized;
  top = n < 3 ? n : 3;
  for (mi = 0; mi < 3; ++mi) {
    for (i = 0; i < n; ++i) idx[i] = i;
    sort_by_abs_desc(idx, idx + n, n, measures[mi]);
    for (i = 0; i < top; ++i) marked[idx[i]] = 1;
  }
  for (i = 0; i < n; ++i)
    if (marked[i]) TRY_GOTO(datamunge_plot_text(p, leverage[i] + dx, studentized[i], labels[i], kInk, 10, 0.5));
  st = set_texts(p, "Influence plot", "area ∝ Cook's distance; top 3 per measure labelled", "Leverage (hat value)",
                 "Studentized residual");
done:
  datamunge_free(idx);
  datamunge_free(marked);
  return st;
}

datamunge_status datamunge_stats_plot_effect(datamunge_plot_PlotBuilder* p, const datamunge_stats_EffectCurveView* e) {
  static const datamunge_plot_RGB band = {37, 99, 235, 0.2};
  datamunge_text_buffer title = {0};
  if (e->n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_effect: empty effect");
  if (e->categorical) {
    DATAMUNGE_TRY(datamunge_plot_error_bars(p, e->x, e->n, e->lower, e->n_lower, e->upper, e->n_upper, 0.15, kBlue, 2.0));
    DATAMUNGE_TRY(datamunge_plot_points(p, e->x, e->n, e->estimate, e->n_estimate, kEmpty, kBlue, 7.0));
    DATAMUNGE_TRY(datamunge_plot_x_ticks(p, e->x, e->n, e->levels, e->n_levels));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.5, (double)e->n - 0.5));
  } else {
    DATAMUNGE_TRY(datamunge_plot_ribbon(p, e->x, e->n, e->lower, e->n_lower, e->upper, e->n_upper, band));
    DATAMUNGE_TRY(datamunge_plot_line(p, e->x, e->n, e->estimate, e->n_estimate, kEmpty, kBlue, 2.5));
  }
  datamunge_text_append(&title, datamunge_text_of("Effect of "));
  datamunge_text_append(&title, e->term);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, e->term));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL,
                                 e->response.size == 0 ? datamunge_text_of("Fitted mean") : e->response);
}

datamunge_status datamunge_stats_plot_marginal_means(datamunge_plot_PlotBuilder* p,
                                                     const datamunge_stats_MarginalMeansView* c) {
  static const datamunge_plot_RGB box = {37, 99, 235, 0.35}, legend_box = {37, 99, 235, 0.6};
  const size_t k = c->k;
  datamunge_text_buffer sub = {0}, title = {0}, ci = {0};
  datamunge_text legend[2];
  datamunge_plot_RGB legend_colors[2];
  double *y = NULL, *a0 = NULL, *a1 = NULL;
  size_t i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (k == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_marginal_means: no levels");
  y = (double*)alloc_array(k, sizeof *y);
  a0 = (double*)alloc_array(k, sizeof *a0);
  a1 = (double*)alloc_array(k, sizeof *a1);
  if (!y || !a0 || !a1) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < k; ++i) y[i] = (double)i;
  for (i = 0; i < k; ++i) {
    const double px[4] = {c->lower[i], c->upper[i], c->upper[i], c->lower[i]};
    const double py[4] = {y[i] - 0.2, y[i] - 0.2, y[i] + 0.2, y[i] + 0.2};
    TRY_GOTO(datamunge_plot_polygon(p, px, 4, py, 4, box, true));
  }
  for (i = 0; i < k; ++i) a0[i] = c->estimate[i] - c->arrow[i], a1[i] = c->estimate[i] + c->arrow[i];
  TRY_GOTO(datamunge_plot_segments(p, a0, k, y, k, a1, k, y, k, kRed, 2.5));
  TRY_GOTO(datamunge_plot_points(p, a0, k, y, k, kEmpty, kRed, 4.0));
  TRY_GOTO(datamunge_plot_points(p, a1, k, y, k, kEmpty, kRed, 4.0));
  TRY_GOTO(datamunge_plot_points(p, c->estimate, k, y, k, kEmpty, kInk, 6.0));
  TRY_GOTO(datamunge_stats_detail_label_rows(p, c->levels, k));
  datamunge_text_appendf(&ci, "%.0f%% confidence interval", 100 * c->level);
  if (ci.failed) {
    st = no_memory();
    goto done;
  }
  legend[0] = datamunge_text_n(ci.data, ci.size), legend[1] = datamunge_text_of("comparison arrow");
  legend_colors[0] = legend_box, legend_colors[1] = kRed;
  TRY_GOTO(datamunge_plot_legend(p, legend, 2, legend_colors, 2));
  datamunge_text_append(&sub, datamunge_text_of("Bonferroni p:"));
  for (i = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j) {
      const double pv = c->p_values[i * k + j];
      datamunge_text_append(&sub, datamunge_text_of(" "));
      datamunge_text_append(&sub, c->levels[i]);
      datamunge_text_append(&sub, datamunge_text_of("–"));
      datamunge_text_append(&sub, c->levels[j]);
      if (pv < 1e-4)
        datamunge_text_append(&sub, datamunge_text_of(" <0.0001"));
      else
        datamunge_text_appendf(&sub, " %.4f", pv);
    }
  datamunge_text_append(&title, datamunge_text_of("Estimated marginal means of "));
  datamunge_text_append(&title, c->factor);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_X_LABEL, "Marginal mean"));
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_Y_LABEL, ""));
  st = datamunge_stats_detail_fit_row_labels(p, c->levels, k, true);
done:
  datamunge_text_buffer_free(&sub);
  datamunge_text_buffer_free(&title);
  datamunge_text_buffer_free(&ci);
  datamunge_free(y);
  datamunge_free(a0);
  datamunge_free(a1);
  return st;
}

/** @brief Appends "{:.2f}" of a finite value, else "outside grid". */
static void append_limit(datamunge_text_buffer* b, double v) {
  if (isfinite(v))
    datamunge_text_appendf(b, "%.2f", v);
  else
    datamunge_text_append(b, datamunge_text_of("outside grid"));
}

datamunge_status datamunge_stats_plot_box_cox(datamunge_plot_PlotBuilder* p, const double* lambda, size_t n_lambda,
                                              const double* log_likelihood, size_t n_log_likelihood, double estimate,
                                              double lower, double upper, double cutoff) {
  datamunge_text_buffer sub = {0};
  double top;
  if (n_lambda == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_box_cox: empty profile");
  DATAMUNGE_TRY(datamunge_plot_line(p, lambda, n_lambda, log_likelihood, n_log_likelihood, kEmpty, kBlue, 2.5));
  top = log_likelihood[argmax(log_likelihood, n_log_likelihood)];
  DATAMUNGE_TRY(datamunge_plot_abline(p, top - cutoff, 0.0, kGrey, 1.0));
  DATAMUNGE_TRY(datamunge_plot_abline_v(p, estimate, kRed, 1.5));
  if (isfinite(lower)) DATAMUNGE_TRY(datamunge_plot_abline_v(p, lower, kGrey, 1.0));
  if (isfinite(upper)) DATAMUNGE_TRY(datamunge_plot_abline_v(p, upper, kGrey, 1.0));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_TITLE, "Box–Cox profile"));
  datamunge_text_appendf(&sub, "maximum at λ = %.2f; interval [", estimate);
  append_limit(&sub, lower);
  datamunge_text_append(&sub, datamunge_text_of(", "));
  append_limit(&sub, upper);
  datamunge_text_append(&sub, datamunge_text_of("]"));
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, "λ"));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, "Profile log-likelihood");
}

datamunge_status datamunge_stats_plot_spread_level(datamunge_plot_PlotBuilder* p, const double* log_fitted,
                                                   size_t n_fitted, const double* log_abs_residual, size_t n_residual,
                                                   double intercept, double slope, double power) {
  datamunge_text_buffer sub = {0};
  DATAMUNGE_TRY(datamunge_plot_points(p, log_fitted, n_fitted, log_abs_residual, n_residual, kEmpty, kPoint, 4.0));
  DATAMUNGE_TRY(datamunge_plot_abline(p, intercept, slope, kRed, 2.0));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_TITLE, "Spread–level plot"));
  datamunge_text_appendf(&sub, "slope %.3f, suggested power transformation %.2f", slope, power);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, "log fitted value"));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, "log |studentized residual|");
}

datamunge_status datamunge_stats_plot_residual_acf(datamunge_plot_PlotBuilder* p, const double* residuals, size_t n,
                                                   size_t max_lag, double durbin_watson_p) {
  datamunge_text_buffer sub = {0};
  double *r = NULL, *lag = NULL, *val = NULL, *zero = NULL, num = 0, den = 0, bound;
  size_t k, t;
  datamunge_status st = DATAMUNGE_OK;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_residual_acf: need at least three residuals");
  if (max_lag == 0) {
    const size_t guess = (size_t)(10 * log10((double)n));
    max_lag = guess < n - 1 ? guess : n - 1;
  }
  {
    /* std::clamp<std::size_t>(max_lag, 1, n - 1) */
    const size_t lifted = max_lag < 1 ? 1 : max_lag;
    max_lag = n - 1 < lifted ? n - 1 : lifted;
  }
  DATAMUNGE_TRY(datamunge_stats_acf(residuals, n, max_lag, &r));
  lag = (double*)alloc_array(max_lag, sizeof *lag);
  val = (double*)alloc_array(max_lag, sizeof *val);
  zero = (double*)alloc_array(max_lag, sizeof *zero);
  if (!lag || !val || !zero) {
    st = no_memory();
    goto done;
  }
  for (k = 1; k <= max_lag; ++k) lag[k - 1] = (double)k, val[k - 1] = r[k], zero[k - 1] = 0.0;
  for (t = 0; t < n; ++t) {
    den += residuals[t] * residuals[t];
    if (t) num += (residuals[t] - residuals[t - 1]) * (residuals[t] - residuals[t - 1]);
  }
  bound = 1.959963984540054 / sqrt((double)n);
  TRY_GOTO(datamunge_plot_segments(p, lag, max_lag, zero, max_lag, lag, max_lag, val, max_lag, kBlue, 3.0));
  TRY_GOTO(datamunge_plot_abline(p, 0.0, 0.0, kGrey, 1.0));
  TRY_GOTO(datamunge_plot_abline(p, bound, 0.0, kRed, 1.0));
  TRY_GOTO(datamunge_plot_abline(p, -bound, 0.0, kRed, 1.0));
  datamunge_text_appendf(&sub, "Durbin–Watson d = %.3f", den > 0 ? num / den : (double)NAN);
  if (isfinite(durbin_watson_p)) datamunge_text_appendf(&sub, ", p = %.4f", durbin_watson_p);
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_TITLE, "Residual autocorrelation"));
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_X_LABEL, "Lag"));
  st = set_str(p, DATAMUNGE_PLOT_Y_LABEL, "ACF");
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(r);
  datamunge_free(lag);
  datamunge_free(val);
  datamunge_free(zero);
  return st;
}

datamunge_status datamunge_stats_plot_isotonic(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                               const double* y, size_t ny, const datamunge_stats_IsotonicBlock* blocks,
                                               size_t n_blocks) {
  static const datamunge_plot_RGB even = {37, 99, 235, 0.16}, odd = {37, 99, 235, 0.08};
  datamunge_text_buffer sub = {0};
  double *sx = NULL, *sy = NULL, *x0 = NULL, *x1 = NULL, *yy = NULL, ylo, yhi;
  size_t b, m = 0, pooled = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (nx != ny || nx == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_isotonic: one response per predictor value");
  if (n_blocks == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_isotonic: the fit has no blocks");
  minmax(y, ny, &ylo, &yhi);
  sx = (double*)alloc_array(n_blocks + 1, sizeof *sx);
  sy = (double*)alloc_array(n_blocks + 1, sizeof *sy);
  x0 = (double*)alloc_array(n_blocks, sizeof *x0);
  x1 = (double*)alloc_array(n_blocks, sizeof *x1);
  yy = (double*)alloc_array(n_blocks, sizeof *yy);
  if (!sx || !sy || !x0 || !x1 || !yy) {
    st = no_memory();
    goto done;
  }
  for (b = 0; b < n_blocks; ++b)
    if (blocks[b].observations > 1) {
      const double px[4] = {blocks[b].first_x, blocks[b].last_x, blocks[b].last_x, blocks[b].first_x};
      const double py[4] = {ylo, ylo, yhi, yhi};
      TRY_GOTO(datamunge_plot_polygon(p, px, 4, py, 4, b % 2 ? odd : even, true));
    }
  TRY_GOTO(datamunge_plot_points(p, x, nx, y, ny, kEmpty, kInk, 4.0));
  for (b = 0; b < n_blocks; ++b) sx[m] = blocks[b].first_x, sy[m++] = blocks[b].level;
  if (blocks[n_blocks - 1].last_x > sx[m - 1]) sx[m] = blocks[n_blocks - 1].last_x, sy[m] = blocks[n_blocks - 1].level, ++m;
  if (m >= 2) TRY_GOTO(datamunge_plot_steps(p, sx, m, sy, m, datamunge_text_of("isotonic fit"), kRed, 2.5));
  for (b = 0; b < n_blocks; ++b) x0[b] = blocks[b].first_x, x1[b] = blocks[b].last_x, yy[b] = blocks[b].level;
  TRY_GOTO(datamunge_plot_segments(p, x0, n_blocks, yy, n_blocks, x1, n_blocks, yy, n_blocks, kRed, 4.0));
  for (b = 0; b < n_blocks; ++b) pooled += blocks[b].observations > 1;
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_TITLE, "Isotonic regression"));
  datamunge_text_appendf(&sub, "%zu blocks from %zu points (%zu pooled)", n_blocks, nx, pooled);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &sub));
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_X_LABEL, "x"));
  st = set_str(p, DATAMUNGE_PLOT_Y_LABEL, "y");
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(sx);
  datamunge_free(sy);
  datamunge_free(x0);
  datamunge_free(x1);
  datamunge_free(yy);
  return st;
}

/** @brief Line-fit legend state of plot_line_fits(). */
typedef struct line_fit_legend {
  datamunge_text_buffer text[5]; /**< Label texts. */
  datamunge_plot_RGB colors[5];  /**< Label colours. */
  size_t count;                  /**< Labels so far. */
} line_fit_legend;

/** @brief Adds one fitted line across [lo, hi] and its legend label. */
static datamunge_status add_line_fit(datamunge_plot_PlotBuilder* p, line_fit_legend* legend, const char* name,
                                     datamunge_stats_LineCoefficients l, size_t k, double lo, double hi) {
  const datamunge_plot_RGB c = datamunge_plot_class_color(k);
  const double lx[2] = {lo, hi}, ly[2] = {l.intercept + l.slope * lo, l.intercept + l.slope * hi};
  char a[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], b[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_text_buffer* t = &legend->text[legend->count];
  DATAMUNGE_TRY(datamunge_plot_line(p, lx, 2, ly, 2, kEmpty, c, 2.0));
  datamunge_plot_format_value(l.intercept, 3, a, sizeof a);
  datamunge_plot_format_value(l.slope, 3, b, sizeof b);
  datamunge_text_append(t, datamunge_text_of(name));
  datamunge_text_append(t, datamunge_text_of(": "));
  datamunge_text_append(t, datamunge_text_of(a));
  datamunge_text_append(t, datamunge_text_of(" + "));
  datamunge_text_append(t, datamunge_text_of(b));
  datamunge_text_append(t, datamunge_text_of("x"));
  legend->colors[legend->count++] = c;
  return t->failed ? no_memory() : DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_line_fits(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                const double* y, size_t ny, datamunge_text x_label,
                                                datamunge_text y_label, double variance_ratio) {
  static const datamunge_plot_RGB scatter = {107, 114, 128, 0.7}, identity = {17, 24, 39, 0.5};
  line_fit_legend legend;
  datamunge_text labels[5];
  datamunge_stats_LineCoefficients ols, pb, ts;
  datamunge_stats_DemingLine dem;
  double mx, my, sxy = 0, sxx = 0, xl, xh, yl, yh, lo, hi;
  size_t i;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  if (nx != ny || nx < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_line_fits: need three or more pairs");
  mx = datamunge_stats_detail_finite_mean(x, nx), my = datamunge_stats_detail_finite_mean(y, ny);
  for (i = 0; i < nx; ++i) sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx);
  ols.intercept = my - sxy / sxx * mx, ols.slope = sxy / sxx;
  DATAMUNGE_TRY(datamunge_stats_deming_regression(x, y, nx, variance_ratio, &dem));
  DATAMUNGE_TRY(datamunge_stats_passing_bablok_regression(x, nx, y, ny, &pb));
  DATAMUNGE_TRY(datamunge_stats_theil_sen_regression(x, y, nx, &ts));
  minmax(x, nx, &xl, &xh);
  minmax(y, ny, &yl, &yh);
  lo = yl < xl ? yl : xl, hi = xh < yh ? yh : xh;
  TRY_GOTO(datamunge_plot_points(p, x, nx, y, ny, kEmpty, scatter, 4.0));
  {
    const double lx[2] = {lo, hi};
    TRY_GOTO(datamunge_plot_line(p, lx, 2, lx, 2, kEmpty, identity, 1.0));
  }
  datamunge_text_append(&legend.text[0], datamunge_text_of("identity"));
  legend.colors[0] = identity, legend.count = 1;
  TRY_GOTO(add_line_fit(p, &legend, "OLS", ols, 0, lo, hi));
  if (dem.has_coefficients) TRY_GOTO(add_line_fit(p, &legend, "Deming", dem.coefficients, 1, lo, hi));
  TRY_GOTO(add_line_fit(p, &legend, "Passing–Bablok", pb, 2, lo, hi));
  TRY_GOTO(add_line_fit(p, &legend, "Theil–Sen", ts, 3, lo, hi));
  for (i = 0; i < legend.count; ++i) {
    if (legend.text[i].failed) {
      st = no_memory();
      goto done;
    }
    labels[i] = datamunge_text_n(legend.text[i].data ? legend.text[i].data : "", legend.text[i].size);
  }
  TRY_GOTO(datamunge_plot_legend(p, labels, legend.count, legend.colors, legend.count));
  TRY_GOTO(set_str(p, DATAMUNGE_PLOT_TITLE, "Method comparison"));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label));
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_label);
done:
  for (i = 0; i < 5; ++i) datamunge_text_buffer_free(&legend.text[i]);
  return st;
}

/* ================================================================== stage 2 */

static const datamunge_plot_RGB kLight = DATAMUNGE_STATS_PLOT_LIGHT;
static const datamunge_plot_RGB kWhite = {255, 255, 255, 1.0};

/** @brief Element @p i of a strided view. */
static double at(datamunge_cvec_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }

/** @brief Whether @p t holds exactly the C string @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
}

/** @brief Text views of labels appended to @p b at offsets off[0..n] (off[n] = end). */
static datamunge_status finish_labels(const datamunge_text_buffer* b, const size_t* off, size_t n,
                                      datamunge_text* out) {
  size_t i;
  if (b->failed) return no_memory();
  for (i = 0; i < n; ++i) out[i] = datamunge_text_n(b->data ? b->data + off[i] : "", off[i + 1] - off[i]);
  return DATAMUNGE_OK;
}

/** @brief Labels "1".."n" in @p b (offsets: n + 1 entries) as text views. */
static datamunge_status number_labels(size_t n, datamunge_text_buffer* b, size_t* off, datamunge_text* out) {
  size_t i;
  for (i = 0; i < n; ++i) off[i] = b->size, datamunge_text_appendf(b, "%zu", i + 1);
  off[n] = b->size;
  return finish_labels(b, off, n, out);
}

/** @brief Appends a datamunge_plot_format_value() result. */
static void append_value(datamunge_text_buffer* b, double v, int digits) {
  char s[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(v, digits, s, sizeof s);
  datamunge_text_append(b, datamunge_text_of(s));
}

/** @brief Stable merge sort of indices by ascending |v| (@p tmp holds n more). */
static void sort_by_abs_asc(size_t* idx, size_t* tmp, size_t n, const double* v) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = idx, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = fabs(v[src[j]]) < fabs(v[src[i]]) ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != idx) memcpy(idx, src, n * sizeof *idx);
}

/* ------------------------------------------------------------------ coefficients and designs */

datamunge_status datamunge_stats_coefficient_set(const double* coefficients, const double* standard_errors,
                                                 const datamunge_text* names, size_t p, size_t df, double level,
                                                 bool intercept, size_t* kept, double* lower, double* upper,
                                                 size_t* count) {
  size_t j, m = 0;
  if (!(level > 0 && level < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "coefficient_set: level must be in (0, 1)");
  DATAMUNGE_TRY(datamunge_stats_lm_confidence_intervals(coefficients, standard_errors, p, df, level, lower, upper));
  for (j = 0; j < p; ++j) {
    if (!intercept && text_is(names[j], "(Intercept)")) continue;
    kept[m++] = j;
  }
  *count = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_model_design_check(int weighted, size_t rows, size_t cols, size_t n_coefficients,
                                                    size_t n_residuals) {
  if (weighted) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "model_design: weighted fits are not supported");
  if (cols != n_coefficients || rows != n_residuals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "model_design: data do not reproduce the fitted design");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_added_variables(const datamunge_cvec_f64* rows, size_t n, size_t p,
                                                 const datamunge_text* names, const double* response, size_t* terms,
                                                 double* x_residual, double* y_residual, double* slope,
                                                 size_t* count) {
  const size_t q = p ? p - 1 : 0;
  double *others = NULL, *xj = NULL, *coef = NULL;
  datamunge_cvec_f64* views = NULL;
  size_t i, j, k, m = 0;
  datamunge_status st = DATAMUNGE_OK;
  *count = 0;
  others = (double*)(q && n > SIZE_MAX / q ? NULL : alloc_array(n * q, sizeof *others));
  xj = (double*)alloc_array(n, sizeof *xj);
  coef = (double*)alloc_array(q, sizeof *coef);
  views = (datamunge_cvec_f64*)alloc_array(n, sizeof *views);
  if (!others || !xj || !coef || !views) {
    st = no_memory();
    goto done;
  }
  for (j = 0; j < p; ++j) {
    double sxy = 0, sxx = 0, *xr = x_residual + m * n, *yr = y_residual + m * n;
    if (text_is(names[j], "(Intercept)")) continue;
    for (i = 0; i < n; ++i) {
      size_t c = 0;
      xj[i] = at(rows[i], j);
      for (k = 0; k < p; ++k)
        if (k != j) others[i * q + c++] = at(rows[i], k);
      views[i] = datamunge_cvec_f64_of(others + i * q, q);
    }
    if (q == 0) {
      if (n) memcpy(xr, xj, n * sizeof *xr), memcpy(yr, response, n * sizeof *yr);
    } else {
      TRY_GOTO(datamunge_stats_detail_least_squares(views, n, xj, n, coef, xr));
      TRY_GOTO(datamunge_stats_detail_least_squares(views, n, response, n, coef, yr));
    }
    for (i = 0; i < n; ++i) sxy += xr[i] * yr[i], sxx += xr[i] * xr[i];
    slope[m] = sxx > 0 ? sxy / sxx : 0.0;
    terms[m++] = j;
  }
  if (m == 0)
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "added_variables: the model has no non-intercept coefficient");
  *count = m;
done:
  datamunge_free(others);
  datamunge_free(xj);
  datamunge_free(coef);
  datamunge_free(views);
  return st;
}

datamunge_status datamunge_stats_partial_residuals(const datamunge_cvec_f64* rows, size_t n, const size_t* columns,
                                                   size_t m, const double* coefficients, const double* residuals,
                                                   double* x, double* partial) {
  size_t c, i;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "partial_residuals: no plain numeric coefficient");
  for (c = 0; c < m; ++c) {
    const size_t j = columns[c];
    for (i = 0; i < n; ++i) {
      const double v = at(rows[i], j);
      x[c * n + i] = v, partial[c * n + i] = residuals[i] + coefficients[j] * v;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_value_grid(const char* who, datamunge_text column, const double* values, size_t n,
                                            size_t points, double* out) {
  double lo, hi;
  if (n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: '%.*s' has no values", who, (int)column.size,
                           column.size ? column.data : "");
  minmax(values, n, &lo, &hi);
  datamunge_stats_detail_linspace(lo, hi, points < 2 ? 2 : points, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_marginal_means_arrows(size_t k, const double* contrast_estimate,
                                                       const double* contrast_se, double df, double level,
                                                       double* p_values, double* arrow) {
  const size_t pairs = k * (k ? k - 1 : 0) / 2;
  const double mm = (double)pairs;
  double crit, *w = NULL, *a = NULL, *rhs = NULL, *inv = NULL;
  datamunge_cvec_f64* views = NULL;
  size_t i, j, r;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(1 - (1 - level) / (2 * mm), df, &crit));
  w = (double*)(k > SIZE_MAX / k ? NULL : alloc_array(k * k, sizeof *w));
  a = (double*)(w ? alloc_array(k * k, sizeof *a) : NULL);
  inv = (double*)(w ? alloc_array(k * k, sizeof *inv) : NULL);
  rhs = (double*)alloc_array(k, sizeof *rhs);
  views = (datamunge_cvec_f64*)alloc_array(k, sizeof *views);
  if (!w || !a || !inv || !rhs || !views) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < k * k; ++i) p_values[i] = 1.0, w[i] = 0.0;
  for (i = 0, r = 0; i < k; ++i)
    for (j = i + 1; j < k; ++j, ++r) {
      const double t = fabs(contrast_estimate[r] / contrast_se[r]);
      double cdf, pv;
      TRY_GOTO(datamunge_random_student_t_cdf(t, df, &cdf));
      pv = 2 * (1 - cdf) * mm;
      pv = pv < 1.0 ? pv : 1.0;
      p_values[i * k + j] = p_values[j * k + i] = pv;
      w[i * k + j] = w[j * k + i] = crit * contrast_se[r];
    }
  for (i = 0; i < k; ++i) arrow[i] = 0.0;
  if (k == 2) {
    arrow[0] = arrow[1] = w[1] / 2;
  } else {
    for (i = 0; i < k; ++i) {
      rhs[i] = 0.0;
      for (j = 0; j < k; ++j) a[i * k + j] = 1.0;
      a[i * k + i] = (double)(k - 1);
      for (j = 0; j < k; ++j)
        if (j != i) rhs[i] += w[i * k + j];
    }
    square_views(a, k, views);
    TRY_GOTO(datamunge_stats_detail_inverse(views, k, "marginal_means_comparison", inv));
    for (i = 0; i < k; ++i) {
      double s = 0;
      for (j = 0; j < k; ++j) s += inv[i * k + j] * rhs[j];
      arrow[i] = 0.0 < s ? s : 0.0;
    }
  }
done:
  datamunge_free(w);
  datamunge_free(a);
  datamunge_free(inv);
  datamunge_free(rhs);
  datamunge_free(views);
  return st;
}

/* ------------------------------------------------------------------ robust diagnostics */

void datamunge_stats_RobustDiagnostics_clear(datamunge_stats_RobustDiagnostics* d) {
  if (!d) return;
  datamunge_free(d->weights);
  datamunge_free(d->standardized_residuals);
  datamunge_free(d->robust_distances);
  datamunge_free(d->outliers);
  datamunge_free(d->leverage_points);
  memset(d, 0, sizeof *d);
}

datamunge_status datamunge_stats_robust_diagnostics(const double* residuals, size_t n, const double* weights,
                                                    size_t n_weights, double scale, datamunge_cmat_f64 predictors,
                                                    datamunge_stats_RobustDiagnostics* out) {
  const datamunge_stats_MCDOptions options = {0, 25000, 128, 50, 0.975, 5489};
  datamunge_stats_MCDResult mcd;
  datamunge_stats_RobustDiagnostics d;
  double q;
  size_t i;
  datamunge_status st = DATAMUNGE_OK;
  memset(&mcd, 0, sizeof mcd);
  memset(&d, 0, sizeof d);
  if (predictors.rows != n || predictors.cols == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_diagnostics: predictor shape");
  if (!(scale > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_diagnostics: zero robust scale");
  d.weights = (double*)alloc_array(n_weights, sizeof *d.weights);
  d.standardized_residuals = (double*)alloc_array(n, sizeof *d.standardized_residuals);
  d.robust_distances = (double*)alloc_array(n, sizeof *d.robust_distances);
  d.outliers = (size_t*)alloc_array(n, sizeof *d.outliers);
  d.leverage_points = (size_t*)alloc_array(n, sizeof *d.leverage_points);
  if (!d.weights || !d.standardized_residuals || !d.robust_distances || !d.outliers || !d.leverage_points) {
    st = no_memory();
    goto done;
  }
  d.n_weights = n_weights, d.n = n, d.residual_cutoff = 2.5;
  if (n_weights) memcpy(d.weights, weights, n_weights * sizeof *weights);
  for (i = 0; i < n; ++i) d.standardized_residuals[i] = residuals[i] / scale;
  TRY_GOTO(datamunge_stats_minimum_covariance_determinant(predictors, &options, &mcd));
  for (i = 0; i < n; ++i) {
    const double s = mcd.squared_distances[i];
    d.robust_distances[i] = sqrt(0.0 < s ? s : 0.0);
  }
  TRY_GOTO(datamunge_random_chi_squared_quantile(0.975, (double)predictors.cols, &q));
  d.distance_cutoff = sqrt(q);
  for (i = 0; i < n; ++i) {
    if (fabs(d.standardized_residuals[i]) > d.residual_cutoff) d.outliers[d.n_outliers++] = i;
    if (d.robust_distances[i] > d.distance_cutoff) d.leverage_points[d.n_leverage_points++] = i;
  }
  *out = d;
  memset(&d, 0, sizeof d);
done:
  datamunge_stats_MCDResult_clear(&mcd);
  datamunge_stats_RobustDiagnostics_clear(&d);
  return st;
}

/* ------------------------------------------------------------------ nonlinear profiles */

void datamunge_stats_NlsProfile_clear(datamunge_stats_NlsProfile* r) {
  size_t j;
  if (!r) return;
  if (r->names)
    for (j = 0; j < r->p; ++j) datamunge_free(r->names[j]);
  datamunge_free(r->names);
  datamunge_free(r->estimate);
  datamunge_free(r->grid);
  datamunge_free(r->tau);
  datamunge_free(r->trace);
  datamunge_free(r->surface);
  memset(r, 0, sizeof *r);
}

/** @brief State of one profile refit. */
typedef struct nls_refit {
  const double* x;               /**< Predictors. */
  const double* y;               /**< Responses. */
  size_t n;                      /**< Observations. */
  const double* weights;         /**< Weights or NULL. */
  datamunge_stats_CurveFn model; /**< Curve. */
  void* user;                    /**< Curve context. */
  size_t p;                      /**< Parameters. */
  double* full;                  /**< Full parameter vector (fixed ones set). */
  double* th;                    /**< Scratch parameter vector. */
  size_t* free_idx;              /**< Free parameter indices. */
  size_t n_free;                 /**< Their number. */
  double* init;                  /**< Starting free values / fitted free values. */
  double* cov;                   /**< NLS covariance scratch. */
  double* fitted;                /**< NLS fitted scratch. */
  double* resid;                 /**< NLS residual scratch. */
} nls_refit;

/** @brief NLS mean callback: the curve at every x with the free parameters set from @p b. */
static datamunge_status refit_mean(void* user, const double* b, size_t nb, double* mean, size_t n) {
  nls_refit* r = (nls_refit*)user;
  size_t k, i;
  memcpy(r->th, r->full, r->p * sizeof *r->th);
  for (k = 0; k < nb; ++k) r->th[r->free_idx[k]] = b[k];
  for (i = 0; i < n; ++i) DATAMUNGE_TRY(r->model(r->user, r->x[i], r->th, r->p, &mean[i]));
  return DATAMUNGE_OK;
}

/** @brief Weighted RSS at @p th (the curve is evaluated twice per term, as the C++ code did). */
static datamunge_status rss_at(const nls_refit* r, const double* th, double* out) {
  double s = 0, a, b;
  size_t i;
  for (i = 0; i < r->n; ++i) {
    DATAMUNGE_TRY(r->model(r->user, r->x[i], th, r->p, &a));
    DATAMUNGE_TRY(r->model(r->user, r->x[i], th, r->p, &b));
    s += (r->weights ? r->weights[i] : 1.0) * (r->y[i] - a) * (r->y[i] - b);
  }
  *out = s;
  return DATAMUNGE_OK;
}

/** @brief Minimizes the RSS over the free parameters with @p nfix fixed (index, value) pairs,
 *         starting from @p start; r->full receives the parameters and @p rss the RSS (NaN when
 *         the fit fails). Only curve errors outside the fit (no free parameter) are returned. */
static datamunge_status refit(nls_refit* r, const size_t* fix_j, const double* fix_v, size_t nfix,
                              const double* start, double* rss) {
  datamunge_stats_NonlinearLeastSquaresOptions o = datamunge_stats_NonlinearLeastSquaresOptions_default();
  datamunge_stats_NonlinearLeastSquaresResult summary;
  size_t j, f;
  memcpy(r->full, start, r->p * sizeof *r->full);
  for (f = 0; f < nfix; ++f) r->full[fix_j[f]] = fix_v[f];
  r->n_free = 0;
  for (j = 0; j < r->p; ++j) {
    int fixed = 0;
    for (f = 0; f < nfix; ++f) fixed |= fix_j[f] == j;
    if (!fixed) r->free_idx[r->n_free++] = j;
  }
  if (r->n_free == 0) return rss_at(r, r->full, rss);
  for (f = 0; f < r->n_free; ++f) r->init[f] = r->full[r->free_idx[f]];
  o.weights = r->weights, o.weights_size = r->weights ? r->n : 0;
  if (datamunge_stats_nonlinear_least_squares(r->y, r->n, r->init, r->n_free, refit_mean, r, &o, r->init,
                                              datamunge_mat_f64_of(r->cov, r->n_free, r->n_free), r->fitted,
                                              r->resid, NULL, &summary) != DATAMUNGE_OK) {
    *rss = NAN;
    return DATAMUNGE_OK;
  }
  for (f = 0; f < r->n_free; ++f) r->full[r->free_idx[f]] = r->init[f];
  if (rss_at(r, r->full, rss) != DATAMUNGE_OK) *rss = NAN;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_nls_profile(const double* x, size_t nx, const double* y, size_t ny,
                                             datamunge_stats_CurveFn model, void* user, const double* parameters,
                                             size_t p, datamunge_cmat_f64 covariance, double residual_variance,
                                             double residual_sum_squares, const datamunge_text* names,
                                             size_t n_names, double width, size_t points, const double* weights,
                                             size_t n_weights, datamunge_stats_NlsProfile* out) {
  const size_t n = nx;
  datamunge_stats_NlsProfile r;
  nls_refit ctx;
  double *start = NULL, s, s_hat;
  size_t j, l, k, mid, step, a, b, pts, cells;
  int dir;
  datamunge_status st = DATAMUNGE_OK;
  memset(&r, 0, sizeof r);
  memset(&ctx, 0, sizeof ctx);
  if (n != ny || n <= p || p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nls_profile: sizes or residual df");
  if (n_weights && n_weights != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nls_profile: one weight per observation");
  pts = points < 5 ? 5 : points;
  if (pts % 2 == 0) ++pts;
  if (pts > SIZE_MAX / pts / p / p / sizeof(double)) return no_memory();
  cells = p * p * pts * pts;
  r.p = p, r.points = pts;
  r.names = (char**)alloc_array(p, sizeof *r.names);
  if (r.names) memset(r.names, 0, p * sizeof *r.names);
  r.estimate = (double*)alloc_array(p, sizeof *r.estimate);
  r.grid = (double*)alloc_array(p * pts, sizeof *r.grid);
  r.tau = (double*)alloc_array(p * pts, sizeof *r.tau);
  r.trace = (double*)alloc_array(p * pts * p, sizeof *r.trace);
  r.surface = (double*)alloc_array(cells, sizeof *r.surface);
  start = (double*)alloc_array(p, sizeof *start);
  ctx.full = (double*)alloc_array(p, sizeof *ctx.full);
  ctx.th = (double*)alloc_array(p, sizeof *ctx.th);
  ctx.free_idx = (size_t*)alloc_array(p, sizeof *ctx.free_idx);
  ctx.init = (double*)alloc_array(p, sizeof *ctx.init);
  ctx.cov = (double*)alloc_array(p * p, sizeof *ctx.cov);
  ctx.fitted = (double*)alloc_array(n, sizeof *ctx.fitted);
  ctx.resid = (double*)alloc_array(n, sizeof *ctx.resid);
  if (!r.names || !r.estimate || !r.grid || !r.tau || !r.trace || !r.surface || !start || !ctx.full || !ctx.th ||
      !ctx.free_idx || !ctx.init || !ctx.cov || !ctx.fitted || !ctx.resid) {
    st = no_memory();
    goto done;
  }
  for (j = 0; j < p; ++j) {
    datamunge_text_buffer nb = {0};
    if (n_names == p)
      datamunge_text_append(&nb, names[j]);
    else
      datamunge_text_appendf(&nb, "θ%zu", j + 1);
    if (nb.failed || !(r.names[j] = (char*)datamunge_alloc(nb.size + 1))) {
      datamunge_text_buffer_free(&nb);
      st = no_memory();
      goto done;
    }
    if (nb.size) memcpy(r.names[j], nb.data, nb.size);
    r.names[j][nb.size] = '\0';
    datamunge_text_buffer_free(&nb);
  }
  memcpy(r.estimate, parameters, p * sizeof *parameters);
  ctx.x = x, ctx.y = y, ctx.n = n, ctx.weights = n_weights ? weights : NULL, ctx.model = model, ctx.user = user;
  ctx.p = p;
  s = sqrt(residual_variance), s_hat = residual_sum_squares;
  mid = pts / 2;
  for (j = 0; j < p; ++j) {
    const double se = sqrt(datamunge_cmat_f64_get(covariance, j, j));
    double* g = r.grid + j * pts;
    datamunge_stats_detail_linspace(parameters[j] - width * se, parameters[j] + width * se, pts, g);
    for (k = 0; k < pts; ++k) {
      r.tau[j * pts + k] = NAN;
      memcpy(r.trace + (j * pts + k) * p, parameters, p * sizeof *parameters);
    }
    r.tau[j * pts + mid] = 0.0;
    for (dir = -1; dir <= 1; dir += 2) {
      memcpy(start, parameters, p * sizeof *start);
      for (step = 1; step <= mid; ++step) {
        double rss, d;
        k = dir < 0 ? mid - step : mid + step;
        TRY_GOTO(refit(&ctx, &j, &g[k], 1, start, &rss));
        memcpy(r.trace + (j * pts + k) * p, ctx.full, p * sizeof *ctx.full);
        if (isfinite(rss)) memcpy(start, ctx.full, p * sizeof *start);
        d = rss - s_hat;
        r.tau[j * pts + k] = (dir < 0 ? -1.0 : 1.0) * sqrt(0.0 < d ? d : 0.0) / s;
      }
    }
  }
  for (k = 0; k < cells; ++k) r.surface[k] = NAN;
  for (j = 0; j < p; ++j)
    for (l = j + 1; l < p; ++l) {
      double* z = r.surface + (j * p + l) * pts * pts;
      for (a = 0; a < pts; ++a)
        for (b = 0; b < pts; ++b) {
          const size_t fj[2] = {j, l};
          const double fv[2] = {r.grid[j * pts + a], r.grid[l * pts + b]};
          double rss, d;
          TRY_GOTO(refit(&ctx, fj, fv, 2, parameters, &rss));
          d = rss - s_hat;
          z[a * pts + b] = isfinite(rss) ? sqrt(0.0 < d ? d : 0.0) / s : NAN;
        }
    }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_NlsProfile_clear(&r);
  datamunge_free(start);
  datamunge_free(ctx.full);
  datamunge_free(ctx.th);
  datamunge_free(ctx.free_idx);
  datamunge_free(ctx.init);
  datamunge_free(ctx.cov);
  datamunge_free(ctx.fitted);
  datamunge_free(ctx.resid);
  return st;
}
