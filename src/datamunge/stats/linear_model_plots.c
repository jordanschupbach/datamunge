/** @file linear_model_plots.c
 *  @brief Numeric kernels and editable panels for linear-model diagnostics.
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
#include <datamunge/stats/lowess.h>
#include <datamunge/stats/minimum_covariance_determinant.h>
#include <datamunge/stats/nonlinear_least_squares.h>
#include <datamunge/stats/response_surface.h>
#include <datamunge/stats/time_series.h>

#include "detail/model_plot_helpers.h"

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Propagates an error through the function's shared cleanup. */
#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = DATAMUNGE_STATS_PLOT_BLUE;   /**< Primary fitted series. */
static const datamunge_plot_RGB kPoint = DATAMUNGE_STATS_PLOT_POINT; /**< Observed point color. */
static const datamunge_plot_RGB kRed = DATAMUNGE_STATS_PLOT_RED;     /**< Flagged cases and comparison lines. */
static const datamunge_plot_RGB kGrey = DATAMUNGE_STATS_PLOT_GREY;   /**< Reference lines. */
static const datamunge_plot_RGB kInk = DATAMUNGE_STATS_PLOT_INK;     /**< Text and dark markings. */
static const datamunge_text kEmpty = {"", 0};                        /**< Unlabeled series. */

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

/** @brief Inverse model information and scratch for repeated scaled variance evaluations. */
typedef struct DesignInformation {
  double* inverse;              /**< Row-major inverse information. */
  datamunge_cvec_f64* rows;      /**< Borrowed rows of the inverse. */
  double* expanded;             /**< Expanded point scratch. */
  size_t n;                     /**< Number of runs. */
  size_t k;                     /**< Number of factors. */
  size_t q;                     /**< Number of expanded terms. */
  datamunge_stats_DesignModel model; /**< Expansion order. */
} DesignInformation;

/** @brief Releases the owned inverse and evaluation scratch. */
static void clear_information(DesignInformation* info) {
  datamunge_free(info->expanded);
  datamunge_free(info->rows);
  datamunge_free(info->inverse);
}

/** @brief Factorizes the model cross-product once for use at multiple predictor coordinates. */
static datamunge_status prepare_information(datamunge_cmat_f64 runs, datamunge_stats_DesignModel model,
    DesignInformation* info) {
  const size_t k = runs.cols, n = runs.rows;
  if (!n || k >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scaled_prediction_variance: fewer runs than model terms");
  if (model != DATAMUNGE_STATS_DESIGN_FIRST_ORDER && k && k > (SIZE_MAX - 1) / k) return no_memory();
  const size_t q = expand_size(k, model);
  if (n < q)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scaled_prediction_variance: fewer runs than model terms");
  if (q > SIZE_MAX / n || q > SIZE_MAX / q / sizeof(double)) return no_memory();
  double* f = alloc_array(n * q, sizeof(*f));
  double* x = alloc_array(k, sizeof(*x));
  double* gram = alloc_array(q * q, sizeof(*gram));
  datamunge_cvec_f64* views = alloc_array(n, sizeof(*views));
  info->inverse = alloc_array(q * q, sizeof(*info->inverse));
  info->expanded = alloc_array(q, sizeof(*info->expanded));
  info->rows = alloc_array(q, sizeof(*info->rows));
  info->n = n;
  info->k = k;
  info->q = q;
  info->model = model;
  datamunge_status st = DATAMUNGE_OK;
  if (!f || !x || !gram || !views || !info->inverse || !info->expanded || !info->rows) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < k; ++c) x[c] = datamunge_cmat_f64_get(runs, r, c);
    expand(x, k, model, f + r * q);
    views[r] = datamunge_cvec_f64_of(f + r * q, q);
  }
  TRY_GOTO(datamunge_stats_detail_crossprod(views, n, gram));
  square_views(gram, q, info->rows);
  TRY_GOTO(datamunge_stats_detail_inverse(info->rows, q, "scaled_prediction_variance", info->inverse));
  square_views(info->inverse, q, info->rows);
done:
  datamunge_free(views);
  datamunge_free(gram);
  datamunge_free(x);
  datamunge_free(f);
  return st;
}

/** @brief Evaluates N times the quadratic form of one expanded predictor. */
static double variance_at(const DesignInformation* info, const double* point) {
  expand(point, info->k, info->model, info->expanded);
  return (double)info->n * datamunge_stats_detail_quad(info->rows, info->expanded, info->q);
}

datamunge_status datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64 runs, datamunge_stats_DesignModel model,
    const double* point, size_t n_point, double* out) {
  if (n_point != runs.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scaled_prediction_variance: one coordinate per factor");
  DesignInformation info = {0};
  const datamunge_status status = prepare_information(runs, model, &info);
  if (status == DATAMUNGE_OK) *out = variance_at(&info, point);
  clear_information(&info);
  return status;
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

/** @brief Stable merge sort of the indices @p idx by |v| (@p tmp holds n more). */
static void sort_by_abs(size_t* idx, size_t* tmp, size_t n, const double* v, int descending) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = idx, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        const double a = fabs(v[src[i]]), b = fabs(v[src[j]]);
        dst[k++] = (descending ? b > a : b < a) ? src[j++] : src[i++];
      }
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
    sort_by_abs(idx, idx + n, n, measures[mi], 1);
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

/** @brief Element @p i of a strided view. */
static double at(datamunge_cvec_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }

/** @brief Whether @p t holds exactly the C string @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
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

datamunge_status datamunge_stats_marginal_means_contrasts(datamunge_mat_f64 contrasts) {
  const size_t k = contrasts.cols;
  if (!contrasts.data || k < 2 || k - 1 > SIZE_MAX / k || contrasts.rows != k * (k - 1) / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "marginal_means_comparison: invalid contrast matrix");
  for (size_t i = 0, r = 0; i < k; ++i)
    for (size_t j = i + 1; j < k; ++j, ++r) {
      for (size_t l = 0; l < k; ++l) *datamunge_mat_f64_at(contrasts, r, l) = 0;
      *datamunge_mat_f64_at(contrasts, r, i) = 1;
      *datamunge_mat_f64_at(contrasts, r, j) = -1;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_marginal_means_arrows(size_t k, const double* contrast_estimate,
                                                       const double* contrast_se, double df, double level,
                                                       double* p_values, double* arrow) {
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "marginal_means_comparison: need at least two levels");
  if (k > SIZE_MAX / k) return no_memory();
  const size_t pairs = k * (k - 1) / 2;
  const double mm = (double)pairs;
  double crit, *w = NULL, *a = NULL, *rhs = NULL, *inv = NULL;
  datamunge_cvec_f64* views = NULL;
  size_t i, j, r;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(1 - (1 - level) / (2 * mm), df, &crit));
  w = (double*)alloc_array(k * k, sizeof *w);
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
  double* init;                  /**< Starting free values followed by fitted values. */
  datamunge_status curve_status; /**< Callback failure seen during the refit. */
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
  if (r->curve_status == DATAMUNGE_UNSUPPORTED) return r->curve_status;
  for (i = 0; i < n; ++i) {
    const datamunge_status status = r->model(r->user, r->x[i], r->th, r->p, &mean[i]);
    if (status != DATAMUNGE_OK) {
      r->curve_status = status;
      return status;
    }
  }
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
  double* const solved = r->init + r->p;
  r->curve_status = DATAMUNGE_OK;
  const datamunge_status status = datamunge_stats_nonlinear_least_squares(r->y, r->n, r->init, r->n_free,
      refit_mean, r, &o, solved, datamunge_mat_f64_of(r->cov, r->n_free, r->n_free), r->fitted,
      r->resid, NULL, &summary);
  if (r->curve_status == DATAMUNGE_UNSUPPORTED) return r->curve_status;
  if (status != DATAMUNGE_OK || r->curve_status != DATAMUNGE_OK) {
    *rss = fabs(NAN);
    return DATAMUNGE_OK;
  }
  for (f = 0; f < r->n_free; ++f) r->full[r->free_idx[f]] = solved[f];
  const datamunge_status evaluated = rss_at(r, r->full, rss);
  if (evaluated == DATAMUNGE_UNSUPPORTED) return evaluated;
  if (evaluated != DATAMUNGE_OK) *rss = fabs(NAN);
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
  if (!out || !x || !y || !model || !parameters || !covariance.data || covariance.rows < p ||
      covariance.cols < p || (n_weights && !weights) || (n_names == p && !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nls_profile: missing input or malformed covariance");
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
  ctx.init = (double*)alloc_array(p, 2 * sizeof *ctx.init);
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
    memcpy(r.trace + (j * pts + mid) * p, parameters, p * sizeof *parameters);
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
  for (j = 0; j < p; ++j) {
    double* absent = r.surface + j * p * pts * pts;
    for (k = 0; k < (j + 1) * pts * pts; ++k) absent[k] = fabs(NAN);
    for (l = j + 1; l < p; ++l) {
      double* z = r.surface + (j * p + l) * pts * pts;
      for (a = 0; a < pts; ++a)
        for (b = 0; b < pts; ++b) {
          const size_t fj[2] = {j, l};
          const double fv[2] = {r.grid[j * pts + a], r.grid[l * pts + b]};
          double rss, d;
          TRY_GOTO(refit(&ctx, fj, fv, 2, parameters, &rss));
          d = rss - s_hat;
          z[a * pts + b] = isfinite(rss) ? sqrt(0.0 < d ? d : 0.0) / s : fabs(NAN);
        }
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

/* ------------------------------------------------------------------ diagnostic panels */

/** @brief Sets a label formed by appending a literal suffix to a borrowed name. */
static datamunge_status set_label_suffix(datamunge_plot_PlotBuilder* plot, datamunge_plot_TextField field,
    datamunge_text name, const char* suffix) {
  datamunge_text_buffer label = {0};
  datamunge_text_append(&label, name);
  datamunge_text_append(&label, datamunge_text_of(suffix));
  return set_buffer(plot, field, &label);
}

datamunge_status datamunge_stats_plot_added_variable(datamunge_plot_PlotBuilder* p, const double* x_residual,
    const double* y_residual, size_t n, double slope, datamunge_text term, datamunge_text response) {
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(slope, 4, value, sizeof(value));
  DATAMUNGE_TRY(datamunge_plot_points(p, x_residual, n, y_residual, n, kEmpty, kPoint, 4.0));
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0, slope, kRed, 2.0));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, term));
  datamunge_text_buffer subtitle = {0};
  datamunge_text_appendf(&subtitle, "slope %s", value);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &subtitle));
  DATAMUNGE_TRY(set_label_suffix(p, DATAMUNGE_PLOT_X_LABEL, term, " | others"));
  return set_label_suffix(p, DATAMUNGE_PLOT_Y_LABEL, response, " | others");
}

datamunge_status datamunge_stats_plot_component_residual(datamunge_plot_PlotBuilder* p, const double* x,
    const double* partial, size_t n, double slope, datamunge_text term) {
  DATAMUNGE_TRY(datamunge_plot_points(p, x, n, partial, n, kEmpty, kPoint, 4.0));
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0, slope, kBlue, 2.0));
  if (n >= 4) {
    double* smooth = alloc_array(n, 2 * sizeof(*smooth));
    if (!smooth) return no_memory();
    datamunge_status st = datamunge_stats_lowess(x, partial, n, 2.0 / 3.0, 3, -1, smooth, smooth + n);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_line(p, smooth, n, smooth + n, n, datamunge_text_of("lowess"), kRed, 2.0);
    datamunge_free(smooth);
    DATAMUNGE_TRY(st);
  }
  const datamunge_text labels[] = {{"component", 9}, {"lowess", 6}};
  const datamunge_plot_RGB colors[] = {kBlue, kRed};
  DATAMUNGE_TRY(datamunge_plot_legend(p, labels, 2, colors, 2));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, term));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, term));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, "Partial residual");
}

/** @brief Draws the positive cutoff, optional negative cutoff, and zero reference line. */
static datamunge_status index_references(datamunge_plot_PlotBuilder* p, double cut, int two) {
  DATAMUNGE_TRY(datamunge_plot_abline(p, cut, 0, kRed, 1.2));
  if (two) DATAMUNGE_TRY(datamunge_plot_abline(p, -cut, 0, kRed, 1.2));
  return datamunge_plot_abline(p, 0, 0, kGrey, 0.8);
}

/** @brief Draws the grouped per-case coefficient influence spikes. */
static datamunge_status dfbeta_panel(datamunge_plot_PlotBuilder* plot, const datamunge_stats_InfluenceView* m,
    const double* zero, double* x, double* value) {
  datamunge_plot_RGB* colors = alloc_array(m->p, sizeof(*colors));
  if (!colors) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < m->p; ++j) {
    colors[j] = datamunge_plot_class_color(j);
    for (size_t i = 0; i < m->n; ++i) {
      x[i] = (double)(i + 1) + 0.6 * (((double)j + 0.5) / (double)m->p - 0.5);
      value[i] = m->dfbetas[i * m->p + j];
    }
    TRY_GOTO(datamunge_plot_segments(plot, x, m->n, zero, m->n, x, m->n, value, m->n, colors[j], 1.5));
  }
  TRY_GOTO(index_references(plot, 2 / sqrt((double)m->n), 1));
  TRY_GOTO(datamunge_plot_legend(plot, m->names, m->p, colors, m->p));
  st = set_texts(plot, "DFBETAS (±2/√n)", NULL, "Observation", "");
done:
  datamunge_free(colors);
  return st;
}

datamunge_status datamunge_stats_plot_influence_index_panel(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_InfluenceView* m, size_t panel) {
  if (!m->n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_influence_index: no cases");
  if (panel > 5) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_influence_index: panel out of range");
  if (panel == 5)
    return datamunge_stats_plot_influence_bubble(p, m->leverage, m->studentized, m->cooks, m->n, m->p, m->labels, m->n_labels);
  double* buffer = datamunge_calloc(m->n, 3 * sizeof(*buffer));
  if (!buffer) return no_memory();
  double* x = buffer + m->n;
  double* value = x + m->n;
  datamunge_status st = DATAMUNGE_OK;
  if (panel == 4) {
    st = dfbeta_panel(p, m, buffer, x, value);
  } else {
    static const char* const titles[] = {"Cook's distance (4/n)", "DFFITS (±2√(p/n))", "Leverage (2p/n)",
        "Studentized residuals (±2)"};
    const double n = (double)m->n, columns = (double)m->p;
    const double cuts[] = {4 / n, 2 * sqrt(columns / n), 2 * columns / n, 2.0};
    const double* values[] = {m->cooks, m->dffits, m->leverage, m->studentized};
    const int two = panel == 1 || panel == 3;
    for (size_t i = 0; i < m->n; ++i) x[i] = (double)(i + 1);
    TRY_GOTO(datamunge_plot_segments(p, x, m->n, buffer, m->n, x, m->n, values[panel], m->n, kBlue, 1.5));
    TRY_GOTO(index_references(p, cuts[panel], two));
    TRY_GOTO(datamunge_stats_detail_label_beyond(p, x, m->n, values[panel], m->n, cuts[panel], m->labels,
        m->n_labels, two != 0, 5));
    st = set_texts(p, titles[panel], NULL, "Observation", "");
  }
done:
  datamunge_free(buffer);
  return st;
}

/** @brief Draws one trace level, shifting category positions to separate their intervals. */
static datamunge_status interaction_line(datamunge_plot_PlotBuilder* p, const datamunge_stats_InteractionView* v,
    size_t i, datamunge_plot_RGB color, double* shifted) {
  const size_t n = v->n_x;
  const double* estimate = v->estimate + i * n;
  const double* lower = v->lower + i * n;
  const double* upper = v->upper + i * n;
  if (v->categorical) {
    const double offset = 0.2 * (((double)i + 0.5) / (double)v->n_trace - 0.5);
    for (size_t j = 0; j < n; ++j) shifted[j] = v->x[j] + offset;
    DATAMUNGE_TRY(datamunge_plot_error_bars(p, shifted, n, lower, n, upper, n, 0.08, color, 1.5));
    DATAMUNGE_TRY(datamunge_plot_line(p, shifted, n, estimate, n, kEmpty, color, 2));
    return datamunge_plot_points(p, shifted, n, estimate, n, kEmpty, color, 6.0);
  }
  datamunge_plot_RGB band = color;
  band.alpha = 0.15;
  DATAMUNGE_TRY(datamunge_plot_ribbon(p, v->x, n, lower, n, upper, n, band));
  return datamunge_plot_line(p, v->x, n, estimate, n, kEmpty, color, 2.5);
}

datamunge_status datamunge_stats_plot_interaction(datamunge_plot_PlotBuilder* p, const datamunge_stats_InteractionView* v) {
  double* shifted = alloc_array(v->categorical ? v->n_x : 0, sizeof(*shifted));
  datamunge_plot_RGB* colors = alloc_array(v->n_trace, sizeof(*colors));
  datamunge_status st = DATAMUNGE_OK;
  if (!shifted || !colors) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < v->n_trace; ++i) {
    colors[i] = datamunge_plot_class_color(i);
    TRY_GOTO(interaction_line(p, v, i, colors[i], shifted));
  }
  if (v->categorical) {
    TRY_GOTO(datamunge_plot_x_ticks(p, v->x, v->n_x, v->x_levels, v->n_x_levels));
    TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.5, (double)v->n_x - 0.5));
  }
  TRY_GOTO(datamunge_plot_legend(p, v->trace_levels, v->n_trace, colors, v->n_trace));
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of("Interaction of "));
  datamunge_text_append(&title, v->x_name);
  datamunge_text_append(&title, datamunge_text_of(" and "));
  datamunge_text_append(&title, v->trace_name);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, v->x_name));
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, v->response);
done:
  datamunge_free(shifted);
  datamunge_free(colors);
  return st;
}

/** @brief Adds a case label, defaulting to its one-based row number. */
static datamunge_status label_case(datamunge_plot_PlotBuilder* p, const datamunge_text* labels, size_t nlabels,
    size_t count, size_t i, double x, double y) {
  char number[32];
  datamunge_text label;
  if (nlabels == count) label = labels[i];
  else {
    datamunge_text_snprintf(number, sizeof(number), "%zu", i + 1);
    label = datamunge_text_of(number);
  }
  return datamunge_plot_text(p, x, y, label, kInk, 10, 0.5);
}

datamunge_status datamunge_stats_plot_robust_weights(datamunge_plot_PlotBuilder* p, const double* weights,
    size_t n, const datamunge_text* labels, size_t n_labels) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_robust_diagnostics: no cases");
  double* zero = datamunge_calloc(n, 2 * sizeof(*zero));
  if (!zero) return no_memory();
  double* x = zero + n;
  for (size_t i = 0; i < n; ++i) x[i] = (double)(i + 1);
  datamunge_status st;
  TRY_GOTO(datamunge_plot_segments(p, x, n, zero, n, x, n, weights, n, kBlue, 1.5));
  TRY_GOTO(datamunge_plot_points(p, x, n, weights, n, kEmpty, kBlue, 4.0));
  const double offset = datamunge_stats_detail_label_offset(x, n);
  for (size_t i = 0; i < n; ++i)
    if (weights[i] < 0.5) TRY_GOTO(label_case(p, labels, n_labels, n, i, x[i] + offset, weights[i]));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.08));
  st = set_texts(p, "Robustness weights", NULL, "Observation", "Weight");
done:
  datamunge_free(zero);
  return st;
}

datamunge_status datamunge_stats_plot_robust_residuals(datamunge_plot_PlotBuilder* p,
    const double* standardized_residuals, const double* robust_distances, size_t n,
    double residual_cutoff, double distance_cutoff, const datamunge_text* labels, size_t n_labels) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_robust_diagnostics: no cases");
  double* gx = alloc_array(n, 4 * sizeof(*gx));
  if (!gx) return no_memory();
  double* gy = gx + n;
  double* ox = gy + n;
  double* oy = ox + n;
  size_t good = 0, outliers = 0;
  datamunge_status st;
  const double offset = datamunge_stats_detail_label_offset(robust_distances, n);
  for (size_t i = 0; i < n; ++i) {
    const double r = standardized_residuals[i], d = robust_distances[i];
    if (fabs(r) > residual_cutoff || d > distance_cutoff) {
      ox[outliers] = d;
      oy[outliers++] = r;
      TRY_GOTO(label_case(p, labels, n_labels, n, i, d + offset, r));
    } else {
      gx[good] = d;
      gy[good++] = r;
    }
  }
  double lo, hi;
  minmax(standardized_residuals, n, &lo, &hi);
  if (-residual_cutoff < lo) lo = -residual_cutoff;
  if (hi < residual_cutoff) hi = residual_cutoff;
  const double pad = 0.08 * (hi - lo);
  double xmax = robust_distances[argmax(robust_distances, n)];
  if (xmax < distance_cutoff) xmax = distance_cutoff;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(settings, lo - pad, hi + pad));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1.12 * xmax));
  TRY_GOTO(datamunge_plot_points(p, gx, good, gy, good, kEmpty, kPoint, 4.0));
  if (outliers) TRY_GOTO(datamunge_plot_points(p, ox, outliers, oy, outliers, kEmpty, kRed, 5.0));
  TRY_GOTO(datamunge_plot_abline(p, residual_cutoff, 0, kGrey, 1.0));
  TRY_GOTO(datamunge_plot_abline(p, -residual_cutoff, 0, kGrey, 1.0));
  TRY_GOTO(datamunge_plot_abline_v(p, distance_cutoff, kGrey, 1.0));
  st = set_texts(p, "Residuals against robust distances", "red: beyond a residual or distance cut-off",
      "Robust (MCD) distance of predictors", "Standardized robust residual");
done:
  datamunge_free(gx);
  return st;
}

datamunge_status datamunge_stats_plot_quantile_process_panel(datamunge_plot_PlotBuilder* p,
    const double* quantiles, size_t n_quantiles, const double* estimate, const double* lower,
    const double* upper, datamunge_text name, const double* ols) {
  DATAMUNGE_TRY(datamunge_plot_ribbon(p, quantiles, n_quantiles, lower, n_quantiles, upper, n_quantiles,
      (datamunge_plot_RGB){37, 99, 235, 0.2}));
  DATAMUNGE_TRY(datamunge_plot_line(p, quantiles, n_quantiles, estimate, n_quantiles, kEmpty, kBlue, 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(p, quantiles, n_quantiles, estimate, n_quantiles, kEmpty, kBlue, 3.5));
  if (ols) {
    const datamunge_plot_RGB limit = {220, 38, 38, 0.5};
    DATAMUNGE_TRY(datamunge_plot_abline(p, ols[0], 0, kRed, 2.0));
    DATAMUNGE_TRY(datamunge_plot_abline(p, ols[1], 0, limit, 1.0));
    DATAMUNGE_TRY(datamunge_plot_abline(p, ols[2], 0, limit, 1.0));
  }
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0, 0, kGrey, 0.8));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, name));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, "Quantile level τ"));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, "Coefficient");
}

datamunge_status datamunge_stats_plot_quantile_fan(datamunge_plot_PlotBuilder* p, const double* x, const double* y,
    size_t n, const double* quantiles, size_t n_quantiles, const double* intercepts, const double* slopes,
    double ls_intercept, double ls_slope, datamunge_text response, datamunge_text predictor) {
  if (!n_quantiles) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_quantile_fan: no quantile levels");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_quantile_fan: fewer than two complete rows");
  DATAMUNGE_TRY(datamunge_plot_points(p, x, n, y, n, kEmpty, (datamunge_plot_RGB){107, 114, 128, 0.6}, 4.0));
  if (n_quantiles == SIZE_MAX) return no_memory();
  typedef char QuantileLabel[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 8];
  QuantileLabel* numbers = alloc_array(n_quantiles, sizeof(*numbers));
  datamunge_text* labels = alloc_array(n_quantiles + 1, sizeof(*labels));
  datamunge_plot_RGB* colors = alloc_array(n_quantiles + 1, sizeof(*colors));
  datamunge_status st = DATAMUNGE_OK;
  if (!numbers || !labels || !colors) {
    st = no_memory();
    goto done;
  }
  double end[2];
  minmax(x, n, &end[0], &end[1]);
  for (size_t i = 0; i < n_quantiles; ++i) {
    const double pos = n_quantiles > 1 ? (double)i / (double)(n_quantiles - 1) : 0.5;
    colors[i] = (datamunge_plot_RGB){(unsigned char)(37 + pos * (220 - 37)),
        (unsigned char)(99 - pos * (99 - 38)), (unsigned char)(235 - pos * (235 - 38)), 1};
    const double values[] = {intercepts[i] + slopes[i] * end[0], intercepts[i] + slopes[i] * end[1]};
    TRY_GOTO(datamunge_plot_line(p, end, 2, values, 2, kEmpty, colors[i], 2.0));
    char number[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(quantiles[i], 2, number, sizeof(number));
    datamunge_text_snprintf(numbers[i], sizeof(numbers[i]), "τ = %s", number);
    labels[i] = datamunge_text_of(numbers[i]);
  }
  const double least_squares[] = {ls_intercept + ls_slope * end[0], ls_intercept + ls_slope * end[1]};
  TRY_GOTO(datamunge_plot_line(p, end, 2, least_squares, 2, kEmpty, kInk, 1.2));
  labels[n_quantiles] = datamunge_text_of("least squares");
  colors[n_quantiles] = kInk;
  TRY_GOTO(datamunge_plot_legend(p, labels, n_quantiles + 1, colors, n_quantiles + 1));
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of("Regression quantiles of "));
  datamunge_text_append(&title, response);
  datamunge_text_append(&title, datamunge_text_of(" on "));
  datamunge_text_append(&title, predictor);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, predictor));
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, response);
done:
  datamunge_free(colors);
  datamunge_free(labels);
  datamunge_free(numbers);
  return st;
}

/** @brief Evaluates the piecewise linear fit using the original segment order. */
static double segmented_value(double x, double at, double value, const double* breaks, size_t n_breaks,
    const double* slopes, size_t n_slopes) {
  for (size_t j = 0; j < n_slopes; ++j) {
    const double end = j < n_breaks ? breaks[j] : INFINITY;
    const double to = end < x ? end : x;
    if (to > at) {
      value += slopes[j] * (to - at);
      at = to;
    }
    if (x <= end) break;
  }
  return value;
}

/** @brief Describes each fitted breakpoint and its interval using the original significant digits. */
static datamunge_status segmented_subtitle(datamunge_plot_PlotBuilder* p, const double* breaks, size_t count,
    const double* lower, const double* upper, size_t intervals) {
  datamunge_text_buffer text = {0};
  const int previous = fegetround();
  const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  for (size_t j = 0; j < count; ++j) {
    datamunge_text_appendf(&text, "%sbreakpoint %.3g", j ? "; " : "", breaks[j]);
    if (j < intervals) datamunge_text_appendf(&text, " [%.3g, %.3g]", lower[j], upper[j]);
  }
  if (changed) (void)fesetround(previous);
  return set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &text);
}

datamunge_status datamunge_stats_plot_segmented(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
    const double* y, size_t ny, double origin, double value_at_origin, const double* breakpoints,
    size_t n_breakpoints, const double* slopes, size_t n_slopes, const double* interval_lower,
    const double* interval_upper, size_t n_intervals) {
  if (!nx || nx != ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmented: one response per predictor value");
  if (n_breakpoints > SIZE_MAX - 2) return no_memory();
  const size_t n = n_breakpoints + 2;
  double* bx = alloc_array(n, 2 * sizeof(*bx));
  if (!bx) return no_memory();
  double* by = bx + n;
  bx[0] = origin;
  if (n_breakpoints) memcpy(bx + 1, breakpoints, n_breakpoints * sizeof(*bx));
  bx[n - 1] = x[argmax(x, nx)];
  for (size_t i = 0; i < n; ++i)
    by[i] = segmented_value(bx[i], origin, value_at_origin, breakpoints, n_breakpoints, slopes, n_slopes);
  double low, high;
  minmax(y, ny, &low, &high);
  const double ys[] = {low, low, high, high};
  datamunge_status st;
  for (size_t i = 0; i < n_intervals; ++i) {
    const double xs[] = {interval_lower[i], interval_upper[i], interval_upper[i], interval_lower[i]};
    TRY_GOTO(datamunge_plot_polygon(p, xs, 4, ys, 4, (datamunge_plot_RGB){220, 38, 38, 0.12}, true));
  }
  TRY_GOTO(datamunge_plot_points(p, x, nx, y, ny, kEmpty, kPoint, 4.0));
  TRY_GOTO(datamunge_plot_line(p, bx, n, by, n, kEmpty, kBlue, 2.5));
  for (size_t j = 0; j < n_breakpoints; ++j) TRY_GOTO(datamunge_plot_abline_v(p, breakpoints[j], kRed, 1.2));
  TRY_GOTO(segmented_subtitle(p, breakpoints, n_breakpoints, interval_lower, interval_upper, n_intervals));
  st = set_texts(p, "Segmented regression", NULL, "x", "y");
done:
  datamunge_free(bx);
  return st;
}

/** @brief Evaluates the finite-difference gradient and its covariance at one plot coordinate. */
static datamunge_status nls_band_point(datamunge_stats_CurveFn model, void* user, double x, const double* parameters,
    size_t count, datamunge_cmat_f64 covariance, double* scratch, double* out, double* se) {
  DATAMUNGE_TRY(model(user, x, parameters, count, out));
  double* th = scratch;
  double* grad = scratch + count;
  for (size_t j = 0; j < count; ++j) {
    memcpy(th, parameters, count * sizeof(*th));
    const double magnitude = fabs(th[j]);
    const double h = 1e-6 * (magnitude > 1.0 ? magnitude : 1.0);
    th[j] += h;
    double up, down;
    DATAMUNGE_TRY(model(user, x, th, count, &up));
    th[j] -= 2 * h;
    DATAMUNGE_TRY(model(user, x, th, count, &down));
    grad[j] = (up - down) / (2 * h);
  }
  double variance = 0;
  for (size_t j = 0; j < count; ++j)
    for (size_t k = 0; k < count; ++k) variance += grad[j] * datamunge_cmat_f64_get(covariance, j, k) * grad[k];
  *se = sqrt(variance > 0 ? variance : 0.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_nls_fit(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
    const double* y, size_t ny, datamunge_stats_CurveFn model, void* user, const double* parameters,
    size_t n_parameters, datamunge_cmat_f64 covariance, double level) {
  if (nx != ny || nx <= n_parameters)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_nls_fit: sizes or residual df");
  if (!model || (n_parameters && (!parameters || !covariance.data ||
      covariance.rows < n_parameters || covariance.cols < n_parameters)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_nls_fit: missing curve or malformed covariance");
  enum { points = 200 };
  double grid[points], fitted[points], lower[points], upper[points], xmin, xmax, t;
  minmax(x, nx, &xmin, &xmax);
  datamunge_stats_detail_linspace(xmin, xmax, points, grid);
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(0.5 + level / 2, (double)(nx - n_parameters), &t));
  double* scratch = alloc_array(n_parameters, 2 * sizeof(*scratch));
  if (!scratch) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < points; ++j) {
    double se = 0;
    TRY_GOTO(nls_band_point(model, user, grid[j], parameters, n_parameters, covariance, scratch, &fitted[j], &se));
    lower[j] = fitted[j] - t * se;
    upper[j] = fitted[j] + t * se;
  }
  TRY_GOTO(datamunge_plot_ribbon(p, grid, points, lower, points, upper, points, (datamunge_plot_RGB){37, 99, 235, 0.2}));
  TRY_GOTO(datamunge_plot_line(p, grid, points, fitted, points, kEmpty, kBlue, 2.5));
  TRY_GOTO(datamunge_plot_points(p, x, nx, y, ny, kEmpty, kInk, 4.5));
  datamunge_text_buffer subtitle = {0};
  for (size_t j = 0; j < n_parameters; ++j) {
    char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], error[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(parameters[j], 4, value, sizeof(value));
    datamunge_plot_format_value(sqrt(datamunge_cmat_f64_get(covariance, j, j)), 3, error, sizeof(error));
    datamunge_text_appendf(&subtitle, "%sθ%zu = %s (SE %s)", j ? ", " : "", j + 1, value, error);
  }
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &subtitle));
  st = set_texts(p, "Nonlinear least-squares fit", NULL, "x", "y");
done:
  datamunge_free(scratch);
  return st;
}

datamunge_status datamunge_stats_plot_anova_means(datamunge_plot_PlotBuilder* p,
    const datamunge_text* levels, size_t k, const double* estimate, const double* lower, const double* upper,
    const double* fitted, size_t n_fitted, double level, datamunge_text factor, datamunge_text response) {
  double* x = alloc_array(k, sizeof(*x));
  if (!x) return no_memory();
  for (size_t i = 0; i < k; ++i) x[i] = (double)i;
  datamunge_status st;
  TRY_GOTO(datamunge_plot_error_bars(p, x, k, lower, k, upper, k, 0.15, kBlue, 2));
  TRY_GOTO(datamunge_plot_points(p, x, k, estimate, k, kEmpty, kBlue, 7));
  TRY_GOTO(datamunge_plot_abline(p, datamunge_stats_detail_finite_mean(fitted, n_fitted), 0, kGrey, 1));
  TRY_GOTO(datamunge_plot_x_ticks(p, x, k, levels, k));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.5, (double)k - 0.5));

  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, datamunge_text_of("Means of "));
  datamunge_text_append(&text, factor);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_TITLE, &text));
  const double percent = 100 * level;
  const int previous = fegetround();
  const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_appendf(&text, "%.0f%% intervals; grey line: mean fitted value", percent);
  if (changed) (void)fesetround(previous);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &text));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, factor));
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, response);
done:
  datamunge_free(x);
  return st;
}

/** @brief Writes an ANOVA label with its share of the total and optional p-value. */
static void anova_label(datamunge_text_buffer* text, datamunge_text term, double percent, double p_value,
    int residual) {
  const int previous = fegetround();
  const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_append(text, term);
  datamunge_text_appendf(text, " (%.0f%%", percent);
  if (!residual) {
    if (p_value < 1e-4) datamunge_text_append(text, datamunge_text_of(", p < 0.0001"));
    else datamunge_text_appendf(text, ", p = %.4f", p_value);
  }
  datamunge_text_append(text, datamunge_text_of(")"));
  if (changed) (void)fesetround(previous);
}

datamunge_status datamunge_stats_plot_anova_sums(datamunge_plot_PlotBuilder* p, const datamunge_text* terms,
    const double* sum_sq, const double* p_values, size_t n_rows) {
  double* values = alloc_array(n_rows, sizeof(*values));
  datamunge_text* labels = alloc_array(n_rows, sizeof(*labels));
  datamunge_plot_RGB* colors = alloc_array(n_rows, sizeof(*colors));
  datamunge_text_buffer* text = datamunge_calloc(n_rows, sizeof(*text));
  datamunge_status st = DATAMUNGE_OK;
  if (!values || !labels || !colors || !text) {
    st = no_memory();
    goto done;
  }
  double total = 0;
  for (size_t i = 0; i < n_rows; ++i) total += sum_sq[i];
  for (size_t i = 0; i < n_rows; ++i) {
    const size_t row = n_rows - 1 - i;
    const int residual = text_is(terms[row], "Residuals");
    values[i] = sum_sq[row];
    colors[i] = residual ? (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT : kBlue;
    anova_label(&text[i], terms[row], 100 * sum_sq[row] / total, residual ? 0 : p_values[row], residual);
    if (text[i].failed) {
      st = no_memory();
      goto done;
    }
    labels[i] = datamunge_text_n(text[i].data, text[i].size);
  }
  TRY_GOTO(datamunge_stats_detail_hbars(p, values, n_rows, colors, n_rows));
  TRY_GOTO(datamunge_stats_detail_label_rows(p, labels, n_rows));
  TRY_GOTO(datamunge_plot_abline_v(p, 0, kInk, 1));
  TRY_GOTO(set_texts(p, "Sums of squares (sequential)", NULL, "Sum of squares", ""));
  st = datamunge_stats_detail_fit_row_labels(p, labels, n_rows, false);
done:
  if (text)
    for (size_t i = 0; i < n_rows; ++i) datamunge_text_buffer_free(&text[i]);
  datamunge_free(text);
  datamunge_free(colors);
  datamunge_free(labels);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_stats_plot_nls_profile_trace(datamunge_plot_PlotBuilder* p, const double* grid,
    const double* tau, size_t n, double estimate, datamunge_text name) {
  double* x = alloc_array(n, 2 * sizeof(*x));
  if (!x) return no_memory();
  double* y = x + n;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(tau[i])) continue;
    x[count] = grid[i];
    y[count++] = tau[i];
  }
  datamunge_status st;
  TRY_GOTO(datamunge_plot_line(p, x, count, y, count, kEmpty, kBlue, 2.5));
  TRY_GOTO(datamunge_plot_points(p, x, count, y, count, kEmpty, kBlue, 3.5));
  TRY_GOTO(datamunge_plot_abline(p, 0, 0, kGrey, 0.8));
  TRY_GOTO(datamunge_plot_abline_v(p, estimate, kGrey, 0.8));
  const datamunge_plot_RGB guide = {220, 38, 38, 0.5};
  TRY_GOTO(datamunge_plot_abline(p, -2, 0, guide, 1));
  TRY_GOTO(datamunge_plot_abline(p, 2, 0, guide, 1));
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of("Profile τ: "));
  datamunge_text_append(&title, name);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, name));
  st = set_str(p, DATAMUNGE_PLOT_Y_LABEL, "τ");
done:
  datamunge_free(x);
  return st;
}

datamunge_status datamunge_stats_plot_nls_profile_pair(datamunge_plot_PlotBuilder* p,
    const double* grid_x, size_t nx, const double* grid_y, size_t ny, const datamunge_cvec_f64* z, size_t nz,
    const double* trace_y, const double* trace_x, double estimate_x, double estimate_y,
    datamunge_text name_x, datamunge_text name_y) {
  const datamunge_plot_RGB colors[] = {kBlue, {124, 58, 237, 1}, kRed, kGrey};
  for (size_t j = 0; j < 3; ++j)
    DATAMUNGE_TRY(datamunge_plot_contour(p, grid_x, nx, grid_y, ny, z, nz, (double)(j + 1), colors[j], 1.8));
  DATAMUNGE_TRY(datamunge_plot_line(p, grid_x, nx, trace_y, nx, kEmpty, kGrey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_line(p, trace_x, ny, grid_y, ny, kEmpty, kGrey, 1.2));
  DATAMUNGE_TRY(datamunge_plot_points(p, &estimate_x, 1, &estimate_y, 1, kEmpty, kInk, 6));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, grid_x[0], grid_x[nx - 1]));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, grid_y[0], grid_y[ny - 1]));
  const datamunge_text labels[] = {datamunge_text_of("|τ| = 1"), datamunge_text_of("|τ| = 2"),
      datamunge_text_of("|τ| = 3"), datamunge_text_of("profile traces")};
  DATAMUNGE_TRY(datamunge_plot_legend(p, labels, 4, colors, 4));
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, name_x);
  datamunge_text_append(&title, datamunge_text_of(" and "));
  datamunge_text_append(&title, name_y);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, name_x));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, name_y);
}

/** @brief Selects the supplied factor labels or the usual letters for a two-level design. */
static datamunge_status factorial_panel_names(datamunge_cmat_f64 runs, size_t ny, const datamunge_text* names,
    size_t count, datamunge_text* labels, char* letters) {
  if (!runs.cols || runs.cols > 20 || runs.rows != ny || (count == runs.cols && !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_factorial: one name and response per run column/row");
  for (size_t j = 0; j < runs.cols; ++j) {
    letters[j] = (char)('A' + j);
    labels[j] = count == runs.cols ? names[j] : datamunge_text_n(letters + j, 1);
  }
  return DATAMUNGE_OK;
}

/** @brief Averages the observations at one level, optionally conditioning on a second factor. */
static double factorial_level_mean(datamunge_cmat_f64 runs, const double* y, size_t column, double level,
    size_t other, double other_level) {
  double total = 0;
  size_t n = 0;
  for (size_t i = 0; i < runs.rows; ++i)
    if (datamunge_cmat_f64_get(runs, i, column) == level &&
        (other == SIZE_MAX || datamunge_cmat_f64_get(runs, i, other) == other_level)) {
      total += y[i];
      ++n;
    }
  return n ? total / (double)n : fabs(NAN);
}

/** @brief Draws the two level means as a line with endpoint markers. */
static datamunge_status factorial_segment(datamunge_plot_PlotBuilder* p, const double* x, const double* y,
    datamunge_plot_RGB color) {
  DATAMUNGE_TRY(datamunge_plot_line(p, x, 2, y, 2, kEmpty, color, 2.5));
  return datamunge_plot_points(p, x, 2, y, 2, kEmpty, color, 6);
}

datamunge_status datamunge_stats_plot_factorial_main(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 runs,
    const double* y, size_t ny, const datamunge_text* names, size_t n_names) {
  char letters[20];
  datamunge_text labels[20];
  double ticks[20];
  DATAMUNGE_TRY(factorial_panel_names(runs, ny, names, n_names, labels, letters));
  for (size_t j = 0; j < runs.cols; ++j) {
    const double x0 = 3.0 * (double)j;
    const double x[] = {x0, x0 + 1};
    const double v[] = {factorial_level_mean(runs, y, j, -1, SIZE_MAX, 0),
        factorial_level_mean(runs, y, j, 1, SIZE_MAX, 0)};
    DATAMUNGE_TRY(factorial_segment(p, x, v, kBlue));
    ticks[j] = x0 + 0.5;
  }
  DATAMUNGE_TRY(datamunge_plot_abline(p, datamunge_stats_detail_finite_mean(y, ny), 0, kGrey, 1));
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, ticks, runs.cols, labels, runs.cols));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.6, 3.0 * (double)runs.cols - 1.4));
  return set_texts(p, "Main effects", "each segment runs from the low to the high level", "Factor", "Mean response");
}

/** @brief Tests a stored effect's label against an ordered pair of named factors. */
static int pair_label(const char* label, datamunge_text a, datamunge_text b, int single) {
  const size_t n = strlen(label), separator = single ? 0 : 1;
  if (a.size > n || separator > n - a.size || b.size != n - a.size - separator) return 0;
  return (!a.size || memcmp(a.data, label, a.size) == 0) && (single || label[a.size] == ':') &&
      (!b.size || memcmp(b.data, label + a.size + separator, b.size) == 0);
}

/** @brief Finds the greatest absolute named two-factor effect, retaining the first tie. */
static void largest_pair(const datamunge_stats_FactorialEffects* e, const datamunge_text* labels,
    size_t count, size_t* a, size_t* b) {
  int single = 1;
  for (size_t j = 0; j < count; ++j) single &= labels[j].size == 1;
  double best = -1;
  *a = 0;
  *b = 1;
  for (size_t i = 0; i < e->count; ++i)
    for (size_t j = 0; j < count; ++j)
      for (size_t k = j + 1; k < count; ++k) {
        const double absolute = fabs(e->effects[i]);
        if (absolute > best && pair_label(e->labels[i], labels[j], labels[k], single)) {
          best = absolute;
          *a = j;
          *b = k;
        }
      }
}

/** @brief Describes the two lines by the low and high levels of the second factor. */
static datamunge_status factorial_legend(datamunge_plot_PlotBuilder* p, datamunge_text name) {
  datamunge_text_buffer text[2] = {{0}, {0}};
  datamunge_text names[2];
  const datamunge_plot_RGB colors[] = {kBlue, kRed};
  for (size_t j = 0; j < 2; ++j) {
    datamunge_text_append(&text[j], name);
    datamunge_text_append(&text[j], datamunge_text_of(j ? " +" : " −"));
    names[j] = datamunge_text_n(text[j].data, text[j].size);
  }
  const datamunge_status status = text[0].failed || text[1].failed ? no_memory() :
      datamunge_plot_legend(p, names, 2, colors, 2);
  datamunge_text_buffer_free(&text[0]);
  datamunge_text_buffer_free(&text[1]);
  return status;
}

datamunge_status datamunge_stats_plot_factorial_interaction(datamunge_plot_PlotBuilder* p,
    datamunge_cmat_f64 runs, const double* y, size_t ny, const datamunge_text* names, size_t n_names,
    const datamunge_stats_FactorialEffects* e) {
  char letters[20];
  datamunge_text labels[20];
  DATAMUNGE_TRY(factorial_panel_names(runs, ny, names, n_names, labels, letters));
  if (runs.cols < 2) return set_str(p, DATAMUNGE_PLOT_TITLE, "Interaction (needs two factors)");
  size_t a, b;
  largest_pair(e, labels, runs.cols, &a, &b);
  const double x[] = {-1, 1};
  const datamunge_text ticks[] = {datamunge_text_of("−"), datamunge_text_of("+")};
  for (int level = -1; level <= 1; level += 2) {
    const double v[] = {factorial_level_mean(runs, y, a, -1, b, (double)level),
        factorial_level_mean(runs, y, a, 1, b, (double)level)};
    DATAMUNGE_TRY(factorial_segment(p, x, v, level < 0 ? kBlue : kRed));
  }
  DATAMUNGE_TRY(factorial_legend(p, labels[b]));
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, x, 2, ticks, 2));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -1.4, 1.4));
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of("Interaction "));
  datamunge_text_append(&title, labels[a]);
  datamunge_text_append(&title, datamunge_text_of(" × "));
  datamunge_text_append(&title, labels[b]);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, labels[a]));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, "Mean response");
}

/** @brief Returns the ascending absolute-effect order, using Yates order for ties. */
static size_t* factorial_order(const datamunge_stats_FactorialEffects* e) {
  size_t* order = alloc_array(e->count, 2 * sizeof(*order));
  if (!order) return NULL;
  for (size_t i = 0; i < e->count; ++i) order[i] = i;
  sort_by_abs(order, order + e->count, e->count, e->effects, 0);
  return order;
}

datamunge_status datamunge_stats_plot_factorial_half_normal(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_FactorialEffects* e) {
  const size_t n = e->count;
  size_t* order = factorial_order(e);
  double* q = alloc_array(n, 2 * sizeof(*q));
  datamunge_status st = DATAMUNGE_OK;
  if (!order || !q) {
    st = no_memory();
    goto done;
  }
  double* a = q + n;
  for (size_t i = 0; i < n; ++i) {
    TRY_GOTO(datamunge_random_normal_quantile(0.5 + 0.5 * ((double)i + 0.5) / (double)n, 0, 1, &q[i]));
    a[i] = fabs(e->effects[order[i]]);
  }
  TRY_GOTO(datamunge_plot_points(p, q, n, a, n, kEmpty, kBlue, 5));
  const double offset = datamunge_stats_detail_label_offset(q, n);
  for (size_t i = 0; i < n; ++i)
    if (a[i] > e->margin)
      TRY_GOTO(datamunge_plot_text(p, q[i] + offset, a[i], datamunge_text_of(e->labels[order[i]]), kInk, 11, 0.5));
  if (e->pse > 0) TRY_GOTO(datamunge_plot_abline(p, 0, e->pse, kGrey, 1.0));
  st = set_texts(p, "Half-normal plot of effects", "grey line: slope = Lenth PSE", "Half-normal quantile", "|effect|");
done:
  datamunge_free(q);
  datamunge_free(order);
  return st;
}

datamunge_status datamunge_stats_plot_factorial_pareto(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_FactorialEffects* e) {
  const size_t n = e->count;
  size_t* order = factorial_order(e);
  double* values = alloc_array(n, sizeof(*values));
  datamunge_text* labels = alloc_array(n, sizeof(*labels));
  datamunge_plot_RGB* colors = alloc_array(n, sizeof(*colors));
  datamunge_status st = DATAMUNGE_OK;
  if (!order || !values || !labels || !colors) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t j = order[i];
    values[i] = fabs(e->effects[j]);
    labels[i] = datamunge_text_of(e->labels[j]);
    colors[i] = e->effects[j] >= 0 ? kBlue : kRed;
  }
  TRY_GOTO(datamunge_stats_detail_hbars(p, values, n, colors, n));
  TRY_GOTO(datamunge_stats_detail_label_rows(p, labels, n));
  TRY_GOTO(datamunge_plot_abline_v(p, e->margin, kInk, 1.2));
  TRY_GOTO(datamunge_plot_abline_v(p, e->simultaneous_margin, kGrey, 1.2));

  char me[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], sme[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(e->margin, 3, me, sizeof(me));
  datamunge_plot_format_value(e->simultaneous_margin, 3, sme, sizeof(sme));
  datamunge_text_buffer subtitle = {0};
  datamunge_text_appendf(&subtitle, "ME %s (black), SME %s (grey); blue positive, red negative", me, sme);
  TRY_GOTO(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &subtitle));
  st = set_texts(p, "Pareto chart of effects", NULL, "|effect|", "");
done:
  datamunge_free(colors);
  datamunge_free(labels);
  datamunge_free(values);
  datamunge_free(order);
  return st;
}

/** @brief Overlays the experimental runs on the selected pair of axes. */
static datamunge_status plot_runs(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 runs,
    size_t a, size_t b, int outlined) {
  if (!runs.rows) return DATAMUNGE_OK;
  double* x = alloc_array(runs.rows, 2 * sizeof(*x));
  if (!x) return no_memory();
  double* y = x + runs.rows;
  for (size_t i = 0; i < runs.rows; ++i) {
    x[i] = datamunge_cmat_f64_get(runs, i, a);
    y[i] = datamunge_cmat_f64_get(runs, i, b);
  }
  datamunge_status st = DATAMUNGE_OK;
  if (outlined)
    TRY_GOTO(datamunge_plot_points(plot, x, runs.rows, y, runs.rows, kEmpty, (datamunge_plot_RGB){255, 255, 255, 1}, 7));
  st = datamunge_plot_points(plot, x, runs.rows, y, runs.rows, kEmpty, kInk, outlined ? 4 : 5);
done:
  datamunge_free(x);
  return st;
}

/** @brief Draws one square grid with a filled contour scale and a labeled color bar. */
static datamunge_status draw_contour_grid(datamunge_plot_PlotBuilder* plot, const double* grid,
    size_t n, const double* values, datamunge_text label, int fixed_levels, double low, double high) {
  datamunge_cvec_f64* rows = alloc_array(n, sizeof(*rows));
  if (!rows) return no_memory();
  square_views(values, n, rows);
  datamunge_plot_FilledContourOptions options = datamunge_plot_FilledContourOptions_default();
  options.color_bar = true;
  options.color_bar_label = label;
  double* ticks = NULL;
  double* levels = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (fixed_levels) {
    size_t count = 0;
    TRY_GOTO(datamunge_plot_pretty_ticks(low, high, 12, &ticks, &count));
    if (count > SIZE_MAX - 2) {
      st = no_memory();
      goto done;
    }
    levels = alloc_array(count + 2, sizeof(*levels));
    if (!levels) {
      st = no_memory();
      goto done;
    }
    size_t m = 0;
    if (!count || ticks[0] > low) levels[m++] = low;
    if (count) memcpy(levels + m, ticks, count * sizeof(*levels));
    m += count;
    if (levels[m - 1] < high) levels[m++] = high;
    options.levels = levels;
    options.n_levels = m;
  }
  st = datamunge_plot_add_filled_contours(plot, grid, n, grid, n, rows, n, &options);
done:
  datamunge_free(levels);
  datamunge_free(ticks);
  datamunge_free(rows);
  return st;
}

/** @brief Marches along the gradient from the center of the displayed response surface. */
static datamunge_status ascent_path(datamunge_plot_PlotBuilder* plot, const datamunge_stats_SurfaceView* s,
    size_t a, size_t b, double radius, double* point) {
  enum { steps = 4000 };
  double* x = alloc_array(steps + 1, 2 * sizeof(*x));
  if (!x) return no_memory();
  double* y = x + steps + 1;
  memset(point, 0, s->k * sizeof(*point));
  x[0] = y[0] = 0;
  size_t count = 1;
  for (int i = 0; i < steps; ++i) {
    double ga = s->linear[a], gb = s->linear[b];
    for (size_t j = 0; j < s->k; ++j) {
      ga += 2 * datamunge_cmat_f64_get(s->quadratic, a, j) * point[j];
      gb += 2 * datamunge_cmat_f64_get(s->quadratic, b, j) * point[j];
    }
    const double norm = hypot(ga, gb);
    if (norm < 1e-6) break;
    point[a] += 0.005 * radius * ga / norm;
    point[b] += 0.005 * radius * gb / norm;
    if (fabs(point[a]) > radius || fabs(point[b]) > radius) break;
    x[count] = point[a];
    y[count++] = point[b];
  }
  const datamunge_status status = datamunge_plot_line(plot, x, count, y, count, kEmpty,
      (datamunge_plot_RGB){255, 255, 255, 1}, 2.5);
  datamunge_free(x);
  return status;
}

/** @brief Sets the surface labels and describes the stationary point. */
static datamunge_status surface_labels(datamunge_plot_PlotBuilder* p, const datamunge_stats_SurfaceView* s,
    size_t a, size_t b, const datamunge_text* names, size_t count) {
  static const char* const kinds[] = {"maximum", "minimum", "saddle point", "ridge"};
  char fmt[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_text_buffer subtitle = {0};
  datamunge_text_appendf(&subtitle, "stationary %s at (", kinds[s->kind % 4]);
  for (size_t i = 0; i < s->n_stationary; ++i) {
    datamunge_plot_format_value(s->stationary_point[i], 2, fmt, sizeof(fmt));
    datamunge_text_appendf(&subtitle, "%s%s", i ? ", " : "", fmt);
  }
  datamunge_plot_format_value(s->stationary_response, 4, fmt, sizeof(fmt));
  datamunge_text_appendf(&subtitle, "), predicted %s", fmt);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, &subtitle));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_TITLE, "Fitted response surface"));
  const size_t axis[] = {a, b};
  const datamunge_plot_TextField fields[] = {DATAMUNGE_PLOT_X_LABEL, DATAMUNGE_PLOT_Y_LABEL};
  for (size_t i = 0; i < 2; ++i) {
    if (axis[i] < count) DATAMUNGE_TRY(datamunge_plot_set_text(p, fields[i], names[axis[i]]));
    else {
      char name[32];
      datamunge_text_snprintf(name, sizeof(name), "x%zu", axis[i] + 1);
      DATAMUNGE_TRY(set_str(p, fields[i], name));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_response_surface(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_SurfaceView* s, datamunge_cmat_f64 runs, size_t a, size_t b,
    double radius, const datamunge_text* names, size_t n_names) {
  if (!s || a >= s->k || b >= s->k || a == b)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_response_surface: factor index out of range");
  enum { n = 61 };
  double grid[n];
  double* values = alloc_array(n * n, sizeof(*values));
  double* point = datamunge_calloc(s->k, sizeof(*point));
  datamunge_status st = DATAMUNGE_OK;
  if (!values || !point) {
    st = no_memory();
    goto done;
  }
  datamunge_stats_detail_linspace(-radius, radius, n, grid);
  double low = INFINITY, high = -INFINITY;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      point[a] = grid[i];
      point[b] = grid[j];
      double v;
      TRY_GOTO(datamunge_stats_predict_quadratic_surface(s->intercept, s->linear, s->k,
          s->quadratic, point, s->k, &v));
      values[i * n + j] = v;
      if (v < low) low = v;
      if (v > high) high = v;
    }
  TRY_GOTO(draw_contour_grid(p, grid, n, values, datamunge_text_of("fitted"), 1, low, high));
  if (runs.cols == s->k) TRY_GOTO(plot_runs(p, runs, a, b, 0));
  TRY_GOTO(ascent_path(p, s, a, b, radius, point));
  if (s->n_stationary == s->k) {
    const double x = s->stationary_point[a], y = s->stationary_point[b];
    if (fabs(x) <= radius && fabs(y) <= radius)
      TRY_GOTO(datamunge_plot_points(p, &x, 1, &y, 1, kEmpty, kRed, 8));
  }
  st = surface_labels(p, s, a, b, names, n_names);
done:
  datamunge_free(point);
  datamunge_free(values);
  return st;
}

/** @brief Checks the named designs have a common nonempty factor space. */
static datamunge_status check_named_designs(const datamunge_stats_NamedDesignView* designs, size_t n) {
  if (!n || !designs) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_design_variance: no designs");
  const size_t k = designs[0].runs.cols;
  for (size_t i = 1; i < n; ++i)
    if (designs[i].runs.cols != k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_design_variance: factor counts differ");
  if (!k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_design_variance: need at least one factor");
  return DATAMUNGE_OK;
}

/** @brief Draws the first design's variance surface or single-factor curve. */
static datamunge_status variance_slice(datamunge_plot_PlotBuilder* plot, const DesignInformation* info,
    datamunge_cmat_f64 runs, double radius) {
  enum { surface_n = 41, curve_n = 101 };
  const int surface = info->k >= 2;
  const size_t count = surface ? surface_n : curve_n;
  double grid[curve_n];
  double* values = alloc_array(surface ? count * count : count, sizeof(*values));
  double* point = datamunge_calloc(info->k, sizeof(*point));
  datamunge_status st = DATAMUNGE_OK;
  if (!values || !point) {
    st = no_memory();
    goto done;
  }
  datamunge_stats_detail_linspace(-radius, radius, count, grid);
  for (size_t i = 0; i < count; ++i) {
    point[0] = grid[i];
    if (surface)
      for (size_t j = 0; j < count; ++j) {
        point[1] = grid[j];
        values[i * count + j] = variance_at(info, point);
      }
    else values[i] = variance_at(info, point);
  }
  if (surface) {
    TRY_GOTO(draw_contour_grid(plot, grid, count, values, datamunge_text_of("SPV"), 0, 0, 0));
    st = plot_runs(plot, runs, 0, 1, 1);
  } else st = datamunge_plot_line(plot, grid, count, values, count, kEmpty, kBlue, 2.5);
done:
  datamunge_free(point);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_stats_plot_design_variance_surface(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_NamedDesignView* designs, size_t n, datamunge_stats_DesignModel model, double radius) {
  DATAMUNGE_TRY(check_named_designs(designs, n));
  DesignInformation info = {0};
  datamunge_status st = prepare_information(designs[0].runs, model, &info);
  if (st == DATAMUNGE_OK) st = variance_slice(p, &info, designs[0].runs, radius);
  clear_information(&info);
  DATAMUNGE_TRY(st);

  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of("Scaled prediction variance: "));
  datamunge_text_append(&title, designs[0].name);
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_TITLE, &title));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, "x1"));
  return set_str(p, DATAMUNGE_PLOT_Y_LABEL, designs[0].runs.cols > 1 ? "x2" : "SPV");
}

/** @brief Radical-inverse coordinate of an index in the specified base. */
static double radical_inverse(size_t index, size_t base) {
  double fraction = 1, value = 0;
  while (index) {
    fraction /= (double)base;
    value += fraction * (double)(index % base);
    index /= base;
  }
  return value;
}

/** @brief Evaluates a design on a Halton sample and orders its prediction variances. */
static datamunge_status fds_values(datamunge_cmat_f64 runs, datamunge_stats_DesignModel model, double radius,
    double* point, double* values, double* scratch, size_t n) {
  static const size_t primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71};
  DesignInformation info = {0};
  const datamunge_status status = prepare_information(runs, model, &info);
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < info.k; ++j)
        point[j] = radius * (2 * radical_inverse(i + 1, primes[j % (sizeof(primes) / sizeof(primes[0]))]) - 1);
      values[i] = variance_at(&info, point);
    }
    sort_values(values, scratch, n);
  }
  clear_information(&info);
  return status;
}

datamunge_status datamunge_stats_plot_fraction_design_space(datamunge_plot_PlotBuilder* p,
    const datamunge_stats_NamedDesignView* designs, size_t n, datamunge_stats_DesignModel model, double radius) {
  DATAMUNGE_TRY(check_named_designs(designs, n));
  enum { samples = 2000 };
  double* fraction = alloc_array(samples, 3 * sizeof(*fraction));
  double* point = alloc_array(designs[0].runs.cols, sizeof(*point));
  datamunge_text_buffer* text = datamunge_calloc(n, sizeof(*text));
  datamunge_text* labels = alloc_array(n, sizeof(*labels));
  datamunge_plot_RGB* colors = alloc_array(n, sizeof(*colors));
  datamunge_status st = DATAMUNGE_OK;
  if (!fraction || !point || !text || !labels || !colors) {
    st = no_memory();
    goto done;
  }
  double* values = fraction + samples;
  for (size_t i = 0; i < samples; ++i) fraction[i] = ((double)i + 0.5) / (double)samples;
  for (size_t i = 0; i < n; ++i) {
    TRY_GOTO(fds_values(designs[i].runs, model, radius, point, values, values + samples, samples));
    colors[i] = datamunge_plot_class_color(i);
    TRY_GOTO(datamunge_plot_line(p, fraction, samples, values, samples, kEmpty, colors[i], 2.5));
    datamunge_text_append(&text[i], designs[i].name);
    datamunge_text_appendf(&text[i], " (N = %zu)", designs[i].runs.rows);
    if (text[i].failed) {
      st = no_memory();
      goto done;
    }
    labels[i] = datamunge_text_n(text[i].data, text[i].size);
  }
  TRY_GOTO(datamunge_plot_legend(p, labels, n, colors, n));
  st = set_texts(p, "Fraction of design space", NULL, "Fraction of region", "Scaled prediction variance");
done:
  if (text)
    for (size_t i = 0; i < n; ++i) datamunge_text_buffer_free(&text[i]);
  datamunge_free(colors);
  datamunge_free(labels);
  datamunge_free(text);
  datamunge_free(point);
  datamunge_free(fraction);
  return st;
}

void datamunge_stats_ReferenceGrid_clear(datamunge_stats_ReferenceGrid* grid) {
  if (!grid) return;
  datamunge_free(grid->cells);
  datamunge_free(grid->settings);
  *grid = (datamunge_stats_ReferenceGrid){0};
}

/** @brief Computes the size of one Cartesian product and validates its fixed settings. */
static datamunge_status reference_rows(const datamunge_stats_ReferenceColumn* columns, size_t count,
    const datamunge_stats_ReferenceCell* cells, size_t* out) {
  size_t rows = 1;
  for (size_t j = 0; j < count; ++j) {
    if (cells[j].kind == DATAMUNGE_STATS_REFERENCE_DEFAULT && columns[j].categorical) {
      const size_t levels = columns[j].level_count;
      if (levels && !columns[j].levels)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_grid: missing factor levels");
      if (levels && rows > SIZE_MAX / levels) return no_memory();
      rows *= levels;
    } else if ((unsigned)cells[j].kind > DATAMUNGE_STATS_REFERENCE_LABEL) {
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_grid: unknown cell kind");
    }
  }
  *out = rows;
  return DATAMUNGE_OK;
}

/** @brief Writes one expanded row, selecting from the last factor to the first. */
static void reference_row(const datamunge_stats_ReferenceColumn* columns, size_t count,
    const datamunge_stats_ReferenceCell* setting, size_t index, datamunge_stats_ReferenceCell* out) {
  for (size_t j = count; j-- > 0;) {
    if (setting[j].kind != DATAMUNGE_STATS_REFERENCE_DEFAULT) {
      out[j] = setting[j];
    } else if (columns[j].categorical) {
      const size_t k = columns[j].level_count;
      out[j] = (datamunge_stats_ReferenceCell){.kind = DATAMUNGE_STATS_REFERENCE_LABEL, .label = columns[j].levels[index % k]};
      index /= k;
    } else {
      out[j] = (datamunge_stats_ReferenceCell){.kind = DATAMUNGE_STATS_REFERENCE_NUMBER, .number = columns[j].mean};
    }
  }
}

datamunge_status datamunge_stats_reference_grid(const datamunge_stats_ReferenceColumn* columns,
    size_t column_count, const datamunge_stats_ReferenceCell* settings, size_t setting_count,
    datamunge_stats_ReferenceGrid* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_grid: missing output");
  *out = (datamunge_stats_ReferenceGrid){0};
  if (column_count && (!columns || (setting_count && !settings)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_grid: missing predictors or settings");
  if (column_count && setting_count > SIZE_MAX / column_count) return no_memory();
  size_t* sizes = alloc_array(setting_count, sizeof(*sizes));
  if (!sizes) return no_memory();
  datamunge_stats_ReferenceGrid grid = {0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < setting_count; ++i) {
    TRY_GOTO(reference_rows(columns, column_count, column_count ? settings + i * column_count : NULL, &sizes[i]));
    if (sizes[i] > SIZE_MAX - grid.rows) {
      st = no_memory();
      goto done;
    }
    grid.rows += sizes[i];
  }
  if (column_count && grid.rows > SIZE_MAX / column_count) {
    st = no_memory();
    goto done;
  }
  grid.cells = alloc_array(grid.rows * column_count, sizeof(*grid.cells));
  grid.settings = alloc_array(grid.rows, sizeof(*grid.settings));
  if (!grid.cells || !grid.settings) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0, row = 0; i < setting_count; ++i)
    for (size_t j = 0; j < sizes[i]; ++j, ++row) {
      grid.settings[row] = i;
      if (column_count) reference_row(columns, column_count, settings + i * column_count, j, grid.cells + row * column_count);
    }
  *out = grid;
  grid = (datamunge_stats_ReferenceGrid){0};
done:
  datamunge_stats_ReferenceGrid_clear(&grid);
  datamunge_free(sizes);
  return st;
}
