/** @file ica.c
 *  @brief Population-whitened deflationary FastICA, inspectable updates and benchmark matching
 *         behind datamunge/stats/ica.h. */
#include <datamunge/algorithms/hungarian.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/ica.h>
#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "ICA: out of memory"); }

/** @brief Converts extended arithmetic to a representable finite double. */
static datamunge_status finite_ica(long double x, double* out) {
  const double y = (double)x;
  if (out) *out = y;
  if (!isfinite(y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA: nonfinite/unrepresentable arithmetic or retained value");
  return DATAMUNGE_OK;
}

/** @brief Sets @p st from @p expr and jumps to `done` on failure. */
#define CK(expr)                               \
  do {                                         \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

/** @brief Entry (i, j) of a read-only view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief Verifies every entry of @p m is finite. */
static datamunge_status check_matrix(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j) DATAMUNGE_TRY(finite_ica(at(m, i, j), NULL));
  return DATAMUNGE_OK;
}

/** @brief Contrast family. */
typedef enum Contrast { LOGCOSH, EXPONENTIAL, CUBE } Contrast;

/** @brief Resolves a contrast name. */
static datamunge_status choose_contrast(datamunge_text name, Contrast* out) {
  if (name.size == 7 && memcmp(name.data, "logcosh", 7) == 0)
    *out = LOGCOSH;
  else if (name.size == 3 && memcmp(name.data, "exp", 3) == 0)
    *out = EXPONENTIAL;
  else if (name.size == 4 && memcmp(name.data, "cube", 4) == 0)
    *out = CUBE;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA: contrast must be logcosh, exp or cube");
  return DATAMUNGE_OK;
}

/** @brief g and g' of the contrast at @p u. */
static datamunge_status contrast_value(Contrast c, double u, double* g, double* gp) {
  if (c == LOGCOSH) {
    const double t = tanh(u);
    *g = t;
    *gp = 1 - t * t;
  } else if (c == EXPONENTIAL) {
    if (fabs(u) > 40) {
      *g = *gp = 0;
    } else {
      const double v = u * u, e = exp(-.5 * v);
      *g = u * e;
      *gp = (1 - v) * e;
    }
  } else {
    DATAMUNGE_TRY(finite_ica((long double)u * u * u, g));
    DATAMUNGE_TRY(finite_ica(3.L * u * u, gp));
  }
  return DATAMUNGE_OK;
}

/** @brief Extended dot product of two k-vectors. */
static datamunge_status dot_ica(const double* a, const double* b, size_t k, double* out) {
  long double s = 0;
  for (size_t j = 0; j < k; ++j) s += (long double)a[j] * b[j];
  return finite_ica(s, out);
}

/** @brief Projects @p w twice off the r orthonormal rows of @p previous (r x k). */
static datamunge_status deflate(double* w, size_t k, const double* previous, size_t r) {
  for (int pass = 0; pass < 2; ++pass)
    for (size_t o = 0; o < r; ++o) {
      const double* old = previous + o * k;
      double dot;
      DATAMUNGE_TRY(dot_ica(w, old, k, &dot));
      for (size_t j = 0; j < k; ++j) DATAMUNGE_TRY(finite_ica((long double)w[j] - (long double)dot * old[j], &w[j]));
    }
  return DATAMUNGE_OK;
}

/** @brief Deflates and normalizes @p w; @p norm receives its norm before normalization. */
static datamunge_status project_normalize(double* w, size_t k, const double* previous, size_t r, double* norm) {
  DATAMUNGE_TRY(deflate(w, k, previous, r));
  double h = 0;
  for (size_t j = 0; j < k; ++j) h = hypot(h, w[j]);
  DATAMUNGE_TRY(finite_ica(h, &h));
  if (h == 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ICA: zero/degenerate deflated direction");
  for (size_t j = 0; j < k; ++j) w[j] /= h;
  if (norm) *norm = h;
  return DATAMUNGE_OK;
}

/** @brief One validated population fixed-point update of @p w (k-vector) on @p z (n x k). */
static datamunge_status step_ica(datamunge_cmat_f64 z, const double* w, Contrast contrast, const double* previous,
                                 size_t r, long double* mean, double* raw, double* direction, double* update_norm,
                                 double* alignment) {
  const size_t n = z.rows, k = z.cols;
  for (size_t j = 0; j < k; ++j) mean[j] = 0;
  long double gp = 0;
  for (size_t i = 0; i < n; ++i) {
    long double projection = 0;
    for (size_t j = 0; j < k; ++j) projection += (long double)at(z, i, j) * w[j];
    double u, g, d;
    DATAMUNGE_TRY(finite_ica(projection, &u));
    DATAMUNGE_TRY(contrast_value(contrast, u, &g, &d));
    gp += d;
    for (size_t j = 0; j < k; ++j) mean[j] += (long double)at(z, i, j) * g;
  }
  for (size_t j = 0; j < k; ++j) DATAMUNGE_TRY(finite_ica((mean[j] - gp * w[j]) / n, &raw[j]));
  DATAMUNGE_TRY(deflate(raw, k, previous, r));
  memcpy(direction, raw, k * sizeof *raw);
  DATAMUNGE_TRY(project_normalize(direction, k, NULL, 0, update_norm));
  double dot;
  DATAMUNGE_TRY(dot_ica(direction, w, k, &dot));
  const double e = 1 - fabs(dot);
  *alignment = 0. < e ? e : 0.;
  return DATAMUNGE_OK;
}

/** @brief Maximum absolute entry of X^T X / n - I. */
static datamunge_status covariance_error(datamunge_cmat_f64 x, double* out) {
  double error = 0;
  for (size_t a = 0; a < x.cols; ++a)
    for (size_t b = 0; b < x.cols; ++b) {
      long double s = 0;
      for (size_t i = 0; i < x.rows; ++i) s += (long double)at(x, i, a) * at(x, i, b);
      double v;
      DATAMUNGE_TRY(finite_ica(s / x.rows, &v));
      const double d = fabs(v - (a == b ? 1. : 0.));
      error = error < d ? d : error;
    }
  *out = error;
  return DATAMUNGE_OK;
}

/** @brief Read-only view of a row-major rows x cols array. */
static datamunge_cmat_f64 cm(const double* data, size_t rows, size_t cols) {
  return datamunge_cmat_f64_of(data, rows, cols);
}

void datamunge_stats_ICAResult_free(datamunge_stats_ICAResult* r) {
  if (!r) return;
  void* arrays[] = {r->kept_rows,        r->mean,              r->centered,           r->eigenvalues,
                    r->whitening,        r->whitened,          r->initial,            r->rotation,
                    r->sources,          r->unmixing,          r->mixing,             r->kurtosis,
                    r->iterations,       r->alignment_errors,  r->component_converged, r->history_component,
                    r->history_iteration, r->history_alignment, r->history_update_norm, r->history_directions};
  for (size_t i = 0; i < sizeof arrays / sizeof *arrays; ++i) datamunge_free(arrays[i]);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_ica_check(size_t features, const datamunge_stats_ICAOptions* o) {
  if (features == 0 || o->n_components == 0 || o->max_iter == 0 || !isfinite(o->tol) || o->tol <= 0 || o->tol >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ICA: require features, positive components/iterations and finite tol in (0,1)");
  Contrast c;
  return choose_contrast(o->contrast, &c);
}

/** @brief Grows the history arrays of @p r to hold at least @p need updates. */
static datamunge_status grow_history(datamunge_stats_ICAResult* r, size_t* cap, size_t need, size_t k) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 64;
  if (next < need) next = need;
  size_t* hc = datamunge_realloc(r->history_component, next * sizeof *hc);
  if (hc) r->history_component = hc;
  size_t* hi = datamunge_realloc(r->history_iteration, next * sizeof *hi);
  if (hi) r->history_iteration = hi;
  double* he = datamunge_realloc(r->history_alignment, next * sizeof *he);
  if (he) r->history_alignment = he;
  double* hn = datamunge_realloc(r->history_update_norm, next * sizeof *hn);
  if (hn) r->history_update_norm = hn;
  double* hw = next > SIZE_MAX / sizeof(double) / k ? NULL : datamunge_realloc(r->history_directions, next * k * sizeof *hw);
  if (hw) r->history_directions = hw;
  if (!hc || !hi || !he || !hn || !hw) return no_memory();
  *cap = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ica_fit(const double* const* values, const uint8_t* const* valid, size_t p,
                                         size_t nrows, const datamunge_stats_ICAOptions* o,
                                         datamunge_stats_ICAResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_ica_check(p, o));
  Contrast contrast = LOGCOSH;
  DATAMUNGE_TRY(choose_contrast(o->contrast, &contrast));
  datamunge_status st = DATAMUNGE_OK;
  double *cov = NULL, *ev = NULL, *vec = NULL, *W = NULL, *w = NULL, *raw = NULL, *dir = NULL;
  long double* mean_ld = NULL;
  out->kept_rows = datamunge_alloc((nrows ? nrows : 1) * sizeof(size_t));
  if (!out->kept_rows) {
    st = no_memory();
    goto done;
  }
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int complete = 1;
    for (size_t j = 0; j < p && complete; ++j)
      if (valid && valid[j] && !valid[j][i]) complete = 0;
    if (complete) out->kept_rows[n++] = i;
  }
  const size_t k = o->n_components;
  if (n < 2 || k > p || k >= n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "ICA: need at least two complete rows and components<=min(features,rows-1)");
    goto done;
  }
  out->observations = n;
  out->features = p;
  out->n_components = k;
  const size_t* kept = out->kept_rows;
  out->mean = datamunge_alloc(p * sizeof(double));
  out->centered = datamunge_alloc(n * p * sizeof(double));
  out->eigenvalues = datamunge_alloc(p * sizeof(double));
  out->whitening = datamunge_alloc(p * k * sizeof(double));
  out->whitened = datamunge_alloc(n * k * sizeof(double));
  out->initial = datamunge_alloc(k * k * sizeof(double));
  out->rotation = datamunge_alloc(k * k * sizeof(double));
  out->sources = datamunge_alloc(n * k * sizeof(double));
  out->unmixing = datamunge_alloc(k * p * sizeof(double));
  out->mixing = datamunge_alloc(p * k * sizeof(double));
  out->kurtosis = datamunge_alloc(k * sizeof(double));
  out->iterations = datamunge_calloc(k, sizeof(size_t));
  out->alignment_errors = datamunge_calloc(k, sizeof(double));
  out->component_converged = datamunge_calloc(k, sizeof(bool));
  cov = datamunge_alloc(p * p * sizeof *cov);
  ev = datamunge_alloc(p * sizeof *ev);
  vec = datamunge_alloc(p * p * sizeof *vec);
  W = datamunge_alloc(k * k * sizeof *W);
  w = datamunge_alloc(k * sizeof *w);
  raw = datamunge_alloc(k * sizeof *raw);
  dir = datamunge_alloc(k * sizeof *dir);
  mean_ld = datamunge_alloc(k * sizeof *mean_ld);
  if (!out->mean || !out->centered || !out->eigenvalues || !out->whitening || !out->whitened || !out->initial ||
      !out->rotation || !out->sources || !out->unmixing || !out->mixing || !out->kurtosis || !out->iterations ||
      !out->alignment_errors || !out->component_converged || !cov || !ev || !vec || !W || !w || !raw || !dir || !mean_ld) {
    st = no_memory();
    goto done;
  }
  double* C = out->centered;
  for (size_t j = 0; j < p; ++j) {
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) {
      double v;
      CK(finite_ica(values[j][kept[i]], &v));
      sum += v;
    }
    CK(finite_ica(sum / n, &out->mean[j]));
    for (size_t i = 0; i < n; ++i) CK(finite_ica((long double)values[j][kept[i]] - out->mean[j], &C[i * p + j]));
  }
  double scale = 0;
  for (size_t i = 0; i < n * p; ++i) scale = scale < fabs(C[i]) ? fabs(C[i]) : scale;
  if (scale == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA: no nonconstant features");
    goto done;
  }
  for (size_t a = 0; a < p; ++a)
    for (size_t b = a; b < p; ++b) {
      long double sum = 0;
      for (size_t i = 0; i < n; ++i) sum += ((long double)C[i * p + a] / scale) * ((long double)C[i * p + b] / scale);
      CK(finite_ica(sum / n, &cov[a * p + b]));
      cov[b * p + a] = cov[a * p + b];
    }
  CK(datamunge_linalg_jacobi_eigen_f64(cm(cov, p, p), 1e-12, 100, ev, datamunge_mat_f64_of(vec, p, p)));
  const double cut = (double)(n < p ? p : n) * DBL_EPSILON * ev[0];
  if (!(ev[k - 1] > cut)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA: insufficient numerical covariance rank");
    goto done;
  }
  long double total_eigen = 0, retained_eigen = 0;
  for (size_t j = 0; j < p; ++j) {
    total_eigen += 0. < ev[j] ? ev[j] : 0.;
    if (j < k) retained_eigen += ev[j];
  }
  CK(finite_ica(retained_eigen / total_eigen, &out->retained_variance_fraction));
  for (size_t j = 0; j < p; ++j) CK(finite_ica((long double)ev[j] * scale * scale, &out->eigenvalues[j]));
  CK(finite_ica((long double)cut * scale * scale, &out->rank_threshold));
  for (size_t j = 0; j < p; ++j)
    for (size_t c = 0; c < k; ++c)
      CK(finite_ica((long double)vec[j * p + c] / ((long double)scale * sqrt(ev[c])), &out->whitening[j * k + c]));
  for (size_t i = 0; i < n; ++i)
    for (size_t c = 0; c < k; ++c) {
      long double v = 0;
      for (size_t j = 0; j < p; ++j) v += (long double)C[i * p + j] * out->whitening[j * k + c];
      CK(finite_ica(v, &out->whitened[i * k + c]));
    }
  const datamunge_cmat_f64 Z = cm(out->whitened, n, k);
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  out->converged = true;
  size_t cap = 0;
  for (size_t c = 0; c < k; ++c) {
    for (size_t j = 0; j < k; ++j) CK(datamunge_random_normal(&source, &w[j]));
    CK(project_normalize(w, k, W, c, NULL));
    memcpy(out->initial + c * k, w, k * sizeof *w);
    for (size_t it = 1; it <= o->max_iter; ++it) {
      double norm, error;
      CK(step_ica(Z, w, contrast, W, c, mean_ld, raw, dir, &norm, &error));
      memcpy(w, dir, k * sizeof *w);
      out->iterations[c] = it;
      out->alignment_errors[c] = error;
      const size_t h = out->history_count;
      CK(grow_history(out, &cap, h + 1, k));
      out->history_component[h] = c + 1;
      out->history_iteration[h] = it;
      out->history_alignment[h] = error;
      out->history_update_norm[h] = norm;
      memcpy(out->history_directions + h * k, w, k * sizeof *w);
      out->history_count = h + 1;
      if (error < o->tol) {
        out->component_converged[c] = true;
        break;
      }
    }
    out->converged = out->converged && out->component_converged[c];
    memcpy(W + c * k, w, k * sizeof *w);
  }
  double* Sr = out->sources;
  for (size_t c = 0; c < k; ++c) {
    double biggest = 0, where = 0;
    for (size_t i = 0; i < n; ++i) {
      long double value = 0;
      for (size_t j = 0; j < k; ++j) value += (long double)out->whitened[i * k + j] * W[c * k + j];
      CK(finite_ica(value, &Sr[i * k + c]));
      if (fabs(Sr[i * k + c]) > biggest) {
        biggest = fabs(Sr[i * k + c]);
        where = Sr[i * k + c];
      }
    }
    const double sign = where < 0 ? -1. : 1.;
    for (size_t j = 0; j < k; ++j) out->rotation[c * k + j] = sign * W[c * k + j];
    long double m2 = 0, m4 = 0;
    for (size_t i = 0; i < n; ++i) {
      Sr[i * k + c] *= sign;
      const long double s = Sr[i * k + c];
      m2 += s * s;
      m4 += s * s * s * s;
    }
    CK(finite_ica(m4 * n / (m2 * m2) - 3, &out->kurtosis[c]));
  }
  for (size_t c = 0; c < k; ++c)
    for (size_t j = 0; j < p; ++j) {
      long double b = 0, a = 0;
      for (size_t d = 0; d < k; ++d) {
        b += (long double)out->rotation[c * k + d] * out->whitening[j * k + d];
        a += (long double)vec[j * p + d] * scale * sqrt(ev[d]) * out->rotation[c * k + d];
      }
      CK(finite_ica(b, &out->unmixing[c * p + j]));
      CK(finite_ica(a, &out->mixing[j * k + c]));
    }
done:
  datamunge_free(cov);
  datamunge_free(ev);
  datamunge_free(vec);
  datamunge_free(W);
  datamunge_free(w);
  datamunge_free(raw);
  datamunge_free(dir);
  datamunge_free(mean_ld);
  if (st != DATAMUNGE_OK) datamunge_stats_ICAResult_free(out);
  return st;
}

datamunge_status datamunge_stats_ica_fixed_point_step(datamunge_cmat_f64 z, const double* w, size_t nw,
                                                      datamunge_text contrast_name, datamunge_cmat_f64 previous,
                                                      datamunge_stats_ICAFixedPointStep* out) {
  const size_t k = z.cols, r = previous.rows;
  if (z.rows < 2 || k == 0 || nw != k || r >= k || (r && previous.cols != k))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA step: invalid dimensions");
  DATAMUNGE_TRY(check_matrix(z));
  DATAMUNGE_TRY(check_matrix(previous));
  for (size_t j = 0; j < k; ++j) DATAMUNGE_TRY(finite_ica(w[j], NULL));
  double d;
  DATAMUNGE_TRY(dot_ica(w, w, k, &d));
  if (fabs(d - 1) > 1e-8) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA step: w must have unit norm");
  double* rows = datamunge_alloc((r ? r : 1) * k * sizeof *rows);
  long double* mean = datamunge_alloc(k * sizeof *mean);
  datamunge_status st = DATAMUNGE_OK;
  if (!rows || !mean) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < r; ++i) {
    double* row = rows + i * k;
    for (size_t j = 0; j < k; ++j) row[j] = at(previous, i, j);
    double self, along;
    CK(dot_ica(row, row, k, &self));
    if (fabs(self - 1) > 1e-8) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA step: invalid prior directions");
      goto done;
    }
    CK(dot_ica(row, w, k, &along));
    if (fabs(along) > 1e-8) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA step: invalid prior directions");
      goto done;
    }
    for (size_t o = 0; o < i; ++o) {
      CK(dot_ica(row, rows + o * k, k, &along));
      if (fabs(along) > 1e-8) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA step: prior directions not orthogonal");
        goto done;
      }
    }
  }
  Contrast contrast = LOGCOSH;
  CK(choose_contrast(contrast_name, &contrast));
  CK(step_ica(z, w, contrast, rows, r, mean, out->raw_update, out->direction, &out->update_norm,
              &out->alignment_error));
done:
  datamunge_free(rows);
  datamunge_free(mean);
  return st;
}

datamunge_status datamunge_stats_ica_transform(const double* const* values, const uint8_t* const* valid, size_t p,
                                               size_t nrows, const double* mean, datamunge_cmat_f64 unmixing,
                                               datamunge_mat_f64 out) {
  const size_t k = unmixing.rows;
  double* x = datamunge_alloc((p ? p : 1) * sizeof *x);
  if (!x) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nrows; ++i) {
    for (size_t j = 0; j < p; ++j) {
      if (valid && valid[j] && !valid[j][i]) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA::transform: null feature");
        goto done;
      }
      double v;
      CK(finite_ica(values[j][i], &v));
      CK(finite_ica((long double)v - mean[j], &x[j]));
    }
    for (size_t c = 0; c < k; ++c) {
      long double v = 0;
      for (size_t j = 0; j < p; ++j) v += (long double)x[j] * at(unmixing, c, j);
      CK(finite_ica(v, &out.data[(ptrdiff_t)i * out.row_stride + (ptrdiff_t)c * out.col_stride]));
    }
  }
done:
  datamunge_free(x);
  return st;
}

datamunge_status datamunge_stats_ica_inverse_transform(datamunge_cmat_f64 scores, const double* mean,
                                                       datamunge_cmat_f64 mixing, datamunge_mat_f64 out) {
  const size_t k = mixing.cols, p = mixing.rows;
  if (scores.cols != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA::inverse_transform: wrong component count");
  DATAMUNGE_TRY(check_matrix(scores));
  for (size_t i = 0; i < scores.rows; ++i)
    for (size_t j = 0; j < p; ++j) {
      long double v = mean[j];
      for (size_t c = 0; c < k; ++c) v += (long double)at(scores, i, c) * at(mixing, j, c);
      DATAMUNGE_TRY(finite_ica(v, &out.data[(ptrdiff_t)i * out.row_stride + (ptrdiff_t)j * out.col_stride]));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ica_source_moments(datamunge_cmat_f64 sources, double* mean, double* variance) {
  const size_t n = sources.rows;
  for (size_t c = 0; c < sources.cols; ++c) {
    long double m = 0, v = 0;
    for (size_t i = 0; i < n; ++i) {
      m += at(sources, i, c);
      v += (long double)at(sources, i, c) * at(sources, i, c);
    }
    DATAMUNGE_TRY(finite_ica(m / n, &mean[c]));
    DATAMUNGE_TRY(finite_ica(v / n, &variance[c]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ica_diagnostics(datamunge_cmat_f64 whitened, datamunge_cmat_f64 sources,
                                                 datamunge_cmat_f64 rotation, datamunge_cmat_f64 centered,
                                                 datamunge_cmat_f64 mixing, double out[4]) {
  const size_t k = rotation.rows, p = centered.cols, n = centered.rows;
  double orthogonal = 0;
  long double residual = 0;
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b) {
      long double v = 0;
      for (size_t j = 0; j < k; ++j) v += (long double)at(rotation, a, j) * at(rotation, b, j);
      double f;
      DATAMUNGE_TRY(finite_ica(v, &f));
      const double d = fabs(f - (a == b ? 1. : 0.));
      orthogonal = orthogonal < d ? d : orthogonal;
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      long double v = at(centered, i, j);
      for (size_t c = 0; c < k; ++c) v -= (long double)at(sources, i, c) * at(mixing, j, c);
      residual += v * v;
    }
  DATAMUNGE_TRY(covariance_error(whitened, &out[0]));
  DATAMUNGE_TRY(covariance_error(sources, &out[1]));
  out[2] = orthogonal;
  return finite_ica(sqrtl(residual / (n * p)), &out[3]);
}

/** @brief Raw-word callback over a xoshiro256** engine. */
static datamunge_status xoshiro_next(void* engine, uint64_t* out) {
  *out = datamunge_random_Xoshiro256StarStar_next((datamunge_random_Xoshiro256StarStar*)engine);
  return DATAMUNGE_OK;
}

/** @brief Whether @p t holds exactly the NUL-terminated @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
}

datamunge_status datamunge_stats_ica_benchmark(size_t n, uint64_t seed, datamunge_text kind, size_t* kout, double* t,
                                               double* s, double* x) {
  const int waveforms = text_is(kind, "waveforms"), gaussian = text_is(kind, "gaussian"),
            uniform = text_is(kind, "uniform"), independent = text_is(kind, "independent");
  if (n < 2 || (!independent && !gaussian && !waveforms && !uniform))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ica_benchmark: n>=2 and a known kind required");
  const size_t k = uniform ? 2 : 3;
  *kout = k;
  datamunge_random_Xoshiro256StarStar engine;
  datamunge_random_Xoshiro256StarStar_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_source(xoshiro_next, &engine);
  static const double a3[3][3] = {{.8, .3, .2}, {.4, .9, .5}, {.6, .2, .7}}, a2[2][2] = {{1, .8}, {.3, 1}};
  for (size_t i = 0; i < k * n; ++i) x[i] = 0;
  for (size_t i = 0; i < n; ++i) {
    t[i] = (double)i;
    if (waveforms) {
      s[0 * n + i] = sin(.060 * i);
      s[1 * n + i] = sin(.093 * i) >= 0 ? 1 : -1;
      s[2 * n + i] = fmod(.050 * i, 2) - 1;
    } else if (gaussian) {
      for (size_t c = 0; c < k; ++c) DATAMUNGE_TRY(datamunge_random_normal(&rng, &s[c * n + i]));
    } else if (uniform) {
      for (size_t c = 0; c < k; ++c) {
        double u;
        DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
        s[c * n + i] = sqrt(3.) * (2 * u - 1);
      }
    } else {
      double u, v, b;
      DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &u));
      u -= .5;
      const double cap = .5 - DBL_EPSILON, au = fabs(u);
      s[0 * n + i] = -copysign(1., u) * log1p(-2 * (cap < au ? cap : au)) / sqrt(2.);
      DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &v));
      s[1 * n + i] = sqrt(3.) * (2 * v - 1);
      DATAMUNGE_TRY(datamunge_random_uniform01(&rng, &b));
      s[2 * n + i] = b < .5 ? -1 : 1;
    }
    for (size_t j = 0; j < k; ++j)
      for (size_t c = 0; c < k; ++c) x[j * n + i] += (k == 2 ? a2[j][c] : a3[j][c]) * s[c * n + i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ica_source_matches(datamunge_cmat_f64 ref, datamunge_cmat_f64 rec, size_t* component,
                                                    double* correlation, double* offset, double* multiplier) {
  const size_t n = ref.rows, k = ref.cols;
  if (n < 2 || k == 0 || rec.rows != n || rec.cols != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA matching: require equal n-by-k inputs, n>=2, k>=1");
  DATAMUNGE_TRY(check_matrix(ref));
  DATAMUNGE_TRY(check_matrix(rec));
  double* buf = datamunge_alloc(k * (4 + 2 * k) * sizeof *buf);
  const double** rows = datamunge_alloc(k * sizeof *rows);
  size_t* sizes = datamunge_alloc(k * sizeof *sizes);
  datamunge_algorithms_AssignmentRun match;
  memset(&match, 0, sizeof match);
  datamunge_status st = DATAMUNGE_OK;
  if (!buf || !rows || !sizes) {
    st = no_memory();
    goto done;
  }
  double *mr = buf, *me = mr + k, *sr = me + k, *se = sr + k, *corr = se + k, *cost = corr + k * k;
  for (size_t c = 0; c < k; ++c) {
    long double r = 0, e = 0;
    for (size_t i = 0; i < n; ++i) {
      r += at(ref, i, c);
      e += at(rec, i, c);
    }
    CK(finite_ica(r / n, &mr[c]));
    CK(finite_ica(e / n, &me[c]));
    long double vr = 0, ve = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double a = (long double)at(ref, i, c) - mr[c], b = (long double)at(rec, i, c) - me[c];
      vr += a * a;
      ve += b * b;
    }
    CK(finite_ica(sqrtl(vr / n), &sr[c]));
    CK(finite_ica(sqrtl(ve / n), &se[c]));
    if (sr[c] == 0 || se[c] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICA matching: constant column");
      goto done;
    }
  }
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b) {
      long double v = 0;
      for (size_t i = 0; i < n; ++i)
        v += (((long double)at(ref, i, a) - mr[a]) / sr[a]) * (((long double)at(rec, i, b) - me[b]) / se[b]);
      double f;
      CK(finite_ica(v / n, &f));
      corr[a * k + b] = f < -1. ? -1. : 1. < f ? 1. : f;
      cost[a * k + b] = -fabs(corr[a * k + b]);
    }
  for (size_t a = 0; a < k; ++a) {
    rows[a] = cost + a * k;
    sizes[a] = k;
  }
  const datamunge_algorithms_AssignmentOptions caps = {0, 0};
  CK(datamunge_algorithms_hungarian_run(rows, sizes, k, caps, &match));
  for (size_t a = 0; a < k; ++a) {
    const size_t b = match.assignment[a];
    const double c = corr[a * k + b];
    double v;
    CK(finite_ica((c < 0 ? -1. : 1.) * sr[a] / se[b], &v));
    component[a] = b;
    correlation[a] = c;
    multiplier[a] = v;
    CK(finite_ica((long double)mr[a] - (long double)v * me[b], &offset[a]));
  }
done:
  datamunge_algorithms_AssignmentRun_free(&match);
  datamunge_free(buf);
  datamunge_free((void*)rows);
  datamunge_free(sizes);
  return st;
}

/* ------------------------------------------------------------------ plots */

/** @brief Bytewise ordering of two texts (as std::string's operator<). */
static int text_less(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  return c < 0 || (c == 0 && a.size < b.size);
}

/** @brief Whether two texts hold the same bytes. */
static int text_equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Stable merge sort of @p idx (n entries) by labels[idx]; @p tmp is n scratch. */
static void sort_by_label(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = text_less(labels[idx[b]], labels[idx[a]]) ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/** @brief Entry (i, j) of a view. */

/** @brief How embedding_plot() labels and checks a figure. */
typedef struct EmbeddingPlotStyle {
  const char* title;       /**< Plot title. */
  const char* range_error; /**< OUT_OF_RANGE message for a bad component. */
  const char* label_error; /**< INVALID_ARGUMENT message for a label count mismatch. */
  const char* axis_format; /**< Axis label format taking the 1-based component (%zu) and, when
                            *   the plot has shares, the component's percentage (%f). */
  const char* ungrouped;   /**< Label of the ungrouped layer. */
  int markers;             /**< Whether groups also get the class marker shapes. */
} EmbeddingPlotStyle;

/** @brief Scatter of columns cx, cy of @p m: one layer, or one per sorted distinct label. */
static datamunge_status embedding_plot(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 m, size_t cx, size_t cy,
                                       const datamunge_text* labels, size_t nlabels, const EmbeddingPlotStyle* style,
                                       const double* share) {
  const size_t n = m.rows;
  if (cx >= m.cols || cy >= m.cols) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s", style->range_error);
  if (labels && nlabels != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", style->label_error);
  const size_t cap = n ? n : 1;
  double* xs = datamunge_alloc(cap * sizeof *xs);
  double* ys = datamunge_alloc(cap * sizeof *ys);
  size_t* idx = datamunge_alloc(cap * sizeof *idx);
  size_t* tmp = datamunge_alloc(cap * sizeof *tmp);
  datamunge_status st = DATAMUNGE_OK;
  if (!xs || !ys || !idx || !tmp) {
    st = no_memory();
    goto done;
  }
  if (!labels) {
    for (size_t i = 0; i < n; ++i) {
      xs[i] = at(m, i, cx);
      ys[i] = at(m, i, cy);
    }
    st = datamunge_plot_points(p, xs, n, ys, n, datamunge_text_of(style->ungrouped), datamunge_plot_class_color(0), 4.0);
    if (st != DATAMUNGE_OK) goto done;
  } else {
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    sort_by_label(idx, tmp, n, labels);
    size_t g = 0;
    for (size_t s = 0; s < n; ++s) {
      if (s > 0 && text_equal(labels[idx[s]], labels[idx[s - 1]])) continue;
      const datamunge_text group = labels[idx[s]];
      size_t k = 0;
      for (size_t i = 0; i < n; ++i) {
        if (!text_equal(labels[i], group)) continue;
        xs[k] = at(m, i, cx);
        ys[k] = at(m, i, cy);
        ++k;
      }
      st = datamunge_plot_points(p, xs, k, ys, k, group, datamunge_plot_class_color(g), 4.0);
      if (st == DATAMUNGE_OK && style->markers) st = datamunge_plot_marker(p, datamunge_plot_class_marker(g));
      if (st != DATAMUNGE_OK) goto done;
      ++g;
    }
  }
  {
    char bx[64], by[64];
    datamunge_text_snprintf(bx, sizeof bx, style->axis_format, cx + 1, share ? share[cx] * 100.0 : 0.0);
    datamunge_text_snprintf(by, sizeof by, style->axis_format, cy + 1, share ? share[cy] * 100.0 : 0.0);
    st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(style->title));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(bx));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(by));
  }
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_stats_ica_plot_sources(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 sources,
                                                  size_t component_x, size_t component_y,
                                                  const datamunge_text* labels, size_t nlabels) {
  static const EmbeddingPlotStyle style = {
      "Independent Component Analysis", "ICA::plot_sources component index out of range",
      "ICA::plot_sources: group_labels must have one entry per fitted observation", "IC%zu", "observations", 0};
  if (component_x >= sources.cols || component_y >= sources.cols)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s", style.range_error);
  if (nlabels != sources.rows || (nlabels && !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", style.label_error);
  static const datamunge_text none = {NULL, 0};
  return embedding_plot(p, sources, component_x, component_y, labels ? labels : &none, nlabels, &style, NULL);
}
