/** @file simpls.c
 *  @brief SIMPLS covariance deflation and prefix validation. */
#include <datamunge/stats/simpls.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
typedef long double ld;

static const size_t MAX_LD = (size_t)PTRDIFF_MAX / sizeof(long double);

static datamunge_status check_storage(size_t rows, size_t cols) {
  if (cols && rows > MAX_LD / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SIMPLS: dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static datamunge_status output(ld value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "SIMPLS: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static int finite_mat(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

static int finite_vec(const double* v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i])) return 0;
  return 1;
}

static datamunge_status validate(datamunge_cmat_f64 x, datamunge_cmat_f64 y, const datamunge_stats_SIMPLSOptions* o) {
  if (x.rows < 2 || x.rows != y.rows || x.cols == 0 || y.cols == 0 || !finite_mat(x) || !finite_mat(y) ||
      !(o->tolerance > 0 && o->tolerance < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: incompatible data or numerical controls");
  return DATAMUNGE_OK;
}

static ld norm(const ld* v, size_t n) {
  ld s = 0.0L;
  for (size_t i = 0; i < n; ++i) s = s + v[i] * v[i];
  return sqrtl(s);
}

static datamunge_cmat_ld cview(const ld* data, size_t rows, size_t cols) { return datamunge_cmat_ld_of(data, rows, cols); }

/* Centered (and scaled) training rows: values n x p, scales p, means p. */
typedef struct {
  ld *values, *scales;
  double* means;
} Centered;

static void centered_free(Centered* c) {
  datamunge_free(c->values);
  datamunge_free(c->scales);
  datamunge_free(c->means);
  memset(c, 0, sizeof *c);
}

static datamunge_status center(datamunge_cmat_f64 data, const size_t* rows, size_t n, int standardize, Centered* c) {
  const size_t p = data.cols;
  memset(c, 0, sizeof *c);
  DATAMUNGE_TRY(check_storage(n, p));
  c->values = (ld*)datamunge_calloc(n * p != 0 ? n * p : 1, sizeof(ld));
  c->scales = (ld*)datamunge_calloc(p ? p : 1, sizeof(ld));
  c->means = (double*)datamunge_calloc(p ? p : 1, sizeof(double));
  if (!c->values || !c->scales || !c->means) {
    centered_free(c);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SIMPLS: out of memory");
  }
  ld common = 0;
  for (size_t j = 0; j < p; ++j) {
    const ld reference = (ld)AT(data, rows[0], j);
    ld offset = 0;
    for (size_t i = 0; i < n; ++i) {
      c->values[i * p + j] = AT(data, rows[i], j) - reference;
      offset += c->values[i * p + j];
    }
    offset /= n;
    const datamunge_status st = output(reference + offset, &c->means[j]);
    if (st != DATAMUNGE_OK) {
      centered_free(c);
      return st;
    }
    ld scale = 0;
    for (size_t i = 0; i < n; ++i) {
      c->values[i * p + j] -= offset;
      scale = hypotl(scale, c->values[i * p + j]);
    }
    c->scales[j] = scale;
    common = common < scale ? scale : common;
  }
  for (size_t j = 0; j < p; ++j) {
    ld divisor = standardize ? c->scales[j] / sqrtl((ld)(n - 1)) : common;
    if (divisor == 0) divisor = 1;
    c->scales[j] = divisor;
    for (size_t i = 0; i < n; ++i) c->values[i * p + j] /= divisor;
  }
  return DATAMUNGE_OK;
}

/* Projects target (size n) off the first `count` columns of basis (n x ld_cols); optionally updates weights. */
static void orthogonalize(ld* target, size_t n, const ld* basis, size_t basis_cols, size_t count, ld* weights,
                          size_t p, const ld* old_weights) {
  for (int pass = 0; pass < 2; ++pass)
    for (size_t k = 0; k < count; ++k) {
      ld overlap = 0;
      for (size_t i = 0; i < n; ++i) overlap += basis[i * basis_cols + k] * target[i];
      for (size_t i = 0; i < n; ++i) target[i] -= overlap * basis[i * basis_cols + k];
      if (weights)
        for (size_t j = 0; j < p; ++j) weights[j] -= overlap * old_weights[j * basis_cols + k];
    }
}

/* Copies the first count columns of work (rows x cols) into a new double matrix with scaling. */
static datamunge_status restore(const ld* work, size_t rows, size_t cols, size_t count, const ld* scales, int divide,
                                datamunge_mat_f64* out) {
  double* data = (double*)datamunge_calloc(rows * count != 0 ? rows * count : 1, sizeof(double));
  if (!data) return datamunge_error(DATAMUNGE_NO_MEMORY, "SIMPLS: out of memory");
  *out = datamunge_mat_f64_of(data, rows, count);
  for (size_t j = 0; j < rows; ++j) {
    const ld multiplier = !scales ? 1 : (divide ? 1 / scales[j] : scales[j]);
    for (size_t k = 0; k < count; ++k) DATAMUNGE_TRY(output(work[j * cols + k] * multiplier, &data[j * count + k]));
  }
  return DATAMUNGE_OK;
}

datamunge_stats_SIMPLSOptions datamunge_stats_SIMPLSOptions_default(void) {
  datamunge_stats_SIMPLSOptions o = {0, 0, 1e-12};
  return o;
}

void datamunge_stats_SIMPLSFit_clear(datamunge_stats_SIMPLSFit* fit) {
  if (!fit) return;
  datamunge_free(fit->predictor_means);
  datamunge_free(fit->response_means);
  datamunge_free(fit->score_weights.data);
  datamunge_free(fit->scores.data);
  datamunge_free(fit->x_loadings.data);
  datamunge_free(fit->y_loadings.data);
  memset(fit, 0, sizeof *fit);
}

void datamunge_stats_SIMPLSCrossValidation_clear(datamunge_stats_SIMPLSCrossValidation* cv) {
  if (!cv) return;
  datamunge_free(cv->mean_squared_error);
  datamunge_stats_SIMPLSFit_clear(&cv->fit);
  memset(cv, 0, sizeof *cv);
}

#define NOMEM() datamunge_error(DATAMUNGE_NO_MEMORY, "SIMPLS: out of memory")

static datamunge_status fit_path(datamunge_cmat_f64 predictors, datamunge_cmat_f64 response, const size_t* rows,
                                 size_t n, size_t max_components, const datamunge_stats_SIMPLSOptions* o,
                                 datamunge_stats_SIMPLSFit* fit) {
  memset(fit, 0, sizeof *fit);
  const size_t p = predictors.cols, q = response.cols;
  size_t limit = max_components;
  if (p < limit) limit = p;
  if (n - 1 < limit) limit = n - 1;
  Centered x, y;
  memset(&y, 0, sizeof y);
  DATAMUNGE_TRY(center(predictors, rows, n, o->scale_predictors, &x));
  datamunge_status st = center(response, rows, n, o->scale_responses, &y);
  ld *covariance = NULL, *weights = NULL, *scores = NULL, *xl = NULL, *yl = NULL, *deflation = NULL, *r = NULL,
     *score = NULL, *x_loading = NULL, *y_loading = NULL, *direction = NULL, *U = NULL, *s = NULL, *V = NULL;
  if (st != DATAMUNGE_OK) goto done;
  fit->predictor_means = x.means;
  fit->predictor_count = p;
  x.means = NULL;
  fit->response_means = y.means;
  fit->response_count = q;
  y.means = NULL;
  size_t fitted = 0;
  if (limit != 0) {
    if ((st = check_storage(p, q)) != DATAMUNGE_OK || (st = check_storage(n, limit)) != DATAMUNGE_OK ||
        (st = check_storage(p, limit)) != DATAMUNGE_OK || (st = check_storage(q, limit)) != DATAMUNGE_OK)
      goto done;
    const size_t k = p < q ? p : q;
    covariance = (ld*)datamunge_calloc(p * q, sizeof(ld));
    weights = (ld*)datamunge_calloc(p * limit, sizeof(ld));
    scores = (ld*)datamunge_calloc(n * limit, sizeof(ld));
    xl = (ld*)datamunge_calloc(p * limit, sizeof(ld));
    yl = (ld*)datamunge_calloc(q * limit, sizeof(ld));
    deflation = (ld*)datamunge_calloc(p * limit, sizeof(ld));
    r = (ld*)datamunge_calloc(p, sizeof(ld));
    score = (ld*)datamunge_calloc(n, sizeof(ld));
    x_loading = (ld*)datamunge_calloc(p, sizeof(ld));
    y_loading = (ld*)datamunge_calloc(q, sizeof(ld));
    direction = (ld*)datamunge_calloc(p, sizeof(ld));
    U = (ld*)datamunge_calloc(p * k, sizeof(ld));
    s = (ld*)datamunge_calloc(k, sizeof(ld));
    V = (ld*)datamunge_calloc(q * k, sizeof(ld));
    if (!covariance || !weights || !scores || !xl || !yl || !deflation || !r || !score || !x_loading || !y_loading ||
        !direction || !U || !s || !V) {
      st = NOMEM();
      goto done;
    }
    datamunge_cmat_ld xv = cview(x.values, n, p), yv = cview(y.values, n, q);
    datamunge_cmat_ld xt = {x.values, p, n, 1, (ptrdiff_t)p}, yt = {y.values, q, n, 1, (ptrdiff_t)q};
    if ((st = datamunge_linalg_dense_matmul_ld(xt, yv, datamunge_mat_ld_of(covariance, p, q))) != DATAMUNGE_OK)
      goto done;
    size_t big = n;
    if (big < p) big = p;
    if (big < q) big = q;
    const ld floor_tol = big * LDBL_EPSILON;
    const ld tolerance = (ld)o->tolerance < floor_tol ? floor_tol : (ld)o->tolerance;
    const ld covariance_cutoff = tolerance * norm(covariance, p * q);
    const ld score_cutoff = tolerance * norm(x.values, n * p);
    for (; fitted < limit; ++fitted) {
      if (q == 1) {
        for (size_t a = 0; a < p; ++a) r[a] = covariance[a];
        const ld length = norm(r, p);
        if (length <= covariance_cutoff) break;
        for (size_t a = 0; a < p; ++a) r[a] /= length;
      } else {
        datamunge_linalg_SVDInfo info = {0, 0, 0};
        if ((st = datamunge_linalg_svd_ld(cview(covariance, p, q), 0.0L, 60, datamunge_mat_ld_of(U, p, k), s,
                                          datamunge_mat_ld_of(V, q, k), &info)) != DATAMUNGE_OK)
          goto done;
        if (!info.converged) {
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "SIMPLS: covariance factorization failed");
          goto done;
        }
        if (s[0] <= covariance_cutoff) break;
        for (size_t a = 0; a < p; ++a) r[a] = U[a * k];
      }
      if ((st = datamunge_linalg_dense_matvec_ld(xv, datamunge_cvec_ld_of(r, p), datamunge_vec_ld_of(score, n))) !=
          DATAMUNGE_OK)
        goto done;
      orthogonalize(score, n, scores, limit, fitted, r, p, weights);
      const ld length = norm(score, n);
      if (length <= score_cutoff) break;
      size_t biggest = 0;
      for (size_t a = 1; a < p; ++a)
        if (fabsl(r[biggest]) < fabsl(r[a])) biggest = a;
      const ld signed_length = copysignl(length, r[biggest]);
      for (size_t a = 0; a < p; ++a) r[a] /= signed_length;
      for (size_t i = 0; i < n; ++i) score[i] /= signed_length;
      if ((st = datamunge_linalg_dense_matvec_ld(xt, datamunge_cvec_ld_of(score, n), datamunge_vec_ld_of(x_loading, p))) !=
              DATAMUNGE_OK ||
          (st = datamunge_linalg_dense_matvec_ld(yt, datamunge_cvec_ld_of(score, n), datamunge_vec_ld_of(y_loading, q))) !=
              DATAMUNGE_OK)
        goto done;
      memcpy(direction, x_loading, p * sizeof(ld));
      orthogonalize(direction, p, deflation, limit, fitted, NULL, 0, NULL);
      const ld direction_norm = norm(direction, p);
      if (direction_norm <= score_cutoff) break;
      for (size_t a = 0; a < p; ++a) direction[a] /= direction_norm;
      for (size_t j = 0; j < q; ++j) {
        ld overlap = 0;
        for (size_t a = 0; a < p; ++a) overlap += direction[a] * covariance[a * q + j];
        for (size_t a = 0; a < p; ++a) covariance[a * q + j] -= direction[a] * overlap;
        yl[j * limit + fitted] = y_loading[j];
      }
      for (size_t i = 0; i < n; ++i) scores[i * limit + fitted] = score[i];
      for (size_t a = 0; a < p; ++a) {
        weights[a * limit + fitted] = r[a];
        xl[a * limit + fitted] = x_loading[a];
        deflation[a * limit + fitted] = direction[a];
      }
    }
  }
  if ((st = restore(weights, p, limit, fitted, x.scales, 1, &fit->score_weights)) != DATAMUNGE_OK) goto done;
  if ((st = restore(scores, n, limit, fitted, NULL, 0, &fit->scores)) != DATAMUNGE_OK) goto done;
  if ((st = restore(xl, p, limit, fitted, x.scales, 0, &fit->x_loadings)) != DATAMUNGE_OK) goto done;
  if ((st = restore(yl, q, limit, fitted, y.scales, 0, &fit->y_loadings)) != DATAMUNGE_OK) goto done;
done:
  centered_free(&x);
  centered_free(&y);
  datamunge_free(covariance);
  datamunge_free(weights);
  datamunge_free(scores);
  datamunge_free(xl);
  datamunge_free(yl);
  datamunge_free(deflation);
  datamunge_free(r);
  datamunge_free(score);
  datamunge_free(x_loading);
  datamunge_free(y_loading);
  datamunge_free(direction);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  if (st != DATAMUNGE_OK) datamunge_stats_SIMPLSFit_clear(fit);
  return st;
}

static datamunge_status component_count(const datamunge_stats_SIMPLSFit* f, const size_t* requested, size_t* out) {
  const size_t components = f->score_weights.cols;
  const size_t count = requested ? *requested : components;
  if (count > components || f->score_weights.rows != f->predictor_count || f->y_loadings.rows != f->response_count ||
      f->y_loadings.cols != components || !finite_mat(datamunge_mat_f64_const(f->score_weights)) ||
      !finite_mat(datamunge_mat_f64_const(f->y_loadings)) || !finite_vec(f->predictor_means, f->predictor_count) ||
      !finite_vec(f->response_means, f->response_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: invalid component count or fitted model");
  *out = count;
  return DATAMUNGE_OK;
}

static void add_component(const datamunge_stats_SIMPLSFit* f, datamunge_cmat_f64 predictors, size_t row, size_t k,
                          ld* prediction) {
  ld score = 0;
  for (size_t j = 0; j < predictors.cols; ++j)
    score += ((ld)AT(predictors, row, j) - f->predictor_means[j]) * AT(f->score_weights, j, k);
  for (size_t j = 0; j < f->response_count; ++j) prediction[j] += score * AT(f->y_loadings, j, k);
}

datamunge_status datamunge_stats_SIMPLSFit_coefficients(const datamunge_stats_SIMPLSFit* fit, const size_t* count,
                                                        datamunge_mat_f64 out) {
  size_t k = 0;
  DATAMUNGE_TRY(component_count(fit, count, &k));
  const size_t p = fit->predictor_count, q = fit->response_count;
  DATAMUNGE_TRY(check_storage(p, q));
  if (out.rows != p || out.cols != q)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: coefficient output must be p x q");
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < q; ++j) {
      ld total = 0;
      for (size_t r = 0; r < k; ++r) total += (ld)AT(fit->score_weights, i, r) * AT(fit->y_loadings, j, r);
      DATAMUNGE_TRY(output(total, &AT(out, i, j)));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SIMPLSFit_predict(const datamunge_stats_SIMPLSFit* fit, datamunge_cmat_f64 predictors,
                                                   const size_t* count, datamunge_mat_f64 out) {
  size_t k = 0;
  DATAMUNGE_TRY(component_count(fit, count, &k));
  const size_t q = fit->response_count;
  if (predictors.cols != fit->predictor_count || !finite_mat(predictors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: incompatible predictors");
  DATAMUNGE_TRY(check_storage(predictors.rows, q));
  if (out.rows != predictors.rows || out.cols != q)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: prediction output must be rows x q");
  ld* prediction = (ld*)datamunge_calloc(q ? q : 1, sizeof(ld));
  if (!prediction) return NOMEM();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < predictors.rows && st == DATAMUNGE_OK; ++i) {
    for (size_t j = 0; j < q; ++j) prediction[j] = fit->response_means[j];
    for (size_t r = 0; r < k; ++r) add_component(fit, predictors, i, r, prediction);
    for (size_t j = 0; j < q && st == DATAMUNGE_OK; ++j) st = output(prediction[j], &AT(out, i, j));
  }
  datamunge_free(prediction);
  return st;
}

datamunge_status datamunge_stats_fit_simpls(datamunge_cmat_f64 predictors, datamunge_cmat_f64 response,
                                            size_t max_components, const datamunge_stats_SIMPLSOptions* options,
                                            datamunge_stats_SIMPLSFit* out) {
  memset(out, 0, sizeof *out);
  const datamunge_stats_SIMPLSOptions defaults = datamunge_stats_SIMPLSOptions_default();
  const datamunge_stats_SIMPLSOptions* o = options ? options : &defaults;
  DATAMUNGE_TRY(validate(predictors, response, o));
  const size_t n = predictors.rows;
  size_t* rows = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!rows) return NOMEM();
  for (size_t i = 0; i < n; ++i) rows[i] = i;
  const datamunge_status st = fit_path(predictors, response, rows, n, max_components, o, out);
  datamunge_free(rows);
  return st;
}

/* Keeps the first count columns of a row-major matrix in place. */
static void trim(datamunge_mat_f64* m, size_t count) {
  if (count == m->cols) return;
  for (size_t i = 0; i < m->rows; ++i)
    for (size_t j = 0; j < count; ++j) m->data[i * count + j] = m->data[i * m->cols + j];
  m->cols = count;
  m->row_stride = (ptrdiff_t)count;
}

datamunge_status datamunge_stats_cross_validate_simpls(datamunge_cmat_f64 predictors, datamunge_cmat_f64 response,
                                                       const int64_t* fold, size_t fold_size, size_t max_components,
                                                       const datamunge_stats_SIMPLSOptions* options,
                                                       datamunge_stats_SIMPLSCrossValidation* out) {
  memset(out, 0, sizeof *out);
  const datamunge_stats_SIMPLSOptions defaults = datamunge_stats_SIMPLSOptions_default();
  const datamunge_stats_SIMPLSOptions* o = options ? options : &defaults;
  DATAMUNGE_TRY(validate(predictors, response, o));
  const size_t n = predictors.rows, q = response.cols;
  if (fold_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: fold assignments must match the data rows");
  datamunge_status st = DATAMUNGE_OK;
  int64_t* labels = (int64_t*)datamunge_calloc(n, sizeof(int64_t));
  size_t* training = (size_t*)datamunge_calloc(n, sizeof(size_t));
  ld *squared_loss = NULL, *prediction = (ld*)datamunge_calloc(q, sizeof(ld));
  datamunge_stats_SIMPLSFit model;
  memset(&model, 0, sizeof model);
  if (!labels || !training || !prediction) {
    st = NOMEM();
    goto done;
  }
  /* Distinct fold labels in increasing order (insertion into a sorted set). */
  size_t groups = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = groups;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (labels[mid] < fold[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    if (lo < groups && labels[lo] == fold[i]) continue;
    memmove(labels + lo + 1, labels + lo, (groups - lo) * sizeof(int64_t));
    labels[lo] = fold[i];
    ++groups;
  }
  int bad = groups < 2;
  for (size_t g = 0; !bad && g < groups; ++g) {
    size_t size = 0;
    for (size_t i = 0; i < n; ++i) size += fold[i] == labels[g];
    if (n - size < 2) bad = 1;
  }
  if (bad) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SIMPLS: each of at least two folds must leave two training rows");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) training[i] = i;
  if ((st = fit_path(predictors, response, training, n, max_components, o, &out->fit)) != DATAMUNGE_OK) goto done;
  size_t common = out->fit.score_weights.cols;
  squared_loss = (ld*)datamunge_calloc(common + 1, sizeof(ld));
  if (!squared_loss) {
    st = NOMEM();
    goto done;
  }
  for (size_t g = 0; g < groups; ++g) {
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
      if (fold[i] != labels[g]) training[m++] = i;
    if ((st = fit_path(predictors, response, training, m, common, o, &model)) != DATAMUNGE_OK) goto done;
    if (model.score_weights.cols < common) common = model.score_weights.cols;
    for (size_t row = 0; row < n; ++row) {
      if (fold[row] != labels[g]) continue;
      for (size_t j = 0; j < q; ++j) prediction[j] = model.response_means[j];
      for (size_t k = 0;; ++k) {
        for (size_t j = 0; j < q; ++j) {
          const ld error = AT(response, row, j) - prediction[j];
          squared_loss[k] += error * error;
        }
        if (k == common) break;
        add_component(&model, predictors, row, k, prediction);
      }
    }
    datamunge_stats_SIMPLSFit_clear(&model);
  }
  size_t selected = 0;
  for (size_t k = 1; k <= common; ++k)
    if (squared_loss[k] < squared_loss[selected]) selected = k;
  trim(&out->fit.score_weights, selected);
  trim(&out->fit.scores, selected);
  trim(&out->fit.x_loadings, selected);
  trim(&out->fit.y_loadings, selected);
  out->mean_squared_error = (double*)datamunge_calloc(common + 1, sizeof(double));
  if (!out->mean_squared_error) {
    st = NOMEM();
    goto done;
  }
  out->mse_size = common + 1;
  out->selected_components = selected;
  {
    const ld observations = (ld)n * q;
    for (size_t k = 0; k <= common; ++k)
      if ((st = output(squared_loss[k] / observations, &out->mean_squared_error[k])) != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(labels);
  datamunge_free(training);
  datamunge_free(squared_loss);
  datamunge_free(prediction);
  datamunge_stats_SIMPLSFit_clear(&model);
  if (st != DATAMUNGE_OK) datamunge_stats_SIMPLSCrossValidation_clear(out);
  return st;
}
