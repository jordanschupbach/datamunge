/** @file weak_iv.c
 *  @brief Anderson-Rubin test inversion, 2SLS and LIML after partialling out exogenous controls
 *         (C port of weak_iv.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/weak_iv.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>

/* Modified Gram-Schmidt orthonormal basis (rank vectors of length n, flat). */
typedef struct Projector {
  double* basis;
  size_t rank, n;
} Projector;

static void project_out(const Projector* p, double* v) {
  for (size_t r = 0; r < p->rank; ++r) {
    const double* q = p->basis + r * p->n;
    double dot = 0;
    for (size_t i = 0; i < p->n; ++i) dot += q[i] * v[i];
    for (size_t i = 0; i < p->n; ++i) v[i] -= dot * q[i];
  }
}

/* Builds the basis of the m columns of row-major a (n x m). */
static datamunge_status projector_build(Projector* p, const double* a, size_t n, size_t m, const char* what) {
  p->basis = NULL;
  p->rank = 0;
  p->n = n;
  if (m == 0) return DATAMUNGE_OK;
  if (n && m > SIZE_MAX / sizeof(double) / n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "weak_iv_inference: out of memory");
  p->basis = (double*)datamunge_alloc(n * m * sizeof(double) + (n * m == 0));
  if (!p->basis) return datamunge_error(DATAMUNGE_NO_MEMORY, "weak_iv_inference: out of memory");
  for (size_t c = 0; c < m; ++c) {
    double* v = p->basis + p->rank * n;
    double norm0 = 0;
    for (size_t i = 0; i < n; ++i) {
      v[i] = a[i * m + c];
      norm0 += v[i] * v[i];
    }
    for (int pass = 0; pass < 2; ++pass) project_out(p, v);
    double norm = 0;
    for (size_t i = 0; i < n; ++i) norm += v[i] * v[i];
    if (!(norm > 1e-20 * (norm0 < 1e-300 ? 1e-300 : norm0))) {
      datamunge_free(p->basis);
      p->basis = NULL;
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "weak_iv_inference: collinear %s", what);
    }
    norm = sqrt(norm);
    for (size_t i = 0; i < n; ++i) v[i] /= norm;
    ++p->rank;
  }
  return DATAMUNGE_OK;
}

static double dot(const double* a, const double* b, size_t n) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

static datamunge_causal_KClassEstimate k_class(double yy, double yd, double dd, double myd, double mdd, double k,
                                               double dof, double t) {
  const double denom = dd - k * mdd;
  datamunge_causal_KClassEstimate e;
  e.k = k;
  e.estimate = (yd - k * myd) / denom;
  const double rss = yy - 2 * e.estimate * yd + e.estimate * e.estimate * dd;
  e.standard_error = sqrt(rss / dof / denom);
  e.lower = e.estimate - t * e.standard_error;
  e.upper = e.estimate + t * e.standard_error;
  return e;
}

static bool all_finite(const double* v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i])) return false;
  return true;
}

datamunge_status datamunge_causal_weak_iv_inference(const double* outcome, size_t n, const double* endogenous,
                                                    size_t endogenous_count,
                                                    const double* instruments, size_t irows, size_t icols,
                                                    const double* controls, size_t crows, size_t ccols,
                                                    const datamunge_causal_WeakIvOptions* options,
                                                    datamunge_causal_WeakIvInference* out) {
  const datamunge_causal_WeakIvOptions o = options ? *options : datamunge_causal_WeakIvOptions_default();
  if (endogenous_count != n || irows != n || icols == 0 || (ccols > 0 && crows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weak_iv_inference: input sizes differ or no instruments");
  if (!(o.alpha > 0 && o.alpha < 1) || !isfinite(o.null_value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "weak_iv_inference: alpha must be in (0, 1) and the null value finite");
  if (!all_finite(outcome, n) || !all_finite(endogenous, n) || !all_finite(instruments, irows * icols) ||
      !all_finite(controls, crows * ccols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weak_iv_inference: inputs must be finite");
  const size_t p = ccols + (o.intercept ? 1 : 0);
  const size_t vecs = 6; /* y, d, my, md and slack */
  if ((n && p > SIZE_MAX / sizeof(double) / n) || (n && icols > SIZE_MAX / sizeof(double) / n) ||
      (n && vecs > SIZE_MAX / sizeof(double) / n))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "weak_iv_inference: out of memory");
  datamunge_status s = DATAMUNGE_OK;
  Projector px = {NULL, 0, n}, pz = {NULL, 0, n};
  double* x = (double*)datamunge_calloc(n * p + 1, sizeof(double));
  double* z = (double*)datamunge_alloc(n * icols * sizeof(double) + 1);
  double* work = (double*)datamunge_alloc(vecs * n * sizeof(double) + 1);
  if (!x || !z || !work) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "weak_iv_inference: out of memory");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    size_t c = 0;
    if (o.intercept) x[i * p + c++] = 1;
    for (size_t j = 0; j < ccols; ++j) x[i * p + c++] = controls[i * ccols + j];
  }
  if ((s = projector_build(&px, x, n, p, "controls")) != DATAMUNGE_OK) goto done;
  double *y = work, *d = work + n, *my = work + 2 * n, *md = work + 3 * n, *col = work + 4 * n;
  for (size_t i = 0; i < n; ++i) {
    y[i] = outcome[i];
    d[i] = endogenous[i];
  }
  project_out(&px, y);
  project_out(&px, d);
  for (size_t j = 0; j < icols; ++j) {
    for (size_t i = 0; i < n; ++i) col[i] = instruments[i * icols + j];
    project_out(&px, col);
    for (size_t i = 0; i < n; ++i) z[i * icols + j] = col[i];
  }
  if ((s = projector_build(&pz, z, n, icols, "instruments")) != DATAMUNGE_OK) goto done;
  const size_t l = pz.rank;
  if (n <= l + p + 1) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weak_iv_inference: too few observations");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    my[i] = y[i];
    md[i] = d[i];
  }
  project_out(&pz, my);
  project_out(&pz, md);
  const double yy = dot(y, y, n), yd = dot(y, d, n), dd = dot(d, d, n);
  const double myy = dot(my, my, n), myd = dot(my, md, n), mdd = dot(md, md, n);
  const double pyy = yy - myy, pyd = yd - myd, pdd = dd - mdd;
  const double df2 = (double)(n - l - p), df1 = (double)l;
  datamunge_causal_WeakIvInference r = {0};
  r.df1 = l;
  r.df2 = n - l - p;
  r.first_stage_f = (pdd / df1) / (mdd / df2);
  const double b0 = o.null_value;
  const double proj = pyy - 2 * b0 * pyd + b0 * b0 * pdd;
  const double resid = myy - 2 * b0 * myd + b0 * b0 * mdd;
  r.ar_statistic = (proj / df1) / (resid / df2);
  double cdf = 0, fq = 0;
  if ((s = datamunge_random_f_cdf(r.ar_statistic, df1, df2, &cdf)) != DATAMUNGE_OK) goto done;
  r.ar_p_value = 1 - cdf;
  if ((s = datamunge_random_f_quantile(1 - o.alpha, df1, df2, &fq)) != DATAMUNGE_OK) goto done;
  const double c = fq * df1 / df2;
  const double qa = c * dd - (c + 1) * pdd;
  const double qb = -2 * c * yd + 2 * (c + 1) * pyd;
  const double qc = c * yy - (c + 1) * pyy;
  datamunge_causal_ConfidenceSet* set = &r.ar_set;
  set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL;
  set->piece_count = 0;
  if (qa == 0) {
    if (qb > 0) {
      set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS;
      set->piece_count = 1;
      set->pieces[0][0] = -qc / qb;
      set->pieces[0][1] = INFINITY;
    } else if (qb < 0) {
      set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS;
      set->piece_count = 1;
      set->pieces[0][0] = -INFINITY;
      set->pieces[0][1] = -qc / qb;
    } else if (qc >= 0) {
      set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_WHOLE_LINE;
      set->piece_count = 1;
      set->pieces[0][0] = -INFINITY;
      set->pieces[0][1] = INFINITY;
    } else
      set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_EMPTY;
  } else {
    const double disc = qb * qb - 4 * qa * qc;
    if (disc <= 0) {
      if (qa > 0) {
        set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_WHOLE_LINE;
        set->piece_count = 1;
        set->pieces[0][0] = -INFINITY;
        set->pieces[0][1] = INFINITY;
      } else
        set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_EMPTY;
    } else {
      const double r1 = (-qb + sqrt(disc)) / (2 * qa), r2 = (-qb - sqrt(disc)) / (2 * qa);
      const double lo = r2 < r1 ? r2 : r1, hi = r1 < r2 ? r2 : r1;
      if (qa < 0) {
        set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL;
        set->piece_count = 1;
        set->pieces[0][0] = lo;
        set->pieces[0][1] = hi;
      } else {
        set->shape = DATAMUNGE_CAUSAL_CONFIDENCE_SET_TWO_RAYS;
        set->piece_count = 2;
        set->pieces[0][0] = -INFINITY;
        set->pieces[0][1] = lo;
        set->pieces[1][0] = hi;
        set->pieces[1][1] = INFINITY;
      }
    }
  }
  const double det_b = myy * mdd - myd * myd;
  const double m11 = (yy * mdd - yd * myd) / det_b, m12 = (-yy * myd + yd * myy) / det_b;
  const double m21 = (yd * mdd - dd * myd) / det_b, m22 = (-yd * myd + dd * myy) / det_b;
  const double tr = m11 + m22, det = m11 * m22 - m12 * m21;
  const double g = tr * tr - 4 * det;
  const double k_liml = 0.5 * (tr - sqrt(g < 0.0 ? 0.0 : g));
  const double dof = (double)(n - p - 1);
  double t = 0;
  if ((s = datamunge_random_student_t_quantile(1 - o.alpha / 2, dof, &t)) != DATAMUNGE_OK) goto done;
  r.tsls = k_class(yy, yd, dd, myd, mdd, 1.0, dof, t);
  r.liml = k_class(yy, yd, dd, myd, mdd, k_liml, dof, t);
  *out = r;
done:
  datamunge_free(px.basis);
  datamunge_free(pz.basis);
  datamunge_free(x);
  datamunge_free(z);
  datamunge_free(work);
  return s;
}
