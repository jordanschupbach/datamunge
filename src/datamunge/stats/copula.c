/** @file copula.c
 *  @brief Elliptical copula densities, C-vine correlation parametrization, L-BFGS fitting and
 *         simulation.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/lbfgs.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/copula.h>
#include <datamunge/stats/correlation_test.h>

#include <float.h>
#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define PI 3.14159265358979323846

typedef datamunge_stats_CopulaFamily Family;

static const double min_df = 0.5, max_df = 1000.0;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "copula: out of memory"); }

static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Inverse and log-determinant of a d x d correlation matrix, with scratch. */
typedef struct Inverse {
  double* inverse; /**< d x d */
  double* L;       /**< d x d */
  double* e;       /**< d */
  double* col;     /**< d */
  double log_det;
  int ok;
} Inverse;

static datamunge_status inverse_init(Inverse* inv, size_t d) {
  memset(inv, 0, sizeof *inv);
  inv->inverse = (double*)datamunge_calloc(d * d + 1, sizeof(double));
  inv->L = (double*)datamunge_calloc(d * d + 1, sizeof(double));
  inv->e = (double*)datamunge_calloc(d + 1, sizeof(double));
  inv->col = (double*)datamunge_calloc(d + 1, sizeof(double));
  if (!inv->inverse || !inv->L || !inv->e || !inv->col) return no_memory();
  return DATAMUNGE_OK;
}

static void inverse_free(Inverse* inv) {
  datamunge_free(inv->inverse);
  datamunge_free(inv->L);
  datamunge_free(inv->e);
  datamunge_free(inv->col);
  memset(inv, 0, sizeof *inv);
}

/** @brief Inverts @p r by Cholesky into @p inv (inv->ok is 0 when not positive definite). */
static datamunge_status invert(datamunge_cmat_f64 r, Inverse* inv) {
  const size_t d = r.rows;
  int ok = 0;
  inv->ok = 0;
  inv->log_det = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(r, datamunge_mat_f64_of(inv->L, d, d), &ok));
  if (!ok) return DATAMUNGE_OK;
  memset(inv->inverse, 0, d * d * sizeof(double));
  for (size_t i = 0; i < d; ++i) {
    inv->log_det += 2 * log(inv->L[i * d + i]);
    memset(inv->e, 0, d * sizeof(double));
    inv->e[i] = 1;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(inv->L, d, d), ok,
                                                                   datamunge_cvec_f64_of(inv->e, d),
                                                                   datamunge_vec_f64_of(inv->col, d)));
    for (size_t k = 0; k < d; ++k) inv->inverse[k * d + i] = inv->col[k];
  }
  inv->ok = 1;
  return DATAMUNGE_OK;
}

/** @brief Log density of the univariate t distribution. */
static double log_t1(double x, double nu) {
  return lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * log(nu * PI) - (nu + 1) / 2 * log1p(x * x / nu);
}

/** @brief Normal or t quantiles of the uniforms @p u into @p x (both rows x cols). */
static datamunge_status scores(datamunge_cmat_f64 u, Family family, double nu, double* x) {
  for (size_t i = 0; i < u.rows; ++i)
    for (size_t j = 0; j < u.cols; ++j)
      DATAMUNGE_TRY(family == DATAMUNGE_STATS_COPULA_GAUSSIAN
                        ? datamunge_random_normal_quantile(AT(u, i, j), 0.0, 1.0, &x[i * u.cols + j])
                        : datamunge_random_student_t_quantile(AT(u, i, j), nu, &x[i * u.cols + j]));
  return DATAMUNGE_OK;
}

/** @brief Total copula log-likelihood of the n x d scores @p x. */
static double log_likelihood(const double* x, size_t n, size_t d, const Inverse* inv, Family family, double nu) {
  const double dd = (double)d;
  double ll = -0.5 * (double)n * inv->log_det;
  const double cst = family == DATAMUNGE_STATS_COPULA_GAUSSIAN
                         ? 0.0
                         : lgamma((nu + dd) / 2) - lgamma(nu / 2) - dd / 2 * log(nu * PI);
  for (size_t i = 0; i < n; ++i) {
    double q = 0, ss = 0, marg = 0;
    const double* xi = x + i * d;
    for (size_t a = 0; a < d; ++a) {
      ss += xi[a] * xi[a];
      for (size_t b = 0; b < d; ++b) q += xi[a] * inv->inverse[a * d + b] * xi[b];
      if (family == DATAMUNGE_STATS_COPULA_STUDENT_T) marg += log_t1(xi[a], nu);
    }
    ll += family == DATAMUNGE_STATS_COPULA_GAUSSIAN ? -0.5 * (q - ss) : cst - (nu + dd) / 2 * log1p(q / nu) - marg;
  }
  return ll;
}

/** @brief Correlation matrix from C-vine partial correlations tanh(z) into @p r (d x d); @p p and
 *         @p l are d x d scratch. */
static void vine_to_correlation(const double* z, size_t d, double* p, double* l, double* r) {
  memset(p, 0, d * d * sizeof(double));
  memset(l, 0, d * d * sizeof(double));
  size_t at = 0;
  for (size_t k = 0; k < d; ++k)
    for (size_t i = k + 1; i < d; ++i) p[k * d + i] = tanh(z[at++]);
  l[0] = 1;
  for (size_t i = 1; i < d; ++i) {
    double rem = 1;
    for (size_t k = 0; k < i; ++k) {
      l[i * d + k] = p[k * d + i] * sqrt(rem);
      rem *= 1 - p[k * d + i] * p[k * d + i];
    }
    l[i * d + i] = sqrt(rem);
  }
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j < d; ++j) {
      double s = 0;
      const size_t top = j < i ? j : i;
      for (size_t k = 0; k <= top; ++k) s += l[i * d + k] * l[j * d + k];
      r[i * d + j] = s;
    }
  for (size_t i = 0; i < d; ++i) r[i * d + i] = 1;
}

/** @brief Inverse of vine_to_correlation() into @p z (d (d - 1) / 2 values); @p L is d x d scratch. */
static datamunge_status correlation_to_vine(const double* r, size_t d, double* L, double* z) {
  int ok = 0;
  DATAMUNGE_TRY(
      datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(r, d, d), datamunge_mat_f64_of(L, d, d), &ok));
  size_t at = 0;
  for (size_t k = 0; k < d; ++k)
    for (size_t i = k + 1; i < d; ++i) {
      double rem = 1;
      for (size_t m = 0; m < k; ++m) rem -= L[i * d + m] * L[i * d + m];
      const double pc = clampd(L[i * d + k] / sqrt(rem), -0.999999, 0.999999);
      z[at++] = atanh(pc);
    }
  return DATAMUNGE_OK;
}

/** @brief Negative mean log-likelihood in (vine z..., log nu) coordinates. */
typedef struct Objective {
  datamunge_cmat_f64 u;
  Family family;
  int fit_r;
  const double* r_fixed; /**< d x d (when !fit_r) */
  double nu_fixed;       /**< NaN when free */
  size_t n, d, nc;
  double* x; /**< n x d scores */
  double cached_nu;
  double best_value;
  double* best; /**< nc */
  int has_best;
  double* grad;      /**< nc */
  double* plus;      /**< nc */
  double* minus;     /**< nc */
  double* r;         /**< d x d */
  double *vp, *vl;   /**< vine scratch */
  Inverse inv;
} Objective;

static void split(const Objective* o, const double* c, double* r, double* nu) {
  const size_t d = o->d, m = o->fit_r ? d * (d - 1) / 2 : 0;
  if (o->fit_r)
    vine_to_correlation(c, d, o->vp, o->vl, r);
  else
    memcpy(r, o->r_fixed, d * d * sizeof(double));
  *nu = o->family == DATAMUNGE_STATS_COPULA_GAUSSIAN ? 0.0
        : isnan(o->nu_fixed) ? exp(clampd(c[m], log(min_df), log(max_df)))
                             : o->nu_fixed;
}

static datamunge_status objective_value(Objective* o, const double* c, double* out) {
  for (size_t i = 0; i < o->nc; ++i)
    if (!isfinite(c[i])) {
      *out = 1e300;
      return DATAMUNGE_OK;
    }
  double nu = 0;
  split(o, c, o->r, &nu);
  DATAMUNGE_TRY(invert(datamunge_cmat_f64_of(o->r, o->d, o->d), &o->inv));
  if (!o->inv.ok) {
    *out = 1e300;
    return DATAMUNGE_OK;
  }
  if (o->family == DATAMUNGE_STATS_COPULA_STUDENT_T && isnan(o->nu_fixed) && nu != o->cached_nu) {
    DATAMUNGE_TRY(scores(o->u, o->family, nu, o->x));
    o->cached_nu = nu;
  }
  const double v = -log_likelihood(o->x, o->n, o->d, &o->inv, o->family, nu) / (double)o->n;
  if (v < o->best_value) {
    o->best_value = v;
    memcpy(o->best, c, o->nc * sizeof(double));
    o->has_best = 1;
  }
  *out = v;
  return DATAMUNGE_OK;
}

static datamunge_status objective_evaluate(void* self, const double* x, size_t n, double* value) {
  (void)n;
  return objective_value((Objective*)self, x, value);
}

static datamunge_status objective_gradient(void* self, const double* c, size_t n, const double** out, size_t* size) {
  Objective* o = (Objective*)self;
  (void)n;
  for (size_t i = 0; i < o->nc; ++i) {
    const double a = fabs(c[i]);
    const double h = 1e-6 * (1.0 < a ? a : 1.0);
    memcpy(o->plus, c, o->nc * sizeof(double));
    memcpy(o->minus, c, o->nc * sizeof(double));
    o->plus[i] += h, o->minus[i] -= h;
    double fp = 0, fm = 0;
    DATAMUNGE_TRY(objective_value(o, o->plus, &fp));
    DATAMUNGE_TRY(objective_value(o, o->minus, &fm));
    o->grad[i] = (fp - fm) / (2 * h);
  }
  *out = o->grad;
  *size = o->nc;
  return DATAMUNGE_OK;
}

/** @brief Validates a correlation matrix and degrees of freedom for @p fn. */
static datamunge_status validate(datamunge_cmat_f64 r, Family family, double df, const char* fn) {
  if (r.rows != r.cols || r.rows < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: correlation must be square", fn);
  if (family == DATAMUNGE_STATS_COPULA_STUDENT_T && !(df > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: df must be positive", fn);
  return DATAMUNGE_OK;
}

datamunge_stats_CopulaOptions datamunge_stats_CopulaOptions_default(void) {
  datamunge_stats_CopulaOptions o;
  memset(&o, 0, sizeof o);
  o.family = DATAMUNGE_STATS_COPULA_GAUSSIAN;
  o.method = DATAMUNGE_STATS_COPULA_MAXIMUM_PSEUDO_LIKELIHOOD;
  o.df = NAN;
  o.max_iterations = 1000;
  o.tolerance = 1e-10;
  return o;
}

void datamunge_stats_CopulaFit_clear(datamunge_stats_CopulaFit* fit) {
  if (!fit) return;
  datamunge_free(fit->correlation);
  datamunge_free(fit->tail_dependence);
  memset(fit, 0, sizeof *fit);
}

/** @brief Stable merge sort of @p idx by the keys col[idx] (strict less). */
static void merge_sort(size_t* idx, size_t* tmp, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_pseudo_observations(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows, d = x.cols;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pseudo_observations: need at least two rows");
  size_t* idx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  double* col = (double*)datamunge_alloc(n * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!idx || !tmp || !col) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n * d; ++i) out[i] = 0.0;
  for (size_t j = 0; j < d; ++j) {
    for (size_t i = 0; i < n; ++i) {
      if (!isfinite(AT(x, i, j))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pseudo_observations: values must be finite");
        goto done;
      }
      col[i] = AT(x, i, j);
      idx[i] = i;
    }
    merge_sort(idx, tmp, n, col);
    for (size_t i = 0; i < n;) {
      size_t k = i;
      while (k + 1 < n && col[idx[k + 1]] == col[idx[i]]) ++k;
      const double rank = ((double)i + (double)k) / 2 + 1;
      for (size_t m = i; m <= k; ++m) out[idx[m] * d + j] = rank / ((double)n + 1);
      i = k + 1;
    }
  }
done:
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(col);
  return st;
}

datamunge_status datamunge_stats_copula_log_density(const double* u, size_t n_u, datamunge_cmat_f64 correlation,
                                                    datamunge_stats_CopulaFamily family, double df, double* out) {
  DATAMUNGE_TRY(validate(correlation, family, df, "copula_log_density"));
  if (n_u != correlation.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copula_log_density: point and matrix dimensions differ");
  for (size_t j = 0; j < n_u; ++j)
    if (!(u[j] > 0 && u[j] < 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copula_log_density: u must lie in (0, 1)");
  const size_t d = n_u;
  Inverse inv;
  datamunge_status st = inverse_init(&inv, d);
  double* x = (double*)datamunge_alloc(d * sizeof(double));
  if (st == DATAMUNGE_OK && !x) st = no_memory();
  if (st != DATAMUNGE_OK) goto done;
  if ((st = invert(correlation, &inv)) != DATAMUNGE_OK) goto done;
  if (!inv.ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "copula_log_density: correlation must be positive definite");
    goto done;
  }
  if ((st = scores(datamunge_cmat_f64_of(u, 1, d), family, df, x)) != DATAMUNGE_OK) goto done;
  *out = log_likelihood(x, 1, d, &inv, family, df);
done:
  inverse_free(&inv);
  datamunge_free(x);
  return st;
}

datamunge_status datamunge_stats_t_copula_tail_dependence(double rho, double df, double* out) {
  if (!(rho > -1 && rho <= 1) || !(df > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_copula_tail_dependence: need rho in (-1, 1] and df > 0");
  if (isinf(df)) {
    *out = rho == 1 ? 1.0 : 0.0;
    return DATAMUNGE_OK;
  }
  double c = 0;
  DATAMUNGE_TRY(datamunge_random_student_t_cdf(-sqrt((df + 1) * (1 - rho) / (1 + rho)), df + 1, &c));
  *out = 2 * c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_copula(datamunge_cmat_f64 u, const datamunge_stats_CopulaOptions* options,
                                            datamunge_stats_CopulaFit* out) {
  const datamunge_stats_CopulaOptions opt = options ? *options : datamunge_stats_CopulaOptions_default();
  const size_t n = u.rows, d = u.cols;
  if (d < 2 || n <= d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_copula: need d >= 2 columns and n > d rows");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j)
      if (!(AT(u, i, j) > 0 && AT(u, i, j) < 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_copula: values must lie in (0, 1)");
  const bool t = opt.family == DATAMUNGE_STATS_COPULA_STUDENT_T;
  if (t && !isnan(opt.df) && !(opt.df > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_copula: fixed df must be positive");

  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_CopulaFit fit;
  memset(&fit, 0, sizeof fit);
  fit.family = opt.family, fit.n = n, fit.d = d;
  Objective obj;
  memset(&obj, 0, sizeof obj);
  Inverse inv;
  memset(&inv, 0, sizeof inv);
  const size_t m = d * (d - 1) / 2;
  double *r = NULL, *xs = NULL, *ys = NULL, *values = NULL, *vectors = NULL, *s = NULL, *c = NULL, *x = NULL;
  r = (double*)datamunge_alloc(d * d * sizeof(double));
  xs = (double*)datamunge_alloc(n * sizeof(double));
  ys = (double*)datamunge_alloc(n * sizeof(double));
  values = (double*)datamunge_alloc(d * sizeof(double));
  vectors = (double*)datamunge_alloc(d * d * sizeof(double));
  s = (double*)datamunge_calloc(d * d, sizeof(double));
  c = (double*)datamunge_alloc((m + 1) * sizeof(double));
  x = (double*)datamunge_alloc(n * d * sizeof(double));
  if (!r || !xs || !ys || !values || !vectors || !s || !c || !x) {
    st = no_memory();
    goto done;
  }
  if ((st = inverse_init(&inv, d)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < d * d; ++i) r[i] = 1.0;
  for (size_t a = 0; a < d; ++a)
    for (size_t b = a + 1; b < d; ++b) {
      for (size_t i = 0; i < n; ++i) xs[i] = AT(u, i, a), ys[i] = AT(u, i, b);
      datamunge_stats_KendallTau kt;
      if ((st = datamunge_stats_kendall_tau(xs, n, ys, n, &kt)) != DATAMUNGE_OK) goto done;
      r[a * d + b] = r[b * d + a] = sin(PI / 2 * kt.tau_b);
    }
  if ((st = datamunge_linalg_jacobi_eigen_f64(datamunge_cmat_f64_of(r, d, d), 1e-12, 100, values,
                                              datamunge_mat_f64_of(vectors, d, d))) != DATAMUNGE_OK)
    goto done;
  if (values[d - 1] < 1e-8) {
    for (size_t a = 0; a < d; ++a)
      for (size_t b = 0; b < d; ++b)
        for (size_t k = 0; k < d; ++k)
          s[a * d + b] += vectors[a * d + k] * (values[k] < 1e-6 ? 1e-6 : values[k]) * vectors[b * d + k];
    for (size_t a = 0; a < d; ++a)
      for (size_t b = 0; b < d; ++b) r[a * d + b] = a == b ? 1.0 : s[a * d + b] / sqrt(s[a * d + a] * s[b * d + b]);
    fit.projected = true;
  }
  const bool fit_r = opt.method == DATAMUNGE_STATS_COPULA_MAXIMUM_PSEUDO_LIKELIHOOD;
  const bool fit_nu = t && isnan(opt.df);
  double nu = t ? (fit_nu ? 5.0 : opt.df) : INFINITY;
  if (fit_r || fit_nu) {
    obj.u = u, obj.family = opt.family, obj.fit_r = fit_r, obj.r_fixed = r;
    obj.nu_fixed = fit_nu ? NAN : nu;
    obj.n = n, obj.d = d, obj.nc = (fit_r ? m : 0) + (fit_nu ? 1 : 0);
    obj.cached_nu = NAN;
    obj.best_value = INFINITY;
    obj.x = (double*)datamunge_alloc(n * d * sizeof(double));
    obj.best = (double*)datamunge_alloc((m + 1) * sizeof(double));
    obj.grad = (double*)datamunge_alloc((m + 1) * sizeof(double));
    obj.plus = (double*)datamunge_alloc((m + 1) * sizeof(double));
    obj.minus = (double*)datamunge_alloc((m + 1) * sizeof(double));
    obj.r = (double*)datamunge_alloc(d * d * sizeof(double));
    obj.vp = (double*)datamunge_alloc(d * d * sizeof(double));
    obj.vl = (double*)datamunge_alloc(d * d * sizeof(double));
    if (!obj.x || !obj.best || !obj.grad || !obj.plus || !obj.minus || !obj.r || !obj.vp || !obj.vl) {
      st = no_memory();
      goto done;
    }
    if ((st = inverse_init(&obj.inv, d)) != DATAMUNGE_OK) goto done;
    if (opt.family == DATAMUNGE_STATS_COPULA_GAUSSIAN || !isnan(obj.nu_fixed))
      if ((st = scores(u, opt.family, opt.family == DATAMUNGE_STATS_COPULA_GAUSSIAN ? 0.0 : obj.nu_fixed, obj.x)) !=
          DATAMUNGE_OK)
        goto done;
    size_t nc = 0;
    if (fit_r) {
      if ((st = correlation_to_vine(r, d, obj.vl, c)) != DATAMUNGE_OK) goto done;
      nc = m;
    }
    if (fit_nu) {
      static const double grid[7] = {2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0};
      double best = INFINITY;
      for (int gi = 0; gi < 7; ++gi) {
        c[nc] = log(grid[gi]);
        double v = 0;
        if ((st = objective_value(&obj, c, &v)) != DATAMUNGE_OK) goto done;
        if (v < best) best = v, nu = grid[gi];
      }
      c[nc++] = log(nu);
    }
    datamunge_optim_LBFGSOptions controls = datamunge_optim_LBFGSOptions_default();
    controls.max_iterations = opt.max_iterations;
    controls.tolerance = opt.tolerance;
    const datamunge_optim_DifferentiableFunction fn = {&obj, objective_evaluate, objective_gradient};
    double value = 0;
    if ((st = datamunge_optim_LBFGS_optimize(&controls, &fn, c, nc, &value)) != DATAMUNGE_OK) goto done;
    double final_value = 0;
    if ((st = objective_value(&obj, c, &final_value)) != DATAMUNGE_OK) goto done;
    split(&obj, (final_value <= obj.best_value || !obj.has_best) ? c : obj.best, obj.r, &nu);
    memcpy(r, obj.r, d * d * sizeof(double));
    if (!t) nu = INFINITY;
  }
  fit.df = nu;
  if ((st = invert(datamunge_cmat_f64_of(r, d, d), &inv)) != DATAMUNGE_OK) goto done;
  if (!inv.ok) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_copula: estimated correlation is not positive definite");
    goto done;
  }
  if ((st = scores(u, opt.family, t ? nu : 0.0, x)) != DATAMUNGE_OK) goto done;
  fit.log_likelihood = log_likelihood(x, n, d, &inv, opt.family, nu);
  fit.parameters = m + (fit_nu ? 1 : 0);
  {
    const double k = (double)fit.parameters;
    fit.aic = -2 * fit.log_likelihood + 2 * k;
    fit.bic = -2 * fit.log_likelihood + k * log((double)n);
  }
  fit.tail_dependence = (double*)datamunge_alloc(d * d * sizeof(double));
  if (!fit.tail_dependence) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < d; ++a)
    for (size_t b = 0; b < d; ++b) {
      fit.tail_dependence[a * d + b] = 1.0;
      if (a != b) {
        if (t) {
          if ((st = datamunge_stats_t_copula_tail_dependence(r[a * d + b], nu, &fit.tail_dependence[a * d + b])) !=
              DATAMUNGE_OK)
            goto done;
        } else {
          fit.tail_dependence[a * d + b] = 0.0;
        }
      }
    }
  fit.correlation = r;
  r = NULL;
  *out = fit;
  memset(&fit, 0, sizeof fit);
done:
  datamunge_stats_CopulaFit_clear(&fit);
  inverse_free(&inv);
  inverse_free(&obj.inv);
  datamunge_free(obj.x);
  datamunge_free(obj.best);
  datamunge_free(obj.grad);
  datamunge_free(obj.plus);
  datamunge_free(obj.minus);
  datamunge_free(obj.r);
  datamunge_free(obj.vp);
  datamunge_free(obj.vl);
  datamunge_free(r);
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(s);
  datamunge_free(c);
  datamunge_free(x);
  return st;
}

/** @brief Marsaglia-Tsang gamma(a) draw, boosted for a < 1. */
static datamunge_status gamma_draw(datamunge_random_Source* rng, double a, double* out) {
  const double dd = (a < 1 ? a + 1 : a) - 1.0 / 3, c = 1 / sqrt(9 * dd);
  double g = 0;
  for (;;) {
    double x = 0, u = 0;
    DATAMUNGE_TRY(datamunge_random_normal(rng, &x));
    const double v = pow(1 + c * x, 3);
    if (v > 0) {
      DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
      if (log(u) < 0.5 * x * x + dd - dd * v + dd * log(v)) {
        g = dd * v;
        break;
      }
    }
  }
  if (a < 1) {
    double u = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
    *out = g * pow(u, 1 / a);
  } else {
    *out = g;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_simulate_copula(datamunge_cmat_f64 correlation, datamunge_stats_CopulaFamily family,
                                                 double df, size_t n, uint64_t seed, double* out) {
  DATAMUNGE_TRY(validate(correlation, family, df, "simulate_copula"));
  const size_t d = correlation.rows;
  double* L = (double*)datamunge_calloc(d * d, sizeof(double));
  double* z = (double*)datamunge_alloc(d * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!L || !z) {
    st = no_memory();
    goto done;
  }
  {
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(correlation, datamunge_mat_f64_of(L, d, d), &ok)) != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_copula: correlation must be positive definite");
      goto done;
    }
  }
  {
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, seed);
    datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
    for (size_t i = 0; i < n * d; ++i) out[i] = 0.0;
    for (size_t i = 0; i < n; ++i) {
      for (size_t k = 0; k < d; ++k)
        if ((st = datamunge_random_normal(&rng, &z[k])) != DATAMUNGE_OK) goto done;
      double w = 1;
      if (family == DATAMUNGE_STATS_COPULA_STUDENT_T) {
        double g = 0;
        if ((st = gamma_draw(&rng, df / 2, &g)) != DATAMUNGE_OK) goto done;
        w = sqrt(df / (2 * g));
      }
      for (size_t j = 0; j < d; ++j) {
        double x = 0;
        for (size_t k = 0; k <= j; ++k) x += L[j * d + k] * z[k];
        if ((st = family == DATAMUNGE_STATS_COPULA_GAUSSIAN
                      ? datamunge_random_normal_cdf(x, 0.0, 1.0, &out[i * d + j])
                      : datamunge_random_student_t_cdf(w * x, df, &out[i * d + j])) != DATAMUNGE_OK)
          goto done;
      }
    }
  }
done:
  datamunge_free(L);
  datamunge_free(z);
  return st;
}
