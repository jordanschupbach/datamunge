/** @file mediation.c
 *  @brief Causal mediation analysis by the mediation formula with bootstrap intervals.
 */
#include <datamunge/causal/mediation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/gauss_hermite.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status md_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double md_max(double a, double b) { return a < b ? b : a; } /* std::max(a, b) */

static double expit(double eta) {
  const double z = exp(-fabs(eta));
  return eta >= 0 ? 1 / (1 + z) : z / (1 + z);
}

/** @brief Solves the SPD system a x = b in place (a: n x n row-major, overwritten; b becomes x). */
static datamunge_status spd_solve(double* a, double* b, size_t n) {
  size_t i, j, k;
  for (j = 0; j < n; ++j) {
    double d = a[j * n + j];
    for (k = 0; k < j; ++k) d -= a[j * n + k] * a[j * n + k];
    if (!(d > 1e-12 * md_max(1.0, fabs(a[j * n + j]))))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mediation_analysis: collinear regression design");
    a[j * n + j] = sqrt(d);
    for (i = j + 1; i < n; ++i) {
      double s = a[i * n + j];
      for (k = 0; k < j; ++k) s -= a[i * n + k] * a[j * n + k];
      a[i * n + j] = s / a[j * n + j];
    }
  }
  for (i = 0; i < n; ++i) {
    for (k = 0; k < i; ++k) b[i] -= a[i * n + k] * b[k];
    b[i] /= a[i * n + i];
  }
  for (i = n; i-- > 0;) {
    for (k = i + 1; k < n; ++k) b[i] -= a[k * n + i] * b[k];
    b[i] /= a[i * n + i];
  }
  return DATAMUNGE_OK;
}

/** @brief Scratch of one regression on an n x p design (x row-major). */
typedef struct md_Reg {
  double *xtx, *w, *z;
} md_Reg;

/** @brief Weighted least squares: beta = (X'WX)^-1 X'Wz. */
static datamunge_status weighted_step(const double* x, size_t n, size_t p, const double* w, const double* z,
                                      double* xtx, double* beta) {
  size_t i, a, b;
  memset(xtx, 0, p * p * sizeof(double));
  memset(beta, 0, p * sizeof(double));
  for (i = 0; i < n; ++i)
    for (a = 0; a < p; ++a) {
      beta[a] += w[i] * x[i * p + a] * z[i];
      for (b = 0; b <= a; ++b) xtx[a * p + b] += w[i] * x[i * p + a] * x[i * p + b];
    }
  for (a = 0; a < p; ++a)
    for (b = a + 1; b < p; ++b) xtx[a * p + b] = xtx[b * p + a];
  return spd_solve(xtx, beta, p);
}

/** @brief Linear or logistic regression of y on x into beta (and sigma for linear models). */
static datamunge_status regress(const double* x, size_t n, size_t p, const double* y,
                                datamunge_causal_MediationModel model, md_Reg* s, double* beta, double* sigma) {
  size_t i, a;
  double deviance = INFINITY;
  int iter;
  if (n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_analysis: more parameters than observations");
  memset(beta, 0, p * sizeof(double));
  *sigma = 0;
  if (model == DATAMUNGE_CAUSAL_MEDIATION_LINEAR) {
    double rss = 0;
    for (i = 0; i < n; ++i) s->w[i] = 1.0;
    DATAMUNGE_TRY(weighted_step(x, n, p, s->w, y, s->xtx, beta));
    for (i = 0; i < n; ++i) {
      double e = y[i];
      for (a = 0; a < p; ++a) e -= x[i * p + a] * beta[a];
      rss += e * e;
    }
    *sigma = sqrt(rss / (double)(n - p));
    return DATAMUNGE_OK;
  }
  for (iter = 0; iter < 100; ++iter) {
    double next = 0;
    for (i = 0; i < n; ++i) {
      double eta = 0, mu;
      for (a = 0; a < p; ++a) eta += x[i * p + a] * beta[a];
      mu = expit(eta);
      s->w[i] = md_max(mu * (1 - mu), 1e-12);
      s->z[i] = eta + (y[i] - mu) / s->w[i];
      next -= 2 * log(md_max(y[i] > 0.5 ? mu : 1 - mu, 1e-300));
    }
    if (fabs(deviance - next) < 1e-10 * (fabs(next) + 0.1)) return DATAMUNGE_OK;
    deviance = next;
    DATAMUNGE_TRY(weighted_step(x, n, p, s->w, s->z, s->xtx, beta));
    for (a = 0; a < p; ++a)
      if (!isfinite(beta[a]) || fabs(beta[a]) > 50)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mediation_analysis: logistic fit diverges (separation)");
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mediation_analysis: logistic fit did not converge");
}

/** @brief Inputs and scratch shared by the point estimate and the bootstrap. */
typedef struct md_Ctx {
  const double *y, *a, *m;
  datamunge_cmat_f64 c;
  size_t n, pc, inter, pm, py;
  const datamunge_causal_MediationOptions* o;
  const double *nodes, *weights;
  double *xm, *xy, *rm, *ry, *bm, *by;
  double sm, sy;
  md_Reg reg;
} md_Ctx;

static datamunge_status fit_models(md_Ctx* t, const size_t* rows) {
  size_t r, j;
  for (r = 0; r < t->n; ++r) {
    const size_t i = rows[r];
    double* xm = t->xm + r * t->pm;
    double* xy = t->xy + r * t->py;
    xm[0] = xy[0] = 1;
    xm[1] = xy[1] = t->a[i];
    xy[2] = t->m[i];
    if (t->o->interaction) xy[3] = t->a[i] * t->m[i];
    for (j = 0; j < t->pc; ++j) xm[2 + j] = xy[3 + t->inter + j] = CM(t->c, i, j);
    t->rm[r] = t->m[i];
    t->ry[r] = t->y[i];
  }
  DATAMUNGE_TRY(regress(t->xm, t->n, t->pm, t->rm, t->o->mediator_model, &t->reg, t->bm, &t->sm));
  return regress(t->xy, t->n, t->py, t->ry, t->o->outcome_model, &t->reg, t->by, &t->sy);
}

static double mean_y(const md_Ctx* t, double base, double slope, double mv) {
  const double eta = base + slope * mv;
  return t->o->outcome_model == DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC ? expit(eta) : eta;
}

static void mediation_formula(const md_Ctx* t, const size_t* rows, double* effects) {
  const datamunge_causal_MediationOptions* o = t->o;
  const double* bm = t->bm;
  const double* by = t->by;
  const double lv[2] = {o->control_value, o->treated_value};
  double q[2][2] = {{0, 0}, {0, 0}}, total, d1;
  size_t r, j, k;
  int ai, mi;
  for (r = 0; r < t->n; ++r) {
    const size_t i = rows[r];
    double cm = 0, cy = 0;
    for (j = 0; j < t->pc; ++j) {
      cm += bm[2 + j] * CM(t->c, i, j);
      cy += by[3 + t->inter + j] * CM(t->c, i, j);
    }
    for (ai = 0; ai < 2; ++ai)
      for (mi = 0; mi < 2; ++mi) {
        const double a = lv[ai], am = lv[mi];
        const double slope = by[2] + (o->interaction ? by[3] * a : 0.0);
        const double base = by[0] + by[1] * a + cy;
        const double mlin = bm[0] + bm[1] * am + cm;
        double v = 0;
        if (o->mediator_model == DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC) {
          const double pm = expit(mlin);
          v = pm * mean_y(t, base, slope, 1) + (1 - pm) * mean_y(t, base, slope, 0);
        } else if (o->outcome_model == DATAMUNGE_CAUSAL_MEDIATION_LINEAR) {
          v = mean_y(t, base, slope, mlin);
        } else {
          for (k = 0; k < o->quadrature_points; ++k)
            v += t->weights[k] * mean_y(t, base, slope, mlin + t->sm * t->nodes[k]);
        }
        q[ai][mi] += v / (double)t->n;
      }
  }
  total = q[1][1] - q[0][0];
  d1 = q[1][1] - q[1][0];
  effects[0] = q[0][1] - q[0][0];
  effects[1] = d1;
  effects[2] = q[1][0] - q[0][0];
  effects[3] = q[1][1] - q[0][1];
  effects[4] = total;
  effects[5] = d1 / total;
}

/** @brief Stable ascending merge sort of doubles. */
static void md_sort(double* v, double* tmp, size_t count) {
  size_t width, lo;
  for (width = 1; width < count; width *= 2) {
    for (lo = 0; lo < count; lo += 2 * width) {
      size_t mid = lo + width, hi, i = lo, j, k = lo;
      if (mid > count) mid = count;
      hi = count - mid < width ? count : mid + width;
      j = mid;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, count * sizeof *v);
    if (width > count / 2) break;
  }
}

static double md_quantile(const double* sorted, size_t size, double p) {
  const double h = ((double)size - 1) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = lo + 1 < size - 1 ? lo + 1 : size - 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

static void summarise(double estimate, double* d, size_t size, double* tmp, double confidence,
                      datamunge_causal_MediationEffect* e) {
  double mean = 0, ss = 0;
  size_t i;
  e->estimate = estimate;
  if (size < 2) {
    e->standard_error = e->lower = e->upper = NAN;
    return;
  }
  for (i = 0; i < size; ++i) mean += d[i] / (double)size;
  for (i = 0; i < size; ++i) ss += (d[i] - mean) * (d[i] - mean);
  e->standard_error = sqrt(ss / (double)(size - 1));
  md_sort(d, tmp, size);
  e->lower = md_quantile(d, size, (1 - confidence) / 2);
  e->upper = md_quantile(d, size, (1 + confidence) / 2);
}

datamunge_causal_MediationOptions datamunge_causal_MediationOptions_default(void) {
  datamunge_causal_MediationOptions o;
  o.mediator_model = DATAMUNGE_CAUSAL_MEDIATION_LINEAR;
  o.outcome_model = DATAMUNGE_CAUSAL_MEDIATION_LINEAR;
  o.interaction = 1;
  o.control_value = 0.0;
  o.treated_value = 1.0;
  o.bootstrap = 0;
  o.seed = 20;
  o.confidence = 0.95;
  o.quadrature_points = 40;
  return o;
}

void datamunge_causal_MediationResult_clear(datamunge_causal_MediationResult* result) {
  if (!result) return;
  datamunge_free(result->mediator_coefficients);
  datamunge_free(result->outcome_coefficients);
  memset(result, 0, sizeof *result);
}

static int md_finite(const double* v, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (!isfinite(v[i])) return 0;
  return 1;
}

static int md_binary(const double* v, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (!(v[i] == 0 || v[i] == 1)) return 0;
  return 1;
}

datamunge_status datamunge_causal_mediation_analysis(const double* outcome, size_t n, const double* treatment,
                                                     size_t n_treatment, const double* mediator, size_t n_mediator,
                                                     datamunge_cmat_f64 covariates,
                                                     const datamunge_causal_MediationOptions* o,
                                                     datamunge_causal_MediationResult* out) {
  const size_t pc = covariates.cols;
  md_Ctx t;
  datamunge_causal_MediationResult res;
  double point[6], e[6], *draws = NULL, *tmp = NULL, *block = NULL, *nodes = NULL, *weights = NULL;
  size_t *rows = NULL, i, j, k, kept = 0, b, total_size;
  datamunge_status st = DATAMUNGE_OK;
  int finite = 1;

  if (n_treatment != n || n_mediator != n || (pc > 0 && covariates.rows != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_analysis: input sizes differ");
  for (i = 0; finite && i < covariates.rows; ++i)
    for (j = 0; finite && j < pc; ++j) finite = isfinite(CM(covariates, i, j));
  if (!md_finite(outcome, n) || !md_finite(treatment, n) || !md_finite(mediator, n) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_analysis: inputs must be finite");
  if ((o->mediator_model == DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC && !md_binary(mediator, n)) ||
      (o->outcome_model == DATAMUNGE_CAUSAL_MEDIATION_LOGISTIC && !md_binary(outcome, n)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_analysis: logistic models need 0/1 variables");
  if (!(o->confidence > 0 && o->confidence < 1) || o->quadrature_points == 0 ||
      o->control_value == o->treated_value || !isfinite(o->control_value) || !isfinite(o->treated_value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mediation_analysis: bad options");
  memset(&res, 0, sizeof res);
  memset(&t, 0, sizeof t);
  t.y = outcome;
  t.a = treatment;
  t.m = mediator;
  t.c = covariates;
  t.n = n;
  t.pc = pc;
  t.inter = o->interaction ? 1 : 0;
  t.pm = 2 + pc;
  t.py = 3 + t.inter + pc;
  t.o = o;
  if (pc > SIZE_MAX / 4 || (n && t.py > SIZE_MAX / sizeof(double) / 2 / n)) return md_oom();
  total_size = n * (t.pm + t.py) + 4 * n + t.py * t.py + t.pm + t.py;
  nodes = (double*)datamunge_calloc(o->quadrature_points, sizeof(double));
  weights = (double*)datamunge_calloc(o->quadrature_points, sizeof(double));
  block = (double*)datamunge_calloc(total_size ? total_size : 1, sizeof(double));
  rows = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  if (!nodes || !weights || !block || !rows) goto nomem;
  st = datamunge_stats_normal_gauss_hermite(o->quadrature_points, nodes, weights);
  if (st != DATAMUNGE_OK) goto done;
  t.nodes = nodes;
  t.weights = weights;
  t.xm = block;
  t.xy = t.xm + n * t.pm;
  t.rm = t.xy + n * t.py;
  t.ry = t.rm + n;
  t.reg.w = t.ry + n;
  t.reg.z = t.reg.w + n;
  t.reg.xtx = t.reg.z + n;
  t.bm = t.reg.xtx + t.py * t.py;
  t.by = t.bm + t.pm;
  for (i = 0; i < n; ++i) rows[i] = i;
  st = fit_models(&t, rows);
  if (st != DATAMUNGE_OK) goto done;
  mediation_formula(&t, rows, point);
  res.mediator_coefficients = (double*)datamunge_calloc(t.pm, sizeof(double));
  res.outcome_coefficients = (double*)datamunge_calloc(t.py, sizeof(double));
  if (!res.mediator_coefficients || !res.outcome_coefficients) goto nomem;
  memcpy(res.mediator_coefficients, t.bm, t.pm * sizeof(double));
  memcpy(res.outcome_coefficients, t.by, t.py * sizeof(double));
  res.n_mediator_coefficients = t.pm;
  res.n_outcome_coefficients = t.py;
  res.mediator_sigma = t.sm;
  if (o->bootstrap > 0) {
    datamunge_random_SplitMix64 engine;
    datamunge_random_Source rng;
    if (o->bootstrap > SIZE_MAX / sizeof(double) / 6) goto nomem;
    draws = (double*)datamunge_calloc(6 * o->bootstrap, sizeof(double));
    tmp = (double*)datamunge_calloc(o->bootstrap, sizeof(double));
    if (!draws || !tmp) goto nomem;
    datamunge_random_SplitMix64_seed(&engine, o->seed);
    rng = datamunge_random_SplitMix64_source(&engine);
    for (b = 0; b < o->bootstrap; ++b) {
      for (i = 0; i < n; ++i) {
        double u = 0;
        st = datamunge_random_uniform01(&rng, &u);
        if (st != DATAMUNGE_OK) goto done;
        rows[i] = (size_t)(u * (double)n) % n;
      }
      /* Any failed resample fit is counted and skipped, as the C++ catch of std::exception. */
      if (fit_models(&t, rows) != DATAMUNGE_OK) {
        ++res.bootstrap_failures;
        continue;
      }
      mediation_formula(&t, rows, e);
      for (k = 0; k < 6; ++k) draws[k * o->bootstrap + kept] = e[k];
      ++kept;
    }
    st = DATAMUNGE_OK;
  }
  summarise(point[0], draws ? draws : point, kept, tmp, o->confidence, &res.indirect_control);
  summarise(point[1], draws ? draws + o->bootstrap : point, kept, tmp, o->confidence, &res.indirect_treated);
  summarise(point[2], draws ? draws + 2 * o->bootstrap : point, kept, tmp, o->confidence, &res.direct_control);
  summarise(point[3], draws ? draws + 3 * o->bootstrap : point, kept, tmp, o->confidence, &res.direct_treated);
  summarise(point[4], draws ? draws + 4 * o->bootstrap : point, kept, tmp, o->confidence, &res.total);
  summarise(point[5], draws ? draws + 5 * o->bootstrap : point, kept, tmp, o->confidence, &res.proportion_mediated);
  *out = res;
  memset(&res, 0, sizeof res);
  goto done;
nomem:
  st = md_oom();
done:
  datamunge_causal_MediationResult_clear(&res);
  datamunge_free(nodes);
  datamunge_free(weights);
  datamunge_free(block);
  datamunge_free(rows);
  datamunge_free(draws);
  datamunge_free(tmp);
  return st;
}
