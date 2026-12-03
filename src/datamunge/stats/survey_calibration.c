/** @file survey_calibration.c
 *  @brief Calibration by damped Newton on the dual and raking by iterative proportional fitting. */
#include <datamunge/stats/survey_calibration.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static double maxd(double a, double b) { return a < b ? b : a; }

static double adjustment(datamunge_stats_CalibrationDistance distance, double u, double lower, double upper,
                         double* derivative) {
  switch (distance) {
  case DATAMUNGE_STATS_CALIBRATION_LINEAR:
    *derivative = (u + 1 < upper && u + 1 > lower) ? 1.0 : 0.0;
    return clampd(u + 1, lower, upper);
  case DATAMUNGE_STATS_CALIBRATION_RAKING: {
    const double e = exp(u);
    *derivative = (u < upper - 1 && u > lower - 1) ? e : 0.0;
    return clampd(e, lower, upper);
  }
  case DATAMUNGE_STATS_CALIBRATION_LOGIT:
  default: {
    const double a = (upper - lower) / ((upper - 1) * (1 - lower));
    const double e = exp(a * u);
    const double den = upper - 1 + (1 - lower) * e;
    const double g = (lower * (upper - 1) + upper * (1 - lower) * e) / den;
    *derivative = upper * (1 - lower) * e * a / den - g * (1 - lower) * e * a / den;
    return g;
  }
  }
}

static double softplus(double x) { return x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)); }

static double antiderivative(datamunge_stats_CalibrationDistance distance, double u, double lower, double upper) {
  switch (distance) {
  case DATAMUNGE_STATS_CALIBRATION_LINEAR: {
    const double knot = u >= 0 ? upper - 1 : lower - 1, bound = u >= 0 ? upper : lower;
    if (fabs(u) <= fabs(knot)) return u + u * u / 2;
    return knot + knot * knot / 2 + bound * (u - knot);
  }
  case DATAMUNGE_STATS_CALIBRATION_RAKING: {
    const double bound = u >= 0 ? upper : lower;
    const double knot = bound > 0 ? log(bound) : -INFINITY;
    if (u >= 0 ? u <= knot : u >= knot) return expm1(u);
    return bound - 1 + bound * (u - knot);
  }
  case DATAMUNGE_STATS_CALIBRATION_LOGIT: {
    const double a = (upper - lower) / ((upper - 1) * (1 - lower));
    const double c = log((1 - lower) / (upper - 1));
    return lower * u + (upper - lower) / a * (softplus(a * u + c) - softplus(c));
  }
  }
  return 0;
}

datamunge_stats_CalibrationOptions datamunge_stats_CalibrationOptions_default(void) {
  datamunge_stats_CalibrationOptions o = {DATAMUNGE_STATS_CALIBRATION_LINEAR, -INFINITY, INFINITY, 1e-9, 50};
  return o;
}

datamunge_stats_RakingOptions datamunge_stats_RakingOptions_default(void) {
  datamunge_stats_RakingOptions o = {1e-10, 1000};
  return o;
}

void datamunge_stats_CalibrationResult_clear(datamunge_stats_CalibrationResult* r) {
  if (!r) return;
  datamunge_free(r->weights);
  datamunge_free(r->g);
  datamunge_free(r->achieved);
  datamunge_free(r->residual);
  memset(r, 0, sizeof *r);
}

static datamunge_status allocate_result(datamunge_stats_CalibrationResult* r, size_t n, size_t k) {
  r->n = n;
  r->constraints = k;
  r->weights = (double*)datamunge_calloc(n, sizeof(double));
  r->g = (double*)datamunge_calloc(n, sizeof(double));
  r->achieved = (double*)datamunge_calloc(k ? k : 1, sizeof(double));
  r->residual = (double*)datamunge_calloc(k ? k : 1, sizeof(double));
  if (!r->weights || !r->g || !r->achieved || !r->residual)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "survey calibration: out of memory");
  return DATAMUNGE_OK;
}

typedef struct {
  const double* weights;
  datamunge_cmat_f64 aux;
  const double* targets;
  const datamunge_stats_CalibrationOptions* o;
  size_t n, p;
  double *g, *deriv;
} Problem;

static int update(const Problem* P, const double* l) {
  int finite = 1;
  for (size_t i = 0; i < P->n; ++i) {
    double u = 0;
    for (size_t a = 0; a < P->p; ++a) u += AT(P->aux, i, a) * l[a];
    P->g[i] = adjustment(P->o->distance, u, P->o->lower, P->o->upper, &P->deriv[i]);
    finite = finite && isfinite(P->g[i]) && isfinite(P->deriv[i]);
  }
  return finite;
}

static void misfit(const Problem* P, double* m) {
  for (size_t a = 0; a < P->p; ++a) m[a] = P->targets[a];
  for (size_t i = 0; i < P->n; ++i)
    for (size_t a = 0; a < P->p; ++a) m[a] -= P->weights[i] * P->g[i] * AT(P->aux, i, a);
}

static double relative(const Problem* P, const double* m) {
  double worst = 0;
  for (size_t a = 0; a < P->p; ++a) worst = maxd(worst, fabs(m[a]) / (1 + fabs(P->targets[a])));
  return worst;
}

static double dual(const Problem* P, const double* l) {
  double s = 0;
  for (size_t i = 0; i < P->n; ++i) {
    double u = 0;
    for (size_t a = 0; a < P->p; ++a) u += AT(P->aux, i, a) * l[a];
    s += P->weights[i] * antiderivative(P->o->distance, u, P->o->lower, P->o->upper);
  }
  for (size_t a = 0; a < P->p; ++a) s -= l[a] * P->targets[a];
  return s;
}

datamunge_status datamunge_stats_calibrate_weights(const double* weights, size_t n, datamunge_cmat_f64 auxiliary,
                                                   const double* targets, size_t p,
                                                   const datamunge_stats_CalibrationOptions* options,
                                                   datamunge_stats_CalibrationResult* r) {
  memset(r, 0, sizeof *r);
  const datamunge_stats_CalibrationOptions defaults = datamunge_stats_CalibrationOptions_default();
  const datamunge_stats_CalibrationOptions* o = options ? options : &defaults;
  if (n == 0 || auxiliary.rows != n || auxiliary.cols == 0 || p != auxiliary.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "calibrate_weights: need one auxiliary row per weight and one target per column");
  if (o->distance != DATAMUNGE_STATS_CALIBRATION_LINEAR && o->distance != DATAMUNGE_STATS_CALIBRATION_RAKING &&
      o->distance != DATAMUNGE_STATS_CALIBRATION_LOGIT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: unknown distance");
  if (!(o->lower < 1 && o->upper > 1) || isnan(o->lower) || isnan(o->upper))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: bounds must satisfy lower < 1 < upper");
  if (o->distance == DATAMUNGE_STATS_CALIBRATION_LOGIT && !(isfinite(o->lower) && isfinite(o->upper)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: logit calibration needs finite bounds");
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(weights[i]) || weights[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: weights must be finite and positive");
    for (size_t a = 0; a < p; ++a)
      if (!isfinite(AT(auxiliary, i, a)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: auxiliary values must be finite");
  }
  for (size_t a = 0; a < p; ++a)
    if (!isfinite(targets[a]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibrate_weights: targets must be finite");

  datamunge_status st = DATAMUNGE_OK;
  double* lambda = (double*)datamunge_calloc(p, sizeof(double));
  double* g = (double*)datamunge_calloc(n, sizeof(double));
  double* deriv = (double*)datamunge_calloc(n, sizeof(double));
  double* m = (double*)datamunge_calloc(p, sizeof(double));
  double* trial = (double*)datamunge_calloc(p, sizeof(double));
  double* jacobian = (double*)datamunge_calloc(p * p, sizeof(double));
  double* damped = (double*)datamunge_calloc(p * p, sizeof(double));
  double* L = (double*)datamunge_calloc(p * p, sizeof(double));
  double* scale = (double*)datamunge_calloc(p, sizeof(double));
  double* rhs = (double*)datamunge_calloc(p, sizeof(double));
  double* step = (double*)datamunge_calloc(p, sizeof(double));
  double* candidate = (double*)datamunge_calloc(p, sizeof(double));
  if (!lambda || !g || !deriv || !m || !trial || !jacobian || !damped || !L || !scale || !rhs || !step ||
      !candidate) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "survey calibration: out of memory");
    goto done;
  }
  Problem P = {weights, auxiliary, targets, o, n, p, g, deriv};
  for (size_t i = 0; i < n; ++i) g[i] = deriv[i] = 1.0;
  (void)update(&P, lambda);
  misfit(&P, m);
  while (relative(&P, m) >= o->tolerance && r->iterations < o->max_iterations) {
    for (size_t k = 0; k < p * p; ++k) jacobian[k] = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b <= a; ++b)
          jacobian[a * p + b] += weights[i] * deriv[i] * AT(auxiliary, i, a) * AT(auxiliary, i, b);
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < a; ++b) jacobian[b * p + a] = jacobian[a * p + b];
    for (size_t a = 0; a < p; ++a) {
      double reference = 0;
      for (size_t i = 0; i < n; ++i) reference += weights[i] * AT(auxiliary, i, a) * AT(auxiliary, i, a);
      if (!(reference > 0)) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "calibrate_weights: an auxiliary column is identically zero");
        goto done;
      }
      scale[a] = 1 / sqrt(maxd(jacobian[a * p + a], 1e-12 * reference));
    }
    for (size_t a = 0; a < p; ++a) {
      rhs[a] = scale[a] * m[a];
      for (size_t b = 0; b < p; ++b) jacobian[a * p + b] *= scale[a] * scale[b];
    }
    int have_step = 0;
    for (double damping = 0;; damping = damping == 0 ? 1e-10 : damping * 10) {
      memcpy(damped, jacobian, p * p * sizeof(double));
      for (size_t a = 0; a < p; ++a) damped[a * p + a] += damping;
      int ok = 0;
      if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(damped, p, p), datamunge_mat_f64_of(L, p, p),
                                              &ok)) != DATAMUNGE_OK)
        goto done;
      if (ok) {
        if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                                   datamunge_cvec_f64_of(rhs, p),
                                                                   datamunge_vec_f64_of(step, p))) != DATAMUNGE_OK)
          goto done;
        have_step = 1;
        break;
      }
      if (r->iterations == 0) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "calibrate_weights: singular constraint matrix (linearly dependent columns)");
        goto done;
      }
      if (damping > 1e10) break;
    }
    if (!have_step) break;
    for (size_t a = 0; a < p; ++a) step[a] *= scale[a];
    const double before = dual(&P, lambda), before_misfit = relative(&P, m);
    double slope = 0;
    for (size_t a = 0; a < p; ++a) slope -= m[a] * step[a];
    double t = 1;
    int accepted = 0;
    for (int halving = 0; halving <= 60 && !accepted; ++halving, t /= 2) {
      for (size_t a = 0; a < p; ++a) candidate[a] = lambda[a] + t * step[a];
      if (!update(&P, candidate)) continue;
      misfit(&P, trial);
      const double value = dual(&P, candidate);
      const int rounding = fabs(t * slope) < 1e-12 * (1 + fabs(before));
      accepted = (isfinite(value) && value <= before + 1e-4 * t * slope) ||
                 (rounding && relative(&P, trial) < before_misfit);
    }
    if (!accepted) {
      (void)update(&P, lambda);
      break;
    }
    memcpy(lambda, candidate, p * sizeof(double));
    memcpy(m, trial, p * sizeof(double));
    ++r->iterations;
  }
  r->max_relative_residual = relative(&P, m);
  r->converged = r->max_relative_residual < o->tolerance;
  {
    const size_t iterations = r->iterations;
    const double worst = r->max_relative_residual;
    const int converged = r->converged;
    if ((st = allocate_result(r, n, p)) != DATAMUNGE_OK) goto done;
    r->iterations = iterations;
    r->max_relative_residual = worst;
    r->converged = converged;
  }
  for (size_t i = 0; i < n; ++i) {
    r->g[i] = g[i];
    r->weights[i] = weights[i] * g[i];
  }
  for (size_t a = 0; a < p; ++a) {
    r->achieved[a] = targets[a] - m[a];
    r->residual[a] = -m[a];
  }
done:
  datamunge_free(lambda);
  datamunge_free(g);
  datamunge_free(deriv);
  datamunge_free(m);
  datamunge_free(trial);
  datamunge_free(jacobian);
  datamunge_free(damped);
  datamunge_free(L);
  datamunge_free(scale);
  datamunge_free(rhs);
  datamunge_free(step);
  datamunge_free(candidate);
  if (st != DATAMUNGE_OK) datamunge_stats_CalibrationResult_clear(r);
  return st;
}

static void margin_sums(const datamunge_stats_RakingMargin* margin, const double* w, size_t n, double* s) {
  for (size_t c = 0; c < margin->totals_size; ++c) s[c] = 0.0;
  for (size_t i = 0; i < n; ++i) s[margin->categories[i]] += w[i];
}

static double worst_error(const datamunge_stats_RakingMargin* margins, size_t count, const double* w, size_t n,
                          double* s) {
  double worst = 0;
  for (size_t k = 0; k < count; ++k) {
    margin_sums(&margins[k], w, n, s);
    for (size_t c = 0; c < margins[k].totals_size; ++c)
      worst = maxd(worst, fabs(s[c] - margins[k].totals[c]) / (1 + fabs(margins[k].totals[c])));
  }
  return worst;
}

datamunge_status datamunge_stats_rake_weights(const double* weights, size_t n,
                                              const datamunge_stats_RakingMargin* margins, size_t margin_count,
                                              const datamunge_stats_RakingOptions* options,
                                              datamunge_stats_CalibrationResult* r) {
  memset(r, 0, sizeof *r);
  const datamunge_stats_RakingOptions defaults = datamunge_stats_RakingOptions_default();
  const datamunge_stats_RakingOptions* o = options ? options : &defaults;
  if (n == 0 || margin_count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rake_weights: need weights and at least one margin");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(weights[i]) || weights[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rake_weights: weights must be finite and positive");
  size_t widest = 0, constraints = 0;
  for (size_t k = 0; k < margin_count; ++k) {
    widest = widest < margins[k].totals_size ? margins[k].totals_size : widest;
    constraints += margins[k].totals_size;
  }
  unsigned char* present = (unsigned char*)datamunge_calloc(widest ? widest : 1, 1);
  double* s = (double*)datamunge_calloc(widest ? widest : 1, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!present || !s) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "survey calibration: out of memory");
    goto done;
  }
  {
    double grand = -1;
    for (size_t k = 0; k < margin_count; ++k) {
      const datamunge_stats_RakingMargin* margin = &margins[k];
      if (margin->categories_size != n || margin->totals_size == 0) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "rake_weights: each margin needs a category per unit and category totals");
        goto done;
      }
      double sum = 0;
      memset(present, 0, margin->totals_size);
      for (size_t i = 0; i < n; ++i) {
        const size_t c = margin->categories[i];
        if (c >= margin->totals_size) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rake_weights: category index out of range");
          goto done;
        }
        present[c] = 1;
      }
      for (size_t c = 0; c < margin->totals_size; ++c) {
        if (!isfinite(margin->totals[c]) || margin->totals[c] < 0 || (margin->totals[c] > 0 && !present[c])) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "rake_weights: totals must be nonnegative, and positive only for sampled categories");
          goto done;
        }
        sum += margin->totals[c];
      }
      if (grand >= 0 && fabs(sum - grand) > 1e-9 * maxd(1.0, grand)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rake_weights: margins must have the same grand total");
        goto done;
      }
      grand = sum;
    }
  }
  if ((st = allocate_result(r, n, constraints)) != DATAMUNGE_OK) goto done;
  memcpy(r->weights, weights, n * sizeof(double));
  while (worst_error(margins, margin_count, r->weights, n, s) >= o->tolerance && r->iterations < o->max_iterations) {
    for (size_t k = 0; k < margin_count; ++k) {
      margin_sums(&margins[k], r->weights, n, s);
      for (size_t i = 0; i < n; ++i) {
        const size_t c = margins[k].categories[i];
        r->weights[i] *= margins[k].totals[c] / s[c];
      }
    }
    ++r->iterations;
  }
  r->max_relative_residual = worst_error(margins, margin_count, r->weights, n, s);
  r->converged = r->max_relative_residual < o->tolerance;
  for (size_t i = 0; i < n; ++i) r->g[i] = r->weights[i] / weights[i];
  {
    size_t j = 0;
    for (size_t k = 0; k < margin_count; ++k) {
      margin_sums(&margins[k], r->weights, n, s);
      for (size_t c = 0; c < margins[k].totals_size; ++c, ++j) {
        r->achieved[j] = s[c];
        r->residual[j] = s[c] - margins[k].totals[c];
      }
    }
  }
done:
  datamunge_free(present);
  datamunge_free(s);
  if (st != DATAMUNGE_OK) datamunge_stats_CalibrationResult_clear(r);
  return st;
}
