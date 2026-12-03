/** @file structural.c
 *  @brief State-space systems, Kalman filter and smoother passes, and the L-BFGS likelihood fit. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/lbfgs.h>
#include <datamunge/stats/structural.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_stats_StructuralModel Model;
#define LOCAL_LEVEL DATAMUNGE_STATS_STRUCTURAL_LOCAL_LEVEL
#define LOCAL_LINEAR_TREND DATAMUNGE_STATS_STRUCTURAL_LOCAL_LINEAR_TREND
#define BASIC_SEASONAL DATAMUNGE_STATS_STRUCTURAL_BASIC_SEASONAL

datamunge_stats_StructuralOptions datamunge_stats_StructuralOptions_default(void) {
  datamunge_stats_StructuralOptions o;
  o.model = LOCAL_LEVEL;
  o.period = 0;
  o.max_iterations = 1000;
  return o;
}

void datamunge_stats_StructuralFit_clear(datamunge_stats_StructuralFit* fit) {
  if (!fit) return;
  datamunge_free(fit->standardized_residuals);
  datamunge_free(fit->filtered);
  datamunge_free(fit->smoothed);
  datamunge_free(fit->final_state);
  datamunge_free(fit->final_covariance);
  memset(fit, 0, sizeof *fit);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "structural: out of memory");
}

/** @brief Number of free state variances: 1, 2 or 3. */
static size_t state_variances(Model model) {
  return model == LOCAL_LEVEL ? 1 : (model == LOCAL_LINEAR_TREND ? 2 : 3);
}

/** @brief State dimension of a model. */
static size_t state_size(Model model, size_t period) {
  return model == LOCAL_LEVEL ? 1 : model == LOCAL_LINEAR_TREND ? 2 : period + 1;
}

/** @brief Time-invariant system y = Z'a + e, a' = T a + eta (storage owned by the caller). */
typedef struct System {
  size_t m;
  double* z;  /* m */
  double* t;  /* m x m */
  double* v;  /* m x m */
  double h;
  double* a0; /* m */
  double prior;
} System;

/** @brief Fills R's makeLevel / makeTrend / makeBSM system with the given variances. */
static void build(System* s, Model model, double first, double prior, const double* variances) {
  const size_t m = s->m, k = state_variances(model);
  size_t i, j;
  memset(s->z, 0, m * sizeof(double));
  memset(s->t, 0, m * m * sizeof(double));
  memset(s->v, 0, m * m * sizeof(double));
  memset(s->a0, 0, m * sizeof(double));
  s->z[0] = 1;
  s->t[0] = 1;
  if (m >= 2) {
    s->t[1] = 1;
    s->t[m + 1] = 1;
  }
  if (model == BASIC_SEASONAL) {
    s->z[2] = 1;
    for (j = 2; j < m; ++j) s->t[2 * m + j] = -1;
    for (j = 2; j + 1 < m; ++j) s->t[(j + 1) * m + j] = 1;
  }
  for (i = 0; i < k; ++i) s->v[i * m + i] = variances[i];
  s->h = variances[k];
  s->a0[0] = first;
  s->prior = prior;
}

/** @brief Per-step storage of a kept pass (all NULL for a likelihood-only pass). */
typedef struct Kept {
  double* std_resid;     /* n */
  double* filtered;      /* n x m */
  double* predicted;     /* n x m */
  double* predicted_cov; /* n x m x m */
  double* mvec;          /* n x m */
  double* gain;          /* n */
  double* innovation;    /* n */
} Kept;

/** @brief Filter workspace: a, anew, M (m each) and P, Pnew, mm (m x m each). */
typedef struct Work {
  double *a, *anew, *M, *P, *Pnew, *mm;
} Work;

/** @brief Sums of the forward recursion. */
typedef struct Pass {
  double ssq;
  double sumlog;
  size_t used;
} Pass;

/** @brief R's KalmanLike / KalmanRun forward recursion; final state in w->a, w->P. */
static Pass filter(const double* y, size_t n, const System* s, Work* w, const Kept* keep) {
  const size_t m = s->m;
  size_t l, i, j, k;
  Pass out = {0, 0, 0};
  memcpy(w->a, s->a0, m * sizeof(double));
  for (i = 0; i < m * m; ++i) w->P[i] = s->prior;
  for (l = 0; l < n; ++l) {
    for (i = 0; i < m; ++i) {
      double tmp = 0;
      for (k = 0; k < m; ++k) tmp += s->t[i * m + k] * w->a[k];
      w->anew[i] = tmp;
    }
    for (i = 0; i < m; ++i)
      for (j = 0; j < m; ++j) {
        double tmp = 0;
        for (k = 0; k < m; ++k) tmp += s->t[i * m + k] * w->P[k * m + j];
        w->mm[i * m + j] = tmp;
      }
    for (i = 0; i < m; ++i)
      for (j = 0; j < m; ++j) {
        double tmp = s->v[i * m + j];
        for (k = 0; k < m; ++k) tmp += w->mm[i * m + k] * s->t[j * m + k];
        w->Pnew[i * m + j] = tmp;
      }
    if (keep) {
      memcpy(keep->predicted + l * m, w->anew, m * sizeof(double));
      memcpy(keep->predicted_cov + l * m * m, w->Pnew, m * m * sizeof(double));
    }
    if (!isnan(y[l])) {
      double resid = y[l], gain = s->h;
      ++out.used;
      for (i = 0; i < m; ++i) resid -= s->z[i] * w->anew[i];
      for (i = 0; i < m; ++i) {
        double tmp = 0;
        for (k = 0; k < m; ++k) tmp += w->Pnew[i * m + k] * s->z[k];
        w->M[i] = tmp;
        gain += s->z[i] * w->M[i];
      }
      out.ssq += resid * resid / gain;
      out.sumlog += log(gain);
      for (i = 0; i < m; ++i) w->a[i] = w->anew[i] + w->M[i] * resid / gain;
      for (i = 0; i < m; ++i)
        for (j = 0; j < m; ++j) w->P[i * m + j] = w->Pnew[i * m + j] - w->M[i] * w->M[j] / gain;
      if (keep) {
        keep->std_resid[l] = resid / sqrt(gain);
        memcpy(keep->mvec + l * m, w->M, m * sizeof(double));
        keep->gain[l] = gain;
        keep->innovation[l] = resid;
      }
    } else {
      memcpy(w->a, w->anew, m * sizeof(double));
      memcpy(w->P, w->Pnew, m * m * sizeof(double));
      if (keep) {
        keep->std_resid[l] = NAN;
        memset(keep->mvec + l * m, 0, m * sizeof(double));
        keep->gain[l] = NAN;
        keep->innovation[l] = NAN;
      }
    }
    if (keep) memcpy(keep->filtered + l * m, w->a, m * sizeof(double));
  }
  return out;
}

/** @brief R's KalmanSmooth backward pass into @p at (n x m), using r (n x m) and mm, L (m x m) workspace. */
static void smooth(const Kept* pass, size_t n, const System* s, double* at, double* r, double* mm, double* L) {
  const size_t m = s->m;
  size_t l, i, j, k;
  memcpy(at, pass->predicted, n * m * sizeof(double));
  memset(r, 0, n * m * sizeof(double));
  for (l = n; l-- > 0;) {
    double gn = 0;
    if (!isnan(pass->gain[l])) {
      gn = 1 / pass->gain[l];
      for (i = 0; i < m; ++i) r[l * m + i] = s->z[i] * pass->innovation[l] * gn;
    }
    if (l + 1 < n) {
      for (i = 0; i < m; ++i)
        for (j = 0; j < m; ++j) mm[i * m + j] = (i == j ? 1.0 : 0.0) - pass->mvec[l * m + i] * s->z[j] * gn;
      for (i = 0; i < m; ++i)
        for (j = 0; j < m; ++j) {
          double tmp = 0;
          for (k = 0; k < m; ++k) tmp += s->t[i * m + k] * mm[k * m + j];
          L[i * m + j] = tmp;
        }
      for (i = 0; i < m; ++i) {
        double tmp = 0;
        for (j = 0; j < m; ++j) tmp += L[j * m + i] * r[(l + 1) * m + j];
        r[l * m + i] += tmp;
      }
    }
    for (i = 0; i < m; ++i) {
      double tmp = 0;
      for (j = 0; j < m; ++j) tmp += pass->predicted_cov[l * m * m + i * m + j] * r[l * m + j];
      at[l * m + i] += tmp;
    }
  }
}

/** @brief Optimizer objective over coordinates x with variances x^2 var(y)/100. */
typedef struct Objective {
  const double* y;
  size_t n;
  Model model;
  double scale;
  System system;
  Work work;
  double* variances; /* k */
  double* point;     /* k */
  double* gradient;  /* k */
} Objective;

static void variances_of(const Objective* o, const double* x, size_t k, double* v) {
  size_t i;
  for (i = 0; i < k; ++i) v[i] = x[i] * x[i] * o->scale;
}

/** @brief Scaled negative log likelihood (1000 when every variance vanishes, 1e10 when nonfinite). */
static double objective_value(Objective* o, const double* x, size_t k) {
  size_t i;
  int all_zero = 1;
  Pass pass;
  double value;
  variances_of(o, x, k, o->variances);
  for (i = 0; i < k && all_zero; ++i) all_zero = o->variances[i] == 0;
  if (all_zero) return 1000;
  build(&o->system, o->model, o->y[0], 1e6 * o->scale, o->variances);
  pass = filter(o->y, o->n, &o->system, &o->work, NULL);
  value = .5 * (pass.ssq + pass.sumlog) / (double)pass.used;
  return isfinite(value) ? value : 1e10;
}

/** @brief Central-difference gradient into o->gradient. */
static void objective_gradient(Objective* o, const double* x, size_t k) {
  size_t i;
  memcpy(o->point, x, k * sizeof(double));
  for (i = 0; i < k; ++i) {
    const double a = fabs(x[i]);
    const double h = 1e-6 * (1.0 < a ? a : 1.0);
    double up, down;
    o->point[i] = x[i] + h;
    up = objective_value(o, o->point, k);
    o->point[i] = x[i] - h;
    down = objective_value(o, o->point, k);
    o->point[i] = x[i];
    o->gradient[i] = (up - down) / (2 * h);
  }
}

static datamunge_status evaluate_cb(void* self, const double* x, size_t n, double* value) {
  *value = objective_value((Objective*)self, x, n);
  return DATAMUNGE_OK;
}

static datamunge_status gradient_cb(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Objective* o = (Objective*)self;
  objective_gradient(o, x, n);
  *out = o->gradient;
  *size = n;
  return DATAMUNGE_OK;
}

/** @brief Allocates system and filter storage for dimension m (one block, freed through s->z). */
static double* alloc_system(System* s, Work* w, size_t m) {
  double* block;
  if (m > SIZE_MAX / sizeof(double) / 8 / (m + 1)) return NULL;
  block = (double*)datamunge_calloc(5 * m * m + 6 * m, sizeof(double));
  if (!block) return NULL;
  s->m = m;
  s->z = block;
  s->a0 = s->z + m;
  s->t = s->a0 + m;
  s->v = s->t + m * m;
  w->a = s->v + m * m;
  w->anew = w->a + m;
  w->M = w->anew + m;
  w->P = w->M + m;
  w->Pnew = w->P + m * m;
  w->mm = w->Pnew + m * m;
  return block;
}

datamunge_status datamunge_stats_fit_structural(const double* y, size_t n,
                                                const datamunge_stats_StructuralOptions* options,
                                                datamunge_stats_StructuralFit* fit) {
  const datamunge_stats_StructuralOptions defaults = datamunge_stats_StructuralOptions_default();
  const datamunge_stats_StructuralOptions* opt = options ? options : &defaults;
  size_t observed = 0, i, j, period, k, m, c;
  double mean = 0, var = 0, scale, largest = 0, x[4] = {1, 1, 1, 1}, v[4], value = 0;
  Objective o;
  double* block = NULL;
  double *kept_block = NULL, *at = NULL;
  Kept keep;
  Pass pass;
  datamunge_optim_LBFGSOptions controls;
  datamunge_optim_DifferentiableFunction fn;
  datamunge_stats_StructuralFit result;
  datamunge_status status;
  memset(fit, 0, sizeof *fit);
  if (n == 0 || isnan(y[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_structural: the first value must be observed");
  for (i = 0; i < n; ++i) {
    if (isinf(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_structural: values must be finite or NaN");
    if (!isnan(y[i])) {
      ++observed;
      mean += y[i];
    }
  }
  if (observed < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_structural: need at least three observed values");
  mean /= (double)observed;
  for (i = 0; i < n; ++i)
    if (!isnan(y[i])) var += (y[i] - mean) * (y[i] - mean);
  var /= (double)(observed - 1);
  if (!(var > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_structural: series is constant");
  period = opt->model == BASIC_SEASONAL ? opt->period : 0;
  if (opt->model == BASIC_SEASONAL && period < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_structural: the basic structural model needs period >= 2");
  scale = var / 100;
  k = state_variances(opt->model) + 1;
  m = state_size(opt->model, period);
  c = state_variances(opt->model);

  memset(&o, 0, sizeof o);
  o.y = y;
  o.n = n;
  o.model = opt->model;
  o.scale = scale;
  o.variances = v;
  block = alloc_system(&o.system, &o.work, m);
  if (!block) return no_memory();
  {
    double point[4], gradient[4];
    o.point = point;
    o.gradient = gradient;
    controls = datamunge_optim_LBFGSOptions_default();
    controls.max_iterations = opt->max_iterations;
    controls.tolerance = 1e-10;
    fn.self = &o;
    fn.evaluate = evaluate_cb;
    fn.gradient = gradient_cb;
    status = datamunge_optim_LBFGS_optimize(&controls, &fn, x, k, &value);
    if (status != DATAMUNGE_OK) {
      datamunge_free(block);
      return status;
    }
    objective_gradient(&o, x, k);
    for (i = 0; i < k; ++i) {
      const double a = fabs(gradient[i]);
      largest = largest < a ? a : largest;
    }
  }
  memset(&result, 0, sizeof result);
  result.model = opt->model;
  result.period = period;
  result.converged = largest < 1e-5;
  variances_of(&o, x, k, v);
  result.level_variance = v[0];
  if (k >= 3) result.slope_variance = v[1];
  if (k >= 4) result.seasonal_variance = v[2];
  result.irregular_variance = v[k - 1];
  build(&o.system, opt->model, y[0], 1e6 * scale, v);

  if (n > SIZE_MAX / sizeof(double) / (m * m + 5 * m + 8) - 1) {
    datamunge_free(block);
    return no_memory();
  }
  kept_block = (double*)datamunge_alloc((n * (m * m + 5 * m + 3) + 2 * m * m) * sizeof(double));
  result.standardized_residuals = (double*)datamunge_alloc(n * sizeof(double));
  result.filtered = (double*)datamunge_alloc(n * c * sizeof(double));
  result.smoothed = (double*)datamunge_alloc(n * c * sizeof(double));
  result.final_state = (double*)datamunge_alloc(m * sizeof(double));
  result.final_covariance = (double*)datamunge_alloc(m * m * sizeof(double));
  if (!kept_block || !result.standardized_residuals || !result.filtered || !result.smoothed || !result.final_state ||
      !result.final_covariance) {
    datamunge_free(kept_block);
    datamunge_free(block);
    datamunge_stats_StructuralFit_clear(&result);
    return no_memory();
  }
  keep.std_resid = result.standardized_residuals;
  keep.gain = kept_block;
  keep.innovation = keep.gain + n;
  keep.filtered = keep.innovation + n;
  keep.predicted = keep.filtered + n * m;
  keep.mvec = keep.predicted + n * m;
  keep.predicted_cov = keep.mvec + n * m;
  at = keep.predicted_cov + n * m * m;
  pass = filter(y, n, &o.system, &o.work, &keep);
  result.log_likelihood =
      -.5 * (pass.ssq + pass.sumlog) - .5 * (double)observed * log(2 * 3.141592653589793238462643383279502884);
  {
    double* r = at + n * m;
    double* mm = r + n * m;
    double* L = mm + m * m;
    smooth(&keep, n, &o.system, at, r, mm, L);
  }
  for (i = 0; i < n; ++i)
    for (j = 0; j < c; ++j) {
      result.filtered[i * c + j] = keep.filtered[i * m + j];
      result.smoothed[i * c + j] = at[i * m + j];
    }
  memcpy(result.final_state, o.work.a, m * sizeof(double));
  memcpy(result.final_covariance, o.work.P, m * m * sizeof(double));
  result.n = n;
  result.components = c;
  result.state_size = m;
  datamunge_free(kept_block);
  datamunge_free(block);
  *fit = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_forecast_structural(const datamunge_stats_StructuralFit* fit, size_t horizon,
                                                     double* mean, double* standard_error) {
  double variances[4];
  size_t count = 0, m, h, i, j, k;
  System s;
  Work w;
  double* block;
  if (horizon == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_structural: horizon must be positive");
  m = state_size(fit->model, fit->period);
  if (fit->state_size != m || (fit->model == BASIC_SEASONAL && m < 3) || !fit->final_state ||
      !fit->final_covariance)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_structural: the final state does not match the model");
  variances[count++] = fit->level_variance;
  if (fit->model != LOCAL_LEVEL) variances[count++] = fit->slope_variance;
  if (fit->model == BASIC_SEASONAL) variances[count++] = fit->seasonal_variance;
  variances[count++] = fit->irregular_variance;
  block = alloc_system(&s, &w, m);
  if (!block) return no_memory();
  build(&s, fit->model, 0, 0, variances);
  memcpy(w.a, fit->final_state, m * sizeof(double));
  memcpy(w.P, fit->final_covariance, m * m * sizeof(double));
  for (h = 0; h < horizon; ++h) {
    double fc = 0, var = s.h;
    for (i = 0; i < m; ++i) {
      double tmp = 0;
      for (k = 0; k < m; ++k) tmp += s.t[i * m + k] * w.a[k];
      w.anew[i] = tmp;
      fc += tmp * s.z[i];
    }
    memcpy(w.a, w.anew, m * sizeof(double));
    for (i = 0; i < m; ++i)
      for (j = 0; j < m; ++j) {
        double tmp = 0;
        for (k = 0; k < m; ++k) tmp += s.t[i * m + k] * w.P[k * m + j];
        w.mm[i * m + j] = tmp;
      }
    for (i = 0; i < m; ++i)
      for (j = 0; j < m; ++j) {
        double tmp = s.v[i * m + j];
        for (k = 0; k < m; ++k) tmp += w.mm[i * m + k] * s.t[j * m + k];
        w.Pnew[i * m + j] = tmp;
      }
    memcpy(w.P, w.Pnew, m * m * sizeof(double));
    for (i = 0; i < m; ++i)
      for (j = 0; j < m; ++j) var += s.z[i] * s.z[j] * w.P[i * m + j];
    mean[h] = fc;
    standard_error[h] = sqrt(var);
  }
  datamunge_free(block);
  return DATAMUNGE_OK;
}
