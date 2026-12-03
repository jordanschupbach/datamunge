/** @file slice_sampling.c
 *  @brief Stepping-out / shrinkage slice updates and elliptical slice updates. */
#include <datamunge/bayes/slice_sampling.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Largest representable state coordinate or scalar endpoint. */
#define STATE_LIMIT DBL_MAX

datamunge_bayes_SliceOptions datamunge_bayes_SliceOptions_default(void) {
  datamunge_bayes_SliceOptions o;
  o.width = 1.0;
  o.max_intervals = 100;
  o.max_proposals = 1000;
  return o;
}

/** @brief Accepts negative infinity; rejects NaN and positive infinity. */
static datamunge_status checked_log_value(double value) {
  if (isnan(value) || value == INFINITY)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "slice sampling: log callback returned NaN or positive infinity");
  return DATAMUNGE_OK;
}

/** @brief Clips a widened endpoint to the representable states. */
static double finite_endpoint(long double endpoint) {
  const long double lo = -(long double)STATE_LIMIT, hi = (long double)STATE_LIMIT;
  const long double t = endpoint < lo ? lo : endpoint;
  return (double)(hi < t ? hi : t);
}

/** @brief Slice membership through a widened log-density difference. */
static int in_slice(double value, double current_log, double log_drop) {
  return isfinite(value) && (long double)current_log - value <= log_drop;
}

/** @brief Checked scalar log density. */
static datamunge_status evaluate1(datamunge_bayes_SliceLogDensityFn f, void* context, double x, double* out) {
  DATAMUNGE_TRY(f(context, x, out));
  return checked_log_value(*out);
}

datamunge_status datamunge_bayes_univariate_slice_step(datamunge_bayes_SliceLogDensityFn log_density, void* context,
                                                       double current, datamunge_random_Source* rng,
                                                       const datamunge_bayes_SliceOptions* options, double* out) {
  const datamunge_bayes_SliceOptions defaults = datamunge_bayes_SliceOptions_default();
  const datamunge_bayes_SliceOptions* o = options ? options : &defaults;
  double current_log = 0, log_drop = 0, u = 0, lower, upper, value = 0;
  uint64_t left_budget = 0;
  long double offset;
  size_t i, right_budget;
  if (!log_density || !isfinite(current) || !isfinite(o->width) || o->width <= 0 || o->max_intervals == 0 ||
      o->max_proposals == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "univariate_slice_step: invalid callback, current state or options");
  DATAMUNGE_TRY(evaluate1(log_density, context, current, &current_log));
  if (!isfinite(current_log))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "univariate_slice_step: current state must have positive density");
  DATAMUNGE_TRY(datamunge_random_exponential(rng, 1.0, &log_drop));
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  offset = (long double)o->width * u;
  lower = finite_endpoint((long double)current - offset);
  upper = finite_endpoint((long double)current + (o->width - offset));
  if (o->max_intervals > 1) DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, o->max_intervals - 1, &left_budget));
  for (i = 0; i < left_budget; ++i) {
    const double next = finite_endpoint((long double)lower - o->width);
    if (next == lower) break;
    DATAMUNGE_TRY(evaluate1(log_density, context, lower, &value));
    if (!in_slice(value, current_log, log_drop)) break;
    lower = next;
  }
  right_budget = o->max_intervals - 1 - (size_t)left_budget;
  for (i = 0; i < right_budget; ++i) {
    const double next = finite_endpoint((long double)upper + o->width);
    if (next == upper) break;
    DATAMUNGE_TRY(evaluate1(log_density, context, upper, &value));
    if (!in_slice(value, current_log, log_drop)) break;
    upper = next;
  }
  for (i = 0; i < o->max_proposals && lower < upper; ++i) {
    double candidate = 0;
    DATAMUNGE_TRY(datamunge_random_uniform(rng, lower, upper, &candidate));
    DATAMUNGE_TRY(evaluate1(log_density, context, candidate, &value));
    if (in_slice(value, current_log, log_drop)) {
      *out = candidate;
      return DATAMUNGE_OK;
    }
    if (candidate < current)
      lower = candidate;
    else
      upper = candidate;
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                         "univariate_slice_step: bracket collapsed or proposal limit exhausted");
}

void datamunge_bayes_EllipticalSliceSampler_clear(datamunge_bayes_EllipticalSliceSampler* s) {
  if (!s) return;
  datamunge_free(s->prior_mean);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_bayes_EllipticalSliceSampler_init(const double* prior_mean, size_t n,
                                                             datamunge_cmat_f64 prior_covariance,
                                                             datamunge_bayes_EllipticalSliceSampler* out) {
  size_t i, j;
  int ok = 0;
  double *block, *cov;
  datamunge_status status;
  memset(out, 0, sizeof *out);
  if (n == 0 || prior_covariance.rows != n || prior_covariance.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "EllipticalSliceSampler: covariance shape must match a nonempty mean");
  for (i = 0; i < n; ++i) {
    if (!isfinite(prior_mean[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EllipticalSliceSampler: mean must be finite");
    for (j = 0; j <= i; ++j) {
      const double a = prior_covariance.data[(ptrdiff_t)i * prior_covariance.row_stride +
                                             (ptrdiff_t)j * prior_covariance.col_stride];
      const double b = prior_covariance.data[(ptrdiff_t)j * prior_covariance.row_stride +
                                             (ptrdiff_t)i * prior_covariance.col_stride];
      if (!isfinite(a) || a != b)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EllipticalSliceSampler: covariance must be finite and symmetric");
    }
  }
  if (n > SIZE_MAX / sizeof(double) / (2 * n + 1)) return datamunge_error(DATAMUNGE_NO_MEMORY, "EllipticalSliceSampler: out of memory");
  block = (double*)datamunge_calloc(n + 2 * n * n, sizeof(double));
  if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "EllipticalSliceSampler: out of memory");
  cov = block + n + n * n;
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      cov[i * n + j] = prior_covariance.data[(ptrdiff_t)i * prior_covariance.row_stride +
                                             (ptrdiff_t)j * prior_covariance.col_stride];
  status = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cov, n, n), datamunge_mat_f64_of(block + n, n, n), &ok);
  if (status == DATAMUNGE_OK) {
    int finite = ok;
    for (i = 0; finite && i < n * n; ++i) finite = isfinite(block[n + i]);
    if (!finite)
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EllipticalSliceSampler: covariance must be positive definite");
  }
  if (status != DATAMUNGE_OK) {
    datamunge_free(block);
    return status;
  }
  memcpy(block, prior_mean, n * sizeof(double));
  out->prior_mean = block;
  out->prior_factor = block + n;
  out->n = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_EllipticalSliceSampler_step(const datamunge_bayes_EllipticalSliceSampler* s,
                                                             datamunge_bayes_SliceLogLikelihoodFn log_likelihood,
                                                             void* context, const double* current, size_t n_current,
                                                             datamunge_random_Source* rng, size_t max_proposals,
                                                             double* out) {
  const size_t n = s->n;
  const double full_turn = 2.0 * 3.141592653589793238462643383279502884;
  double current_log = 0, log_drop = 0, angle = 0, lower, upper, value = 0;
  long double* direction;
  double *normal, *candidate;
  size_t i, j;
  int valid = log_likelihood != NULL && n != 0 && n_current == n && max_proposals != 0;
  datamunge_status status = DATAMUNGE_OK;
  for (i = 0; valid && i < n_current; ++i) valid = isfinite(current[i]);
  if (!valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "EllipticalSliceSampler::step: invalid callback, state or proposal limit");
  DATAMUNGE_TRY(log_likelihood(context, current, n, &current_log));
  DATAMUNGE_TRY(checked_log_value(current_log));
  if (!isfinite(current_log))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "EllipticalSliceSampler::step: current state must have positive likelihood");
  if (n > SIZE_MAX / sizeof(long double) / 4) return datamunge_error(DATAMUNGE_NO_MEMORY, "EllipticalSliceSampler: out of memory");
  direction = (long double*)datamunge_calloc(n, sizeof(long double));
  normal = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!direction || !normal) {
    datamunge_free(direction);
    datamunge_free(normal);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EllipticalSliceSampler: out of memory");
  }
  candidate = normal + n;
  memset(candidate, 0, n * sizeof(double));
  for (i = 0; i < n && status == DATAMUNGE_OK; ++i) status = datamunge_random_normal(rng, &normal[i]);
  if (status != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i)
    for (j = 0; j <= i; ++j) direction[i] += (long double)s->prior_factor[i * n + j] * normal[j];
  if ((status = datamunge_random_exponential(rng, 1.0, &log_drop)) != DATAMUNGE_OK) goto done;
  if ((status = datamunge_random_uniform(rng, 0, full_turn, &angle)) != DATAMUNGE_OK) goto done;
  lower = angle - full_turn;
  upper = angle;
  for (i = 0; i < max_proposals; ++i) {
    const double sine = sin(angle);
    const double cosine = cos(angle);
    int representable = 1;
    for (j = 0; j < n; ++j) {
      const long double coordinate = (long double)s->prior_mean[j];
      const long double v = coordinate + ((long double)current[j] - coordinate) * cosine + direction[j] * sine;
      if (!isfinite(v) || fabsl(v) > STATE_LIMIT) {
        representable = 0;
        break;
      }
      candidate[j] = (double)v;
    }
    if (representable) {
      if ((status = log_likelihood(context, candidate, n, &value)) != DATAMUNGE_OK) goto done;
      if ((status = checked_log_value(value)) != DATAMUNGE_OK) goto done;
      if (in_slice(value, current_log, log_drop)) {
        memcpy(out, candidate, n * sizeof(double));
        goto done;
      }
    }
    if (angle < 0)
      lower = angle;
    else
      upper = angle;
    if (i + 1 == max_proposals || !(lower < upper)) break;
    if ((status = datamunge_random_uniform(rng, lower, upper, &angle)) != DATAMUNGE_OK) goto done;
  }
  status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "EllipticalSliceSampler::step: bracket collapsed or proposal limit exhausted");
done:
  datamunge_free(direction);
  datamunge_free(normal);
  return status;
}
