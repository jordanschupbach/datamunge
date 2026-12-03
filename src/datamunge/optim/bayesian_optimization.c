/** @file bayesian_optimization.c
 *  @brief Bayesian optimization loop (bayesian_optimization.h).
 *
 *  Replaces std::uniform_real_distribution(0, 1) with the library uniform01() sampler. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/bayesian_optimization.h>
#include <datamunge/random/random.h>
#include <string.h>

datamunge_optim_BayesianOptimizationOptions datamunge_optim_BayesianOptimizationOptions_default(
    void) {
  datamunge_optim_BayesianOptimizationOptions o = {8, 50, 42, 128, 20};
  return o;
}

void datamunge_optim_BayesianOptimizationResult_free(
    datamunge_optim_BayesianOptimizationResult* result) {
  if (!result)
    return;
  datamunge_free(result->best_point);
  datamunge_free(result->points);
  datamunge_free(result->values);
  datamunge_free(result->best_values);
  datamunge_free(result->acquisition_values);
  memset(result, 0, sizeof *result);
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Uniform point in the box. */
static datamunge_status
draw(datamunge_random_Source* rng, const double* lower, const double* upper, size_t d, double* q) {
  size_t j;
  for (j = 0; j < d; ++j) {
    double u = 0.0;
    DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
    q[j] = lower[j] + u * (upper[j] - lower[j]);
  }
  return DATAMUNGE_OK;
}

/** @brief Evaluates point @p r->count (already written) and appends its value and running minimum.
 */
static datamunge_status record(
    const datamunge_optim_ArbitraryFunction*    function,
    datamunge_optim_BayesianOptimizationResult* r) {
  const size_t d = r->dimension, i = r->count;
  double       v = 0.0;
  DATAMUNGE_TRY(function->evaluate(function->self, r->points + i * d, d, &v));
  r->values[i] = v;
  r->best_values[i] =
      i == 0 ? v : (v < r->best_values[i - 1] ? v : r->best_values[i - 1]); /* std::min */
  r->count = i + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_BayesianOptimization_run(
    const datamunge_optim_BayesianOptimizationOptions* options,
    const datamunge_optim_ArbitraryFunction*           function,
    const double*                                      lower,
    size_t                                             lower_size,
    const double*                                      upper,
    size_t                                             upper_size,
    const datamunge_optim_BayesianSurrogate*           surrogate,
    datamunge_optim_BayesianOptimizationResult*        result) {
  datamunge_status                           status = DATAMUNGE_OK;
  datamunge_optim_BayesianOptimizationResult r;
  datamunge_random_MersenneTwister64         engine;
  datamunge_random_Source                    rng;
  const size_t                               d = lower_size;
  const size_t initial    = options->initial_samples < 1 ? 1 : options->initial_samples;
  const size_t candidates = options->candidates < 1 ? 1 : options->candidates;
  size_t       total, i, j, it, best;
  double *     best_q = NULL, *q = NULL, *step = NULL;

  if (d == 0 || upper_size != d)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "BayesianOptimization: bounds must be non-empty and match");
  for (j = 0; j < d; ++j)
    if (!(lower[j] < upper[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BayesianOptimization: invalid bounds");

  memset(&r, 0, sizeof r);
  total = initial + options->max_iterations;
  if (total < initial || total > ((size_t)-1) / sizeof(double) / d)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BayesianOptimization: out of memory");
  r.dimension          = d;
  r.points             = (double*)datamunge_calloc(total, d * sizeof(double));
  r.values             = (double*)datamunge_calloc(total, sizeof(double));
  r.best_values        = (double*)datamunge_calloc(total, sizeof(double));
  r.acquisition_values = (double*)datamunge_calloc(options->max_iterations, sizeof(double));
  r.best_point         = (double*)datamunge_calloc(d, sizeof(double));
  best_q               = (double*)datamunge_calloc(d, sizeof(double));
  q                    = (double*)datamunge_calloc(d, sizeof(double));
  step                 = (double*)datamunge_calloc(d, sizeof(double));
  if (!r.points || !r.values || !r.best_values || !r.acquisition_values || !r.best_point ||
      !best_q || !q || !step) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "BayesianOptimization: out of memory");
    goto done;
  }
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (i = 0; i < initial; ++i) {
    TRY_(draw(&rng, lower, upper, d, r.points + r.count * d));
    TRY_(record(function, &r));
  }

  for (it = 0; it < options->max_iterations; ++it) {
    const double incumbent  = r.best_values[r.count - 1];
    double       best_score = 0.0;
    int          have       = 0;
    size_t       k, h;
    TRY_(surrogate->fit(surrogate->self, r.points, r.count, d, r.values));
    for (k = 0; k < candidates; ++k) {
      double a = 0.0;
      TRY_(draw(&rng, lower, upper, d, q));
      TRY_(surrogate->acquisition(surrogate->self, q, d, incumbent, &a));
      if (!have || a > best_score) {
        best_score = a;
        memcpy(best_q, q, d * sizeof(double));
        have = 1;
      }
    }
    /* Compass search on the acquisition, starting from the best candidate. */
    for (j = 0; j < d; ++j)
      step[j] = 0.1 * (upper[j] - lower[j]);
    for (h = 0; h < options->refine_iterations; ++h) {
      int moved = 1;
      while (moved) {
        moved = 0;
        for (j = 0; j < d && !moved; ++j) {
          static const double signs[2] = {1.0, -1.0};
          size_t              s;
          for (s = 0; s < 2; ++s) {
            double a = 0.0;
            memcpy(q, best_q, d * sizeof(double));
            q[j] = clamp(q[j] + signs[s] * step[j], lower[j], upper[j]);
            if (q[j] == best_q[j])
              continue;
            TRY_(surrogate->acquisition(surrogate->self, q, d, incumbent, &a));
            if (a > best_score) {
              best_score = a;
              memcpy(best_q, q, d * sizeof(double));
              moved = 1;
              break;
            }
          }
        }
      }
      for (j = 0; j < d; ++j)
        step[j] *= 0.5;
    }
    r.acquisition_values[r.acquisition_count++] = best_score;
    memcpy(r.points + r.count * d, best_q, d * sizeof(double));
    TRY_(record(function, &r));
  }
#undef TRY_

  best = 0; /* std::min_element: first smallest */
  for (i = 1; i < r.count; ++i)
    if (r.values[i] < r.values[best])
      best = i;
  memcpy(r.best_point, r.points + best * d, d * sizeof(double));
  r.best_value = r.values[best];
  *result      = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_optim_BayesianOptimizationResult_free(&r);
  datamunge_free(best_q);
  datamunge_free(q);
  datamunge_free(step);
  return status;
}

datamunge_status datamunge_optim_BayesianOptimization_optimize(
    const datamunge_optim_BayesianOptimizationOptions* options,
    const datamunge_optim_ArbitraryFunction*           function,
    double*                                            coordinates,
    size_t                                             n,
    const double*                                      lower,
    size_t                                             lower_size,
    const double*                                      upper,
    size_t                                             upper_size,
    const datamunge_optim_BayesianSurrogate*           surrogate,
    double*                                            value) {
  datamunge_optim_BayesianOptimizationResult r;
  if (lower_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "BayesianOptimization: bounds must match coordinates");
  DATAMUNGE_TRY(datamunge_optim_BayesianOptimization_run(
      options, function, lower, lower_size, upper, upper_size, surrogate, &r));
  memcpy(coordinates, r.best_point, n * sizeof(double));
  *value = r.best_value;
  datamunge_optim_BayesianOptimizationResult_free(&r);
  return DATAMUNGE_OK;
}
