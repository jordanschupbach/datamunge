/** @file evolution_strategy.c
 *  @brief (mu, lambda) / (mu + lambda) evolution strategy generations (evolution_strategy.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers (uniform01(), normal(),
 *  uniform_u64()) and std::sort with a stable merge sort (ties keep their order). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/evolution_strategy.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_EvolutionStrategyOptions datamunge_optim_EvolutionStrategyOptions_default(void) {
  datamunge_optim_EvolutionStrategyOptions o = {15, 100, {"comma", 5}, 0.5, 300, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Whether @p t equals the NUL-terminated @p s. */
static int text_is(datamunge_text t, const char* s) {
  const size_t len = strlen(s);
  return t.size == len && (len == 0 || memcmp(t.data, s, len) == 0);
}

/** @brief Stable merge sort of @p idx[0, count) by values[idx] (ascending, `<`). */
static void sort_by_value(size_t* idx, size_t* tmp, size_t count, const double* values) {
  size_t width, i;
  for (width = 1; width < count; width *= 2) {
    for (i = 0; i < count; i += 2 * width) {
      size_t lo = i, mid = i + width < count ? i + width : count,
             hi = i + 2 * width < count ? i + 2 * width : count;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi)
        tmp[k++] = values[idx[b]] < values[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid)
        tmp[k++] = idx[a++];
      while (b < hi)
        tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, count * sizeof(size_t));
  }
}

datamunge_status datamunge_optim_EvolutionStrategy_optimize(
    const datamunge_optim_EvolutionStrategyOptions* options,
    const datamunge_optim_ArbitraryFunction*        function,
    double*                                         coordinates,
    size_t                                          n,
    const double*                                   lower_bound,
    size_t                                          lower_size,
    const double*                                   upper_bound,
    size_t                                          upper_size,
    double*                                         value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t                             mu, lambda, total, i, j, generation, stagnant = 0;
  int                                comma;
  double                             tau, best_value, prev_best;
  /* Rows [0, mu) are parents, rows [mu, mu + lambda) offspring; x, sigma and value per row. */
  double *x = NULL, *sigma = NULL, *val = NULL, *best = NULL, *next_x = NULL, *next_sigma = NULL,
         *next_val = NULL;
  size_t *idx = NULL, *tmp = NULL;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "EvolutionStrategy::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EvolutionStrategy::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "EvolutionStrategy::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->mu < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "EvolutionStrategy::optimize: mu must be at least 1");
  if (options->offspring_size < options->mu)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EvolutionStrategy::optimize: offspring_size must be at least mu");
  comma = text_is(options->strategy, "comma");
  if (!comma && !text_is(options->strategy, "plus"))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EvolutionStrategy::optimize: strategy must be 'comma' or 'plus'");
  if (options->initial_step_size <= 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EvolutionStrategy::optimize: initial_step_size must be positive");

  mu     = options->mu;
  lambda = options->offspring_size;
  total  = mu + lambda;
  /* Standard Schwefel self-adaptation learning rate for a single global step size. */
  tau = 1.0 / sqrt(2.0 * sqrt((double)n));
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  if (total < mu || n > ((size_t)-1) / sizeof(double) / total)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EvolutionStrategy: out of memory");
  x          = (double*)datamunge_calloc(total, n * sizeof(double));
  sigma      = (double*)datamunge_calloc(total, sizeof(double));
  val        = (double*)datamunge_calloc(total, sizeof(double));
  next_x     = (double*)datamunge_calloc(mu, n * sizeof(double));
  next_sigma = (double*)datamunge_calloc(mu, sizeof(double));
  next_val   = (double*)datamunge_calloc(mu, sizeof(double));
  best       = (double*)datamunge_calloc(n, sizeof(double));
  idx        = (size_t*)datamunge_calloc(total, sizeof(size_t));
  tmp        = (size_t*)datamunge_calloc(total, sizeof(size_t));
  if (!x || !sigma || !val || !next_x || !next_sigma || !next_val || !best || !idx || !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "EvolutionStrategy: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (j = 0; j < n; ++j)
    x[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  sigma[0] = options->initial_step_size;
  for (i = 1; i < mu; ++i) {
    for (j = 0; j < n; ++j) {
      double u = 0.0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      x[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
    sigma[i] = options->initial_step_size;
  }
  for (i = 0; i < mu; ++i)
    TRY_(function->evaluate(function->self, x + i * n, n, &val[i]));

  memcpy(best, x, n * sizeof(double));
  best_value = val[0];
  for (i = 0; i < mu; ++i)
    if (val[i] < best_value) {
      best_value = val[i];
      memcpy(best, x + i * n, n * sizeof(double));
    }
  prev_best = best_value;

  for (generation = 0; generation < options->max_generations; ++generation) {
    size_t c, first, count;
    for (c = mu; c < total; ++c) {
      double*  child = x + c * n;
      uint64_t p     = 0;
      double   z     = 0.0;
      TRY_(datamunge_random_uniform_u64(&rng, 0, mu - 1, &p));
      TRY_(datamunge_random_normal(&rng, &z));
      sigma[c] = sigma[p] * exp(tau * z);
      for (j = 0; j < n; ++j) {
        double step = 0.0, v;
        TRY_(datamunge_random_normal(&rng, &step));
        v        = x[p * n + j] + sigma[c] * step;
        child[j] = clamp(v, lower_bound[j], upper_bound[j]);
      }
      TRY_(function->evaluate(function->self, child, n, &val[c]));
      if (val[c] < best_value) {
        best_value = val[c];
        memcpy(best, child, n * sizeof(double));
      }
    }

    /* Comma selection ranks the offspring only; plus ranks parents followed by offspring. */
    first = comma ? mu : 0;
    count = comma ? lambda : total;
    for (i = 0; i < count; ++i)
      idx[i] = first + i;
    sort_by_value(idx, tmp, count, val);
    for (i = 0; i < mu; ++i) {
      memcpy(next_x + i * n, x + idx[i] * n, n * sizeof(double));
      next_sigma[i] = sigma[idx[i]];
      next_val[i]   = val[idx[i]];
    }
    memcpy(x, next_x, mu * n * sizeof(double));
    memcpy(sigma, next_sigma, mu * sizeof(double));
    memcpy(val, next_val, mu * sizeof(double));

    if (fabs(prev_best - best_value) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
  }
#undef TRY_

  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(x);
  datamunge_free(sigma);
  datamunge_free(val);
  datamunge_free(next_x);
  datamunge_free(next_sigma);
  datamunge_free(next_val);
  datamunge_free(best);
  datamunge_free(idx);
  datamunge_free(tmp);
  return status;
}
