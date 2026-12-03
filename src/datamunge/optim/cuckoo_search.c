/** @file cuckoo_search.c
 *  @brief Cuckoo search iterations (cuckoo_search.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1), 0 + sd * normal() for N(0, sd) and uniform_u64() for nest indices. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/cuckoo_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief pi as in <math.h> M_PI (not ISO C). */
static const double cuckoo_pi = 3.14159265358979323846;

datamunge_optim_CuckooSearchOptions datamunge_optim_CuckooSearchOptions_default(void) {
  datamunge_optim_CuckooSearchOptions o = {25, 0.4, 1.5, 0.01, 500, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief One Levy-distributed step per dimension (Mantegna): u / |v|^(1/beta), u ~ N(0, sigma_u),
 *         v ~ N(0, 1). */
static datamunge_status
levy_step(datamunge_random_Source* rng, size_t n, double beta, double sigma_u, double* step) {
  size_t d;
  for (d = 0; d < n; ++d) {
    double zu = 0.0, zv = 0.0, u, v;
    DATAMUNGE_TRY(datamunge_random_normal(rng, &zu));
    u = 0.0 + sigma_u * zu;
    DATAMUNGE_TRY(datamunge_random_normal(rng, &zv));
    v       = 0.0 + 1.0 * zv;
    step[d] = u / pow(fabs(v), 1.0 / beta);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_CuckooSearch_optimize(
    const datamunge_optim_CuckooSearchOptions* options,
    const datamunge_optim_ArbitraryFunction*   function,
    double*                                    coordinates,
    size_t                                     n,
    const double*                              lower_bound,
    size_t                                     lower_size,
    const double*                              upper_bound,
    size_t                                     upper_size,
    double*                                    value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t                             pop, i, j, d, iter, best_idx, stagnant = 0;
  double                             beta, sigma_u, best_value, prev_best;
  double *nests = NULL, *values = NULL, *best = NULL, *x_best = NULL, *step = NULL,
         *candidate = NULL;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CuckooSearch::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "CuckooSearch::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "CuckooSearch::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CuckooSearch::optimize: population_size must be at least 2");
  if (options->discovery_rate < 0.0 || options->discovery_rate > 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CuckooSearch::optimize: discovery_rate must be in [0, 1]");
  if (options->levy_beta <= 0.0 || options->levy_beta > 2.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CuckooSearch::optimize: levy_beta must be in (0, 2]");
  if (options->step_scale <= 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CuckooSearch::optimize: step_scale must be positive");

  pop = options->population_size;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng  = datamunge_random_MersenneTwister64_source(&engine);
  beta = options->levy_beta;
  sigma_u =
      pow(tgamma(1.0 + beta) * sin(cuckoo_pi * beta / 2.0) /
              (tgamma((1.0 + beta) / 2.0) * beta * pow(2.0, (beta - 1.0) / 2.0)),
          1.0 / beta);

  if (n > ((size_t)-1) / sizeof(double) / pop)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "CuckooSearch: out of memory");
  nests     = (double*)datamunge_calloc(pop, n * sizeof(double));
  values    = (double*)datamunge_calloc(pop, sizeof(double));
  best      = (double*)datamunge_calloc(n, sizeof(double));
  x_best    = (double*)datamunge_calloc(n, sizeof(double));
  step      = (double*)datamunge_calloc(n, sizeof(double));
  candidate = (double*)datamunge_calloc(n, sizeof(double));
  if (!nests || !values || !best || !x_best || !step || !candidate) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "CuckooSearch: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (i = 0; i < pop; ++i)
    for (j = 0; j < n; ++j) {
      const double range = upper_bound[j] - lower_bound[j];
      double       u     = 0.0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      nests[i * n + j] = lower_bound[j] + u * range;
    }
  for (j = 0; j < n; ++j)
    nests[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < pop; ++i)
    TRY_(function->evaluate(function->self, nests + i * n, n, &values[i]));

  best_idx = 0;
  for (i = 1; i < pop; ++i)
    if (values[i] < values[best_idx])
      best_idx = i;
  memcpy(best, nests + best_idx * n, n * sizeof(double));
  best_value = values[best_idx];
  prev_best  = best_value;

  for (iter = 0; iter < options->max_iterations; ++iter) {
    /* 1. Levy flights around the best nest at the start of this phase. */
    memcpy(x_best, best, n * sizeof(double));
    for (i = 0; i < pop; ++i) {
      double   candidate_value = 0.0;
      uint64_t pick            = 0;
      TRY_(levy_step(&rng, n, beta, sigma_u, step));
      for (d = 0; d < n; ++d) {
        candidate[d] =
            nests[i * n + d] + options->step_scale * step[d] * (nests[i * n + d] - x_best[d]);
        candidate[d] = clamp(candidate[d], lower_bound[d], upper_bound[d]);
      }
      TRY_(function->evaluate(function->self, candidate, n, &candidate_value));
      if (candidate_value < best_value) {
        best_value = candidate_value;
        memcpy(best, candidate, n * sizeof(double));
      }
      TRY_(datamunge_random_uniform_u64(&rng, 0, pop - 1, &pick));
      if (candidate_value < values[pick]) {
        memcpy(nests + pick * n, candidate, n * sizeof(double));
        values[pick] = candidate_value;
      }
    }

    /* 2. Discovery: abandon nests toward the difference of two random others. */
    for (i = 0; i < pop; ++i) {
      double   u = 0.0;
      uint64_t a = 0, b = 0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      if (u >= options->discovery_rate)
        continue;
      TRY_(datamunge_random_uniform_u64(&rng, 0, pop - 1, &a));
      TRY_(datamunge_random_uniform_u64(&rng, 0, pop - 1, &b));
      while (b == a)
        TRY_(datamunge_random_uniform_u64(&rng, 0, pop - 1, &b));
      for (d = 0; d < n; ++d) {
        double r = 0.0, v;
        TRY_(datamunge_random_uniform01(&rng, &r));
        v                = nests[i * n + d] + r * (nests[a * n + d] - nests[b * n + d]);
        nests[i * n + d] = clamp(v, lower_bound[d], upper_bound[d]);
      }
      TRY_(function->evaluate(function->self, nests + i * n, n, &values[i]));
      if (values[i] < best_value) {
        best_value = values[i];
        memcpy(best, nests + i * n, n * sizeof(double));
      }
    }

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
  datamunge_free(nests);
  datamunge_free(values);
  datamunge_free(best);
  datamunge_free(x_best);
  datamunge_free(step);
  datamunge_free(candidate);
  return status;
}
