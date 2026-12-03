/** @file cross_entropy_method.c
 *  @brief Cross-entropy method iterations (cross_entropy_method.h).
 *
 *  Replaces std::normal_distribution(0, 1) with the library normal() sampler and std::sort
 *  with a stable merge sort (ties keep sampling order). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/cross_entropy_method.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_CrossEntropyMethodOptions datamunge_optim_CrossEntropyMethodOptions_default(void) {
  datamunge_optim_CrossEntropyMethodOptions o = {60, 0.2, 1.0, 0.7, 300, 1e-10, 42};
  return o;
}

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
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

datamunge_status datamunge_optim_CrossEntropyMethod_optimize(
    const datamunge_optim_CrossEntropyMethodOptions* options,
    const datamunge_optim_ArbitraryFunction*         function,
    double*                                          coordinates,
    size_t                                           n,
    const double*                                    lower_bound,
    size_t                                           lower_size,
    const double*                                    upper_bound,
    size_t                                           upper_size,
    double*                                          value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t                             pop, elite_count, j, i, iteration, member, stagnant = 0;
  double *mean = NULL, *std_dev = NULL, *best = NULL, *points = NULL, *values = NULL,
         *elite_mean = NULL, *elite_std = NULL;
  size_t *idx = NULL, *tmp = NULL;
  double  best_value = 0.0, prev_best, elite_scaled;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CrossEntropyMethod::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "CrossEntropyMethod::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "CrossEntropyMethod::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 4)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "CrossEntropyMethod::optimize: population_size must be at least 4");
  if (!(options->elite_ratio > 0.0) || options->elite_ratio > 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CrossEntropyMethod::optimize: elite_ratio must be in (0, 1]");
  if (!(options->initial_std_dev > 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "CrossEntropyMethod::optimize: initial_std_dev must be positive");
  if (!(options->smoothing > 0.0) || options->smoothing > 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "CrossEntropyMethod::optimize: smoothing must be in (0, 1]");

  pop          = options->population_size;
  elite_scaled = ceil((double)pop * options->elite_ratio);
  elite_count  = (size_t)elite_scaled;
  elite_count  = 2 < elite_count ? elite_count : 2; /* std::max<size_t>(2, ...) */

  if (n > ((size_t)-1) / sizeof(double) / pop)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "CrossEntropyMethod: out of memory");
  mean       = (double*)datamunge_calloc(n, sizeof(double));
  std_dev    = (double*)datamunge_calloc(n, sizeof(double));
  best       = (double*)datamunge_calloc(n, sizeof(double));
  elite_mean = (double*)datamunge_calloc(n, sizeof(double));
  elite_std  = (double*)datamunge_calloc(n, sizeof(double));
  points     = (double*)datamunge_calloc(pop, n * sizeof(double));
  values     = (double*)datamunge_calloc(pop, sizeof(double));
  idx        = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  tmp        = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  if (!mean || !std_dev || !best || !elite_mean || !elite_std || !points || !values || !idx ||
      !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "CrossEntropyMethod: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (j = 0; j < n; ++j)
    mean[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (j = 0; j < n; ++j)
    std_dev[j] = options->initial_std_dev;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  memcpy(best, mean, n * sizeof(double));
  TRY_(function->evaluate(function->self, best, n, &best_value));
  prev_best = best_value;

  for (iteration = 0; iteration < options->max_iterations; ++iteration) {
    int collapsed = 1;
    for (member = 0; member < pop; ++member) {
      double* point = points + member * n;
      for (j = 0; j < n; ++j) {
        double z = 0.0;
        TRY_(datamunge_random_normal(&rng, &z));
        point[j] = mean[j] + std_dev[j] * z;
        point[j] = clamp(point[j], lower_bound[j], upper_bound[j]);
      }
      TRY_(function->evaluate(function->self, point, n, &values[member]));
      if (values[member] < best_value) {
        memcpy(best, point, n * sizeof(double));
        best_value = values[member];
      }
    }
    for (i = 0; i < pop; ++i)
      idx[i] = i;
    sort_by_value(idx, tmp, pop, values);

    for (j = 0; j < n; ++j)
      elite_mean[j] = 0.0;
    for (i = 0; i < elite_count; ++i)
      for (j = 0; j < n; ++j)
        elite_mean[j] += points[idx[i] * n + j];
    for (j = 0; j < n; ++j)
      elite_mean[j] /= (double)elite_count;

    for (j = 0; j < n; ++j)
      elite_std[j] = 0.0;
    for (i = 0; i < elite_count; ++i)
      for (j = 0; j < n; ++j) {
        const double d = points[idx[i] * n + j] - elite_mean[j];
        elite_std[j] += d * d;
      }
    for (j = 0; j < n; ++j)
      elite_std[j] = sqrt(elite_std[j] / (double)elite_count);

    for (j = 0; j < n; ++j) {
      double updated_std;
      mean[j]     = options->smoothing * elite_mean[j] + (1.0 - options->smoothing) * mean[j];
      updated_std = options->smoothing * elite_std[j] + (1.0 - options->smoothing) * std_dev[j];
      if (!(updated_std > 0.0) || isnan(updated_std))
        updated_std = 1e-12;
      std_dev[j] = updated_std;
    }

    for (j = 0; j < n; ++j)
      if (std_dev[j] >= options->tolerance) {
        collapsed = 0;
        break;
      }
    if (fabs(prev_best - best_value) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best = best_value;
    if (collapsed)
      break;
  }
#undef TRY_

  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(mean);
  datamunge_free(std_dev);
  datamunge_free(best);
  datamunge_free(elite_mean);
  datamunge_free(elite_std);
  datamunge_free(points);
  datamunge_free(values);
  datamunge_free(idx);
  datamunge_free(tmp);
  return status;
}
