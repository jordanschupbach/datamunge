/** @file estimation_of_distribution.c
 *  @brief Gaussian EDA generations (estimation_of_distribution.h).
 *
 *  Replaces std::normal_distribution(0, 1) with the library normal() sampler and std::sort
 *  with a stable merge sort (ties keep sampling order). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/estimation_of_distribution.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_EstimationOfDistributionOptions
datamunge_optim_EstimationOfDistributionOptions_default(void) {
  datamunge_optim_EstimationOfDistributionOptions o = {60, 0.5, 1.0, 1e-9, 300, 1e-10, 42};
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

/** @brief Cholesky-Banachiewicz factor L (row-major n x n, L L^T = covariance); non-positive
 *         pivots are floored at 1e-300. */
static void cholesky(const double* covariance, size_t n, double* l) {
  size_t i, j, k;
  for (i = 0; i < n * n; ++i)
    l[i] = 0.0;
  for (i = 0; i < n; ++i) {
    for (j = 0; j <= i; ++j) {
      double sum = covariance[i * n + j];
      for (k = 0; k < j; ++k)
        sum -= l[i * n + k] * l[j * n + k];
      if (j < i) {
        l[i * n + j] = sum / l[j * n + j];
      } else {
        l[i * n + i] = sqrt(sum < 1e-300 ? 1e-300 : sum); /* std::max(sum, 1e-300) */
      }
    }
  }
}

datamunge_status datamunge_optim_EstimationOfDistribution_optimize(
    const datamunge_optim_EstimationOfDistributionOptions* options,
    const datamunge_optim_ArbitraryFunction*               function,
    double*                                                coordinates,
    size_t                                                 n,
    const double*                                          lower_bound,
    size_t                                                 lower_size,
    const double*                                          upper_bound,
    size_t                                                 upper_size,
    double*                                                value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  size_t                             pop, mu, j, i, d1, d2, generation, member, stagnant = 0;
  double *mean = NULL, *covariance = NULL, *l = NULL, *best = NULL, *points = NULL, *values = NULL,
         *z = NULL, *mean_new = NULL, *covariance_new = NULL;
  size_t *idx = NULL, *tmp = NULL;
  double  best_value = 0.0, prev_best_value, scaled;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "EstimationOfDistribution::optimize: lower_bound must be < upper_bound in every "
          "dimension");
  if (options->population_size < 4)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: population_size must be at least 4");
  if (!(options->selection_ratio > 0.0) || options->selection_ratio > 1.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: selection_ratio must be in (0, 1]");
  if (!(options->initial_std_dev > 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: initial_std_dev must be positive");
  if (options->covariance_regularization < 0.0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "EstimationOfDistribution::optimize: covariance_regularization must be non-negative");

  pop    = options->population_size;
  scaled = ceil((double)pop * options->selection_ratio);
  mu     = (size_t)scaled;
  mu     = 2 < mu ? mu : 2; /* std::max<size_t>(2, ...) */

  if (n > ((size_t)-1) / sizeof(double) / (pop > n ? pop : n))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "EstimationOfDistribution: out of memory");
  mean           = (double*)datamunge_calloc(n, sizeof(double));
  covariance     = (double*)datamunge_calloc(n, n * sizeof(double));
  covariance_new = (double*)datamunge_calloc(n, n * sizeof(double));
  l              = (double*)datamunge_calloc(n, n * sizeof(double));
  best           = (double*)datamunge_calloc(n, sizeof(double));
  z              = (double*)datamunge_calloc(n, sizeof(double));
  mean_new       = (double*)datamunge_calloc(n, sizeof(double));
  points         = (double*)datamunge_calloc(pop, n * sizeof(double));
  values         = (double*)datamunge_calloc(pop, sizeof(double));
  idx            = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  tmp            = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  if (!mean || !covariance || !covariance_new || !l || !best || !z || !mean_new || !points ||
      !values || !idx || !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "EstimationOfDistribution: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (j = 0; j < n; ++j)
    mean[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (j = 0; j < n; ++j)
    covariance[j * n + j] = options->initial_std_dev * options->initial_std_dev;

  memcpy(best, mean, n * sizeof(double));
  TRY_(function->evaluate(function->self, best, n, &best_value));
  prev_best_value = best_value;

  for (generation = 0; generation < options->max_generations; ++generation) {
    int     collapsed = 1;
    double* swap;
    cholesky(covariance, n, l);
    for (member = 0; member < pop; ++member) {
      double* point = points + member * n;
      size_t  row, k;
      for (j = 0; j < n; ++j)
        TRY_(datamunge_random_normal(&rng, &z[j]));
      for (row = 0; row < n; ++row) {
        double displacement = 0.0;
        for (k = 0; k <= row; ++k)
          displacement += l[row * n + k] * z[k];
        point[row] = clamp(mean[row] + displacement, lower_bound[row], upper_bound[row]);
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
      mean_new[j] = 0.0;
    for (i = 0; i < mu; ++i)
      for (j = 0; j < n; ++j)
        mean_new[j] += points[idx[i] * n + j];
    for (j = 0; j < n; ++j)
      mean_new[j] /= (double)mu;

    for (j = 0; j < n * n; ++j)
      covariance_new[j] = 0.0;
    for (i = 0; i < mu; ++i) {
      const double* p = points + idx[i] * n;
      for (d1 = 0; d1 < n; ++d1) {
        const double diff1 = p[d1] - mean_new[d1];
        for (d2 = 0; d2 < n; ++d2) {
          const double diff2 = p[d2] - mean_new[d2];
          covariance_new[d1 * n + d2] += diff1 * diff2;
        }
      }
    }
    for (j = 0; j < n * n; ++j)
      covariance_new[j] /= (double)mu;
    for (j = 0; j < n; ++j)
      covariance_new[j * n + j] += options->covariance_regularization;

    swap           = mean;
    mean           = mean_new;
    mean_new       = swap;
    swap           = covariance;
    covariance     = covariance_new;
    covariance_new = swap;

    if (fabs(prev_best_value - best_value) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best_value = best_value;

    for (j = 0; j < n; ++j)
      if (covariance[j * n + j] >= options->tolerance * options->tolerance) {
        collapsed = 0;
        break;
      }
    if (collapsed)
      break;
  }
#undef TRY_

  memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(mean);
  datamunge_free(covariance);
  datamunge_free(covariance_new);
  datamunge_free(l);
  datamunge_free(best);
  datamunge_free(z);
  datamunge_free(mean_new);
  datamunge_free(points);
  datamunge_free(values);
  datamunge_free(idx);
  datamunge_free(tmp);
  return status;
}
