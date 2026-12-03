/** @file acor.c
 *  @brief ACOR archive sampling (acor.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1) and mean + sd * normal() for N(mean, sd); the archive is ranked with a stable merge
 *  sort (ties keep archive-then-ant order). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/acor.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief pi as in <math.h> M_PI (not ISO C). */
static const double acor_pi = 3.14159265358979323846;

datamunge_optim_ACOROptions datamunge_optim_ACOROptions_default(void) {
  datamunge_optim_ACOROptions o = {50, 40, 0.5, 0.85, 500, 1e-10, 42};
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

/** @brief First i with u <= cumulative[i], else the last index. */
static size_t roulette_select(const double* cumulative, size_t size, double u) {
  size_t i;
  for (i = 0; i < size; ++i)
    if (u <= cumulative[i])
      return i;
  return size - 1;
}

datamunge_status datamunge_optim_ACOR_optimize(
    const datamunge_optim_ACOROptions*       options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value) {
  datamunge_status status = DATAMUNGE_OK;
  size_t           k, m, j, i, iter, stagnant = 0, total;
  double           q, xi, best_value, prev_best, fallback_range = 0.0;
  double *         pos = NULL, *val = NULL, *best = NULL, *weights = NULL, *cumulative = NULL,
         *merged_pos                     = NULL;
  size_t *                           idx = NULL, *tmp = NULL;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "ACOR::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->archive_size < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: archive_size must be at least 2");
  if (options->samples_per_iteration < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: samples_per_iteration must be at least 1");
  if (!(options->locality > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: locality must be positive");
  if (!(options->convergence_speed > 0.0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ACOR::optimize: convergence_speed must be positive");

  k     = options->archive_size;
  m     = options->samples_per_iteration;
  q     = options->locality;
  xi    = options->convergence_speed;
  total = k + m;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  if (total < k || n > ((size_t)-1) / sizeof(double) / total)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ACOR: out of memory");
  /* Rows [0, k) are the archive, rows [k, k + m) this iteration's ants. */
  pos        = (double*)datamunge_calloc(total, n * sizeof(double));
  merged_pos = (double*)datamunge_calloc(k, n * sizeof(double));
  val        = (double*)datamunge_calloc(total, sizeof(double));
  best       = (double*)datamunge_calloc(n, sizeof(double));
  weights    = (double*)datamunge_calloc(k, sizeof(double));
  cumulative = (double*)datamunge_calloc(k, sizeof(double));
  idx        = (size_t*)datamunge_calloc(total, sizeof(size_t));
  tmp        = (size_t*)datamunge_calloc(total, sizeof(size_t));
  if (!pos || !merged_pos || !val || !best || !weights || !cumulative || !idx || !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "ACOR: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  for (i = 0; i < k; ++i)
    for (j = 0; j < n; ++j) {
      double u = 0.0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      pos[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j)
    pos[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < k; ++i)
    TRY_(function->evaluate(function->self, pos + i * n, n, &val[i]));

  /* Stable sort of the archive by value. */
  for (i = 0; i < k; ++i)
    idx[i] = i;
  sort_by_value(idx, tmp, k, val);
  for (i = 0; i < k; ++i)
    memcpy(merged_pos + i * n, pos + idx[i] * n, n * sizeof(double));
  for (i = 0; i < k; ++i)
    weights[i] = val[idx[i]];
  memcpy(pos, merged_pos, k * n * sizeof(double));
  memcpy(val, weights, k * sizeof(double));

  memcpy(best, pos, n * sizeof(double));
  best_value = val[0];
  for (i = 0; i < k; ++i)
    if (val[i] < best_value) {
      best_value = val[i];
      memcpy(best, pos + i * n, n * sizeof(double));
    }
  prev_best = best_value;

  /* Fallback spread for the excluded k == 1 case and for collapsed kernels. */
  for (j = 0; j < n; ++j) {
    const double width = upper_bound[j] - lower_bound[j];
    fallback_range     = fallback_range < width ? width : fallback_range;
  }

  for (iter = 0; iter < options->max_iterations; ++iter) {
    /* Gaussian-kernel selection weights by rank (the archive is sorted best-first). */
    const double denom      = q * (double)k * sqrt(2.0 * acor_pi);
    double       weight_sum = 0.0, running = 0.0;
    size_t       a, d;
    for (i = 0; i < k; ++i) {
      const double rank = (double)i;
      weights[i]        = exp(-(rank * rank) / (2.0 * q * q * (double)k * (double)k)) / denom;
      weight_sum += weights[i];
    }
    for (i = 0; i < k; ++i) {
      running += weights[i] / weight_sum;
      cumulative[i] = running;
    }
    cumulative[k - 1] = 1.0; /* guard against floating-point drift */

    for (a = 0; a < m; ++a) {
      double* ant = pos + (k + a) * n;
      for (d = 0; d < n; ++d) {
        double u = 0.0, sigma, z = 0.0;
        size_t l;
        TRY_(datamunge_random_uniform01(&rng, &u));
        l = roulette_select(cumulative, k, u);
        if (k > 1) {
          double sum_abs_dist = 0.0;
          size_t e;
          for (e = 0; e < k; ++e)
            if (e != l)
              sum_abs_dist += fabs(pos[e * n + d] - pos[l * n + d]);
          sigma = (xi / (double)(k - 1)) * sum_abs_dist;
        } else {
          sigma = 1e-6 * fallback_range;
        }
        if (sigma <= 0.0)
          sigma = 1e-12 * (fallback_range < 1.0 ? 1.0 : fallback_range);
        TRY_(datamunge_random_normal(&rng, &z));
        ant[d] = clamp(pos[l * n + d] + sigma * z, lower_bound[d], upper_bound[d]);
      }
      TRY_(function->evaluate(function->self, ant, n, &val[k + a]));
      if (val[k + a] < best_value) {
        best_value = val[k + a];
        memcpy(best, ant, n * sizeof(double));
      }
    }

    /* Merge the archive with the ants and keep the k best (stable). */
    for (i = 0; i < total; ++i)
      idx[i] = i;
    sort_by_value(idx, tmp, total, val);
    for (i = 0; i < k; ++i) {
      memcpy(merged_pos + i * n, pos + idx[i] * n, n * sizeof(double));
      weights[i] = val[idx[i]];
    }
    memcpy(pos, merged_pos, k * n * sizeof(double));
    memcpy(val, weights, k * sizeof(double));

    if (val[0] < best_value) {
      best_value = val[0];
      memcpy(best, pos, n * sizeof(double));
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
  datamunge_free(pos);
  datamunge_free(merged_pos);
  datamunge_free(val);
  datamunge_free(best);
  datamunge_free(weights);
  datamunge_free(cumulative);
  datamunge_free(idx);
  datamunge_free(tmp);
  return status;
}
