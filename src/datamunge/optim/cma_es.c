/** @file cma_es.c
 *  @brief CMA-ES update, sampling and stopping, and the boxed restart variants (cma_es.h). */
#include "boxed_search_detail.h"
#include "symmetric_eigen_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/cma_es.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double cma_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double cma_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Euclidean norm (sum of squares in order, then sqrt). */
static double cma_norm(const double* values, size_t n) {
  double squared = 0.0;
  size_t i;
  for (i = 0; i < n; ++i) squared += values[i] * values[i];
  return sqrt(squared);
}

/** @brief Stable top-down merge sort of offspring indices by ascending loss. */
static void cma_sort(const double* values, size_t* idx, size_t* tmp, size_t count) {
  size_t mid, i, j, k;
  if (count < 2) return;
  mid = count / 2;
  cma_sort(values, idx, tmp, mid);
  cma_sort(values, idx + mid, tmp, count - mid);
  i = 0, j = mid, k = 0;
  while (i < mid && j < count) tmp[k++] = values[idx[j]] < values[idx[i]] ? idx[j++] : idx[i++];
  while (i < mid) tmp[k++] = idx[i++];
  while (j < count) tmp[k++] = idx[j++];
  memcpy(idx, tmp, count * sizeof(size_t));
}

/** @brief Calls the objective table at @p x. */
static datamunge_status cma_call(const datamunge_optim_ArbitraryFunction* f, const double* x, size_t n,
                                 double* value) {
  return f->evaluate(f->self, x, n, value);
}

/** @brief Allocates @p count zeroed doubles (at least one); NULL on overflow or failure. */
static double* cma_zeros(size_t count) {
  if (count > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_calloc(count ? count : 1, sizeof(double));
}

/** @brief One dense or diagonal CMA run, optionally projected to the unit box.
 *  @param coordinates Start, overwritten with the local best on success.
 *  @param budget Maximum calls including the start. */
static datamunge_status cma_run(const datamunge_optim_ArbitraryFunction* function, double* coordinates, size_t n,
                                const datamunge_optim_CMAESOptions* options, int diagonal, int boxed, size_t budget,
                                double* result) {
  size_t lambda, mu, i, j, row, column, generation, calls, csize;
  double weight_sum = 0.0, weight_sq_sum = 0.0, mu_eff, n_d, c_sigma, d_sigma, c_c, learning, c1, c_mu, expected_norm;
  double sigma, best_value = 0, t;
  double *weights = NULL, *mean = NULL, *covariance = NULL, *path_sigma = NULL, *path_covariance = NULL;
  double *best = NULL, *values = NULL, *vectors = NULL, *scratch = NULL, *axes = NULL, *normal = NULL;
  double *points = NULL, *steps = NULL, *losses = NULL, *weighted_step = NULL, *inverse_sqrt_step = NULL;
  double *next_covariance = NULL;
  size_t *order = NULL, *tmp = NULL;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  datamunge_status                   st = DATAMUNGE_OK;

  if (n == 0) return cma_call(function, coordinates, 0, result);
  lambda = options->population_size == 0 ? 4 + (size_t)floor(3.0 * log((double)n)) : options->population_size;
  if (lambda < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CMAES: population_size must be at least 2");
  if (boxed && budget == 1) return cma_call(function, coordinates, n, result);
  mu = lambda / 2;
  if (lambda > SIZE_MAX / sizeof(double) / n || n > SIZE_MAX / sizeof(double) / n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "CMAES: out of memory");
  csize   = diagonal ? n : n * n;
  weights = cma_zeros(mu);
  if (!weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "CMAES: out of memory");
  for (i = 0; i < mu; ++i) {
    weights[i] = log((double)mu + 0.5) - log((double)(i + 1));
    weight_sum += weights[i];
  }
  for (i = 0; i < mu; ++i) {
    weights[i] /= weight_sum;
    weight_sq_sum += weights[i] * weights[i];
  }
  mu_eff  = 1.0 / weight_sq_sum;
  n_d     = (double)n;
  c_sigma = (mu_eff + 2.0) / (n_d + mu_eff + 5.0);
  t       = sqrt((mu_eff - 1.0) / (n_d + 1.0)) - 1.0;
  d_sigma = 1.0 + 2.0 * (0.0 < t ? t : 0.0) + c_sigma;
  c_c     = (4.0 + mu_eff / n_d) / (n_d + 4.0 + 2.0 * mu_eff / n_d);
  learning = diagonal ? (n_d + 1.5) / 3 : 1;
  c1       = learning * 2.0 / (pow(n_d + 1.3, 2.0) + mu_eff);
  t        = learning * 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / (pow(n_d + 2.0, 2.0) + mu_eff);
  c_mu     = t < 1.0 - c1 ? t : 1.0 - c1;
  expected_norm = sqrt(n_d) * (1.0 - 1.0 / (4.0 * n_d) + 1.0 / (21.0 * n_d * n_d));

  mean              = cma_zeros(n);
  covariance        = cma_zeros(csize);
  next_covariance   = cma_zeros(csize);
  path_sigma        = cma_zeros(n);
  path_covariance   = cma_zeros(n);
  best              = cma_zeros(n);
  values            = cma_zeros(n);
  vectors           = cma_zeros(diagonal ? 1 : n * n);
  scratch           = cma_zeros(csize);
  axes              = cma_zeros(n);
  normal            = cma_zeros(n);
  points            = cma_zeros(lambda * n);
  steps             = cma_zeros(lambda * n);
  losses            = cma_zeros(lambda);
  weighted_step     = cma_zeros(n);
  inverse_sqrt_step = cma_zeros(n);
  order             = (size_t*)datamunge_calloc(lambda, sizeof(size_t));
  tmp               = (size_t*)datamunge_calloc(lambda, sizeof(size_t));
  if (!mean || !covariance || !next_covariance || !path_sigma || !path_covariance || !best || !values || !vectors ||
      !scratch || !axes || !normal || !points || !steps || !losses || !weighted_step || !inverse_sqrt_step || !order ||
      !tmp) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "CMAES: out of memory");
    goto done;
  }
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  memcpy(mean, coordinates, n * sizeof(double));
  for (i = 0; i < n; ++i) covariance[diagonal ? i : i * n + i] = 1.0;
  sigma = options->initial_step_size;
  memcpy(best, mean, n * sizeof(double));
  st = cma_call(function, best, n, &best_value);
  if (st != DATAMUNGE_OK) goto done;
  calls = 1;

  for (generation = 0; generation < options->max_generations && calls < budget; ++generation) {
    const size_t left  = budget - calls;
    const size_t count = left < lambda ? left : lambda;
    double       path_factor, normalized_path, covariance_path_factor, old_covariance_factor, largest_axis;
    int          h_sigma;
    size_t       member;
    if (diagonal) {
      memcpy(values, covariance, n * sizeof(double));
    } else {
      memcpy(scratch, covariance, csize * sizeof(double));
      for (i = 0; i < n * n; ++i) vectors[i] = 0.0;
      datamunge_optim_detail_symmetric_eigensystem(scratch, n, 1e-30, values, vectors);
    }
    for (i = 0; i < n; ++i) axes[i] = sqrt(1e-30 < values[i] ? values[i] : 1e-30);
    for (member = 0; member < count; ++member) {
      double* point = points + member * n;
      double* step  = steps + member * n;
      double  v     = 0;
      for (i = 0; i < n; ++i) {
        double z = 0;
        st       = datamunge_random_normal(&rng, &z);
        if (st != DATAMUNGE_OK) goto done;
        normal[i] = 0.0 + 1.0 * z;
      }
      for (row = 0; row < n; ++row) {
        step[row] = 0.0;
        if (diagonal) {
          step[row] = axes[row] * normal[row];
        } else {
          for (column = 0; column < n; ++column) step[row] += vectors[row * n + column] * axes[column] * normal[column];
        }
        point[row] = mean[row] + sigma * step[row];
        if (boxed) {
          point[row] = cma_clamp(point[row], 0.0, 1.0);
          step[row]  = (point[row] - mean[row]) / sigma;
        }
      }
      st = cma_call(function, point, n, &v);
      if (st != DATAMUNGE_OK) goto done;
      ++calls;
      if (v < best_value) {
        memcpy(best, point, n * sizeof(double));
        best_value = v;
      }
      losses[member] = v;
    }
    if (count < lambda) break;
    for (i = 0; i < lambda; ++i) order[i] = i;
    cma_sort(losses, order, tmp, lambda);
    for (j = 0; j < n; ++j) weighted_step[j] = mean[j] = 0.0;
    for (i = 0; i < mu; ++i) {
      const double* point = points + order[i] * n;
      const double* step  = steps + order[i] * n;
      for (j = 0; j < n; ++j) {
        mean[j] += weights[i] * point[j];
        weighted_step[j] += weights[i] * step[j];
      }
    }
    for (j = 0; j < n; ++j) inverse_sqrt_step[j] = 0.0;
    if (diagonal) {
      for (j = 0; j < n; ++j) inverse_sqrt_step[j] = weighted_step[j] / axes[j];
    } else {
      for (column = 0; column < n; ++column) {
        double projection = 0.0;
        for (row = 0; row < n; ++row) projection += vectors[row * n + column] * weighted_step[row];
        projection /= axes[column];
        for (row = 0; row < n; ++row) inverse_sqrt_step[row] += vectors[row * n + column] * projection;
      }
    }
    path_factor = sqrt(c_sigma * (2.0 - c_sigma) * mu_eff);
    for (j = 0; j < n; ++j) path_sigma[j] = (1.0 - c_sigma) * path_sigma[j] + path_factor * inverse_sqrt_step[j];
    normalized_path =
        cma_norm(path_sigma, n) / sqrt(1.0 - pow(1.0 - c_sigma, 2.0 * (double)(generation + 1)));
    h_sigma                = normalized_path < (1.4 + 2.0 / (n_d + 1.0)) * expected_norm;
    covariance_path_factor = h_sigma ? sqrt(c_c * (2.0 - c_c) * mu_eff) : 0.0;
    for (j = 0; j < n; ++j)
      path_covariance[j] = (1.0 - c_c) * path_covariance[j] + covariance_path_factor * weighted_step[j];
    old_covariance_factor = 1.0 - c1 - c_mu + (h_sigma ? 0.0 : c1 * c_c * (2.0 - c_c));
    for (i = 0; i < csize; ++i) next_covariance[i] = 0.0;
    for (row = 0; row < n; ++row) {
      const size_t first_column = diagonal ? row : 0;
      const size_t last_column  = diagonal ? row + 1 : n;
      for (column = first_column; column < last_column; ++column) {
        const size_t index = diagonal ? row : row * n + column;
        double v = old_covariance_factor * covariance[index] + c1 * path_covariance[row] * path_covariance[column];
        for (i = 0; i < mu; ++i) {
          const double* step = steps + order[i] * n;
          v += c_mu * weights[i] * step[row] * step[column];
        }
        next_covariance[index] = v;
      }
    }
    {
      double* swap    = covariance;
      covariance      = next_covariance;
      next_covariance = swap;
    }
    sigma *= exp((c_sigma / d_sigma) * (cma_norm(path_sigma, n) / expected_norm - 1.0));
    largest_axis = axes[0];
    for (i = 1; i < n; ++i)
      if (largest_axis < axes[i]) largest_axis = axes[i];
    if (!diagonal && sigma * largest_axis <= options->tolerance) break;
    if (boxed) sigma = cma_clamp(sigma, 1e-12, 1.0);
  }
  memcpy(coordinates, best, n * sizeof(double));
  *result = best_value;
done:
  datamunge_free(weights);
  datamunge_free(mean);
  datamunge_free(covariance);
  datamunge_free(next_covariance);
  datamunge_free(path_sigma);
  datamunge_free(path_covariance);
  datamunge_free(best);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(scratch);
  datamunge_free(axes);
  datamunge_free(normal);
  datamunge_free(points);
  datamunge_free(steps);
  datamunge_free(losses);
  datamunge_free(weighted_step);
  datamunge_free(inverse_sqrt_step);
  datamunge_free(order);
  datamunge_free(tmp);
  return st;
}

datamunge_optim_CMAESOptions datamunge_optim_CMAESOptions_default(void) {
  datamunge_optim_CMAESOptions o;
  o.population_size   = 0;
  o.initial_step_size = 0.5;
  o.max_generations   = 500;
  o.tolerance         = 1e-8;
  o.seed              = 42;
  return o;
}

datamunge_optim_CMASearchOptions datamunge_optim_CMASearchOptions_default(void) {
  datamunge_optim_CMASearchOptions o;
  o.evaluations             = 1000;
  o.seed                    = 42;
  o.method                  = DATAMUNGE_OPTIM_CMA_SEPARABLE;
  o.population              = 0;
  o.initial_scale           = 0.25;
  o.tolerance               = 1e-10;
  o.generations_per_restart = 30;
  return o;
}

datamunge_status datamunge_optim_CMAES_optimize(const datamunge_optim_CMAESOptions* options,
                                                const datamunge_optim_ArbitraryFunction* function,
                                                double* coordinates, size_t n, double* value) {
  if (options->initial_step_size <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CMAES: initial_step_size must be positive");
  if (options->tolerance < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CMAES: tolerance must be non-negative");
  return cma_run(function, coordinates, n, options, 0, 0, SIZE_MAX, value);
}

/** @brief Unit-box objective: maps into the box and records checked, counted calls. */
typedef struct cma_normalized {
  const datamunge_optim_ArbitraryFunction* function;
  const double *                           lower, *upper;
  size_t                                   n, calls;
  double *                                 point, *best;
  double                                   best_value;
} cma_normalized;

static datamunge_status cma_normalized_evaluate(void* self, const double* unit, size_t n, double* value) {
  cma_normalized* s = (cma_normalized*)self;
  size_t          j;
  for (j = 0; j < n; ++j) s->point[j] = cma_lerp(s->lower[j], s->upper[j], unit[j]);
  DATAMUNGE_TRY(datamunge_optim_detail_score(s->function, s->point, s->n, value));
  ++s->calls;
  if (*value < s->best_value) {
    memcpy(s->best, s->point, s->n * sizeof(double));
    s->best_value = *value;
  }
  return DATAMUNGE_OK;
}

/** @brief U(0, 1) as std::uniform_real_distribution(0, 1) maps it. */
static datamunge_status cma_uniform(datamunge_random_Source* rng, double* out) {
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  *out = 0.0 + u * (1.0 - 0.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_CMASearch_optimize(const datamunge_optim_CMASearchOptions* o,
                                                    const datamunge_optim_ArbitraryFunction* function,
                                                    double* coordinates, size_t n, const double* lower,
                                                    size_t lower_size, const double* upper, size_t upper_size,
                                                    double* value) {
  const int diagonal = o->method == DATAMUNGE_OPTIM_CMA_SEPARABLE, bipop = o->method == DATAMUNGE_OPTIM_CMA_BIPOP;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  cma_normalized                     s;
  datamunge_optim_ArbitraryFunction  normalized;
  double*                            block = NULL;
  double *                           start, *center;
  size_t                             base, next_large, large_work = 0, small_work = 0, i;
  datamunge_status                   st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if ((!diagonal && !bipop && o->method != DATAMUNGE_OPTIM_CMA_IPOP) || o->population == 1 ||
      !(o->initial_scale > 0 && o->initial_scale <= 1) ||
      (!diagonal && (o->generations_per_restart == 0 || !(o->tolerance >= 0 && isfinite(o->tolerance)))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid CMA search controls");
  if (!diagonal && n > (SIZE_MAX - 1) / 20 / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dense covariance size overflows");
  block = cma_zeros(4 * n);
  if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "CMA search: out of memory");
  start  = block;
  center = block + n;
  s.point = block + 2 * n;
  s.best  = block + 3 * n;
  memcpy(start, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(start, n, lower, upper, center);
  if (st != DATAMUNGE_OK) goto done;
  s.function          = function;
  s.lower             = lower;
  s.upper             = upper;
  s.n                 = n;
  s.calls             = 0;
  s.best_value        = INFINITY;
  normalized.self     = &s;
  normalized.evaluate = &cma_normalized_evaluate;

  base       = o->population == 0 ? 4 + (size_t)(3 * log((double)n)) : o->population;
  next_large = base;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  while (s.calls < o->evaluations) {
    const size_t                 before = s.calls;
    size_t                       remaining = o->evaluations - before, population = next_large, size;
    double                       scale = 1e-12 < o->initial_scale ? o->initial_scale : 1e-12, local = 0;
    const int                    small = bipop && small_work < large_work;
    datamunge_optim_CMAESOptions controls;
    uint64_t                     seed = 0;
    if (small) {
      double       u = 0, v = 0, small_population, ratio, shrunk;
      const size_t gap = large_work - small_work;
      st               = cma_uniform(&rng, &u);
      if (st != DATAMUNGE_OK) goto done;
      ratio            = (0.5 * (double)next_large) / (double)base;
      ratio            = 1.0 < ratio ? ratio : 1.0;
      small_population = (double)base * pow(ratio, u * u);
      population       = (size_t)((double)remaining < small_population ? (double)remaining : small_population);
      st               = cma_uniform(&rng, &v);
      if (st != DATAMUNGE_OK) goto done;
      shrunk    = scale * pow(10.0, -2 * v);
      scale     = 1e-12 < shrunk ? shrunk : 1e-12;
      remaining = gap < remaining ? gap : remaining;
    } else if (!diagonal) {
      next_large = next_large <= o->evaluations / 2 ? 2 * next_large
                                                    : (next_large < o->evaluations ? o->evaluations : next_large);
    }
    size = remaining < population ? remaining : population;
    st   = datamunge_random_next_u64(&rng, &seed);
    if (st != DATAMUNGE_OK) goto done;
    controls.population_size   = 2 < size ? size : 2;
    controls.initial_step_size = scale;
    controls.max_generations   = diagonal ? remaining : o->generations_per_restart;
    controls.tolerance         = o->tolerance;
    controls.seed              = seed;
    st = cma_run(&normalized, center, n, &controls, diagonal, 1, remaining, &local);
    if (st != DATAMUNGE_OK) goto done;
    if (small)
      small_work += s.calls - before;
    else
      large_work += s.calls - before;
    if (s.calls < o->evaluations)
      for (i = 0; i < n; ++i) {
        st = cma_uniform(&rng, &center[i]);
        if (st != DATAMUNGE_OK) goto done;
      }
  }
  memcpy(coordinates, s.best, n * sizeof(double));
  *value = s.best_value;
done:
  datamunge_free(block);
  return st;
}
