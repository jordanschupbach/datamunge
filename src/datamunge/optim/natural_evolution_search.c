/** @file natural_evolution_search.c
 *  @brief Natural-gradient Gaussian updates and rank-shaped antithetic search
 *         (natural_evolution_search.h). */
#include "boxed_search_detail.h"
#include "symmetric_eigen_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/optim/natural_evolution_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double nes_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double nes_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Counts checked objective calls and keeps the earliest best point. */
typedef struct nes_counter {
  const datamunge_optim_ArbitraryFunction* function;   /**< Objective. */
  size_t                                   n;          /**< Dimension. */
  size_t                                   calls;      /**< Completed calls. */
  double*                                  best;       /**< Earliest best point (n). */
  double                                   best_value; /**< Best value (+inf before the first call). */
} nes_counter;

static datamunge_status nes_observe(nes_counter* c, const double* x, double* value) {
  DATAMUNGE_TRY(datamunge_optim_detail_score(c->function, x, c->n, value));
  ++c->calls;
  if (*value < c->best_value) {
    memcpy(c->best, x, c->n * sizeof(double));
    c->best_value = *value;
  }
  return DATAMUNGE_OK;
}

/** @brief Sort key of index @p i (losses or pair minima). */
static double nes_key(const double* losses, int pairs, size_t i) {
  if (!pairs) return losses[i];
  return losses[2 * i + 1] < losses[2 * i] ? losses[2 * i + 1] : losses[2 * i];
}

/** @brief Stable top-down merge sort of indices by ascending key. */
static void nes_sort(const double* losses, int pairs, size_t* idx, size_t* tmp, size_t count) {
  size_t mid, i, j, k;
  if (count < 2) return;
  mid = count / 2;
  nes_sort(losses, pairs, idx, tmp, mid);
  nes_sort(losses, pairs, idx + mid, tmp, count - mid);
  i = 0, j = mid, k = 0;
  while (i < mid && j < count)
    tmp[k++] = nes_key(losses, pairs, idx[j]) < nes_key(losses, pairs, idx[i]) ? idx[j++] : idx[i++];
  while (i < mid) tmp[k++] = idx[i++];
  while (j < count) tmp[k++] = idx[j++];
  memcpy(idx, tmp, count * sizeof(size_t));
}

/** @brief Scratch for utilities() and ars_weights(). */
typedef struct nes_rank {
  size_t* order;   /**< 2 population. */
  size_t* tmp;     /**< 2 population. */
  double* weights; /**< 2 population. */
} nes_rank;

/** @brief Centered utilities in sample order with tied ranks averaged (NES logarithmic or linear). */
static void nes_utilities(const double* loss, size_t count, int logarithmic, nes_rank* r, double* result) {
  size_t i, start;
  for (i = 0; i < count; ++i) r->order[i] = i;
  nes_sort(loss, 0, r->order, r->tmp, count);
  if (count < 2) {
    for (i = 0; i < count; ++i) result[i] = 0;
    return;
  }
  for (i = 0; i < count; ++i) {
    if (logarithmic) {
      const double v = log((double)count / 2.0 + 1) - log((double)i + 1.0);
      r->weights[i]  = 0.0 < v ? v : 0.0;
    } else {
      r->weights[i] = 0.5 - (double)i / (double)(count - 1);
    }
  }
  if (logarithmic) {
    double total = 0.0;
    for (i = 0; i < count; ++i) total = total + r->weights[i];
    for (i = 0; i < count; ++i) r->weights[i] = r->weights[i] / total - 1.0 / (double)count;
  }
  for (start = 0; start < count;) {
    size_t end = start + 1;
    double average;
    while (end < count && loss[r->order[end]] == loss[r->order[start]]) ++end;
    if (end - start == count) {
      average = 0;
    } else {
      double sum = 0.0;
      for (i = start; i < end; ++i) sum = sum + r->weights[i];
      average = sum / (double)(end - start);
    }
    for (; start < end; ++start) result[r->order[start]] = average;
  }
}

/** @brief Standardized ARS coefficients of antithetic pairs (losses interleaved by pair). */
static void nes_ars_weights(const double* losses, size_t pairs, size_t retained, nes_rank* r, double* weights) {
  long double scale = 0, mean = 0, squares = 0, deviation;
  size_t      i;
  for (i = 0; i < pairs; ++i) r->order[i] = i;
  nes_sort(losses, 1, r->order, r->tmp, pairs);
  for (i = 0; i < retained; ++i) {
    const long double a = fabsl((long double)losses[2 * r->order[i]]);
    const long double b = fabsl((long double)losses[2 * r->order[i] + 1]);
    scale               = scale < a ? a : scale;
    scale               = scale < b ? b : scale;
  }
  for (i = 0; i < pairs; ++i) weights[i] = 0;
  if (scale == 0) return;
  for (i = 0; i < retained; ++i)
    mean += (losses[2 * r->order[i]] / scale + losses[2 * r->order[i] + 1] / scale) / (long double)(2 * retained);
  for (i = 0; i < retained; ++i) {
    const long double a = losses[2 * r->order[i]] / scale - mean;
    const long double b = losses[2 * r->order[i] + 1] / scale - mean;
    squares += a * a + b * b;
  }
  deviation = sqrtl(squares / (long double)(2 * retained));
  if (deviation == 0) return;
  for (i = 0; i < retained; ++i) {
    const size_t index = r->order[i];
    weights[index] = (double)((losses[2 * index + 1] / scale - losses[2 * index] / scale) /
                              ((long double)retained * deviation));
  }
}

/** @brief result = factor * vector (dense row-major n x n, or diagonal). */
static void nes_transform(const double* factor, const double* vector, size_t n, int full, double* result) {
  size_t i, k;
  for (i = 0; i < n; ++i) {
    if (full) {
      double s = 0.0;
      for (k = 0; k < n; ++k) s = s + factor[i * n + k] * vector[k];
      result[i] = s;
    } else {
      result[i] = factor[i] * vector[i];
    }
  }
}

/** @brief factor <- factor * expm(rate / 2 * gradient) via the eigensystem, rescaled to max |.| <= 1.
 *  @param scratch 3 n^2 + n values. */
static void nes_exponential_update(double* factor, double* gradient, size_t n, double rate, double* scratch) {
  double* values    = scratch;
  double* vectors   = scratch + n;
  double* projected = vectors + n * n;
  double  maximum   = 0;
  size_t  i, j, k;
  for (i = 0; i < n * n; ++i) vectors[i] = 0.0;
  datamunge_optim_detail_symmetric_eigensystem(gradient, n, -INFINITY, values, vectors);
  for (i = 0; i < n; ++i) {
    for (j = 0; j < n; ++j) {
      double projection = 0;
      for (k = 0; k < n; ++k) projection += factor[i * n + k] * vectors[k * n + j];
      projected[i * n + j] = projection * exp(nes_clamp(0.5 * rate * values[j], -3.0, 3.0));
    }
  }
  for (i = 0; i < n; ++i) {
    for (j = 0; j < n; ++j) {
      double s = 0.0, a;
      for (k = 0; k < n; ++k) s = s + projected[i * n + k] * vectors[j * n + k];
      factor[i * n + j] = s;
      a                 = fabs(s);
      maximum           = maximum < a ? a : maximum;
    }
  }
  if (maximum > 1)
    for (i = 0; i < n * n; ++i) factor[i] /= maximum;
}

datamunge_optim_NaturalSearchOptions datamunge_optim_NaturalSearchOptions_default(void) {
  datamunge_optim_NaturalSearchOptions o;
  o.evaluations         = 1000;
  o.seed                = 42;
  o.method              = DATAMUNGE_OPTIM_NES_SNES;
  o.population          = 24;
  o.scale               = 0.15;
  o.learning_rate       = 0.1;
  o.covariance_rate     = 0.2;
  o.retained_directions = 0;
  return o;
}

/** @brief Maps a clamped unit point into @p trial and observes it. */
static datamunge_status nes_evaluate(nes_counter* c, const double* point, const double* lower, const double* upper,
                                     double* trial, double* value) {
  size_t j;
  for (j = 0; j < c->n; ++j) trial[j] = nes_lerp(lower[j], upper[j], nes_clamp(point[j], 0.0, 1.0));
  return nes_observe(c, trial, value);
}

/** @brief Allocates @p count doubles (at least one), zeroed; NULL on overflow or failure. */
static double* nes_zeros(size_t count) {
  if (count > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_calloc(count ? count : 1, sizeof(double));
}

datamunge_status datamunge_optim_NaturalEvolutionSearch_optimize(
    const datamunge_optim_NaturalSearchOptions* o, const datamunge_optim_ArbitraryFunction* function,
    double* coordinates, size_t n, const double* lower, size_t lower_size, const double* upper, size_t upper_size,
    double* value) {
  const datamunge_optim_NaturalSearchMethod method = o->method;
  const int full = method == DATAMUNGE_OPTIM_NES_XNES;
  const int natural = full || method == DATAMUNGE_OPTIM_NES_SNES;
  const int ars     = method == DATAMUNGE_OPTIM_NES_ARS;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  nes_counter                        c;
  nes_rank                           r = {NULL, NULL, NULL};
  double *trial = NULL, *center = NULL, *best = NULL, *factor = NULL, *first_moment = NULL, *second_moment = NULL;
  double *noise = NULL, *losses = NULL, *mean = NULL, *covariance = NULL, *step = NULL, *candidate = NULL;
  double *coefficients = NULL, *scratch = NULL, ignored = 0, correction1 = 1, correction2 = 1;
  size_t  fsize, pop2, i, j, k;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(datamunge_optim_detail_validate_box(n, lower, lower_size, upper, upper_size, o->evaluations));
  if (!(natural || ars || method == DATAMUNGE_OPTIM_NES_OPENAI_ES) || o->population < 2 ||
      !(o->scale > 0 && o->scale <= 1 && o->learning_rate > 0 && o->learning_rate <= 1) ||
      (natural && !(o->covariance_rate > 0 && o->covariance_rate <= 1)) ||
      (ars && o->retained_directions > o->population))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid natural or antithetic evolution search controls");
  if (full && n > (SIZE_MAX - 1) / 20 / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Natural evolution factor dimensions overflow");
  fsize = full ? n * n : n;
  if (o->population > SIZE_MAX / 2 / sizeof(double) || o->population > SIZE_MAX / 2 / sizeof(size_t) || (n && o->population > SIZE_MAX / sizeof(double) / n))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "natural evolution search: out of memory");
  pop2          = 2 * o->population;
  trial         = nes_zeros(n);
  center        = nes_zeros(n);
  best          = nes_zeros(n);
  factor        = nes_zeros(fsize);
  first_moment  = nes_zeros(n);
  second_moment = nes_zeros(n);
  noise         = nes_zeros(o->population * n);
  losses        = nes_zeros(pop2);
  mean          = nes_zeros(n);
  covariance    = nes_zeros(fsize);
  step          = nes_zeros(n);
  candidate     = nes_zeros(n);
  coefficients  = nes_zeros(pop2);
  scratch       = full ? nes_zeros(3 * fsize + n) : nes_zeros(1);
  r.order       = (size_t*)datamunge_calloc(pop2, sizeof(size_t));
  r.tmp         = (size_t*)datamunge_calloc(pop2, sizeof(size_t));
  r.weights     = nes_zeros(pop2);
  if (!trial || !center || !best || !factor || !first_moment || !second_moment || !noise || !losses || !mean ||
      !covariance || !step || !candidate || !coefficients || !scratch || !r.order || !r.tmp || !r.weights) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "natural evolution search: out of memory");
    goto done;
  }

  memcpy(trial, coordinates, n * sizeof(double));
  st = datamunge_optim_detail_normalize_start(trial, n, lower, upper, center);
  if (st != DATAMUNGE_OK) goto done;
  c.function   = function;
  c.n          = n;
  c.calls      = 0;
  c.best       = best;
  c.best_value = INFINITY;
  st           = nes_observe(&c, trial, &ignored);
  if (st != DATAMUNGE_OK) goto done;

  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  for (j = 0; j < n; ++j) factor[full ? j * n + j : j] = o->scale;
  while (c.calls < o->evaluations) {
    const size_t remaining = o->evaluations - c.calls;
    const size_t limit     = remaining / (natural ? 1 : 2);
    const size_t count     = limit < o->population ? limit : o->population;
    size_t       nl        = 0;
    if (count == 0) {
      st = nes_evaluate(&c, center, lower, upper, trial, &ignored);
      break;
    }
    for (i = 0; i < count * n; ++i) noise[i] = 0;
    for (i = 0; i < count; ++i) {
      double* sample = noise + i * n;
      for (j = 0; j < n; ++j) {
        if (lower[j] != upper[j]) {
          double z = 0;
          st       = datamunge_random_normal(&rng, &z);
          if (st != DATAMUNGE_OK) goto done;
          sample[j] = 0.0 + 1.0 * z;
        }
      }
      nes_transform(factor, sample, n, full, step);
      for (j = 0; j < n; ++j) candidate[j] = center[j] + step[j];
      st = nes_evaluate(&c, candidate, lower, upper, trial, &losses[nl++]);
      if (st != DATAMUNGE_OK) goto done;
      if (!natural) {
        for (j = 0; j < n; ++j) candidate[j] = center[j] - step[j];
        st = nes_evaluate(&c, candidate, lower, upper, trial, &losses[nl++]);
        if (st != DATAMUNGE_OK) goto done;
      }
    }

    for (j = 0; j < n; ++j) mean[j] = 0;
    if (natural) {
      nes_utilities(losses, count, 1, &r, coefficients);
      for (i = 0; i < fsize; ++i) covariance[i] = 0;
      for (i = 0; i < count; ++i) {
        const double* noise_i = noise + i * n;
        const double  weight  = coefficients[i];
        for (j = 0; j < n; ++j) {
          mean[j] += weight * noise_i[j];
          if (full) {
            for (k = 0; k < n; ++k) covariance[j * n + k] += weight * (noise_i[j] * noise_i[k] - (double)(j == k));
          } else {
            covariance[j] += weight * (noise_i[j] * noise_i[j] - 1);
          }
        }
      }
      nes_transform(factor, mean, n, full, step);
      memcpy(mean, step, n * sizeof(double));
      if (full) {
        nes_exponential_update(factor, covariance, n, o->covariance_rate, scratch);
      } else {
        for (j = 0; j < n; ++j)
          factor[j] = nes_clamp(factor[j] * exp(0.5 * o->covariance_rate * covariance[j]), 1e-12, 1.0);
      }
    } else {
      if (ars) {
        const size_t keep = o->retained_directions == 0
                                ? count
                                : (o->retained_directions < count ? o->retained_directions : count);
        nes_ars_weights(losses, count, keep, &r, coefficients);
      } else {
        nes_utilities(losses, 2 * count, 0, &r, coefficients);
      }
      for (i = 0; i < count; ++i) {
        const double floor_scale = 1e-12 < o->scale ? o->scale : 1e-12;
        const double weight      = ars ? coefficients[i]
                                       : (coefficients[2 * i] - coefficients[2 * i + 1]) /
                                        (2.0 * (double)count * floor_scale);
        for (j = 0; j < n; ++j) mean[j] += weight * noise[i * n + j];
      }
      if (!ars) {
        correction1 *= 0.9;
        correction2 *= 0.999;
        for (j = 0; j < n; ++j) {
          first_moment[j]  = 0.9 * first_moment[j] + 0.1 * mean[j];
          second_moment[j] = 0.999 * second_moment[j] + 0.001 * mean[j] * mean[j];
          mean[j]          = (first_moment[j] / (1 - correction1)) / (sqrt(second_moment[j] / (1 - correction2)) + 1e-8);
        }
      }
    }
    for (j = 0; j < n; ++j) center[j] = nes_clamp(center[j] + o->learning_rate * mean[j], 0.0, 1.0);
  }
  if (st != DATAMUNGE_OK) goto done;
  memcpy(coordinates, best, n * sizeof(double));
  *value = c.best_value;
done:
  datamunge_free(trial);
  datamunge_free(center);
  datamunge_free(best);
  datamunge_free(factor);
  datamunge_free(first_moment);
  datamunge_free(second_moment);
  datamunge_free(noise);
  datamunge_free(losses);
  datamunge_free(mean);
  datamunge_free(covariance);
  datamunge_free(step);
  datamunge_free(candidate);
  datamunge_free(coefficients);
  datamunge_free(scratch);
  datamunge_free(r.order);
  datamunge_free(r.tmp);
  datamunge_free(r.weights);
  return st;
}
