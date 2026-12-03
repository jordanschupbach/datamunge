/** @file genetic_algorithm.c
 *  @brief Real-coded genetic algorithm generations (genetic_algorithm.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1), 0 + sd * normal() for N(0, sd), uniform_u64() for indices, and a cumulative-weight
 *  roulette for std::discrete_distribution. Ranks use a stable merge sort (ties keep
 *  population order) instead of std::sort. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/genetic_algorithm.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_GAOptions datamunge_optim_GAOptions_default(void) {
  datamunge_optim_GAOptions o = {
      100, 500, 0.8, 0.1, 0.1, {"tournament", 10}, 3, {"blend", 5}, 0.5, 1, 2, 1e-10, 42};
  return o;
}

/** @brief Parsed parent selection rule. */
enum { SELECT_TOURNAMENT, SELECT_ROULETTE, SELECT_RANK };
/** @brief Parsed crossover rule. */
enum { CROSS_SINGLE_POINT, CROSS_UNIFORM, CROSS_BLEND };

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

/** @brief Index drawn with probability proportional to @p weights: the first i whose running
 *         sum exceeds uniform01() * total (the last index if none does). */
static datamunge_status
roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0.0, u = 0.0, acc = 0.0;
  size_t i;
  for (i = 0; i < size; ++i)
    total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (i = 0; i < size; ++i) {
    acc += weights[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

/** @brief First index of the smallest value (ties keep the earlier index). */
static size_t best_index(const double* values, size_t size) {
  size_t b = 0, i;
  for (i = 1; i < size; ++i)
    if (values[i] < values[b])
      b = i;
  return b;
}

/** @brief Draws a parent by tournament or by the prepared roulette/rank weights. */
static datamunge_status select_parent(
    datamunge_random_Source* rng,
    int                      selection,
    const double*            values,
    const double*            weights,
    size_t                   pop,
    size_t                   tournament_size,
    size_t*                  out) {
  if (selection == SELECT_TOURNAMENT) {
    uint64_t best = 0, cand = 0;
    size_t   k;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, pop - 1, &best));
    for (k = 1; k < tournament_size; ++k) {
      DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, pop - 1, &cand));
      if (values[cand] < values[best])
        best = cand;
    }
    *out = (size_t)best;
    return DATAMUNGE_OK;
  }
  return roulette(rng, weights, pop, out);
}

datamunge_status datamunge_optim_GeneticAlgorithm_optimize(
    const datamunge_optim_GAOptions*         options,
    const datamunge_optim_ArbitraryFunction* function,
    double*                                  coordinates,
    size_t                                   n,
    const double*                            lower_bound,
    size_t                                   lower_size,
    const double*                            upper_bound,
    size_t                                   upper_size,
    double*                                  value) {
  datamunge_status                   status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            rng;
  int                                selection, crossover;
  size_t                             pop, i, j, gen, stagnant = 0, final_best;
  double                             prev_best;
  double *x = NULL, *values = NULL, *next_x = NULL, *next_values = NULL, *weights = NULL,
         *child1 = NULL, *child2 = NULL, *swap;
  size_t *order = NULL, *tmp = NULL;

  if (n == 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "GeneticAlgorithm::optimize: coordinates must not be empty");
  if (lower_size != n || upper_size != n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "GeneticAlgorithm::optimize: bound size must match coordinates size");
  for (j = 0; j < n; ++j)
    if (!(lower_bound[j] < upper_bound[j]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "GeneticAlgorithm::optimize: lower_bound must be < upper_bound in every dimension");
  if (options->population_size < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "GeneticAlgorithm::optimize: population_size must be at least 2");

  if (text_is(options->selection_strategy, "tournament"))
    selection = SELECT_TOURNAMENT;
  else if (text_is(options->selection_strategy, "roulette"))
    selection = SELECT_ROULETTE;
  else if (text_is(options->selection_strategy, "rank"))
    selection = SELECT_RANK;
  else
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "GeneticAlgorithm::optimize: unknown selection_strategy '%.*s'",
        (int)options->selection_strategy.size,
        options->selection_strategy.data ? options->selection_strategy.data : "");
  if (text_is(options->crossover_strategy, "single_point"))
    crossover = CROSS_SINGLE_POINT;
  else if (text_is(options->crossover_strategy, "uniform"))
    crossover = CROSS_UNIFORM;
  else if (text_is(options->crossover_strategy, "blend"))
    crossover = CROSS_BLEND;
  else
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "GeneticAlgorithm::optimize: unknown crossover_strategy '%.*s'",
        (int)options->crossover_strategy.size,
        options->crossover_strategy.data ? options->crossover_strategy.data : "");

  pop = options->population_size;
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  rng = datamunge_random_MersenneTwister64_source(&engine);
  if (n > ((size_t)-1) / sizeof(double) / pop)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GeneticAlgorithm: out of memory");
  x           = (double*)datamunge_calloc(pop, n * sizeof(double));
  next_x      = (double*)datamunge_calloc(pop, n * sizeof(double));
  values      = (double*)datamunge_calloc(pop, sizeof(double));
  next_values = (double*)datamunge_calloc(pop, sizeof(double));
  weights     = (double*)datamunge_calloc(pop, sizeof(double));
  child1      = (double*)datamunge_calloc(n, sizeof(double));
  child2      = (double*)datamunge_calloc(n, sizeof(double));
  order       = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  tmp         = (size_t*)datamunge_calloc(pop, sizeof(size_t));
  if (!x || !next_x || !values || !next_values || !weights || !child1 || !child2 || !order ||
      !tmp) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GeneticAlgorithm: out of memory");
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
      double u = 0.0;
      TRY_(datamunge_random_uniform01(&rng, &u));
      x[i * n + j] = lower_bound[j] + u * (upper_bound[j] - lower_bound[j]);
    }
  for (j = 0; j < n; ++j)
    x[j] = clamp(coordinates[j], lower_bound[j], upper_bound[j]);
  for (i = 0; i < pop; ++i)
    TRY_(function->evaluate(function->self, x + i * n, n, &values[i]));
  prev_best = values[best_index(values, pop)];

  for (gen = 0; gen < options->max_generations; ++gen) {
    size_t count = 0;
    double current_best;
    if (selection == SELECT_ROULETTE) {
      double max_val = values[0]; /* *std::max_element (first largest) */
      for (i = 1; i < pop; ++i)
        if (max_val < values[i])
          max_val = values[i];
      for (i = 0; i < pop; ++i)
        weights[i] = (max_val - values[i]) + 1e-9;
    } else if (selection == SELECT_RANK) {
      size_t rank;
      for (i = 0; i < pop; ++i)
        order[i] = i;
      sort_by_value(order, tmp, pop, values);
      for (rank = 0; rank < pop; ++rank)
        weights[order[rank]] = (double)(pop - rank);
    }

    if (options->elitism) {
      const size_t elites = options->elite_count < pop ? options->elite_count : pop;
      for (i = 0; i < pop; ++i)
        order[i] = i;
      sort_by_value(order, tmp, pop, values);
      for (i = 0; i < elites; ++i) {
        memcpy(next_x + count * n, x + order[i] * n, n * sizeof(double));
        next_values[count] = values[order[i]];
        ++count;
      }
    }

    while (count < pop) {
      size_t  p1 = 0, p2 = 0, c;
      double  u = 0.0;
      double* children[2];
      TRY_(select_parent(&rng, selection, values, weights, pop, options->tournament_size, &p1));
      TRY_(select_parent(&rng, selection, values, weights, pop, options->tournament_size, &p2));
      memcpy(child1, x + p1 * n, n * sizeof(double));
      memcpy(child2, x + p2 * n, n * sizeof(double));

      TRY_(datamunge_random_uniform01(&rng, &u));
      if (u < options->crossover_rate) {
        if (crossover == CROSS_SINGLE_POINT) {
          uint64_t cut = 1;
          if (n > 1)
            TRY_(datamunge_random_uniform_u64(&rng, 1, n - 1, &cut));
          for (j = (size_t)cut; j < n; ++j) {
            const double t = child1[j];
            child1[j]      = child2[j];
            child2[j]      = t;
          }
        } else if (crossover == CROSS_UNIFORM) {
          for (j = 0; j < n; ++j) {
            double r = 0.0;
            TRY_(datamunge_random_uniform01(&rng, &r));
            if (r < 0.5) {
              const double t = child1[j];
              child1[j]      = child2[j];
              child2[j]      = t;
            }
          }
        } else {
          for (j = 0; j < n; ++j) {
            const double a = x[p1 * n + j], b = x[p2 * n + j];
            const double lo       = b < a ? b : a; /* std::min */
            const double hi       = a < b ? b : a; /* std::max */
            const double d        = hi - lo;
            const double range_lo = lo - options->blend_alpha * d;
            const double range_hi = hi + options->blend_alpha * d;
            double       r1 = 0.0, r2 = 0.0;
            TRY_(datamunge_random_uniform01(&rng, &r1));
            child1[j] = range_lo + r1 * (range_hi - range_lo);
            TRY_(datamunge_random_uniform01(&rng, &r2));
            child2[j] = range_lo + r2 * (range_hi - range_lo);
          }
        }
      }

      children[0] = child1;
      children[1] = child2;
      for (c = 0; c < 2; ++c) {
        double* child = children[c];
        for (j = 0; j < n; ++j) {
          double r = 0.0;
          TRY_(datamunge_random_uniform01(&rng, &r));
          if (r < options->mutation_rate) {
            const double sd = options->mutation_std_dev * (upper_bound[j] - lower_bound[j]);
            double       z  = 0.0;
            TRY_(datamunge_random_normal(&rng, &z));
            child[j] += 0.0 + sd * z;
          }
          child[j] = clamp(child[j], lower_bound[j], upper_bound[j]);
        }
      }

      memcpy(next_x + count * n, child1, n * sizeof(double));
      TRY_(function->evaluate(function->self, child1, n, &next_values[count]));
      ++count;
      if (count < pop) {
        memcpy(next_x + count * n, child2, n * sizeof(double));
        TRY_(function->evaluate(function->self, child2, n, &next_values[count]));
        ++count;
      }
    }

    swap        = x;
    x           = next_x;
    next_x      = swap;
    swap        = values;
    values      = next_values;
    next_values = swap;

    current_best = values[best_index(values, pop)];
    if (fabs(prev_best - current_best) < options->tolerance) {
      if (++stagnant > 20)
        break;
    } else {
      stagnant = 0;
    }
    prev_best = current_best;
  }
#undef TRY_

  final_best = best_index(values, pop);
  memcpy(coordinates, x + final_best * n, n * sizeof(double));
  *value = values[final_best];
done:
  datamunge_free(x);
  datamunge_free(next_x);
  datamunge_free(values);
  datamunge_free(next_values);
  datamunge_free(weights);
  datamunge_free(child1);
  datamunge_free(child2);
  datamunge_free(order);
  datamunge_free(tmp);
  return status;
}
