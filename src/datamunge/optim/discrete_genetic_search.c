/** @file discrete_genetic_search.c
 *  @brief Binary/permutation genetic search with islands (discrete_genetic_search.h).
 *
 *  Replaces the C++ <random> distributions with the library samplers: uniform01() for
 *  U(0, 1), uniform01() < 1/2 for std::bernoulli_distribution, uniform_u64() for indices and a
 *  Fisher-Yates shuffle over uniform_u64() for std::shuffle. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/discrete_genetic_search.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_optim_DiscreteGeneticOptions datamunge_optim_DiscreteGeneticOptions_default(void) {
  datamunge_optim_DiscreteGeneticOptions o = {
      1000, 42, DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY, 24, 3, 0.9, 0.1, 0.5, 0, 1, 8};
  return o;
}

void datamunge_optim_DiscreteGeneticResult_free(datamunge_optim_DiscreteGeneticResult* result) {
  if (!result)
    return;
  datamunge_free(result->point);
  result->point = NULL;
  result->size  = 0;
}

/** @brief Run state: islands of evaluated chromosomes and the incumbent. */
typedef struct Search {
  datamunge_optim_DiscreteGeneticObjective      objective;
  void*                                         user;
  const datamunge_optim_DiscreteGeneticOptions* options;
  datamunge_random_Source                       rng;
  size_t                                        dims, count, pop;
  size_t*        genes;       /**< count * pop * dims; island i member m at (i * pop + m) * dims. */
  double*        values;      /**< count * pop. */
  size_t*        sizes;       /**< Members per island. */
  size_t*        next_genes;  /**< pop * dims (generational replacement). */
  double*        next_values; /**< pop. */
  size_t*        child;       /**< dims. */
  size_t*        elite_genes; /**< count * dims (migration). */
  double*        elite_values; /**< count. */
  unsigned char* present;      /**< dims (order crossover). */
  size_t*        best;         /**< dims: incumbent point. */
  int            has_best;
  double         best_value;
  size_t         evaluations;
} Search;

/** @brief Scores @p genes, requires a finite loss, counts the call and keeps the incumbent. */
static datamunge_status evaluate(Search* s, const size_t* genes, double* value) {
  double v = 0.0;
  DATAMUNGE_TRY(s->objective(s->user, genes, s->dims, &v));
  if (!isfinite(v))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Discrete genetic loss must be finite");
  ++s->evaluations;
  if (v < s->best_value) {
    s->best_value = v;
    memcpy(s->best, genes, s->dims * sizeof(size_t));
    s->has_best = 1;
  }
  *value = v;
  return DATAMUNGE_OK;
}

/** @brief Index of the lowest-loss of @p size tournament draws from @p island_size members. */
static datamunge_status parent(Search* s, const double* values, size_t island_size, size_t* out) {
  uint64_t winner = 0, candidate = 0;
  size_t   i;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&s->rng, 0, island_size - 1, &winner));
  for (i = 1; i < s->options->tournament; ++i) {
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&s->rng, 0, island_size - 1, &candidate));
    if (values[candidate] < values[winner])
      winner = candidate;
  }
  *out = (size_t)winner;
  return DATAMUNGE_OK;
}

/** @brief Two ordered distinct loci of a chromosome of length @p n (at least two). */
static datamunge_status loci(Search* s, size_t n, size_t* lo, size_t* hi) {
  uint64_t a = 0, b = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&s->rng, 0, n - 1, &a));
  DATAMUNGE_TRY(datamunge_random_uniform_u64(&s->rng, 0, n - 2, &b));
  if (b >= a)
    ++b;
  *lo = (size_t)(b < a ? b : a);
  *hi = (size_t)(b < a ? a : b);
  return DATAMUNGE_OK;
}

/** @brief Order crossover: keeps a segment of @p genes and fills the rest cyclically in the
 *         order of @p other. */
static datamunge_status order_crossover(Search* s, size_t* genes, const size_t* other) {
  const size_t n  = s->dims;
  size_t       lo = 0, hi = 0, i, insert, read;
  DATAMUNGE_TRY(loci(s, n, &lo, &hi));
  memset(s->present, 0, n);
  for (i = lo; i <= hi; ++i)
    s->present[genes[i]] = 1;
  insert = (hi + 1) % n;
  read   = insert;
  for (i = 0; i < n; ++i) {
    const size_t value = other[read];
    if (!s->present[value]) {
      genes[insert] = value;
      insert        = (insert + 1) % n;
    }
    read = (read + 1) % n;
  }
  return DATAMUNGE_OK;
}

/** @brief Chooses parents in island @p island and writes a feasible child to s->child. */
static datamunge_status offspring(Search* s, size_t island) {
  const datamunge_optim_DiscreteGeneticOptions* o       = s->options;
  const size_t*                                 members = s->genes + island * s->pop * s->dims;
  const double*                                 values  = s->values + island * s->pop;
  const size_t                                  size    = s->sizes[island];
  size_t*                                       genes   = s->child;
  const size_t*                                 other;
  size_t                                        first = 0, second = 0, j;
  double                                        u = 0.0;
  DATAMUNGE_TRY(parent(s, values, size, &first));
  memcpy(genes, members + first * s->dims, s->dims * sizeof(size_t));
  DATAMUNGE_TRY(parent(s, values, size, &second));
  other = members + second * s->dims;
  if (o->encoding == DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY) {
    int cross;
    DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
    cross = u < o->crossover;
    for (j = 0; j < s->dims; ++j) {
      if (cross) {
        DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
        if (u < 0.5)
          genes[j] = other[j];
      }
      DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
      if (u < o->mutation)
        genes[j] = 1 - genes[j];
    }
  } else if (s->dims >= 2) {
    DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
    if (u < o->crossover)
      DATAMUNGE_TRY(order_crossover(s, genes, other));
    DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
    if (u < o->mutation) {
      size_t lo = 0, hi = 0;
      DATAMUNGE_TRY(loci(s, s->dims, &lo, &hi));
      DATAMUNGE_TRY(datamunge_random_uniform01(&s->rng, &u));
      if (u < o->inversion) {
        while (lo < hi) { /* std::reverse(lo, hi + 1) */
          const size_t t = genes[lo];
          genes[lo++]    = genes[hi];
          genes[hi--]    = t;
        }
      } else {
        const size_t t = genes[lo];
        genes[lo]      = genes[hi];
        genes[hi]      = t;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief First lowest-loss member (std::ranges::min_element). */
static size_t min_member(const double* values, size_t size) {
  size_t best = 0, i;
  for (i = 1; i < size; ++i)
    if (values[i] < values[best])
      best = i;
  return best;
}

/** @brief First highest-loss member (std::ranges::max_element). */
static size_t max_member(const double* values, size_t size) {
  size_t worst = 0, i;
  for (i = 1; i < size; ++i)
    if (values[worst] < values[i])
      worst = i;
  return worst;
}

/** @brief Ring migration: each island's champion replaces the next island's worst if better. */
static void migrate(Search* s) {
  size_t i;
  for (i = 0; i < s->count; ++i) {
    const size_t m = min_member(s->values + i * s->pop, s->sizes[i]);
    memcpy(
        s->elite_genes + i * s->dims,
        s->genes + (i * s->pop + m) * s->dims,
        s->dims * sizeof(size_t));
    s->elite_values[i] = s->values[i * s->pop + m];
  }
  for (i = 0; i < s->count; ++i) {
    const size_t d = (i + 1) % s->count;
    const size_t w = max_member(s->values + d * s->pop, s->sizes[d]);
    if (s->elite_values[i] < s->values[d * s->pop + w]) {
      memcpy(
          s->genes + (d * s->pop + w) * s->dims,
          s->elite_genes + i * s->dims,
          s->dims * sizeof(size_t));
      s->values[d * s->pop + w] = s->elite_values[i];
    }
  }
}

/** @brief Allocates @p a * @p b elements of @p size bytes (zeroed), NULL on overflow or failure. */
static void* alloc3(size_t a, size_t b, size_t size) {
  if (b && a > ((size_t)-1) / b)
    return NULL;
  return datamunge_calloc(a * b, size);
}

datamunge_status datamunge_optim_discrete_genetic_search(
    datamunge_optim_DiscreteGeneticObjective      objective,
    void*                                         user,
    size_t                                        dimensions,
    const datamunge_optim_DiscreteGeneticOptions* options,
    datamunge_optim_DiscreteGeneticResult*        result) {
  datamunge_status                              status = DATAMUNGE_OK;
  datamunge_random_MersenneTwister64            engine;
  Search                                        s;
  size_t                                        individual, i, j, sweep = 0;
  const datamunge_optim_DiscreteGeneticOptions* o = options;

  if (!objective || dimensions == 0 || o->evaluations == 0 || o->population < 2 ||
      o->tournament == 0 || o->islands == 0 ||
      (o->encoding != DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY &&
       o->encoding != DATAMUNGE_OPTIM_GENETIC_ENCODING_PERMUTATION) ||
      !(o->crossover >= 0 && o->crossover <= 1 && o->mutation >= 0 && o->mutation <= 1 &&
        o->inversion >= 0 && o->inversion <= 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "Invalid discrete genetic search domain or controls");

  memset(&s, 0, sizeof s);
  s.objective  = objective;
  s.user       = user;
  s.options    = o;
  s.dims       = dimensions;
  s.count      = o->islands < o->evaluations ? o->islands : o->evaluations;
  s.pop        = o->population;
  s.best_value = HUGE_VAL;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  s.rng = datamunge_random_MersenneTwister64_source(&engine);

  /* Islands never hold more than min(population, evaluations) members. */
  if (s.pop > o->evaluations)
    s.pop = o->evaluations;
  s.genes        = (size_t*)(s.count <= ((size_t)-1) / s.pop
                                 ? alloc3(s.count * s.pop, dimensions, sizeof(size_t))
                                 : NULL);
  s.values       = (double*)alloc3(s.count, s.pop, sizeof(double));
  s.sizes        = (size_t*)datamunge_calloc(s.count, sizeof(size_t));
  s.next_genes   = (size_t*)alloc3(s.pop, dimensions, sizeof(size_t));
  s.next_values  = (double*)datamunge_calloc(s.pop, sizeof(double));
  s.child        = (size_t*)datamunge_calloc(dimensions, sizeof(size_t));
  s.elite_genes  = (size_t*)alloc3(s.count, dimensions, sizeof(size_t));
  s.elite_values = (double*)datamunge_calloc(s.count, sizeof(double));
  s.present      = (unsigned char*)datamunge_calloc(dimensions, 1);
  s.best         = (size_t*)datamunge_calloc(dimensions, sizeof(size_t));
  if (!s.genes || !s.values || !s.sizes || !s.next_genes || !s.next_values || !s.child ||
      !s.elite_genes || !s.elite_values || !s.present || !s.best) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "discrete_genetic_search: out of memory");
    goto done;
  }

#define TRY_(expr)              \
  do {                          \
    status = (expr);            \
    if (status != DATAMUNGE_OK) \
      goto done;                \
  } while (0)

  /* Round-robin initialization. */
  for (individual = 0; individual < o->population && s.evaluations < o->evaluations; ++individual) {
    for (i = 0; i < s.count; ++i) {
      size_t* genes = s.child;
      if (s.evaluations == o->evaluations)
        break;
      if (o->encoding == DATAMUNGE_OPTIM_GENETIC_ENCODING_BINARY) {
        for (j = 0; j < dimensions; ++j) {
          double u = 0.0;
          TRY_(datamunge_random_uniform01(&s.rng, &u));
          genes[j] = u < 0.5;
        }
      } else {
        for (j = 0; j < dimensions; ++j)
          genes[j] = j;
        for (j = dimensions; j > 1; --j) { /* Fisher-Yates (replaces std::shuffle) */
          uint64_t pick = 0;
          size_t   t;
          TRY_(datamunge_random_uniform_u64(&s.rng, 0, (uint64_t)(j - 1), &pick));
          t                   = genes[j - 1];
          genes[j - 1]        = genes[(size_t)pick];
          genes[(size_t)pick] = t;
        }
      }
      {
        const size_t slot = i * s.pop + s.sizes[i];
        double       v    = 0.0;
        TRY_(evaluate(&s, genes, &v));
        memcpy(s.genes + slot * dimensions, genes, dimensions * sizeof(size_t));
        s.values[slot] = v;
        ++s.sizes[i];
      }
    }
  }

  while (s.evaluations < o->evaluations) {
    for (i = 0; i < s.count; ++i) {
      size_t* members = s.genes + i * s.pop * dimensions;
      double* values  = s.values + i * s.pop;
      if (s.evaluations == o->evaluations)
        break;
      if (o->steady_state) {
        double v = 0.0;
        size_t worst;
        TRY_(offspring(&s, i));
        TRY_(evaluate(&s, s.child, &v));
        worst = max_member(values, s.sizes[i]);
        if (v < values[worst]) {
          memcpy(members + worst * dimensions, s.child, dimensions * sizeof(size_t));
          values[worst] = v;
        }
      } else {
        const size_t elite = min_member(values, s.sizes[i]);
        size_t       next  = 1;
        memcpy(s.next_genes, members + elite * dimensions, dimensions * sizeof(size_t));
        s.next_values[0] = values[elite];
        while (next < s.sizes[i] && s.evaluations < o->evaluations) {
          TRY_(offspring(&s, i));
          TRY_(evaluate(&s, s.child, &s.next_values[next]));
          memcpy(s.next_genes + next * dimensions, s.child, dimensions * sizeof(size_t));
          ++next;
        }
        memcpy(members, s.next_genes, next * dimensions * sizeof(size_t));
        memcpy(values, s.next_values, next * sizeof(double));
        s.sizes[i] = next;
      }
    }
    ++sweep;
    if (s.evaluations < o->evaluations && s.count > 1 && o->migration_interval != 0 &&
        sweep % o->migration_interval == 0)
      migrate(&s);
  }
#undef TRY_

  result->point = s.best;
  result->size  = s.has_best ? dimensions : 0;
  if (!s.has_best) {
    datamunge_free(s.best);
    result->point = NULL;
  }
  s.best              = NULL;
  result->value       = s.best_value;
  result->evaluations = s.evaluations;
done:
  datamunge_free(s.genes);
  datamunge_free(s.values);
  datamunge_free(s.sizes);
  datamunge_free(s.next_genes);
  datamunge_free(s.next_values);
  datamunge_free(s.child);
  datamunge_free(s.elite_genes);
  datamunge_free(s.elite_values);
  datamunge_free(s.present);
  datamunge_free(s.best);
  return status;
}
