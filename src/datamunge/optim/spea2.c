/** @file spea2.c
 *  @brief Single SPEA2 scoring, archive selection and seeded producing pipeline. */
#include <datamunge/optim/spea2.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/multi_objective.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <string.h>

typedef datamunge_optim_SPEA2Candidate Candidate;
typedef datamunge_optim_SPEA2Options Options;

/* ------------------------------------------------------------------ helpers */

/** @brief Invocation-local work and history accounting. */
typedef struct sp_context {
  const Options* options;  /**< Controls. */
  size_t* evaluations;     /**< Callback counter. */
  size_t* dominance_tests; /**< Dominance counter. */
  size_t* distance_calls;  /**< Distance counter. */
  size_t* archive_removals;/**< Removal counter. */
  size_t retained;         /**< History units retained. */
  size_t** removed;        /**< Optional removed-index sink (dynamic array). */
  size_t* removed_count;   /**< Its length. */
  size_t removed_cap;      /**< Its capacity. */
} sp_context;

/** @brief Increments a work counter before its policy/capacity overflows. */
static datamunge_status sp_count(size_t* value, size_t cap) {
  if (*value == SIZE_MAX || (cap && *value >= cap)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: work");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Admits @p n retained history units. */
static datamunge_status sp_copy(sp_context* c, size_t n) {
  if (n > SIZE_MAX - c->retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: history capacity");
  c->retained += n;
  if (c->options->max_history_values && c->retained > c->options->max_history_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: history");
  return DATAMUNGE_OK;
}

/** @brief Allocation of @p count elements of @p size bytes (at least one element). */
static datamunge_status sp_array(void** p, size_t count, size_t size) {
  if (!count) count = 1;
  if (count > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
  *p = datamunge_alloc(count * size);
  return *p ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
}

/** @brief Grows a dynamic index array to hold @p need entries. */
static datamunge_status sp_grow(size_t** p, size_t* capacity, size_t need) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t c = *capacity ? *capacity : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > SIZE_MAX / sizeof **p) return datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
  size_t* q = (size_t*)datamunge_realloc(*p, c * sizeof **p);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
  *p = q;
  *capacity = c;
  return DATAMUNGE_OK;
}

/** @brief Validates a complete finite objective vector (dimension 0 accepts any positive size). */
static datamunge_status sp_objective(const double* f, size_t size, size_t dimension) {
  if (!size || (dimension && size != dimension))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2: objective dimension");
  for (size_t k = 0; k < size; ++k)
    if (!isfinite(f[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2: finite objectives");
  return DATAMUNGE_OK;
}

/** @brief Ascending stable merge sort of doubles with scratch @p tmp. */
static void sp_sort(double* a, double* tmp, size_t n) {
  for (size_t width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = width < n - lo ? lo + width : n;
      const size_t hi = 2 * width < n - lo ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Monotone, exact-at-endpoints a + t (b - a): std::lerp semantics, implemented from the
 *         reference formulation in P0811R3. */
static double sp_lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

/** @brief Finite Euclidean objective distance accumulated with hypotl in long double. */
static datamunge_status sp_distance(sp_context* c, const double* a, const double* b, size_t m, double* out) {
  DATAMUNGE_TRY(sp_count(c->distance_calls, c->options->max_distance_calls));
  long double norm = 0;
  for (size_t k = 0; k < m; ++k) norm = hypotl(norm, (long double)a[k] - b[k]);
  if (!isfinite(norm) || norm > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "SPEA2: objective distance");
  *out = (double)norm;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ fitness and selection */

/** @brief Raw + density fitness of a complete pool (rows @p f of @p m objectives). */
static datamunge_status sp_assign_fitness(sp_context* c, const double* const* f, size_t P, size_t m, Candidate* pool) {
  if (P && P > SIZE_MAX / P) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: dominance matrix capacity");
  if (c->options->max_pool_size && P > c->options->max_pool_size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: pool");
  datamunge_status s = DATAMUNGE_OK;
  size_t* strength = NULL;
  unsigned char* dom = NULL;
  double* dists = NULL;
  double* tmp = NULL;
  if ((s = sp_array((void**)&strength, P, sizeof *strength))) goto done;
  if ((s = sp_array((void**)&dom, P * P, 1))) goto done;
  if ((s = sp_array((void**)&dists, P, sizeof *dists))) goto done;
  if ((s = sp_array((void**)&tmp, P, sizeof *tmp))) goto done;
  memset(strength, 0, (P ? P : 1) * sizeof *strength);
  memset(dom, 0, P ? P * P : 1);
  for (size_t i = 0; i < P; ++i)
    for (size_t j = 0; j < P; ++j)
      if (i != j) {
        if ((s = sp_count(c->dominance_tests, c->options->max_dominance_tests))) goto done;
        if (datamunge_optim_dominates(f[i], f[j], m)) {
          dom[i * P + j] = 1;
          ++strength[i];
        }
      }
  for (size_t i = 0; i < P; ++i) {
    double raw = 0.0;
    for (size_t j = 0; j < P; ++j)
      if (dom[j * P + i]) raw += (double)strength[j];
    size_t d = 0;
    for (size_t j = 0; j < P; ++j)
      if (i != j) {
        if ((s = sp_distance(c, f[i], f[j], m, &dists[d]))) goto done;
        ++d;
      }
    sp_sort(dists, tmp, d);
    const size_t k = (size_t)sqrt((double)P);
    const size_t want = k ? k - 1 : 0;
    const double kth = d == 0 ? 0.0 : dists[d - 1 < want ? d - 1 : want];
    pool[i].pool_index = i;
    pool[i].strength = strength[i];
    pool[i].raw = raw;
    pool[i].density = 1.0 / (kth + 2.0);
    pool[i].fitness = raw + pool[i].density;
    if (!isfinite(pool[i].fitness)) {
      s = datamunge_error(DATAMUNGE_OVERFLOW, "SPEA2: fitness");
      goto done;
    }
  }
done:
  datamunge_free(strength);
  datamunge_free(dom);
  datamunge_free(dists);
  datamunge_free(tmp);
  return s;
}

/** @brief Fitness-then-index order of dominated candidates (indices into @p pool). */
static void sp_sort_dominated(size_t* a, size_t* tmp, size_t n, const Candidate* pool) {
  for (size_t width = 1; width < n; width = width > n / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = width < n - lo ? lo + width : n;
      const size_t hi = 2 * width < n - lo ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        const Candidate* x = &pool[a[j]];
        const Candidate* y = &pool[a[i]];
        const int less = x->fitness < y->fitness || (x->fitness == y->fitness && x->pool_index < y->pool_index);
        tmp[k++] = less ? a[j++] : a[i++];
      }
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Environmental selection of at most @p cap pool members into @p archive (pool indices,
 *         capacity P); sets @p count. */
static datamunge_status sp_select(sp_context* c, const double* const* f, size_t P, size_t m, const Candidate* pool,
                                  size_t cap, size_t* archive, size_t* count) {
  datamunge_status s = DATAMUNGE_OK;
  size_t* dominated = NULL;
  size_t* tmp = NULL;
  double* sorted = NULL;
  double* scratch = NULL;
  size_t A = 0, D = 0;
  if ((s = sp_array((void**)&dominated, P, sizeof *dominated))) goto done;
  for (size_t i = 0; i < P; ++i) {
    if (pool[i].fitness < 1.0)
      archive[A++] = i;
    else
      dominated[D++] = i;
  }
  if (A < cap) {
    if ((s = sp_array((void**)&tmp, D, sizeof *tmp))) goto done;
    sp_sort_dominated(dominated, tmp, D, pool);
    for (size_t i = 0; i < D && A < cap; ++i) archive[A++] = dominated[i];
    goto done;
  }
  while (A > cap) {
    const size_t w = A - 1;
    if (A > SIZE_MAX / w) {
      s = datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
      goto done;
    }
    datamunge_free(sorted);
    sorted = NULL;
    if ((s = sp_array((void**)&sorted, A * w, sizeof *sorted))) goto done;
    if (!scratch && (s = sp_array((void**)&scratch, A, sizeof *scratch))) goto done;
    for (size_t i = 0; i < A; ++i) {
      double* row = sorted + i * w;
      size_t d = 0;
      for (size_t j = 0; j < A; ++j)
        if (i != j) {
          if ((s = sp_distance(c, f[archive[i]], f[archive[j]], m, &row[d]))) goto done;
          ++d;
        }
      sp_sort(row, scratch, w);
    }
    size_t victim = 0;
    for (size_t i = 1; i < A; ++i) {
      const double* ri = sorted + i * w;
      const double* rv = sorted + victim * w;
      for (size_t t = 0; t < w; ++t) {
        if (ri[t] < rv[t]) {
          victim = i;
          break;
        }
        if (ri[t] > rv[t]) break;
      }
    }
    if ((s = sp_count(c->archive_removals, 0))) goto done;
    if (c->removed) {
      if ((s = sp_copy(c, 1))) goto done;
      if ((s = sp_grow(c->removed, &c->removed_cap, *c->removed_count + 1))) goto done;
      (*c->removed)[(*c->removed_count)++] = pool[archive[victim]].pool_index;
    }
    memmove(archive + victim, archive + victim + 1, (A - victim - 1) * sizeof *archive);
    --A;
  }
done:
  *count = A;
  datamunge_free(dominated);
  datamunge_free(tmp);
  datamunge_free(sorted);
  datamunge_free(scratch);
  return s;
}

/* ------------------------------------------------------------------ public API */

datamunge_optim_SPEA2Options datamunge_optim_SPEA2Options_default(void) {
  Options o;
  o.population_size = 100;
  o.archive_size = 0;
  o.max_generations = 250;
  o.crossover_rate = 0.9;
  o.eta_crossover = 15.0;
  o.mutation_rate = -1.0;
  o.eta_mutation = 20.0;
  o.seed = 42;
  o.max_pool_size = 2000;
  o.max_evaluations = 1000000;
  o.max_dominance_tests = 100000000;
  o.max_distance_calls = 1000000000;
  o.max_history_values = 5000000;
  return o;
}

void datamunge_optim_SPEA2Selection_free(datamunge_optim_SPEA2Selection* r) {
  if (!r) return;
  datamunge_free(r->pool);
  datamunge_free(r->selected);
  datamunge_free(r->truncated);
  memset(r, 0, sizeof *r);
}

void datamunge_optim_SPEA2Run_free(datamunge_optim_SPEA2Run* r) {
  if (!r) return;
  datamunge_free(r->front_x);
  datamunge_free(r->front_f);
  for (size_t g = 0; g < r->generation_count; ++g) {
    datamunge_optim_SPEA2Generation* gen = &r->generations[g];
    datamunge_free(gen->pool);
    datamunge_free(gen->pool_x);
    datamunge_free(gen->pool_f);
    datamunge_free(gen->selected);
    datamunge_free(gen->truncated);
  }
  datamunge_free(r->generations);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_optim_spea2_select_trace(const double* const* objectives, const size_t* sizes,
                                                    size_t count, size_t capacity, const Options* options,
                                                    datamunge_optim_SPEA2Selection* out) {
  memset(out, 0, sizeof *out);
  const Options o = options ? *options : datamunge_optim_SPEA2Options_default();
  if (!capacity) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2: archive capacity");
  if (o.max_pool_size && count > o.max_pool_size) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: objective pool");
  size_t evaluations = 0, removals = 0;
  sp_context c;
  memset(&c, 0, sizeof c);
  c.options = &o;
  c.evaluations = &evaluations;
  c.dominance_tests = &out->dominance_tests;
  c.distance_calls = &out->distance_calls;
  c.archive_removals = &removals;
  datamunge_status s = DATAMUNGE_OK;
  size_t* archive = NULL;
  size_t dimension = 0, kept = 0;
  for (size_t i = 0; i < count; ++i) {
    if ((s = sp_objective(objectives[i], sizes[i], dimension))) goto done;
    dimension = sizes[i];
    if ((s = sp_copy(&c, 5)) || (s = sp_copy(&c, sizes[i]))) goto done;
  }
  if ((s = sp_array((void**)&out->pool, count, sizeof *out->pool))) goto done;
  out->pool_count = count;
  if ((s = sp_assign_fitness(&c, objectives, count, dimension, out->pool))) goto done;
  c.removed = &out->truncated;
  c.removed_count = &out->truncated_count;
  if ((s = sp_array((void**)&archive, count, sizeof *archive))) goto done;
  if ((s = sp_select(&c, objectives, count, dimension, out->pool, capacity, archive, &kept))) goto done;
  if ((s = sp_copy(&c, kept))) goto done;
  if ((s = sp_array((void**)&out->selected, kept, sizeof *out->selected))) goto done;
  for (size_t i = 0; i < kept; ++i) out->selected[i] = out->pool[archive[i]].pool_index;
  out->selected_count = kept;
done:
  datamunge_free(archive);
  if (s) datamunge_optim_SPEA2Selection_free(out);
  return s;
}

/** @brief Optimizer state. */
typedef struct sp_state {
  const datamunge_optim_MultiObjectiveFunction* fn; /**< Objective. */
  const double* lower;                               /**< Lower bounds. */
  const double* upper;                               /**< Upper bounds. */
  size_t n;                                          /**< Dimension. */
  size_t dimension;                                  /**< Objective count (0 before the first call). */
  sp_context* c;                                     /**< Accounting. */
  size_t N;                                          /**< Population. */
  double* pop_f;                                     /**< N x m population objectives (after the first call). */
} sp_state;

/** @brief Checks @p x, evaluates once and stores the objectives in population row @p slot. */
static datamunge_status sp_evaluate(sp_state* st, const double* x, size_t slot) {
  for (size_t j = 0; j < st->n; ++j)
    if (!isfinite(x[j]) || x[j] < st->lower[j] || x[j] > st->upper[j])
      return datamunge_error(DATAMUNGE_OVERFLOW, "SPEA2: offspring bounds");
  DATAMUNGE_TRY(sp_count(st->c->evaluations, st->c->options->max_evaluations));
  const double* values = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(st->fn->evaluate(st->fn->self, x, st->n, &values, &size));
  DATAMUNGE_TRY(sp_objective(values, size, st->dimension));
  if (!st->dimension) DATAMUNGE_TRY(sp_array((void**)&st->pop_f, st->N * size, sizeof *st->pop_f));
  st->dimension = size;
  memcpy(st->pop_f + slot * size, values, size * sizeof *values);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_spea2_run(const datamunge_optim_MultiObjectiveFunction* function,
                                           const double* lower, size_t n, const double* upper, size_t upper_size,
                                           const Options* options, int capture, datamunge_optim_SPEA2Run* out) {
  memset(out, 0, sizeof *out);
  if (!function || !function->evaluate)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2: objective callback required");
  const Options o = options ? *options : datamunge_optim_SPEA2Options_default();
  if (!isfinite(o.crossover_rate) || o.crossover_rate < 0 || o.crossover_rate > 1 || !isfinite(o.mutation_rate) ||
      o.mutation_rate > 1 || !isfinite(o.eta_crossover) || o.eta_crossover <= 0 || !isfinite(o.eta_mutation) ||
      o.eta_mutation <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2: controls");
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2::optimize: bounds must not be empty");
  if (upper_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SPEA2::optimize: lower/upper bound sizes must match");
  for (size_t j = 0; j < n; ++j)
    if (!isfinite(lower[j]) || !isfinite(upper[j]) || !isfinite(upper[j] - lower[j]) || !(lower[j] < upper[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "SPEA2::optimize: lower_bound must be < upper_bound in every dimension");
  const size_t N = o.population_size < 2 ? 2 : o.population_size;
  const size_t Nbar = o.archive_size == 0 ? N : o.archive_size;
  if (N > SIZE_MAX - Nbar || (o.max_pool_size && N + Nbar > o.max_pool_size))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SPEA2: complete pool geometry");
  const double mut_rate = o.mutation_rate < 0.0 ? 1.0 / (double)n : o.mutation_rate;

  sp_context c;
  memset(&c, 0, sizeof c);
  c.options = &o;
  c.evaluations = &out->evaluations;
  c.dominance_tests = &out->dominance_tests;
  c.distance_calls = &out->distance_calls;
  c.archive_removals = &out->archive_removals;
  out->n = n;
  sp_state st = {function, lower, upper, n, 0, &c, N, NULL};
  datamunge_status s = DATAMUNGE_OK;
  double* pop_x = NULL;         /* N x n */
  double* arch_x = NULL;        /* A x n */
  double* arch_f = NULL;        /* A x m */
  double* arch_fit = NULL;      /* A */
  size_t A = 0;
  double* pool_x = NULL;        /* P x n */
  double* pool_f = NULL;        /* P x m */
  const double** rows = NULL;   /* P */
  Candidate* pool = NULL;       /* P */
  size_t* archive = NULL;       /* P */
  size_t* front = NULL;
  size_t* front_sizes = NULL;
  size_t gen_cap = 0;

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  if ((s = sp_array((void**)&pop_x, N * n, sizeof *pop_x))) goto done;
  for (size_t i = 0; i < N; ++i) {
    double* x = pop_x + i * n;
    for (size_t j = 0; j < n; ++j) {
      double u = 0;
      if ((s = datamunge_random_uniform01(&src, &u))) goto done;
      x[j] = sp_lerp(lower[j], upper[j], u);
    }
    if ((s = sp_evaluate(&st, x, i))) goto done;
  }
  const size_t m = st.dimension;
  out->m = m;

  for (size_t gen = 0; gen < o.max_generations; ++gen) {
    const size_t P = N + A;
    if ((s = sp_array((void**)&pool_x, P * n, sizeof *pool_x))) goto done;
    if ((s = sp_array((void**)&pool_f, P * m, sizeof *pool_f))) goto done;
    if ((s = sp_array((void**)&rows, P, sizeof *rows))) goto done;
    if ((s = sp_array((void**)&pool, P, sizeof *pool))) goto done;
    if ((s = sp_array((void**)&archive, P, sizeof *archive))) goto done;
    memcpy(pool_x, pop_x, N * n * sizeof *pool_x);
    memcpy(pool_f, st.pop_f, N * m * sizeof *pool_f);
    if (A) {
      memcpy(pool_x + N * n, arch_x, A * n * sizeof *pool_x);
      memcpy(pool_f + N * m, arch_f, A * m * sizeof *pool_f);
    }
    for (size_t i = 0; i < P; ++i) rows[i] = pool_f + i * m;
    if ((s = sp_assign_fitness(&c, (const double* const*)rows, P, m, pool))) goto done;
    datamunge_optim_SPEA2Generation* g = NULL;
    if (capture) {
      if ((s = sp_copy(&c, 1))) goto done;
      for (size_t i = 0; i < P; ++i)
        if ((s = sp_copy(&c, 5)) || (s = sp_copy(&c, n)) || (s = sp_copy(&c, m))) goto done;
      if (out->generation_count == gen_cap) {
        const size_t cap = gen_cap ? 2 * gen_cap : 8;
        if (cap > SIZE_MAX / sizeof *out->generations) {
          s = datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
          goto done;
        }
        datamunge_optim_SPEA2Generation* q = (datamunge_optim_SPEA2Generation*)datamunge_realloc(
            out->generations, cap * sizeof *out->generations);
        if (!q) {
          s = datamunge_error(DATAMUNGE_NO_MEMORY, "SPEA2: out of memory");
          goto done;
        }
        out->generations = q;
        gen_cap = cap;
      }
      g = &out->generations[out->generation_count++];
      memset(g, 0, sizeof *g);
      g->generation = gen;
      g->evaluations = out->evaluations;
      g->pool_count = P;
      g->pool = pool;
      g->pool_x = pool_x;
      g->pool_f = pool_f;
      pool = NULL;
      pool_x = NULL;
      pool_f = NULL;
      if ((s = sp_array((void**)&pool, P, sizeof *pool))) goto done;
      memcpy(pool, g->pool, P * sizeof *pool);
      if ((s = sp_array((void**)&pool_x, P * n, sizeof *pool_x))) goto done;
      if ((s = sp_array((void**)&pool_f, P * m, sizeof *pool_f))) goto done;
      memcpy(pool_x, g->pool_x, P * n * sizeof *pool_x);
      memcpy(pool_f, g->pool_f, P * m * sizeof *pool_f);
      for (size_t i = 0; i < P; ++i) rows[i] = pool_f + i * m;
      c.removed = &g->truncated;
      c.removed_count = &g->truncated_count;
      c.removed_cap = 0;
    }
    size_t kept = 0;
    if ((s = sp_select(&c, (const double* const*)rows, P, m, pool, Nbar, archive, &kept))) goto done;
    if (capture) {
      if ((s = sp_copy(&c, kept))) goto done;
      if ((s = sp_array((void**)&g->selected, kept, sizeof *g->selected))) goto done;
      for (size_t i = 0; i < kept; ++i) g->selected[i] = pool[archive[i]].pool_index;
      g->selected_count = kept;
      c.removed = NULL;
      c.removed_count = NULL;
    }
    /* The new archive in selection order. */
    datamunge_free(arch_x);
    datamunge_free(arch_f);
    datamunge_free(arch_fit);
    arch_x = arch_f = arch_fit = NULL;
    if ((s = sp_array((void**)&arch_x, kept * n, sizeof *arch_x))) goto done;
    if ((s = sp_array((void**)&arch_f, kept * m, sizeof *arch_f))) goto done;
    if ((s = sp_array((void**)&arch_fit, kept, sizeof *arch_fit))) goto done;
    for (size_t i = 0; i < kept; ++i) {
      memcpy(arch_x + i * n, pool_x + archive[i] * n, n * sizeof *arch_x);
      memcpy(arch_f + i * m, pool_f + archive[i] * m, m * sizeof *arch_f);
      arch_fit[i] = pool[archive[i]].fitness;
    }
    A = kept;
    datamunge_free(pool_x);
    datamunge_free(pool_f);
    datamunge_free((void*)rows);
    datamunge_free(pool);
    datamunge_free(archive);
    pool_x = pool_f = NULL;
    rows = NULL;
    pool = NULL;
    archive = NULL;

    if (gen + 1 == o.max_generations) break;

    /* Mating: binary tournaments on the archive (lower fitness wins), then variation. */
    size_t made = 0;
    while (made < N) {
      size_t parent[2];
      for (int t = 0; t < 2; ++t) {
        uint64_t a = 0, b = 0;
        if ((s = datamunge_random_uniform_u64(&src, 0, (uint64_t)(A - 1), &a))) goto done;
        if ((s = datamunge_random_uniform_u64(&src, 0, (uint64_t)(A - 1), &b))) goto done;
        parent[t] = arch_fit[a] <= arch_fit[b] ? (size_t)a : (size_t)b;
      }
      double* c1 = pop_x + made * n;
      double* c2 = made + 1 < N ? pop_x + (made + 1) * n : NULL;
      double* c2tmp = NULL;
      if (!c2) {
        if ((s = sp_array((void**)&c2tmp, n, sizeof *c2tmp))) goto done;
        c2 = c2tmp;
      }
      s = datamunge_optim_sbx_crossover(arch_x + parent[0] * n, arch_x + parent[1] * n, c1, c2, n, lower, upper,
                                        o.crossover_rate, o.eta_crossover, &src);
      if (!s) s = datamunge_optim_polynomial_mutation(c1, n, lower, upper, mut_rate, o.eta_mutation, &src);
      if (!s) s = sp_evaluate(&st, c1, made);
      if (!s) ++made;
      if (!s && made < N) {
        s = datamunge_optim_polynomial_mutation(c2, n, lower, upper, mut_rate, o.eta_mutation, &src);
        if (!s) s = sp_evaluate(&st, c2, made);
        if (!s) ++made;
      }
      datamunge_free(c2tmp);
      if (s) goto done;
    }
  }

  /* Front: the non-dominated members of the final archive. */
  if ((s = sp_array((void**)&rows, A, sizeof *rows))) goto done;
  if ((s = sp_array((void**)&front, A, sizeof *front))) goto done;
  if ((s = sp_array((void**)&front_sizes, A, sizeof *front_sizes))) goto done;
  for (size_t i = 0; i < A; ++i) rows[i] = arch_f + i * m, front_sizes[i] = m;
  size_t fc = 0;
  datamunge_optim_non_dominated_front((const double* const*)rows, front_sizes, A, front, &fc);
  if ((s = sp_array((void**)&out->front_x, fc * n, sizeof *out->front_x))) goto done;
  if ((s = sp_array((void**)&out->front_f, fc * m, sizeof *out->front_f))) goto done;
  for (size_t i = 0; i < fc; ++i) {
    memcpy(out->front_x + i * n, arch_x + front[i] * n, n * sizeof *arch_x);
    memcpy(out->front_f + i * m, arch_f + front[i] * m, m * sizeof *arch_f);
  }
  out->front_count = fc;
done:
  datamunge_free(pop_x);
  datamunge_free(st.pop_f);
  datamunge_free(arch_x);
  datamunge_free(arch_f);
  datamunge_free(arch_fit);
  datamunge_free(pool_x);
  datamunge_free(pool_f);
  datamunge_free((void*)rows);
  datamunge_free(pool);
  datamunge_free(archive);
  datamunge_free(front);
  datamunge_free(front_sizes);
  if (s) datamunge_optim_SPEA2Run_free(out);
  return s;
}
