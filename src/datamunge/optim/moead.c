/** @file moead.c
 *  @brief Shared decomposition optimizer with optional offspring/replacement capture. */
#include <datamunge/optim/moead.h>

#include <datamunge/base/alloc.h>
#include <datamunge/optim/multi_objective.h>
#include <datamunge/random/random.h>

#include "../base/platform/int128.h"

#include <math.h>
#include <string.h>

typedef datamunge_optim_MOEADResult Result;

datamunge_optim_MOEADOptions datamunge_optim_MOEADOptions_default(void) {
  datamunge_optim_MOEADOptions o;
  o.population_size = 100;
  o.max_generations = 250;
  o.neighborhood_size = 20;
  o.decomposition = "tchebycheff";
  o.decomposition_size = 11;
  o.crossover_rate = .9;
  o.eta_crossover = 20;
  o.mutation_rate = -1;
  o.eta_mutation = 20;
  o.seed = 42;
  return o;
}

void datamunge_optim_MOEADResult_free(Result* r) {
  if (!r) return;
  datamunge_free(r->final_x);
  datamunge_free(r->final_f);
  datamunge_free(r->front);
  datamunge_free(r->probe_x);
  datamunge_free(r->probe_f);
  datamunge_free(r->weights);
  datamunge_free(r->neighbors);
  datamunge_free(r->initial_x);
  datamunge_free(r->initial_f);
  datamunge_free(r->initial_ideal);
  datamunge_free(r->steps);
  datamunge_free(r->step_child_x);
  datamunge_free(r->step_child_f);
  datamunge_free(r->step_ideal);
  datamunge_free(r->replacements);
  datamunge_free(r->final_ideal);
  memset(r, 0, sizeof *r);
}

/** @brief Allocation of @p count elements of @p size bytes (NULL on overflow/failure). */
static void* moead_array(size_t count, size_t size) {
  if (!count) count = 1;
  if (count > SIZE_MAX / size) return NULL;
  return datamunge_alloc(count * size);
}

/** @brief c * x / d exactly in 128 bits; returns 0 when the quotient exceeds 64 bits (via @p big). */
static uint64_t moead_muldiv(uint64_t c, uint64_t x, uint32_t d, int* big) {
  uint64_t lo = 0;
  const uint64_t hi = datamunge_mul64(c, x, &lo);
  /* Long division of the 128-bit (hi, lo) by d in 32-bit limbs. */
  const uint32_t limbs[4] = {(uint32_t)(hi >> 32), (uint32_t)hi, (uint32_t)(lo >> 32), (uint32_t)lo};
  uint32_t q[4];
  uint64_t rem = 0;
  for (int i = 0; i < 4; ++i) {
    const uint64_t cur = (rem << 32) | limbs[i];
    q[i] = (uint32_t)(cur / d);
    rem = cur % d;
  }
  *big = q[0] != 0 || q[1] != 0;
  return ((uint64_t)q[2] << 32) | q[3];
}

/** @brief Exact lattice row count C(H + m - 1, m - 1), saturating at SIZE_MAX. */
static size_t moead_lattice_count(size_t H, size_t m) {
  const size_t k = m - 1 < H ? m - 1 : H;
  uint64_t c = 1;
  for (size_t i = 0; i < k; ++i) {
    int big = 0;
    c = moead_muldiv(c, (uint64_t)(H + m - 1 - i), (uint32_t)(i + 1), &big);
    if (big || c > SIZE_MAX) return SIZE_MAX;
  }
  return (size_t)c;
}

/** @brief Solver state. */
typedef struct moead_state {
  datamunge_optim_VectorFn fn; /**< Objective callback. */
  void* self;                  /**< Its context. */
  const double* lower;         /**< Lower bounds. */
  const double* upper;         /**< Upper bounds. */
  size_t n;                    /**< Dimension. */
  size_t m;                    /**< Objectives. */
  int trace;                   /**< Capture enabled. */
  size_t cap;                  /**< Capture quota. */
  int weighted_sum;            /**< Scalarization. */
  Result* r;                   /**< Result. */
  double* ideal;               /**< Current ideal. */
  size_t step_cap;             /**< Allocated steps. */
} moead_state;

/** @brief Admits capture units. */
static datamunge_status moead_admit(moead_state* st, size_t amount) {
  if (!st->trace) return DATAMUNGE_OK;
  size_t* e = &st->r->captured_entries;
  if (amount > SIZE_MAX - *e || (st->cap && (*e > st->cap || amount > st->cap - *e)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MOEAD: capture quota exceeded");
  *e += amount;
  return DATAMUNGE_OK;
}

/** @brief Draws x uniformly in the box. */
static datamunge_status moead_random_point(moead_state* st, datamunge_random_Source* src, double* x) {
  for (size_t j = 0; j < st->n; ++j) {
    double u = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &u));
    x[j] = st->lower[j] + u * (st->upper[j] - st->lower[j]);
  }
  return DATAMUNGE_OK;
}

/** @brief Validated evaluation of a candidate into f (length m). */
static datamunge_status moead_evaluate(moead_state* st, const double* x, double* f) {
  for (size_t j = 0; j < st->n; ++j)
    if (!isfinite(x[j]) || x[j] < st->lower[j] || x[j] > st->upper[j])
      return datamunge_error(DATAMUNGE_OVERFLOW, "MOEAD: variation left finite bounds");
  const double* out = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(st->fn(st->self, x, st->n, &out, &size));
  if (st->trace) ++st->r->evaluations;
  if (size != st->m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD: objective dimension changed");
  for (size_t k = 0; k < size; ++k)
    if (!isfinite(out[k])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MOEAD: nonfinite objective");
  if (size) memcpy(f, out, size * sizeof(double));
  return DATAMUNGE_OK;
}

/** @brief Ideal-anchored scalar score of f under weight w. */
static datamunge_status moead_scalarize(const moead_state* st, const double* f, const double* w, double* out) {
  const double* ideal = st->ideal;
  if (st->weighted_sum) {
    double s = 0.0;
    for (size_t k = 0; k < st->m; ++k) s += w[k] * (f[k] - ideal[k]);
    if (!isfinite(s)) return datamunge_error(DATAMUNGE_OVERFLOW, "MOEAD: scalarization overflow");
    *out = s;
    return DATAMUNGE_OK;
  }
  double g = 0.0;
  for (size_t k = 0; k < st->m; ++k) {
    const double wk = w[k] < 1e-6 ? 1e-6 : w[k];
    const double v = wk * fabs(f[k] - ideal[k]);
    if (g < v) g = v;
  }
  if (!isfinite(g)) return datamunge_error(DATAMUNGE_OVERFLOW, "MOEAD: scalarization overflow");
  *out = g;
  return DATAMUNGE_OK;
}

/** @brief Das-Dennis lattice rows (row-major, Npop x m) in lexicographic order, H divisions. */
static datamunge_status moead_weights(size_t H, size_t m, size_t count, double* w) {
  typedef struct frame {
    size_t left, depth, next;
  } frame;
  size_t* partial = (size_t*)moead_array(m, sizeof(size_t));
  frame* stack = (frame*)moead_array(m + 1, sizeof(frame));
  if (!partial || !stack) {
    datamunge_free(partial);
    datamunge_free(stack);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  }
  size_t top = 0, rows = 0;
  stack[top].left = H;
  stack[top].depth = 0;
  stack[top].next = 0;
  ++top;
  while (top) {
    frame* f = &stack[top - 1];
    if (f->depth == m - 1) {
      partial[f->depth] = f->left;
      if (rows < count)
        for (size_t i = 0; i < m; ++i) w[rows * m + i] = (double)partial[i] / (double)H;
      ++rows;
      --top;
      continue;
    }
    if (f->next > f->left) {
      --top;
      continue;
    }
    const size_t value = f->next++, next_depth = f->depth + 1, remaining = f->left - value;
    partial[f->depth] = value;
    stack[top].left = remaining;
    stack[top].depth = next_depth;
    stack[top].next = 0;
    ++top;
  }
  datamunge_free(partial);
  datamunge_free(stack);
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of idx[lo, hi) by key ascending. */
static void moead_sort(size_t* idx, size_t* tmp, const double* key, size_t lo, size_t hi) {
  if (hi - lo < 2) return;
  const size_t mid = lo + (hi - lo) / 2;
  moead_sort(idx, tmp, key, lo, mid);
  moead_sort(idx, tmp, key, mid, hi);
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) tmp[k++] = key[idx[j]] < key[idx[i]] ? idx[j++] : idx[i++];
  while (i < mid) tmp[k++] = idx[i++];
  while (j < hi) tmp[k++] = idx[j++];
  memcpy(idx + lo, tmp + lo, (hi - lo) * sizeof *idx);
}

/** @brief Appends one step record (trace only). */
static datamunge_status moead_push_step(moead_state* st, size_t T) {
  Result* r = st->r;
  if (r->step_count < st->step_cap) return DATAMUNGE_OK;
  const size_t cap = st->step_cap ? st->step_cap * 2 : 64;
  const size_t n = st->n ? st->n : 1, m = st->m;
  if (cap > SIZE_MAX / sizeof(datamunge_optim_MOEADReplacement) / (T ? T : 1) || cap > SIZE_MAX / sizeof(double) / n ||
      cap > SIZE_MAX / sizeof(double) / m)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  void* p;
  if (!(p = datamunge_realloc(r->steps, cap * sizeof *r->steps))) goto oom;
  r->steps = (datamunge_optim_MOEADStep*)p;
  if (!(p = datamunge_realloc(r->step_child_x, cap * n * sizeof(double)))) goto oom;
  r->step_child_x = (double*)p;
  if (!(p = datamunge_realloc(r->step_child_f, cap * m * sizeof(double)))) goto oom;
  r->step_child_f = (double*)p;
  if (!(p = datamunge_realloc(r->step_ideal, cap * m * sizeof(double)))) goto oom;
  r->step_ideal = (double*)p;
  if (!(p = datamunge_realloc(r->replacements, cap * (T ? T : 1) * sizeof *r->replacements))) goto oom;
  r->replacements = (datamunge_optim_MOEADReplacement*)p;
  st->step_cap = cap;
  return DATAMUNGE_OK;
oom:
  return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
}

/** @brief The solver body; buffers in @p st->r are freed by the caller on failure. */
static datamunge_status moead_solve(moead_state* st, const datamunge_optim_MOEADOptions* o, size_t upper_size,
                                    double** scratch) {
  Result* r = st->r;
  const size_t n = st->n;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD::optimize: bounds must not be empty");
  if (upper_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD::optimize: lower/upper bound sizes must match");
  for (size_t j = 0; j < n; ++j)
    if (!isfinite(st->lower[j]) || !isfinite(st->upper[j]) || !isfinite(st->upper[j] - st->lower[j]) ||
        !(st->lower[j] < st->upper[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "MOEAD::optimize: lower_bound must be < upper_bound in every dimension");
  const char* d = o->decomposition ? o->decomposition : "";
  st->weighted_sum = o->decomposition_size == 12 && memcmp(d, "weighted_sum", 12) == 0;
  if (!st->weighted_sum && !(o->decomposition_size == 11 && memcmp(d, "tchebycheff", 11) == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "MOEAD::optimize: decomposition must be 'tchebycheff' or 'weighted_sum'");
  if (o->population_size < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD: population must be at least two");
  if (o->population_size > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MOEAD: requested population cap exceeded");
  if (!isfinite(o->crossover_rate) || o->crossover_rate < 0 || o->crossover_rate > 1 || !isfinite(o->mutation_rate) ||
      (o->mutation_rate >= 0 && o->mutation_rate > 1) || !isfinite(o->eta_crossover) || o->eta_crossover < 0 ||
      !isfinite(o->eta_mutation) || o->eta_mutation < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD: invalid variation options");
  DATAMUNGE_TRY(moead_admit(st, n));
  DATAMUNGE_TRY(moead_admit(st, n));
  if (!st->fn) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD: objective callback required");
  const double mut_rate = o->mutation_rate < 0.0 ? 1.0 / (double)n : o->mutation_rate;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);

  /* Probe: fixes the objective count. */
  double* probe = (double*)moead_array(n, sizeof(double));
  scratch[0] = probe;
  if (!probe) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  DATAMUNGE_TRY(moead_random_point(st, &src, probe));
  const double* f0 = NULL;
  size_t m = 0;
  DATAMUNGE_TRY(st->fn(st->self, probe, n, &f0, &m));
  if (st->trace) ++r->evaluations;
  if (m < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MOEAD: at least two objectives required");
  if (m > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MOEAD: objective geometry cap exceeded");
  for (size_t k = 0; k < m; ++k)
    if (!isfinite(f0[k])) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "MOEAD: nonfinite objective");
  st->m = r->m = m;
  r->n = n;
  if (st->trace) {
    DATAMUNGE_TRY(moead_admit(st, 1));
    DATAMUNGE_TRY(moead_admit(st, n));
    DATAMUNGE_TRY(moead_admit(st, m));
    r->probe_x = (double*)moead_array(n, sizeof(double));
    r->probe_f = (double*)moead_array(m, sizeof(double));
    if (!r->probe_x || !r->probe_f) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
    memcpy(r->probe_x, probe, n * sizeof(double));
    memcpy(r->probe_f, f0, m * sizeof(double));
  }

  /* Weights: largest lattice not exceeding max(requested, m). */
  const size_t want = o->population_size < m ? m : o->population_size;
  size_t H = 1;
  while (moead_lattice_count(H + 1, m) <= want) ++H;
  const size_t Npop = moead_lattice_count(H, m);
  r->population = Npop;
  double* weights = (double*)moead_array(Npop, m * sizeof(double));
  scratch[1] = weights;
  if (!weights || Npop > SIZE_MAX / m) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  DATAMUNGE_TRY(moead_weights(H, m, Npop, weights));
  if (o->max_generations > (SIZE_MAX - Npop - 1) / Npop)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MOEAD: evaluation count overflow");
  if (st->trace)
    for (size_t i = 0; i < Npop; ++i) {
      DATAMUNGE_TRY(moead_admit(st, 1));
      DATAMUNGE_TRY(moead_admit(st, m));
    }
  const size_t nsize = o->neighborhood_size < 2 ? 2 : o->neighborhood_size;
  const size_t T = nsize < Npop ? nsize : Npop;
  r->neighborhood = T;

  /* Neighborhoods: the T nearest weights by stable sort of squared distances. */
  size_t* neighbors = (size_t*)moead_array(Npop, T * sizeof(size_t));
  size_t* order = (size_t*)moead_array(Npop, sizeof(size_t));
  size_t* tmp = (size_t*)moead_array(Npop, sizeof(size_t));
  double* dist = (double*)moead_array(Npop, sizeof(double));
  scratch[2] = (double*)(void*)neighbors;
  scratch[3] = (double*)(void*)order;
  scratch[4] = (double*)(void*)tmp;
  scratch[5] = dist;
  if (!neighbors || !order || !tmp || !dist) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  for (size_t i = 0; i < Npop; ++i) {
    const double* wi = weights + i * m;
    for (size_t a = 0; a < Npop; ++a) {
      const double* wa = weights + a * m;
      double da = 0.0;
      for (size_t k = 0; k < m; ++k) da += (wi[k] - wa[k]) * (wi[k] - wa[k]);
      dist[a] = da;
      order[a] = a;
    }
    moead_sort(order, tmp, dist, 0, Npop);
    memcpy(neighbors + i * T, order, T * sizeof(size_t));
  }
  if (st->trace)
    for (size_t i = 0; i < Npop; ++i) {
      DATAMUNGE_TRY(moead_admit(st, 1));
      DATAMUNGE_TRY(moead_admit(st, T));
    }

  /* Initial population and ideal. */
  double* X = (double*)moead_array(Npop, n * sizeof(double));
  double* F = (double*)moead_array(Npop, m * sizeof(double));
  st->ideal = (double*)moead_array(m, sizeof(double));
  r->final_x = X;
  r->final_f = F;
  if (!X || !F || !st->ideal || Npop > SIZE_MAX / n) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  for (size_t k = 0; k < m; ++k) st->ideal[k] = INFINITY;
  for (size_t i = 0; i < Npop; ++i) {
    DATAMUNGE_TRY(moead_random_point(st, &src, X + i * n));
    DATAMUNGE_TRY(moead_evaluate(st, X + i * n, F + i * m));
    for (size_t k = 0; k < m; ++k)
      if (F[i * m + k] < st->ideal[k]) st->ideal[k] = F[i * m + k];
  }
  if (st->trace) {
    for (size_t i = 0; i < Npop; ++i) {
      DATAMUNGE_TRY(moead_admit(st, 1));
      DATAMUNGE_TRY(moead_admit(st, n));
      DATAMUNGE_TRY(moead_admit(st, m));
    }
    DATAMUNGE_TRY(moead_admit(st, m));
    r->weights = weights;
    scratch[1] = NULL;
    r->neighbors = neighbors;
    scratch[2] = NULL;
    r->initial_x = (double*)moead_array(Npop, n * sizeof(double));
    r->initial_f = (double*)moead_array(Npop, m * sizeof(double));
    r->initial_ideal = (double*)moead_array(m, sizeof(double));
    if (!r->initial_x || !r->initial_f || !r->initial_ideal) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
    memcpy(r->initial_x, X, Npop * n * sizeof(double));
    memcpy(r->initial_f, F, Npop * m * sizeof(double));
    memcpy(r->initial_ideal, st->ideal, m * sizeof(double));
  }

  /* Generations. */
  double* c1 = (double*)moead_array(n, sizeof(double));
  double* c2 = (double*)moead_array(n, sizeof(double));
  double* fy = (double*)moead_array(m, sizeof(double));
  scratch[6] = c1;
  scratch[7] = c2;
  scratch[8] = fy;
  if (!c1 || !c2 || !fy) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  const double* W = r->weights ? r->weights : weights;
  const size_t* NB = r->neighbors ? r->neighbors : neighbors;
  for (size_t gen = 0; gen < o->max_generations; ++gen) {
    for (size_t i = 0; i < Npop; ++i) {
      uint64_t pa = 0, pb = 0;
      DATAMUNGE_TRY(datamunge_random_uniform_u64(&src, 0, (uint64_t)(T - 1), &pa));
      const size_t a = NB[i * T + (size_t)pa];
      DATAMUNGE_TRY(datamunge_random_uniform_u64(&src, 0, (uint64_t)(T - 1), &pb));
      const size_t b = NB[i * T + (size_t)pb];
      memcpy(c1, X + a * n, n * sizeof(double));
      memcpy(c2, X + b * n, n * sizeof(double));
      DATAMUNGE_TRY(datamunge_optim_sbx_crossover(c1, c2, c1, c2, n, st->lower, st->upper, o->crossover_rate,
                                                  o->eta_crossover, &src));
      DATAMUNGE_TRY(datamunge_optim_polynomial_mutation(c1, n, st->lower, st->upper, mut_rate, o->eta_mutation, &src));
      DATAMUNGE_TRY(moead_evaluate(st, c1, fy));
      for (size_t k = 0; k < m; ++k)
        if (fy[k] < st->ideal[k]) st->ideal[k] = fy[k];
      size_t s = 0;
      if (st->trace) {
        DATAMUNGE_TRY(moead_admit(st, 1));
        DATAMUNGE_TRY(moead_admit(st, n));
        DATAMUNGE_TRY(moead_admit(st, m));
        DATAMUNGE_TRY(moead_admit(st, m));
        DATAMUNGE_TRY(moead_push_step(st, T));
        s = r->step_count;
        r->steps[s].generation = gen;
        r->steps[s].subproblem = i;
        r->steps[s].parent_a = a;
        r->steps[s].parent_b = b;
        memcpy(r->step_child_x + s * n, c1, n * sizeof(double));
        memcpy(r->step_child_f + s * m, fy, m * sizeof(double));
        memcpy(r->step_ideal + s * m, st->ideal, m * sizeof(double));
      }
      for (size_t q = 0; q < T; ++q) {
        const size_t j = NB[i * T + q];
        double child_score = 0, incumbent_score = 0;
        DATAMUNGE_TRY(moead_scalarize(st, fy, W + j * m, &child_score));
        DATAMUNGE_TRY(moead_scalarize(st, F + j * m, W + j * m, &incumbent_score));
        const int replace = child_score <= incumbent_score;
        if (st->trace) {
          DATAMUNGE_TRY(moead_admit(st, 1));
          datamunge_optim_MOEADReplacement* rep = &r->replacements[s * T + q];
          rep->neighbor = j;
          rep->incumbent_score = incumbent_score;
          rep->child_score = child_score;
          rep->replaced = replace;
        }
        if (replace) {
          memcpy(X + j * n, c1, n * sizeof(double));
          memcpy(F + j * m, fy, m * sizeof(double));
        }
      }
      if (st->trace) ++r->step_count;
    }
  }

  if (st->trace) {
    for (size_t i = 0; i < Npop; ++i) {
      DATAMUNGE_TRY(moead_admit(st, 1));
      DATAMUNGE_TRY(moead_admit(st, n));
      DATAMUNGE_TRY(moead_admit(st, m));
    }
    DATAMUNGE_TRY(moead_admit(st, m));
    r->final_ideal = (double*)moead_array(m, sizeof(double));
    if (!r->final_ideal) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
    memcpy(r->final_ideal, st->ideal, m * sizeof(double));
  }
  const double** rows = (const double**)moead_array(Npop, sizeof(double*));
  size_t* sizes = (size_t*)moead_array(Npop, sizeof(size_t));
  r->front = (size_t*)moead_array(Npop, sizeof(size_t));
  scratch[9] = (double*)(void*)rows;
  scratch[10] = (double*)(void*)sizes;
  if (!rows || !sizes || !r->front) return datamunge_error(DATAMUNGE_NO_MEMORY, "MOEAD: out of memory");
  for (size_t i = 0; i < Npop; ++i) {
    rows[i] = F + i * m;
    sizes[i] = m;
  }
  datamunge_optim_non_dominated_front(rows, sizes, Npop, r->front, &r->front_count);
  if (st->trace)
    for (size_t i = 0; i < r->front_count; ++i) {
      DATAMUNGE_TRY(moead_admit(st, 1));
      DATAMUNGE_TRY(moead_admit(st, n));
      DATAMUNGE_TRY(moead_admit(st, m));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_moead_run(const datamunge_optim_MultiObjectiveFunction* function, const double* lower,
                                           size_t n, const double* upper, size_t upper_size,
                                           const datamunge_optim_MOEADOptions* options, int trace, size_t max_entries,
                                           Result* out) {
  memset(out, 0, sizeof *out);
  const datamunge_optim_MOEADOptions o = options ? *options : datamunge_optim_MOEADOptions_default();
  moead_state st;
  memset(&st, 0, sizeof st);
  st.fn = function ? function->evaluate : NULL;
  st.self = function ? function->self : NULL;
  st.lower = lower;
  st.upper = upper;
  st.n = n;
  st.trace = trace != 0;
  st.cap = max_entries;
  st.r = out;
  double* scratch[11] = {NULL};
  const datamunge_status s = moead_solve(&st, &o, upper_size, scratch);
  for (int i = 0; i < 11; ++i) datamunge_free(scratch[i]);
  datamunge_free(st.ideal);
  if (s != DATAMUNGE_OK) datamunge_optim_MOEADResult_free(out);
  return s;
}
