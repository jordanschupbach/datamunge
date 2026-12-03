/** @file k_medoids.c
 *  @brief Random-start full best-swap k-medoids with optional observations (k_medoids.h). */
#include <datamunge/algorithms/k_medoids.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <math.h>
#include <string.h>

/* libstdc++ vector<double>::max_size() of the C++ API. */
#define DOUBLES_MAX ((size_t)PTRDIFF_MAX / sizeof(double))

static datamunge_status add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "medoids count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "medoids: out of memory"); }

static datamunge_status validate(const double* const* rows, const size_t* sizes, size_t n, size_t k, size_t cells) {
  size_t dim, r, d;
  if (!k || k > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "medoids k");
  dim = sizes[0];
  if (!dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "medoids zero dimension");
  for (r = 0; r < n; ++r) {
    if (sizes[r] != dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "medoids ragged");
    for (d = 0; d < dim; ++d)
      if (!isfinite(rows[r][d])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "medoids nonfinite");
  }
  if (n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "medoids matrix overflow");
  if (cells && n * n > cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "medoids matrix quota");
  if (n * n > DOUBLES_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "medoids matrix size");
  return DATAMUNGE_OK;
}

typedef struct capture {
  datamunge_algorithms_KMedoidsTrace* t;
  size_t cap, cand_cap, state_cap;
} capture;

static datamunge_status admit(capture* c, size_t amount) {
  size_t next;
  if (!c) return DATAMUNGE_OK;
  next = c->t->captured_entries;
  DATAMUNGE_TRY(add(&next, amount));
  if (c->cap && next > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "medoids trace quota");
  c->t->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status distance(const double* a, const double* b, size_t dim, double* out) {
  long double value = 0;
  size_t d;
  for (d = 0; d < dim; ++d) value = hypotl(value, (long double)a[d] - b[d]);
  if (!isfinite(value) || value > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "medoids distance");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status assign(const double* D, size_t n, const size_t* medoids, size_t k, size_t* assignment,
                               datamunge_algorithms_KMedoidsWork* work, double* out) {
  double cost = 0;
  size_t i, c;
  DATAMUNGE_TRY(add(&work->assignment_passes, 1));
  for (i = 0; i < n; ++i) {
    size_t best = 0;
    double bd = INFINITY;
    for (c = 0; c < k; ++c) {
      DATAMUNGE_TRY(add(&work->distance_lookups, 1));
      if (D[i * n + medoids[c]] < bd) {
        bd = D[i * n + medoids[c]];
        best = c;
      }
    }
    assignment[i] = best;
    cost += bd;
    if (!isfinite(cost)) return datamunge_error(DATAMUNGE_OVERFLOW, "medoids objective");
  }
  *out = cost;
  return DATAMUNGE_OK;
}

static datamunge_status push_state(capture* c, const size_t* medoids, size_t k, const size_t* assignment, size_t n,
                                   double cost) {
  datamunge_algorithms_KMedoidsTrace* t = c->t;
  if (t->state_count == c->state_cap) {
    size_t nc = c->state_cap ? 2 * c->state_cap : 8;
    size_t* m;
    size_t* a;
    double* s;
    if (nc > SIZE_MAX / sizeof(size_t) / n) return nomem();
    m = (size_t*)datamunge_realloc(t->state_medoids, nc * k * sizeof(size_t));
    if (!m) return nomem();
    t->state_medoids = m;
    a = (size_t*)datamunge_realloc(t->state_assignments, nc * n * sizeof(size_t));
    if (!a) return nomem();
    t->state_assignments = a;
    s = (double*)datamunge_realloc(t->state_costs, nc * sizeof(double));
    if (!s) return nomem();
    t->state_costs = s;
    c->state_cap = nc;
  }
  memcpy(t->state_medoids + t->state_count * k, medoids, k * sizeof(size_t));
  memcpy(t->state_assignments + t->state_count * n, assignment, n * sizeof(size_t));
  t->state_costs[t->state_count] = cost;
  ++t->state_count;
  return DATAMUNGE_OK;
}

static datamunge_status push_candidate(capture* c, size_t iteration, size_t slot, size_t point, double cost,
                                       int changed) {
  datamunge_algorithms_KMedoidsTrace* t = c->t;
  datamunge_algorithms_KMedoidsCandidate* x;
  if (t->candidate_count == c->cand_cap) {
    size_t nc = c->cand_cap ? 2 * c->cand_cap : 64;
    datamunge_algorithms_KMedoidsCandidate* d =
        (datamunge_algorithms_KMedoidsCandidate*)datamunge_realloc(t->candidates, nc * sizeof(*d));
    if (!d) return nomem();
    t->candidates = d;
    c->cand_cap = nc;
  }
  x = &t->candidates[t->candidate_count++];
  x->iteration = iteration;
  x->slot = slot;
  x->point = point;
  x->cost = cost;
  x->best_changed = changed;
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

static datamunge_status run(const double* const* rows, const size_t* sizes, size_t n, size_t k, size_t limit,
                            uint64_t seed, datamunge_algorithms_KMedoidsResult* result,
                            datamunge_algorithms_KMedoidsWork* work, capture* c) {
  const size_t dim = sizes[0];
  double *D = NULL, cost = 0;
  size_t *idx = NULL, *trial = NULL, *tmp = NULL, i, j, iteration;
  char* is_medoid = NULL;
  datamunge_random_MersenneTwister64* engine = NULL;
  datamunge_random_Source source;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(admit(c, n));
  DATAMUNGE_TRY(admit(c, 1));
  D = (double*)datamunge_calloc(n * n, sizeof(double));
  idx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  trial = (size_t*)datamunge_alloc(k * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  is_medoid = (char*)datamunge_calloc(n, 1);
  engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(*engine));
  result->medoids = (size_t*)datamunge_alloc(k * sizeof(size_t));
  result->assignment = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!D || !idx || !trial || !tmp || !is_medoid || !engine || !result->medoids || !result->assignment) {
    st = nomem();
    goto done;
  }
  result->k = k;
  result->n = n;
  for (i = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j) {
      double dist = 0;
      if ((st = distance(rows[i], rows[j], dim, &dist)) != DATAMUNGE_OK) goto done;
      D[i * n + j] = D[j * n + i] = dist;
      if ((st = add(&work->distance_pairs, 1)) != DATAMUNGE_OK) goto done;
    }
  datamunge_random_MersenneTwister64_seed(engine, seed);
  source = datamunge_random_source(mt_next, engine);
  for (i = 0; i < n; ++i) idx[i] = i;
  for (i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
    uint64_t pick = 0;
    size_t t;
    datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick);
    t = idx[i - 1];
    idx[i - 1] = idx[(size_t)pick];
    idx[(size_t)pick] = t;
  }
  memcpy(result->medoids, idx, k * sizeof(size_t));
  for (i = 0; i < k; ++i) is_medoid[result->medoids[i]] = 1;
  if ((st = assign(D, n, result->medoids, k, result->assignment, work, &cost)) != DATAMUNGE_OK) goto done;
  if (c && (st = push_state(c, result->medoids, k, result->assignment, n, cost)) != DATAMUNGE_OK) goto done;
  for (iteration = 0; iteration < limit; ++iteration) {
    double best_cost = cost;
    size_t best_m = 0, best_o = 0, mi, o;
    int improved = 0;
    for (mi = 0; mi < k; ++mi)
      for (o = 0; o < n; ++o) {
        double tc = 0;
        int changed;
        if (is_medoid[o]) continue;
        if ((st = admit(c, 1)) != DATAMUNGE_OK) goto done;
        memcpy(trial, result->medoids, k * sizeof(size_t));
        trial[mi] = o;
        if ((st = assign(D, n, trial, k, tmp, work, &tc)) != DATAMUNGE_OK) goto done;
        if ((st = add(&work->candidates, 1)) != DATAMUNGE_OK) goto done;
        changed = tc < best_cost - 1e-12;
        if (c && (st = push_candidate(c, iteration, mi, o, tc, changed)) != DATAMUNGE_OK) goto done;
        if (changed) {
          best_cost = tc;
          best_m = mi;
          best_o = o;
          improved = 1;
        }
      }
    if (!improved) {
      if (c) c->t->stop = DATAMUNGE_ALGORITHMS_K_MEDOIDS_NO_IMPROVEMENT;
      break;
    }
    if ((st = admit(c, 1)) != DATAMUNGE_OK) goto done;
    is_medoid[result->medoids[best_m]] = 0;
    result->medoids[best_m] = best_o;
    is_medoid[best_o] = 1;
    if ((st = assign(D, n, result->medoids, k, result->assignment, work, &cost)) != DATAMUNGE_OK) goto done;
    result->iterations = iteration + 1;
    if (c && (st = push_state(c, result->medoids, k, result->assignment, n, cost)) != DATAMUNGE_OK) goto done;
  }
  result->total_cost = cost;
done:
  datamunge_free(D);
  datamunge_free(idx);
  datamunge_free(trial);
  datamunge_free(tmp);
  datamunge_free(is_medoid);
  datamunge_free(engine);
  return st;
}

datamunge_status datamunge_algorithms_k_medoids(const double* const* rows, const size_t* row_sizes, size_t n, size_t k,
                                                size_t max_iterations, uint64_t seed,
                                                datamunge_algorithms_KMedoidsResult* out) {
  datamunge_algorithms_KMedoidsWork work;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  memset(&work, 0, sizeof(work));
  DATAMUNGE_TRY(validate(rows, row_sizes, n, k, 0));
  st = run(rows, row_sizes, n, k, max_iterations, seed, out, &work, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_KMedoidsResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_k_medoids_trace(const double* const* rows, const size_t* row_sizes, size_t n,
                                                      size_t k, size_t max_iterations, uint64_t seed,
                                                      size_t max_entries, size_t max_distance_cells,
                                                      datamunge_algorithms_KMedoidsTrace* out) {
  capture c;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  out->stop = DATAMUNGE_ALGORITHMS_K_MEDOIDS_ITERATION_LIMIT;
  DATAMUNGE_TRY(validate(rows, row_sizes, n, k, max_distance_cells));
  c.t = out;
  c.cap = max_entries;
  c.cand_cap = 0;
  c.state_cap = 0;
  st = run(rows, row_sizes, n, k, max_iterations, seed, &out->result, &out->work, &c);
  if (st != DATAMUNGE_OK) datamunge_algorithms_KMedoidsTrace_free(out);
  return st;
}

void datamunge_algorithms_KMedoidsResult_free(datamunge_algorithms_KMedoidsResult* result) {
  if (!result) return;
  datamunge_free(result->medoids);
  datamunge_free(result->assignment);
  memset(result, 0, sizeof(*result));
}

void datamunge_algorithms_KMedoidsTrace_free(datamunge_algorithms_KMedoidsTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_KMedoidsResult_free(&trace->result);
  datamunge_free(trace->candidates);
  datamunge_free(trace->state_medoids);
  datamunge_free(trace->state_assignments);
  datamunge_free(trace->state_costs);
  memset(trace, 0, sizeof(*trace));
  trace->stop = DATAMUNGE_ALGORITHMS_K_MEDOIDS_ITERATION_LIMIT;
}
