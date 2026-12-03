/** @file hopfield_network.c
 *  @brief Hopfield training, energy and shuffled asynchronous recall (hopfield_network.h). */
#include <datamunge/algorithms/hopfield_network.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_HopfieldOptions Options;
typedef datamunge_algorithms_HopfieldRecallRun Run;
typedef datamunge_algorithms_HopfieldRecallTrace Trace;

/* libstdc++ max_size() of vector<double> and vector<vector<double>>. */
#define DOUBLES_MAX ((size_t)PTRDIFF_MAX / sizeof(double))
#define ROWS_MAX ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Hopfield: out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_square(size_t n, size_t* out) {
  if (n && n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield weight count");
  if (n > DOUBLES_MAX || n > ROWS_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield matrix size");
  *out = n * n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_signs(const int* state, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (state[i] != -1 && state[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield signs must be -1 or +1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_network(const double* const* rows, const size_t* row_sizes, size_t n) {
  size_t i, j;
  for (i = 0; i < n; ++i)
    if (row_sizes[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield square weights required");
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j)
      if (!isfinite(rows[i][j]) || rows[i][j] != rows[j][i] || (i == j && rows[i][j] != 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield finite symmetric zero-diagonal weights required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_state(size_t n, const int* state, size_t state_size) {
  if (state_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield state length");
  return datamunge_algorithms_hopfield_signs(state, state_size);
}

datamunge_status datamunge_algorithms_hopfield_admit(size_t n, Options options) {
  size_t count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_square(n, &count));
  if ((options.max_neurons && n > options.max_neurons) || (options.max_weights && count > options.max_weights))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield matrix policy");
  return DATAMUNGE_OK;
}

static datamunge_status capture(Trace* trace, size_t units, Options options) {
  if (trace) {
    size_t next = 0;
    DATAMUNGE_TRY(add(trace->captured_entries, units, &next));
    if (options.max_trace_entries && next > options.max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield history policy");
    trace->captured_entries = next;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_energy_terms(const double* const* rows, size_t n, const int* state,
                                                            size_t* diagnostic_terms, double* out) {
  double e = 0;
  size_t i, j;
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) {
      e -= rows[i][j] * state[i] * state[j];
      if (diagnostic_terms) DATAMUNGE_TRY(add(*diagnostic_terms, 1, diagnostic_terms));
    }
  e *= .5;
  if (!isfinite(e)) return datamunge_error(DATAMUNGE_OVERFLOW, "Hopfield nonfinite energy");
  *out = e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_energy(const double* const* rows, const size_t* row_sizes, size_t n,
                                                      const int* state, size_t state_size, double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_network(rows, row_sizes, n));
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_state(n, state, state_size));
  return datamunge_algorithms_hopfield_energy_terms(rows, n, state, NULL, out);
}

datamunge_status datamunge_algorithms_hopfield_train(const int* const* patterns, const size_t* pattern_sizes,
                                                     size_t count, Options options, double** weights, size_t* n_out) {
  const size_t n = count ? pattern_sizes[0] : 0;
  size_t p, i, j;
  double *w, inv;
  for (p = 0; p < count; ++p) {
    if (pattern_sizes[p] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield pattern row length");
    DATAMUNGE_TRY(datamunge_algorithms_hopfield_signs(patterns[p], n));
  }
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_admit(n, options));
  *weights = NULL;
  *n_out = n;
  if (n == 0) return DATAMUNGE_OK;
  if (!(w = (double*)datamunge_calloc(n * n, sizeof(double)))) return no_memory();
  for (p = 0; p < count; ++p)
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j)
        if (i != j) w[i * n + j] += (double)(patterns[p][i] * patterns[p][j]);
  inv = 1. / (double)n;
  for (i = 0; i < n * n; ++i) w[i] *= inv;
  *weights = w;
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

/* Grows the per-sweep trace arrays to hold one more sweep. */
static datamunge_status reserve_sweep(Trace* t, size_t n, size_t* capacity) {
  size_t cap;
  void* p;
  if (t->sweep_count < *capacity) return DATAMUNGE_OK;
  cap = *capacity ? 2 * *capacity : 4;
  if (cap > SIZE_MAX / sizeof(datamunge_algorithms_HopfieldSweep) || (n && cap > SIZE_MAX / n / sizeof(datamunge_algorithms_HopfieldUpdate)))
    return no_memory();
  if (!(p = datamunge_realloc(t->sweeps, cap * sizeof(datamunge_algorithms_HopfieldSweep)))) return no_memory();
  t->sweeps = (datamunge_algorithms_HopfieldSweep*)p;
  if (n) {
    if (!(p = datamunge_realloc(t->orders, cap * n * sizeof(size_t)))) return no_memory();
    t->orders = (size_t*)p;
    if (!(p = datamunge_realloc(t->updates, cap * n * sizeof(datamunge_algorithms_HopfieldUpdate)))) return no_memory();
    t->updates = (datamunge_algorithms_HopfieldUpdate*)p;
    if (!(p = datamunge_realloc(t->states_after, cap * n * sizeof(int)))) return no_memory();
    t->states_after = (int*)p;
  }
  *capacity = cap;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const double* const* rows, const size_t* row_sizes, size_t n, const int* initial,
                                size_t state_size, size_t budget, uint64_t seed, Options options, Run* run,
                                Trace* trace, size_t* order, datamunge_random_MersenneTwister64* engine) {
  datamunge_random_Source source;
  double observed_energy = 0;
  size_t k, i, units = 0, capacity = 0;
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_network(rows, row_sizes, n));
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_state(n, initial, state_size));
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_admit(n, options));
  if (trace) {
    DATAMUNGE_TRY(add(1, n, &units));
    DATAMUNGE_TRY(capture(trace, units, options));
  }
  if (n && !(run->state = (int*)datamunge_alloc(n * sizeof(int)))) return no_memory();
  if (n) memcpy(run->state, initial, n * sizeof(int));
  run->n = n;
  for (i = 0; i < n; ++i) order[i] = i;
  datamunge_random_MersenneTwister64_seed(engine, seed);
  source = datamunge_random_source(mt_next, engine);
  if (trace) {
    DATAMUNGE_TRY(datamunge_algorithms_hopfield_energy_terms(rows, n, run->state, &run->work.diagnostic_energy_terms,
                                                             &observed_energy));
    trace->initial_energy = observed_energy;
  }
  for (k = 0; k < budget; ++k) {
    int changed = 0;
    size_t flips = 0;
    datamunge_algorithms_HopfieldUpdate* updates = NULL;
    if (trace) {
      size_t u3 = 0, u2 = 0;
      DATAMUNGE_TRY(add(n, n, &u2));
      DATAMUNGE_TRY(add(n, u2, &u3));
      DATAMUNGE_TRY(add(1, u3, &units));
      DATAMUNGE_TRY(capture(trace, units, options));
      DATAMUNGE_TRY(reserve_sweep(trace, n, &capacity));
      updates = trace->updates ? trace->updates + trace->sweep_count * n : NULL;
    }
    for (i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
      uint64_t pick = 0;
      size_t t;
      DATAMUNGE_TRY(datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick));
      t = order[i - 1];
      order[i - 1] = order[(size_t)pick];
      order[(size_t)pick] = t;
    }
    if (trace && n) memcpy(trace->orders + trace->sweep_count * n, order, n * sizeof(size_t));
    for (i = 0; i < n; ++i) {
      const size_t idx = order[i];
      double field = 0;
      size_t j;
      int before, after;
      for (j = 0; j < n; ++j) {
        field += rows[idx][j] * run->state[j];
        DATAMUNGE_TRY(add(run->work.field_terms, 1, &run->work.field_terms));
      }
      if (!isfinite(field)) return datamunge_error(DATAMUNGE_OVERFLOW, "Hopfield nonfinite field");
      before = run->state[idx];
      after = field >= 0 ? 1 : -1;
      DATAMUNGE_TRY(add(run->work.neuron_updates, 1, &run->work.neuron_updates));
      if (after != before) {
        run->state[idx] = after;
        changed = 1;
        DATAMUNGE_TRY(add(run->work.flips, 1, &run->work.flips));
        ++flips;
      }
      if (updates) {
        updates[i].neuron = idx;
        updates[i].field = field;
        updates[i].before = before;
        updates[i].after = after;
      }
    }
    run->sweeps = k + 1;
    if (trace) {
      datamunge_algorithms_HopfieldSweep* s = &trace->sweeps[trace->sweep_count];
      s->sweep = k + 1;
      s->flips = flips;
      s->energy_before = observed_energy;
      if (n) memcpy(trace->states_after + trace->sweep_count * n, run->state, n * sizeof(int));
      DATAMUNGE_TRY(datamunge_algorithms_hopfield_energy_terms(rows, n, run->state,
                                                               &run->work.diagnostic_energy_terms, &observed_energy));
      s->energy_after = observed_energy;
      ++trace->sweep_count;
    }
    if (!changed) {
      run->stop = DATAMUNGE_ALGORITHMS_HOPFIELD_NO_CHANGE;
      break;
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status recall(const double* const* rows, const size_t* row_sizes, size_t n, const int* state,
                               size_t state_size, size_t max_sweeps, uint64_t seed, Options options, Run* run,
                               Trace* trace) {
  size_t* order = NULL;
  datamunge_random_MersenneTwister64* engine = NULL;
  datamunge_status st;
  memset(run, 0, sizeof(*run));
  run->stop = DATAMUNGE_ALGORITHMS_HOPFIELD_SWEEP_LIMIT;
  if ((n && n <= SIZE_MAX / sizeof(size_t) && !(order = (size_t*)datamunge_alloc(n * sizeof(size_t)))) ||
      !(engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(*engine)))) {
    datamunge_free(order);
    return no_memory();
  }
  st = execute(rows, row_sizes, n, state, state_size, max_sweeps, seed, options, run, trace, order, engine);
  datamunge_free(order);
  datamunge_free(engine);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HopfieldRecallRun_free(run);
  return st;
}

datamunge_status datamunge_algorithms_hopfield_recall_run(const double* const* rows, const size_t* row_sizes, size_t n,
                                                          const int* state, size_t state_size, size_t max_sweeps,
                                                          uint64_t seed, Options options, Run* out) {
  return recall(rows, row_sizes, n, state, state_size, max_sweeps, seed, options, out, NULL);
}

datamunge_status datamunge_algorithms_hopfield_recall_trace(const double* const* rows, const size_t* row_sizes,
                                                            size_t n, const int* state, size_t state_size,
                                                            size_t max_sweeps, uint64_t seed, Options options,
                                                            Trace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = recall(rows, row_sizes, n, state, state_size, max_sweeps, seed, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HopfieldRecallTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_hopfield_hamming(const int* a, size_t a_size, const int* b, size_t b_size,
                                                       size_t* out) {
  size_t d = 0, i;
  if (a_size != b_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield Hamming lengths differ");
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_signs(a, a_size));
  DATAMUNGE_TRY(datamunge_algorithms_hopfield_signs(b, b_size));
  for (i = 0; i < a_size; ++i) d += a[i] != b[i];
  *out = d;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_HopfieldRecallRun_free(Run* run) {
  if (!run) return;
  datamunge_free(run->state);
  memset(run, 0, sizeof(*run));
  run->stop = DATAMUNGE_ALGORITHMS_HOPFIELD_SWEEP_LIMIT;
}

void datamunge_algorithms_HopfieldRecallTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_algorithms_HopfieldRecallRun_free(&trace->run);
  datamunge_free(trace->sweeps);
  datamunge_free(trace->orders);
  datamunge_free(trace->updates);
  datamunge_free(trace->states_after);
  memset(trace, 0, sizeof(*trace));
  trace->run.stop = DATAMUNGE_ALGORITHMS_HOPFIELD_SWEEP_LIMIT;
}
