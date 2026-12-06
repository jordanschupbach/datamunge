/** @file grover.c
 *  @brief Checked Grover simulation with full-phase capture and selected operator work.
 */
#include <datamunge/algorithms/grover.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief pi rounded to double (std::numbers::pi). */
#define GROVER_PI 3.141592653589793238462643383279502884

typedef datamunge_algorithms_c128 c128;

/** @brief Checked addition. */
static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked multiplication. */
static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Validates n, target and iterations; yields 2^n. */
static datamunge_status geometry(int n, size_t target, int iterations, size_t cap, size_t* out) {
  if (n < 0 || n >= 64 || iterations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Grover invalid n/iterations");
  const size_t N = (size_t)1 << n;
  if (target >= N) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Grover target outside state");
  if ((cap && N > cap) || N > (size_t)PTRDIFF_MAX / sizeof(c128))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover complete state limit");
  *out = N;
  return DATAMUNGE_OK;
}

/** @brief Rejects a nonfinite value. */
static datamunge_status check_finite(c128 z) {
  if (!isfinite(z.re) || !isfinite(z.im))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Grover arithmetic became nonfinite");
  return DATAMUNGE_OK;
}

/** @brief |z|^2 as std::norm. */
static double norm2(c128 z) { return z.re * z.re + z.im * z.im; }

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Grover: out of memory"); }

/** @brief Copy of a state, or NULL. */
static c128* copy_state(const c128* s, size_t size) {
  c128* c = (c128*)datamunge_alloc(size * sizeof *c);
  if (c) memcpy(c, s, size * sizeof *c);
  return c;
}

/** @brief Oracle, mean and diffusion; records into @p capture and counts into @p work when non-NULL. */
static datamunge_status step(c128* state, size_t size, size_t target, datamunge_algorithms_GroverStep* capture,
                             datamunge_algorithms_GroverWork* work) {
  if (work) {
    DATAMUNGE_TRY(add(work->oracle_calls, 1, &work->oracle_calls));
    DATAMUNGE_TRY(add(work->mean_terms, size, &work->mean_terms));
    DATAMUNGE_TRY(add(work->diffusion_updates, size, &work->diffusion_updates));
  }
  state[target].re = -state[target].re;
  state[target].im = -state[target].im;
  if (capture && !(capture->after_oracle = copy_state(state, size))) return no_memory();
  c128 mean = {0, 0};
  for (size_t i = 0; i < size; ++i) {
    mean.re += state[i].re;
    mean.im += state[i].im;
  }
  mean.re /= (double)size;
  mean.im /= (double)size;
  DATAMUNGE_TRY(check_finite(mean));
  if (capture) capture->oracle_mean = mean;
  for (size_t i = 0; i < size; ++i) {
    state[i].re = 2. * mean.re - state[i].re;
    state[i].im = 2. * mean.im - state[i].im;
    DATAMUNGE_TRY(check_finite(state[i]));
  }
  if (capture) {
    if (!(capture->after_diffusion = copy_state(state, size))) return no_memory();
    capture->marked_probability = norm2(state[target]);
  }
  return DATAMUNGE_OK;
}

/** @brief Preparation and iterations; fills @p trace / @p probabilities when non-NULL. */
static datamunge_status execute(int n, size_t target, int iterations, datamunge_algorithms_GroverOptions o,
                                datamunge_algorithms_GroverTrace* trace, double* probabilities,
                                datamunge_algorithms_GroverRun* r) {
  size_t N = 0;
  DATAMUNGE_TRY(geometry(n, target, iterations, o.max_amplitudes, &N));
  if (trace) {
    size_t twoN = 0, inner = 0, prod = 0, units = 0;
    DATAMUNGE_TRY(multiply(2, N, &twoN));
    DATAMUNGE_TRY(add(twoN, 1, &inner));
    DATAMUNGE_TRY(multiply((size_t)iterations, inner, &prod));
    DATAMUNGE_TRY(add(N, prod, &units));
    if (o.max_trace_entries && units > o.max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover complete capture limit");
    trace->captured_entries = units;
    if (iterations) {
      trace->steps = (datamunge_algorithms_GroverStep*)datamunge_alloc((size_t)iterations * sizeof *trace->steps);
      if (!trace->steps) return no_memory();
    }
  }
  memset(r, 0, sizeof *r);
  r->state = (c128*)datamunge_alloc(N * sizeof(c128));
  if (!r->state) return no_memory();
  r->size = N;
  datamunge_algorithms_qstate_zero(r->state, N);
  r->work.initialized_slots = N;
  for (int q = 0; q < n; ++q) {
    datamunge_algorithms_h_gate(r->state, N, q);
    DATAMUNGE_TRY(add(r->work.hadamard_gates, 1, &r->work.hadamard_gates));
    DATAMUNGE_TRY(add(r->work.hadamard_pairs, N / 2, &r->work.hadamard_pairs));
  }
  if (trace && !(trace->initial = copy_state(r->state, N))) return no_memory();
  if (probabilities) probabilities[0] = norm2(r->state[target]);
  for (int k = 0; k < iterations; ++k) {
    datamunge_algorithms_GroverStep record;
    memset(&record, 0, sizeof record);
    record.iteration = k + 1;
    const datamunge_status s = step(r->state, N, target, trace ? &record : NULL, &r->work);
    if (s != DATAMUNGE_OK) {
      datamunge_free(record.after_oracle);
      datamunge_free(record.after_diffusion);
      return s;
    }
    if (trace) trace->steps[trace->step_count++] = record;
    if (probabilities) probabilities[k + 1] = norm2(r->state[target]);
  }
  r->result.measured = datamunge_algorithms_most_probable(r->state, N);
  r->result.success_prob = norm2(r->state[target]);
  r->result.iterations = iterations;
  r->work.argmax_terms = N;
  return DATAMUNGE_OK;
}

/** @brief round(pi/4 sqrt(2^n)). */
static datamunge_status legacy_iterations(int n, int* out) {
  size_t N = 0;
  DATAMUNGE_TRY(geometry(n, 0, 0, 0, &N));
  const double k = round(GROVER_PI / 4 * sqrt((double)N));
  if (k > INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover iteration count limit");
  *out = (int)k;
  return DATAMUNGE_OK;
}

datamunge_algorithms_GroverOptions datamunge_algorithms_GroverOptions_default(void) {
  const datamunge_algorithms_GroverOptions o = {1048576, 1000000};
  return o;
}

void datamunge_algorithms_GroverRun_free(datamunge_algorithms_GroverRun* run) {
  if (!run) return;
  datamunge_free(run->state);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_GroverTrace_free(datamunge_algorithms_GroverTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_GroverRun_free(&trace->run);
  datamunge_free(trace->initial);
  for (size_t i = 0; i < trace->step_count; ++i) {
    datamunge_free(trace->steps[i].after_oracle);
    datamunge_free(trace->steps[i].after_diffusion);
  }
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_grover_step(c128* s, size_t size, size_t target) {
  if (size == 0 || target >= size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Grover step target/state invalid");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(s[i].re) || !isfinite(s[i].im))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Grover step state must be finite");
  return step(s, size, target, NULL, NULL);
}

datamunge_status datamunge_algorithms_grover(int n, size_t target, datamunge_algorithms_GroverResult* out) {
  int iterations = 0;
  DATAMUNGE_TRY(legacy_iterations(n, &iterations));
  const datamunge_algorithms_GroverOptions none = {0, 0};
  datamunge_algorithms_GroverRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = execute(n, target, iterations, none, NULL, NULL, &r);
  if (s == DATAMUNGE_OK) *out = r.result;
  datamunge_algorithms_GroverRun_free(&r);
  return s;
}

datamunge_status datamunge_algorithms_grover_run(int n, size_t target, int iterations,
                                                 datamunge_algorithms_GroverOptions options,
                                                 datamunge_algorithms_GroverRun* out) {
  datamunge_algorithms_GroverRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = execute(n, target, iterations, options, NULL, NULL, &r);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GroverRun_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grover_trace(int n, size_t target, int iterations,
                                                   datamunge_algorithms_GroverOptions options,
                                                   datamunge_algorithms_GroverTrace* out) {
  datamunge_algorithms_GroverTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s = execute(n, target, iterations, options, &t, NULL, &t.run);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GroverTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grover_success_trace(int n, size_t target, int max_iters, double** out,
                                                           size_t* count) {
  size_t N = 0, c = 0;
  DATAMUNGE_TRY(geometry(n, target, max_iters, 0, &N));
  DATAMUNGE_TRY(add((size_t)max_iters, 1, &c));
  double* p = (double*)datamunge_alloc(c * sizeof(double));
  if (!p) return no_memory();
  const datamunge_algorithms_GroverOptions none = {0, 0};
  datamunge_algorithms_GroverRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = execute(n, target, max_iters, none, NULL, p, &r);
  datamunge_algorithms_GroverRun_free(&r);
  if (s != DATAMUNGE_OK) {
    datamunge_free(p);
    return s;
  }
  *out = p;
  *count = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grover_first_peak_iterations(int n, int* out) {
  size_t N = 0;
  DATAMUNGE_TRY(geometry(n, 0, 0, 0, &N));
  if (n <= 1) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const double k = floor(GROVER_PI / (4 * asin(1 / sqrt((double)N))));
  if (k > INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Grover first peak count limit");
  *out = (int)k;
  return DATAMUNGE_OK;
}
