/** @file deutsch_jozsa.c
 *  @brief Shared Deutsch-Jozsa circuit and sequential promised comparison.
 */
#include <datamunge/algorithms/deutsch_jozsa.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/** @brief std::vector<std::complex<double>>::max_size(). */
#define DJ_STATE_MAX ((size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_c128))
/** @brief std::vector<int>::max_size(). */
#define DJ_INT_MAX ((size_t)PTRDIFF_MAX / sizeof(int))

/** @brief Checks n and f; yields 2^n. */
static datamunge_status dimension(int n, datamunge_algorithms_DeutschJozsaOracle f, size_t* size) {
  if (n < 0 || n >= 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "deutsch_jozsa: invalid qubit count");
  if (!f) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "deutsch_jozsa: empty callback");
  *size = (size_t)1 << n;
  return DATAMUNGE_OK;
}

/** @brief Allocates a state of @p size amplitudes. */
static datamunge_algorithms_c128* new_state(size_t size) {
  return (datamunge_algorithms_c128*)datamunge_alloc(size * sizeof(datamunge_algorithms_c128));
}

/** @brief Copies a state, or NULL on allocation failure. */
static datamunge_algorithms_c128* copy_state(const datamunge_algorithms_c128* s, size_t size) {
  datamunge_algorithms_c128* c = new_state(size);
  if (c) memcpy(c, s, size * sizeof *c);
  return c;
}

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "deutsch_jozsa: out of memory"); }

/** @brief The circuit; records into @p trace when non-NULL (arrays freed by the caller on failure). */
static datamunge_status circuit(int n, size_t size, datamunge_algorithms_DeutschJozsaOracle f, void* user,
                                datamunge_algorithms_DeutschJozsaTrace* trace,
                                datamunge_algorithms_DeutschJozsaResult* out) {
  datamunge_algorithms_c128* state = new_state(size);
  if (!state) return no_memory();
  datamunge_algorithms_qstate_zero(state, size);
  for (int q = 0; q < n; ++q) datamunge_algorithms_h_gate(state, size, q);
  if (trace) {
    trace->n = n;
    trace->size = size;
    trace->before_oracle = copy_state(state, size);
    trace->truth_table = (int*)datamunge_alloc(size * sizeof(int));
    if (!trace->before_oracle || !trace->truth_table) {
      datamunge_free(state);
      return no_memory();
    }
    memset(trace->truth_table, 0, size * sizeof(int));
    trace->work.oracle_applications = 1;
    trace->work.hadamard_gates = (size_t)n;
    trace->work.butterflies = (size_t)n * (size / 2);
  }
  for (size_t x = 0; x < size; ++x) {
    int value = 0;
    const datamunge_status s = f(user, x, &value);
    if (s != DATAMUNGE_OK) {
      datamunge_free(state);
      return s;
    }
    const int bit = value & 1;
    if (bit) {
      state[x].re = -state[x].re;
      state[x].im = -state[x].im;
    }
    if (trace) {
      trace->truth_table[x] = bit;
      trace->ones += (size_t)bit;
      ++trace->work.callback_calls;
      trace->work.phase_flips += (size_t)bit;
    }
  }
  if (trace) {
    trace->after_oracle = copy_state(state, size);
    if (!trace->after_oracle) {
      datamunge_free(state);
      return no_memory();
    }
  }
  for (int q = 0; q < n; ++q) {
    datamunge_algorithms_h_gate(state, size, q);
    if (trace) {
      ++trace->work.hadamard_gates;
      trace->work.butterflies += size / 2;
    }
  }
  const double p0 = state[0].re * state[0].re + state[0].im * state[0].im;
  out->constant = p0 > 0.5;
  out->prob_all_zero = p0;
  if (trace) {
    trace->result = *out;
    trace->final_state = state;
    trace->mean_phase = 1.0 - 2.0 * ((double)trace->ones / (double)size);
    trace->promise = (trace->ones == 0 || trace->ones == size) ? DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_CONSTANT
                     : (size > 1 && trace->ones == size / 2) ? DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_BALANCED
                                                              : DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_NEITHER;
  } else {
    datamunge_free(state);
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DeutschJozsaTrace_free(datamunge_algorithms_DeutschJozsaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->truth_table);
  datamunge_free(trace->before_oracle);
  datamunge_free(trace->after_oracle);
  datamunge_free(trace->final_state);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_deutsch_jozsa(int n, datamunge_algorithms_DeutschJozsaOracle f, void* user,
                                                    datamunge_algorithms_DeutschJozsaResult* out) {
  size_t size = 0;
  DATAMUNGE_TRY(dimension(n, f, &size));
  if (size > DJ_STATE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "deutsch_jozsa: state capacity");
  return circuit(n, size, f, user, NULL, out);
}

datamunge_status datamunge_algorithms_deutsch_jozsa_trace(int n, datamunge_algorithms_DeutschJozsaOracle f,
                                                          void* user, size_t max_basis_states,
                                                          datamunge_algorithms_DeutschJozsaTrace* out) {
  size_t size = 0;
  DATAMUNGE_TRY(dimension(n, f, &size));
  if ((max_basis_states && size > max_basis_states) || size > DJ_STATE_MAX || size > DJ_INT_MAX ||
      (n > 0 && size > SIZE_MAX / (size_t)n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "deutsch_jozsa_trace: state cap, capacity or work overflow");
  datamunge_algorithms_DeutschJozsaTrace t;
  memset(&t, 0, sizeof t);
  t.promise = DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_NEITHER;
  datamunge_algorithms_DeutschJozsaResult r;
  const datamunge_status s = circuit(n, size, f, user, &t, &r);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_DeutschJozsaTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_deutsch_jozsa_classical(int n, datamunge_algorithms_DeutschJozsaOracle f,
                                                              void* user,
                                                              datamunge_algorithms_DeutschJozsaClassicalResult* out) {
  size_t size = 0;
  DATAMUNGE_TRY(dimension(n, f, &size));
  const size_t limit = size == 1 ? 1 : size / 2 + 1;
  int value = 0;
  DATAMUNGE_TRY(f(user, 0, &value));
  const int first = value & 1;
  for (size_t x = 1; x < limit; ++x) {
    DATAMUNGE_TRY(f(user, x, &value));
    if ((value & 1) != first) {
      out->constant = false;
      out->queries = x + 1;
      return DATAMUNGE_OK;
    }
  }
  out->constant = true;
  out->queries = limit;
  return DATAMUNGE_OK;
}
