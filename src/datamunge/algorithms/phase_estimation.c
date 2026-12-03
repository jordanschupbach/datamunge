/** @file phase_estimation.c
 *  @brief Counting-register phase estimation (C port of phase_estimation.cpp).
 */
#include <datamunge/algorithms/phase_estimation.h>
#include <datamunge/algorithms/qft.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_c128 c128;
#define PE_PI 3.141592653589793238462643383279502884

datamunge_algorithms_PhaseEstimationOptions datamunge_algorithms_PhaseEstimationOptions_default(void) {
  datamunge_algorithms_PhaseEstimationOptions o;
  o.max_basis_states = 1048576;
  o.max_trace_entries = 1048576;
  return o;
}

void datamunge_algorithms_PhaseEstimationTrace_free(datamunge_algorithms_PhaseEstimationTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->after_hadamards);
  datamunge_free(trace->after_kickback);
  datamunge_free(trace->after_inverse_qft);
  datamunge_free(trace->distribution);
  memset(trace, 0, sizeof *trace);
}

static c128* copy_state(const c128* s, size_t n) {
  c128* p = (c128*)datamunge_alloc(n * sizeof(c128));
  if (p) memcpy(p, s, n * sizeof(c128));
  return p;
}

static datamunge_status run(int t, double phi, const datamunge_algorithms_PhaseEstimationOptions* options, int capture,
                            datamunge_algorithms_PhaseEstimationTrace* out) {
  memset(out, 0, sizeof *out);
  if (t < 0 || t >= (int)(sizeof(size_t) * CHAR_BIT) || !isfinite(phi) || phi < 0 || phi >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "phase estimation qubits/phase");
  const size_t n = (size_t)1 << t;
  if (n > (size_t)PTRDIFF_MAX / sizeof(c128) || (options->max_basis_states && n > options->max_basis_states))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "phase estimation basis policy");
  if (capture && (n > SIZE_MAX / 4 || (options->max_trace_entries && 4 * n > options->max_trace_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "phase estimation history policy");
  out->qubits = t;
  out->phase = phi;
  out->size = n;
  c128* state = (c128*)datamunge_alloc(n * sizeof(c128));
  if (!state) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_qstate_zero(state, n);
  for (int q = 0; q < t; ++q) {
    datamunge_algorithms_h_gate(state, n, q);
    ++out->hadamards;
  }
  if (capture && !(out->after_hadamards = copy_state(state, n))) goto oom;
  for (int q = 0; q < t; ++q) {
    datamunge_algorithms_phase_gate(state, n, q, 2 * PE_PI * phi * (double)((size_t)1 << q));
    ++out->phase_gates;
  }
  if (capture && !(out->after_kickback = copy_state(state, n))) goto oom;
  {
    const datamunge_algorithms_QFTOptions qo = {0, 0};
    datamunge_algorithms_QFTTrace qt;
    memset(&qt, 0, sizeof qt);
    st = datamunge_algorithms_qft_run(state, n, t, true, &qo, false, &qt);
    datamunge_free(state);
    state = NULL;
    if (st != DATAMUNGE_OK) goto fail;
    state = qt.state;
    qt.state = NULL;
    datamunge_algorithms_QFTTrace_free(&qt);
  }
  {
    const size_t m = datamunge_algorithms_most_probable(state, n);
    out->result.estimate = (double)m / (double)n;
    out->result.measured = m;
    out->result.probability = state[m].re * state[m].re + state[m].im * state[m].im;
  }
  if (capture) {
    out->distribution = (double*)datamunge_alloc(n * sizeof(double));
    if (!out->distribution) goto oom;
    datamunge_algorithms_probabilities(state, n, out->distribution);
    out->after_inverse_qft = state;
  } else {
    datamunge_free(state);
  }
  return DATAMUNGE_OK;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
fail:
  datamunge_free(state);
  datamunge_algorithms_PhaseEstimationTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_phase_estimation(int t, double phi,
                                                       datamunge_algorithms_PhaseEstimationResult* out) {
  const datamunge_algorithms_PhaseEstimationOptions o = datamunge_algorithms_PhaseEstimationOptions_default();
  datamunge_algorithms_PhaseEstimationTrace tr;
  DATAMUNGE_TRY(run(t, phi, &o, 0, &tr));
  *out = tr.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_phase_estimation_trace(int t, double phi,
                                                             const datamunge_algorithms_PhaseEstimationOptions* options,
                                                             datamunge_algorithms_PhaseEstimationTrace* out) {
  const datamunge_algorithms_PhaseEstimationOptions o =
      options ? *options : datamunge_algorithms_PhaseEstimationOptions_default();
  return run(t, phi, &o, 1, out);
}
