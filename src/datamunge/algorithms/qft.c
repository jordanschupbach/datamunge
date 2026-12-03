/** @file qft.c
 *  @brief QFT gate network over the quantum_sim.h kernels (see qft.h). */
#include <datamunge/algorithms/qft.h>
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief The double nearest pi (std::numbers::pi). */
#define QFT_PI 3.141592653589793238462643383279502884

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Run state shared by the gate helper. */
typedef struct Producer {
  datamunge_algorithms_QFTTrace* out;          /**< Output. */
  const datamunge_algorithms_QFTOptions* options; /**< Limits. */
  bool capture;                                /**< Whether gates are recorded. */
  size_t N;                                    /**< Amplitudes. */
  size_t entries;                              /**< Admitted history entries. */
  size_t gate_cap;                             /**< Gate capacity. */
} Producer;

static datamunge_status gate(Producer* p, datamunge_algorithms_FourierGateKind kind, int control, int target,
                             double angle) {
  const size_t N = p->N;
  const datamunge_algorithms_QFTOptions* o = p->options;
  if (p->capture) {
    if (N == SIZE_MAX || N + 1 > SIZE_MAX - p->entries ||
        (o->max_trace_entries && (p->entries > o->max_trace_entries || N + 1 > o->max_trace_entries - p->entries)))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fourier history cap");
    p->entries += N + 1;
  }
  datamunge_algorithms_QFTTrace* out = p->out;
  if (kind == DATAMUNGE_ALGORITHMS_FOURIER_HADAMARD) {
    datamunge_algorithms_h_gate(out->state, N, target);
    ++out->hadamards;
  } else if (kind == DATAMUNGE_ALGORITHMS_FOURIER_CONTROLLED_PHASE) {
    datamunge_algorithms_controlled_phase(out->state, N, control, target, angle);
    ++out->phase_gates;
  } else {
    datamunge_algorithms_swap_qubits(out->state, N, control, target);
    ++out->swaps;
  }
  for (size_t i = 0; i < N; ++i)
    if (!isfinite(out->state[i].re) || !isfinite(out->state[i].im))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Fourier nonfinite amplitude");
  if (p->capture) {
    if (out->gate_count == p->gate_cap) {
      const size_t grown = p->gate_cap ? 2 * p->gate_cap : 16;
      if (grown > SIZE_MAX / sizeof(datamunge_algorithms_FourierGate) || grown > SIZE_MAX / sizeof(datamunge_algorithms_c128) / N)
        return oom();
      void* g = datamunge_realloc(out->gates, grown * sizeof(datamunge_algorithms_FourierGate));
      if (!g) return oom();
      out->gates = (datamunge_algorithms_FourierGate*)g;
      void* s = datamunge_realloc(out->gate_states, grown * N * sizeof(datamunge_algorithms_c128));
      if (!s) return oom();
      out->gate_states = (datamunge_algorithms_c128*)s;
      p->gate_cap = grown;
    }
    datamunge_algorithms_FourierGate* gr = &out->gates[out->gate_count];
    gr->kind = kind;
    gr->control = control;
    gr->target = target;
    gr->angle = angle;
    gr->after_begin = out->gate_count * N;
    memcpy(out->gate_states + gr->after_begin, out->state, N * sizeof(datamunge_algorithms_c128));
    ++out->gate_count;
  }
  return DATAMUNGE_OK;
}

static datamunge_status produce(const datamunge_algorithms_c128* s, size_t size, int n, bool inverse,
                                const datamunge_algorithms_QFTOptions* o, bool capture, datamunge_algorithms_QFTTrace* out) {
  if (n < 0 || n >= (int)(sizeof(size_t) * 8)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fourier qubit count");
  const size_t N = (size_t)1 << n;
  if (size != N) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fourier state shape");
  for (size_t i = 0; i < N; ++i)
    if (!isfinite(s[i].re) || !isfinite(s[i].im)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fourier input finite");
  if (o->max_basis_states && N > o->max_basis_states) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fourier basis cap");
  Producer p;
  memset(&p, 0, sizeof p);
  p.out = out;
  p.options = o;
  p.capture = capture;
  p.N = N;
  if (N > SIZE_MAX / sizeof(datamunge_algorithms_c128)) return oom();
  if (capture) {
    if (N > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fourier history size");
    p.entries = 2 * N;
    if (o->max_trace_entries && p.entries > o->max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fourier history cap");
    out->initial = (datamunge_algorithms_c128*)datamunge_alloc(N * sizeof(datamunge_algorithms_c128));
    if (!out->initial) return oom();
    memcpy(out->initial, s, N * sizeof(datamunge_algorithms_c128));
  }
  out->state = (datamunge_algorithms_c128*)datamunge_alloc(N * sizeof(datamunge_algorithms_c128));
  if (!out->state) return oom();
  memcpy(out->state, s, N * sizeof(datamunge_algorithms_c128));
  out->size = N;
  if (!inverse) {
    for (int j = n - 1; j >= 0; --j) {
      DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_HADAMARD, j, j, 0));
      for (int k = j - 1; k >= 0; --k)
        DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_CONTROLLED_PHASE, k, j, QFT_PI / (double)((size_t)1 << (j - k))));
    }
    for (int i = 0; i < n / 2; ++i) DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_SWAP, i, n - 1 - i, 0));
  } else {
    for (int i = 0; i < n / 2; ++i) DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_SWAP, i, n - 1 - i, 0));
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < j; ++k)
        DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_CONTROLLED_PHASE, k, j, -QFT_PI / (double)((size_t)1 << (j - k))));
      DATAMUNGE_TRY(gate(&p, DATAMUNGE_ALGORITHMS_FOURIER_HADAMARD, j, j, 0));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_algorithms_QFTOptions datamunge_algorithms_QFTOptions_default(void) {
  datamunge_algorithms_QFTOptions o;
  o.max_basis_states = 1048576;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_QFTTrace_free(datamunge_algorithms_QFTTrace* t) {
  if (!t) return;
  datamunge_free(t->state);
  datamunge_free(t->initial);
  datamunge_free(t->gates);
  datamunge_free(t->gate_states);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_qft_run(const datamunge_algorithms_c128* s, size_t size, int n, bool inverse,
                                              const datamunge_algorithms_QFTOptions* options, bool capture,
                                              datamunge_algorithms_QFTTrace* out) {
  const datamunge_algorithms_QFTOptions defaults = datamunge_algorithms_QFTOptions_default();
  datamunge_algorithms_QFTTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = produce(s, size, n, inverse, options ? options : &defaults, capture, &t);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_QFTTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_qft_comb(int n, size_t period, size_t offset,
                                               const datamunge_algorithms_QFTOptions* options,
                                               datamunge_algorithms_c128** out, size_t* size) {
  const datamunge_algorithms_QFTOptions defaults = datamunge_algorithms_QFTOptions_default();
  const datamunge_algorithms_QFTOptions* o = options ? options : &defaults;
  *out = NULL;
  *size = 0;
  if (n < 0 || n >= (int)(sizeof(size_t) * 8)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fourier comb qubits");
  const size_t N = (size_t)1 << n;
  if (!period || offset >= N) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fourier comb support");
  if (o->max_basis_states && N > o->max_basis_states) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fourier comb basis cap");
  const size_t count = 1 + (N - 1 - offset) / period;
  if (N > SIZE_MAX / sizeof(datamunge_algorithms_c128)) return oom();
  datamunge_algorithms_c128* s = (datamunge_algorithms_c128*)datamunge_alloc(N * sizeof *s);
  if (!s) return oom();
  for (size_t i = 0; i < N; ++i) s[i].re = s[i].im = 0.0;
  const double amplitude = 1 / sqrt((double)count);
  for (size_t k = 0; k < count; ++k) {
    s[offset + k * period].re = amplitude;
    s[offset + k * period].im = 0;
  }
  *out = s;
  *size = N;
  return DATAMUNGE_OK;
}
