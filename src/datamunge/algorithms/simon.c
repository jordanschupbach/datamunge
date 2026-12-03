/** @file simon.c
 *  @brief Simon's algorithm by exact state-vector evolution (see simon.h). */
#include <datamunge/algorithms/quantum_sim.h>
#include <datamunge/algorithms/simon.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status run(int n, size_t period, const datamunge_algorithms_SimonOptions* o, bool capture,
                            datamunge_algorithms_SimonRun* r) {
  if (n < 1 || n > 15 || 2 * n >= (int)(sizeof(size_t) * 8)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simon: bit width");
  const size_t inputs = (size_t)1 << n, amplitudes = (size_t)1 << (2 * n);
  if (!period || period >= inputs) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simon: nonzero in-range period");
  if ((o->max_amplitudes && amplitudes > o->max_amplitudes) ||
      amplitudes > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_c128))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "simon: amplitudes");
  r->amplitudes = amplitudes;
  datamunge_algorithms_c128* state = (datamunge_algorithms_c128*)datamunge_alloc(amplitudes * sizeof *state);
  datamunge_algorithms_c128* output = (datamunge_algorithms_c128*)datamunge_alloc(amplitudes * sizeof *output);
  r->probabilities = (double*)datamunge_alloc(inputs * sizeof(double));
  int* where = (int*)datamunge_alloc((size_t)n * sizeof(int));
  size_t* rows = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!state || !output || !r->probabilities || !where) {
    st = oom();
    goto done;
  }
  datamunge_algorithms_qstate_zero(state, amplitudes);
  for (int q = 0; q < n; ++q) {
    datamunge_algorithms_h_gate(state, amplitudes, q);
    ++r->hadamard_calls;
  }
  for (size_t i = 0; i < amplitudes; ++i) output[i].re = output[i].im = 0.0;
  for (size_t x = 0; x < inputs; ++x) {
    const size_t y = x ^ period;
    const size_t fx = y < x ? y : x;
    output[x | (fx << n)] = state[x];
    ++r->oracle_writes;
  }
  {
    datamunge_algorithms_c128* t = state;
    state = output;
    output = t;
  }
  for (int q = 0; q < n; ++q) {
    datamunge_algorithms_h_gate(state, amplitudes, q);
    ++r->hadamard_calls;
  }
  r->probability_count = inputs;
  for (size_t i = 0; i < inputs; ++i) r->probabilities[i] = 0;
  for (size_t i = 0; i < amplitudes; ++i) {
    const double x = state[i].re, y = state[i].im;
    r->probabilities[i & (inputs - 1)] += x * x + y * y;
  }
  size_t m = 0;
  for (size_t y = 1; y < inputs; ++y)
    if (r->probabilities[y] > 1e-9) ++m;
  if (m) {
    r->observed_y = (size_t*)datamunge_alloc(m * sizeof(size_t));
    rows = (size_t*)datamunge_alloc(m * sizeof(size_t));
    if (!r->observed_y || !rows) {
      st = oom();
      goto done;
    }
    for (size_t y = 1; y < inputs; ++y)
      if (r->probabilities[y] > 1e-9) r->observed_y[r->observed_count++] = y;
    memcpy(rows, r->observed_y, m * sizeof(size_t));
  }
  for (int c = 0; c < n; ++c) where[c] = -1;
  size_t retained = 0, reduction_cap = 0, pool_cap = 0;
  for (int col = 0; col < n && r->rank < (int)m; ++col) {
    size_t selected = m;
    for (size_t i = (size_t)r->rank; i < m; ++i)
      if ((rows[i] >> col) & 1) {
        selected = i;
        break;
      }
    if (selected == m) continue;
    {
      const size_t t = rows[r->rank];
      rows[r->rank] = rows[selected];
      rows[selected] = t;
    }
    for (size_t i = 0; i < m; ++i)
      if (i != (size_t)r->rank && ((rows[i] >> col) & 1)) {
        rows[i] ^= rows[r->rank];
        ++r->row_xors;
      }
    where[col] = r->rank;
    if (capture) {
      if (m == SIZE_MAX || retained > SIZE_MAX - m - 1) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "simon: history capacity");
        goto done;
      }
      retained += m + 1;
      if (o->max_history_values && retained > o->max_history_values) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "simon: history");
        goto done;
      }
      if (r->reduction_count == reduction_cap) {
        const size_t grown = reduction_cap ? 2 * reduction_cap : 8;
        void* p = datamunge_realloc(r->reduction, grown * sizeof(datamunge_algorithms_SimonReduction));
        if (!p) {
          st = oom();
          goto done;
        }
        r->reduction = (datamunge_algorithms_SimonReduction*)p;
        reduction_cap = grown;
      }
      if (r->reduction_row_count + m > pool_cap) {
        size_t grown = pool_cap ? 2 * pool_cap : 64;
        while (grown < r->reduction_row_count + m) grown *= 2;
        void* p = datamunge_realloc(r->reduction_rows, grown * sizeof(size_t));
        if (!p) {
          st = oom();
          goto done;
        }
        r->reduction_rows = (size_t*)p;
        pool_cap = grown;
      }
      datamunge_algorithms_SimonReduction* red = &r->reduction[r->reduction_count++];
      red->column = col;
      red->pivot_row = (size_t)r->rank;
      red->row_begin = r->reduction_row_count;
      red->row_count = m;
      memcpy(r->reduction_rows + r->reduction_row_count, rows, m * sizeof(size_t));
      r->reduction_row_count += m;
    }
    ++r->rank;
  }
  for (int free_col = 0; free_col < n; ++free_col)
    if (where[free_col] < 0) {
      size_t solution = (size_t)1 << free_col;
      for (int col = 0; col < n; ++col)
        if (where[col] >= 0 && ((rows[where[col]] >> free_col) & 1)) solution |= (size_t)1 << col;
      r->recovered_period = solution;
      break;
    }
done:
  datamunge_free(state);
  datamunge_free(output);
  datamunge_free(where);
  datamunge_free(rows);
  return st;
}

datamunge_algorithms_SimonOptions datamunge_algorithms_SimonOptions_default(void) {
  datamunge_algorithms_SimonOptions o;
  o.max_amplitudes = 1048576;
  o.max_history_values = 1000000;
  return o;
}

void datamunge_algorithms_SimonRun_free(datamunge_algorithms_SimonRun* r) {
  if (!r) return;
  datamunge_free(r->observed_y);
  datamunge_free(r->probabilities);
  datamunge_free(r->reduction);
  datamunge_free(r->reduction_rows);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_simon_run(int n, size_t period, const datamunge_algorithms_SimonOptions* options,
                                                bool capture, datamunge_algorithms_SimonRun* out) {
  const datamunge_algorithms_SimonOptions defaults = datamunge_algorithms_SimonOptions_default();
  datamunge_algorithms_SimonRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = run(n, period, options ? options : &defaults, capture, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SimonRun_free(&r);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
