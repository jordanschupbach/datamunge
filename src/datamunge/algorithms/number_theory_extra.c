/** @file number_theory_extra.c
 *  @brief Exact bounded Fermat difference-of-squares kernel (see number_theory_extra.h). */
#include <datamunge/algorithms/number_theory_extra.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/wide_integer.h"

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_uint128 u128;

/** @brief Shared kernel; @p trace (may be NULL) receives the rows. */
static datamunge_status fermat_kernel(uint64_t n, size_t max_trials, datamunge_algorithms_FermatTrace* trace,
                                      size_t max_entries, datamunge_algorithms_FermatOutcome* result) {
  if (n < 2 || !max_trials)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fermat requires n>=2 and a positive trial budget");
  datamunge_algorithms_FermatOutcome out;
  memset(&out, 0, sizeof out);
  out.stop = DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIAL_LIMIT;
  out.n = n;
  out.returned_factor = n;
  if (n % 2 == 0) {
    out.returned_factor = 2;
    out.cofactor = n / 2;
    out.proper_split = n > 2;
    out.stop = DATAMUNGE_ALGORITHMS_FERMAT_STOP_EVEN;
    *result = out;
    return DATAMUNGE_OK;
  }
  uint64_t a = datamunge_algorithms_integer_sqrt_u64(n);
  if (a * a < n) ++a;
  out.start_a = a;
  size_t capacity = 0;
  for (;;) {
    if (trace) {
      if (max_entries && trace->row_count >= max_entries)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fermat capture record limit exceeded");
      if (trace->row_count == capacity) {
        const size_t grown = capacity ? capacity * 2 : 16;
        if (grown > SIZE_MAX / sizeof(datamunge_algorithms_FermatStep)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        void* p = datamunge_realloc(trace->rows, grown * sizeof(datamunge_algorithms_FermatStep));
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        trace->rows = (datamunge_algorithms_FermatStep*)p;
        capacity = grown;
      }
    }
    const u128 difference = dm_u128_sub(dm_u128_product(a, a), dm_u128_word(n));
    const uint64_t b = datamunge_algorithms_integer_sqrt_u128(difference);
    const bool square = dm_u128_cmp(dm_u128_product(b, b), difference) == 0;
    if (trace) {
      datamunge_algorithms_FermatStep* row = &trace->rows[trace->row_count++];
      row->a = a;
      row->difference = difference;
      row->b = b;
      row->square = square;
      ++trace->captured_entries;
    }
    ++out.trials;
    out.last_a = a;
    out.last_b = b;
    if (square) {
      const uint64_t f = a - b;
      out.proper_split = f > 1 && f < n;
      out.returned_factor = out.proper_split ? f : n;
      out.cofactor = out.proper_split ? a + b : 1;
      out.stop = out.proper_split ? DATAMUNGE_ALGORITHMS_FERMAT_STOP_FACTOR : DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR;
      *result = out;
      return DATAMUNGE_OK;
    }
    if (out.trials == max_trials) {
      *result = out;
      return DATAMUNGE_OK;
    }
    /* Every odd input has its trivial pair at a = (n + 1) / 2 <= 2^63, reached before a or the
     * trial count can wrap. */
    ++a;
    ++out.increments;
  }
}

void datamunge_algorithms_FermatTrace_free(datamunge_algorithms_FermatTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->rows);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_fermat_factor_work(uint64_t n, size_t max_trials,
                                                         datamunge_algorithms_FermatOutcome* out) {
  return fermat_kernel(n, max_trials, NULL, 0, out);
}

datamunge_status datamunge_algorithms_fermat_factor_trace(uint64_t n, size_t max_trials, size_t max_entries,
                                                          datamunge_algorithms_FermatTrace* out) {
  datamunge_algorithms_FermatTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = fermat_kernel(n, max_trials, &t, max_entries, &t.outcome);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FermatTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_fermat_stop_name(datamunge_algorithms_FermatStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_FERMAT_STOP_EVEN: return "even";
    case DATAMUNGE_ALGORITHMS_FERMAT_STOP_FACTOR: return "factor";
    case DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIVIAL_PAIR: return "trivial pair";
    case DATAMUNGE_ALGORITHMS_FERMAT_STOP_TRIAL_LIMIT: return "trial limit";
  }
  return "unknown";
}
