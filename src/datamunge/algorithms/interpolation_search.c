/** @file interpolation_search.c
 *  @brief Exact widened floor arithmetic in one shared sorted-input interpolation loop.
 */
#include <datamunge/algorithms/interpolation_search.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

typedef datamunge_algorithms_InterpolationSearchProbe is_probe;

void datamunge_algorithms_InterpolationSearchTrace_free(datamunge_algorithms_InterpolationSearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  trace->probes = NULL;
  trace->probe_count = 0;
}

static datamunge_status is_increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation count");
  ++*n;
  return DATAMUNGE_OK;
}

/** @brief floor((a * b) / d) for a <= d, d > 0 (the quotient is at most b). */
static uint64_t is_muldiv(uint64_t a, uint64_t b, uint64_t d) {
#if defined(DATAMUNGE_HAVE_U128)
  return (uint64_t)(((datamunge_u128)a * b) / d);
#else
  uint64_t low;
  uint64_t high = datamunge_mul64(a, b, &low);
  /* restoring division of the 128-bit product (high < d since the quotient fits 64 bits) */
  uint64_t q = 0, r = high;
  for (int bit = 63; bit >= 0; --bit) {
    const uint64_t carry = r >> 63;
    r = (r << 1) | ((low >> bit) & 1u);
    q <<= 1;
    if (carry || r >= d) {
      r -= d;
      q |= 1u;
    }
  }
  return q;
#endif
}

typedef struct is_history {
  is_probe* data;
  size_t size, cap, max_probes;
} is_history;

static datamunge_status is_execute(const int* a, size_t n, int key,
                                   datamunge_algorithms_InterpolationSearchOptions options, is_history* capture,
                                   datamunge_algorithms_InterpolationSearchRun* res) {
  if (n > (size_t)PTRDIFF_MAX || (options.max_elements && n > options.max_elements))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation complete input size");
  datamunge_algorithms_InterpolationSearchRun out;
  out.result = datamunge_algorithms_SearchResult_default();
  out.work.endpoint_guards = out.work.flat_tests = out.work.key_comparisons = 0;
  datamunge_algorithms_SearchResult* r = &out.result;
  datamunge_algorithms_InterpolationSearchWork* w = &out.work;
  ptrdiff_t lo = 0, hi = (ptrdiff_t)n - 1;
  while (lo <= hi) {
    DATAMUNGE_TRY(is_increment(&w->endpoint_guards));
    const int low = a[(size_t)lo];
    if (key < low) break;
    DATAMUNGE_TRY(is_increment(&w->endpoint_guards));
    const int high = a[(size_t)hi];
    if (key > high) break;
    DATAMUNGE_TRY(is_increment(&w->flat_tests));
    const bool flat = low == high;
    uint64_t numerator = 0, denominator = 0;
    size_t offset = 0;
    if (!flat) {
      numerator = (uint64_t)((int64_t)key - (int64_t)low);
      denominator = (uint64_t)((int64_t)high - (int64_t)low);
      offset = (size_t)is_muldiv(numerator, (uint64_t)(size_t)(hi - lo), denominator);
    }
    const ptrdiff_t pos = lo + (ptrdiff_t)offset;
    if (capture && capture->max_probes && capture->size >= capture->max_probes)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation actual probe cap");
    const int value = a[(size_t)pos];
    DATAMUNGE_TRY(is_increment(&r->probes));
    if (capture) {
      if (capture->size == capture->cap) {
        const size_t next = capture->cap ? capture->cap * 2 : 16;
        is_probe* p = (is_probe*)datamunge_realloc(capture->data, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "interpolation_search_trace: out of memory");
        capture->data = p;
        capture->cap = next;
      }
      is_probe p = {lo, hi, pos, low, high, value, numerator, denominator, offset, flat};
      capture->data[capture->size++] = p;
    }
    if (flat) {
      r->found = true;
      r->index = pos;
      break;
    }
    DATAMUNGE_TRY(is_increment(&w->key_comparisons));
    if (value == key) {
      r->found = true;
      r->index = pos;
      break;
    }
    DATAMUNGE_TRY(is_increment(&w->key_comparisons));
    if (value < key) lo = pos + 1;
    else hi = pos - 1;
  }
  *res = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_interpolation_search_run(const int* a, size_t n, int key,
                                                               datamunge_algorithms_InterpolationSearchOptions options,
                                                               datamunge_algorithms_InterpolationSearchRun* out) {
  return is_execute(a, n, key, options, NULL, out);
}

datamunge_status datamunge_algorithms_interpolation_search_trace(
    const int* a, size_t n, int key, datamunge_algorithms_InterpolationSearchOptions options,
    datamunge_algorithms_InterpolationSearchTrace* out) {
  is_history h = {NULL, 0, 0, options.max_probes};
  datamunge_algorithms_InterpolationSearchRun run;
  const datamunge_status st = is_execute(a, n, key, options, &h, &run);
  if (st != DATAMUNGE_OK) {
    datamunge_free(h.data);
    return st;
  }
  out->run = run;
  out->probes = h.data;
  out->probe_count = h.size;
  return DATAMUNGE_OK;
}
