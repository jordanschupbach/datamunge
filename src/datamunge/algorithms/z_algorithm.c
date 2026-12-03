/** @file z_algorithm.c
 *  @brief Shared instrumented Z-box loop over bytes or a virtual non-byte-sentinel join. */
#include <datamunge/algorithms/z_algorithm.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Virtual sequence: plain bytes (pattern NULL) or pattern + sentinel 256 + text. */
typedef struct zseq {
  const unsigned char* text;
  size_t n;
  const unsigned char* pattern;
  size_t m;
} zseq;

/** @brief Symbol at index @p i. */
static unsigned symbol(const zseq* q, size_t i) {
  if (!q->pattern) return q->text[i];
  if (i < q->m) return q->pattern[i];
  if (i == q->m) return 256;
  return q->text[i - q->m - 1];
}

/** @brief Z-box loop over @p len symbols; @p trace (9 * len doubles) may be NULL. */
static void z_preprocess(const zseq* q, size_t n, size_t* values, size_t* comparisons, size_t* successful,
                         size_t* box_reuses, double* trace) {
  size_t left = 0, right = 0;
  *comparisons = *successful = *box_reuses = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t old_left = left, old_right = right, old_comparisons = *comparisons;
    size_t seed = 0;
    if (i == 0)
      values[0] = n;
    else {
      if (i < right) {
        const size_t a = right - i, b = values[i - left];
        seed = b < a ? b : a;
        ++*box_reuses;
      }
      values[i] = seed;
      while (values[i] < n - i) {
        ++*comparisons;
        if (symbol(q, values[i]) != symbol(q, i + values[i])) break;
        ++values[i];
        ++*successful;
      }
      if (i + values[i] > right) {
        left = i;
        right = i + values[i];
      }
    }
    if (trace) {
      trace[0 * n + i] = (double)i;
      trace[1 * n + i] = (double)symbol(q, i);
      trace[2 * n + i] = (double)values[i];
      trace[3 * n + i] = (double)seed;
      trace[4 * n + i] = (double)old_left;
      trace[5 * n + i] = (double)old_right;
      trace[6 * n + i] = (double)left;
      trace[7 * n + i] = (double)right;
      trace[8 * n + i] = (double)(*comparisons - old_comparisons);
    }
  }
}

void datamunge_algorithms_ZArrayStats_free(datamunge_algorithms_ZArrayStats* stats) {
  if (!stats) return;
  datamunge_free(stats->values);
  memset(stats, 0, sizeof *stats);
}

void datamunge_algorithms_ZSearchStats_free(datamunge_algorithms_ZSearchStats* stats) {
  if (!stats) return;
  datamunge_free(stats->positions);
  memset(stats, 0, sizeof *stats);
}

/** @brief Allocates @p n size_t values (non-NULL result for n == 0 is not required). */
static datamunge_status alloc_sizes(size_t n, size_t** out) {
  *out = NULL;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(size_t)) return datamunge_error(DATAMUNGE_NO_MEMORY, "z_algorithm: out of memory");
  *out = (size_t*)datamunge_alloc(n * sizeof(size_t));
  return *out ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "z_algorithm: out of memory");
}

datamunge_status datamunge_algorithms_z_array_stats(datamunge_text s, datamunge_algorithms_ZArrayStats* out) {
  memset(out, 0, sizeof *out);
  zseq q = {(const unsigned char*)s.data, s.size, NULL, 0};
  DATAMUNGE_TRY(alloc_sizes(s.size, &out->values));
  out->size = s.size;
  z_preprocess(&q, s.size, out->values, &out->comparisons, &out->successful_comparisons, &out->box_reuses, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_z_array_trace(datamunge_text s, double* out) {
  size_t* values = NULL;
  size_t c, sc, br;
  zseq q = {(const unsigned char*)s.data, s.size, NULL, 0};
  DATAMUNGE_TRY(alloc_sizes(s.size, &values));
  z_preprocess(&q, s.size, values, &c, &sc, &br, out);
  datamunge_free(values);
  return DATAMUNGE_OK;
}

/** @brief Search core: counters, plus positions when @p positions is non-NULL, else only the count. */
static datamunge_status z_search(datamunge_text text, datamunge_text pattern, datamunge_algorithms_ZSearchStats* out,
                                 int want_positions) {
  const size_t n = text.size, m = pattern.size;
  memset(out, 0, sizeof *out);
  if (m == 0) {
    if (n == SIZE_MAX) return datamunge_error(DATAMUNGE_NO_MEMORY, "z_algorithm: out of memory");
    if (want_positions) {
      DATAMUNGE_TRY(alloc_sizes(n + 1, &out->positions));
      for (size_t i = 0; i <= n; ++i) out->positions[i] = i;
    }
    out->count = n + 1;
    return DATAMUNGE_OK;
  }
  if (m > n) return DATAMUNGE_OK;
  if (n == SIZE_MAX || m > SIZE_MAX - n - 1)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "z_search: virtual sequence length overflow");
  const size_t len = m + 1 + n;
  size_t* values = NULL;
  DATAMUNGE_TRY(alloc_sizes(len, &values));
  zseq q = {(const unsigned char*)text.data, n, (const unsigned char*)pattern.data, m};
  size_t successful = 0;
  z_preprocess(&q, len, values, &out->comparisons, &successful, &out->box_reuses, NULL);
  out->processed_symbols = len;
  size_t count = 0;
  for (size_t i = m + 1; i < len; ++i)
    if (values[i] >= m) ++count;
  if (want_positions && count) {
    datamunge_status st = alloc_sizes(count, &out->positions);
    if (st != DATAMUNGE_OK) {
      datamunge_free(values);
      return st;
    }
    size_t k = 0;
    for (size_t i = m + 1; i < len; ++i)
      if (values[i] >= m) out->positions[k++] = i - m - 1;
  }
  out->count = count;
  datamunge_free(values);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_z_search_stats(datamunge_text text, datamunge_text pattern,
                                                     datamunge_algorithms_ZSearchStats* out) {
  return z_search(text, pattern, out, 1);
}

datamunge_status datamunge_algorithms_z_search_summary(const datamunge_text* texts, const uint8_t* valid,
                                                       size_t nrows, const datamunge_text* patterns, size_t npatterns,
                                                       double* out) {
  for (size_t p = 0; p < npatterns; ++p) {
    double nbytes = 0, nmatch = 0, nrecords = 0, ncompare = 0, nprocessed = 0, bound = 0, nreuse = 0;
    for (size_t r = 0; r < nrows; ++r) {
      if (valid && !valid[r])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
      datamunge_algorithms_ZSearchStats work;
      DATAMUNGE_TRY(z_search(texts[r], patterns[p], &work, 0));
      nbytes += texts[r].size;
      nmatch += work.count;
      nrecords += work.count != 0;
      ncompare += work.comparisons;
      nprocessed += work.processed_symbols;
      nreuse += work.box_reuses;
      if (work.processed_symbols > 0) bound += 2.0 * (double)(work.processed_symbols - 1);
    }
    out[0 * npatterns + p] = (double)nrows;
    out[1 * npatterns + p] = nbytes;
    out[2 * npatterns + p] = nmatch;
    out[3 * npatterns + p] = nrecords;
    out[4 * npatterns + p] = ncompare;
    out[5 * npatterns + p] = nprocessed;
    out[6 * npatterns + p] = bound;
    out[7 * npatterns + p] = nreuse;
  }
  return DATAMUNGE_OK;
}
