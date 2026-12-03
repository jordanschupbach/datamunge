/* Shared checked rolling-row longest common substring producer with optional DP capture. */
#include <datamunge/algorithms/longest_common_substring.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCSubstring: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCSubstring: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status produce(const int* a, size_t n, const int* b, size_t m,
                                datamunge_algorithms_LCSubstringTrace* trace, size_t quota,
                                datamunge_algorithms_LCSubstringAnalysis* result) {
  size_t cols = 0, cells = 0;
  DATAMUNGE_TRY(add(m, 1, &cols));
  DATAMUNGE_TRY(mul(n, m, &cells));
  if (n > (size_t)PTRDIFF_MAX || m > (size_t)PTRDIFF_MAX || cols > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCSubstring: sequence geometry");
  if (trace) {
    size_t t1 = 0, t2 = 0, t3 = 0, t4 = 0, total = 0;
    DATAMUNGE_TRY(add(n, m, &t1));
    DATAMUNGE_TRY(add(n, 1, &t2));
    DATAMUNGE_TRY(mul(t2, cols, &t3));
    DATAMUNGE_TRY(add(t3, cells, &t4));
    DATAMUNGE_TRY(add(t1, t4, &total));
    if (quota && total > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCSubstring: complete trace quota");
    trace->captured_entries = total;
    trace->a = (int*)datamunge_alloc(n * sizeof(int));
    trace->b = (int*)datamunge_alloc(m * sizeof(int));
    if (!trace->a || !trace->b) return no_memory();
    if (n) memcpy(trace->a, a, n * sizeof(int));
    if (m) memcpy(trace->b, b, m * sizeof(int));
    trace->a_count = n;
    trace->b_count = m;
    if (t3 > SIZE_MAX / sizeof(size_t) || cells > SIZE_MAX / sizeof *trace->cells) return no_memory();
    trace->rows = (size_t*)datamunge_alloc(t3 * sizeof(size_t));
    trace->cells = (datamunge_algorithms_LCSubstringCell*)datamunge_alloc(cells * sizeof *trace->cells);
    if (!trace->rows || !trace->cells) return no_memory();
    trace->row_size = cols;
  }
  size_t* prev = (size_t*)datamunge_calloc(cols, sizeof(size_t));
  size_t* cur = (size_t*)datamunge_calloc(cols, sizeof(size_t));
  if (!prev || !cur) {
    datamunge_free(prev);
    datamunge_free(cur);
    return no_memory();
  }
  if (trace) memcpy(trace->rows + trace->row_count++ * cols, prev, cols * sizeof(size_t));
  for (size_t i = 1; i <= n; ++i) {
    for (size_t j = 1; j <= m; ++j) {
      ++result->work.cells;
      const bool equal = a[i - 1] == b[j - 1];
      const size_t diagonal = equal ? prev[j - 1] : 0;
      cur[j] = equal ? diagonal + 1 : 0;
      if (equal) ++result->work.matches;
      else ++result->work.resets;
      const bool record = cur[j] > result->length;
      if (record) {
        result->length = cur[j];
        result->a_start = i - result->length;
        result->b_start = j - result->length;
        ++result->work.records;
      }
      if (trace) {
        datamunge_algorithms_LCSubstringCell c = {i, j, equal, diagonal, cur[j], record};
        trace->cells[trace->cell_count++] = c;
      }
    }
    size_t* tmp = prev;
    prev = cur;
    cur = tmp;
    if (trace) memcpy(trace->rows + trace->row_count++ * cols, prev, cols * sizeof(size_t));
  }
  datamunge_free(prev);
  datamunge_free(cur);
  result->sequence = (int*)datamunge_alloc(result->length * sizeof(int));
  if (!result->sequence) return no_memory();
  if (result->length) memcpy(result->sequence, a + result->a_start, result->length * sizeof(int));
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LCSubstringAnalysis_free(datamunge_algorithms_LCSubstringAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->sequence);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_LCSubstringTrace_free(datamunge_algorithms_LCSubstringTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->a);
  datamunge_free(trace->b);
  datamunge_free(trace->rows);
  datamunge_free(trace->cells);
  datamunge_algorithms_LCSubstringAnalysis_free(&trace->analysis);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_lcsubstring_analyze(const int* a, size_t n, const int* b, size_t m,
                                                          datamunge_algorithms_LCSubstringAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(a, n, b, m, NULL, 0, out);
  if (st) datamunge_algorithms_LCSubstringAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lcsubstring_trace(const int* a, size_t n, const int* b, size_t m,
                                                        size_t max_entries,
                                                        datamunge_algorithms_LCSubstringTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(a, n, b, m, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LCSubstringTrace_free(out);
  return st;
}

void datamunge_algorithms_lcsubstring_bytes(const char* text, size_t n, int* out) {
  for (size_t i = 0; i < n; ++i) out[i] = (unsigned char)text[i];
}
