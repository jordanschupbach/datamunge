/** @file lcs.c
 *  @brief Checked full-table LCS producer (see lcs.h). */
#include <datamunge/algorithms/lcs.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

/** @brief Validates geometry; @p cells receives (n + 1)(m + 1). */
static datamunge_status lcs_geometry(size_t n, size_t m, size_t* cells) {
  const size_t max = SIZE_MAX;
  if ((n < m ? n : m) > (size_t)INT_MAX || n == max || m == max || n > max - m || (n + 1) > max / (m + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCS complete geometry");
  const size_t c = (n + 1) * (m + 1);
  /* std::vector max_size limits of the C++ table layout (vector of rows, int cells) */
  const size_t rows_max = (size_t)PTRDIFF_MAX / (3 * sizeof(void*)), ints_max = (size_t)PTRDIFF_MAX / sizeof(int);
  if (n + 1 > rows_max || m + 1 > ints_max || c > ints_max) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCS table geometry");
  *cells = c;
  return DATAMUNGE_OK;
}

/** @brief Fills the table and traces back; @p steps (capacity n + m) is filled when non-NULL. */
static datamunge_status lcs_run(const int* a, size_t n, const int* b, size_t m, int* c,
                                datamunge_algorithms_LCSStep* steps, size_t* step_count,
                                datamunge_algorithms_LCSAnalysis* out) {
  const size_t w = m + 1;
  memset(out, 0, sizeof *out);
  for (size_t j = 0; j <= m; ++j) c[j] = 0;
  for (size_t i = 1; i <= n; ++i) {
    c[i * w] = 0;
    for (size_t j = 1; j <= m; ++j) {
      if (a[i - 1] == b[j - 1]) {
        c[i * w + j] = c[(i - 1) * w + j - 1] + 1;
      } else {
        const int up = c[(i - 1) * w + j], left = c[i * w + j - 1];
        c[i * w + j] = up < left ? left : up;
      }
      ++out->work.cells;
    }
  }
  const size_t len = (size_t)c[n * w + m];
  out->sequence = datamunge_alloc(len ? len * sizeof(int) : 1);
  if (!out->sequence) return DATAMUNGE_NO_MEMORY;
  size_t i = n, j = m, k = len;
  while (i && j) {
    datamunge_algorithms_LCSStep step = {i, j, DATAMUNGE_ALGORITHMS_LCS_MATCH};
    if (a[i - 1] == b[j - 1]) {
      out->sequence[--k] = a[i - 1];
      --i;
      --j;
      ++out->work.matches;
    } else if (c[(i - 1) * w + j] >= c[i * w + j - 1]) {
      step.move = DATAMUNGE_ALGORITHMS_LCS_UP;
      --i;
    } else {
      step.move = DATAMUNGE_ALGORITHMS_LCS_LEFT;
      --j;
    }
    ++out->work.traceback_steps;
    if (steps) steps[(*step_count)++] = step;
  }
  out->length = len;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lcs_analyze(const int* a, size_t n, const int* b, size_t m,
                                                  datamunge_algorithms_LCSAnalysis* out) {
  memset(out, 0, sizeof *out);
  size_t cells = 0;
  DATAMUNGE_TRY(lcs_geometry(n, m, &cells));
  int* c = datamunge_alloc(cells * sizeof(int));
  if (!c) return DATAMUNGE_NO_MEMORY;
  const datamunge_status st = lcs_run(a, n, b, m, c, NULL, NULL, out);
  datamunge_free(c);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LCSAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lcs_trace(const int* a, size_t n, const int* b, size_t m, size_t max_entries,
                                                datamunge_algorithms_LCSTrace* out) {
  memset(out, 0, sizeof *out);
  size_t cells = 0;
  DATAMUNGE_TRY(lcs_geometry(n, m, &cells));
  const size_t sum = n + m;
  if (sum > (SIZE_MAX - cells) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCS capture geometry");
  const size_t bound = cells + 2 * sum;
  if (max_entries && bound > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCS complete conservative capture quota");
  out->table = datamunge_alloc(cells * sizeof(int));
  out->steps = datamunge_alloc(sum ? sum * sizeof *out->steps : 1);
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->table && out->steps) st = lcs_run(a, n, b, m, out->table, out->steps, &out->step_count, &out->analysis);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LCSTrace_free(out);
    return st;
  }
  out->rows = n + 1;
  out->cols = m + 1;
  out->captured_entries = sum + cells + out->step_count;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LCSAnalysis_free(datamunge_algorithms_LCSAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->sequence);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_LCSTrace_free(datamunge_algorithms_LCSTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->table);
  datamunge_free(trace->steps);
  datamunge_algorithms_LCSAnalysis_free(&trace->analysis);
  memset(trace, 0, sizeof *trace);
}
