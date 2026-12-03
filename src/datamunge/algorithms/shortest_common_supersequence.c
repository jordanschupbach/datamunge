/** @file shortest_common_supersequence.c
 *  @brief Checked LCS table and deterministic reverse-emission stream. */
#include <datamunge/algorithms/shortest_common_supersequence.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

datamunge_status datamunge_algorithms_shortest_common_supersequence_run(const int* a, size_t n, const int* b, size_t m,
                                                                        datamunge_algorithms_SCSOptions o, int capture,
                                                                        datamunge_algorithms_SCSRun* out) {
  const size_t max = SIZE_MAX;
  if (n > (size_t)INT_MAX || m > (size_t)INT_MAX || (o.max_length && (n > o.max_length || m > o.max_length)) ||
      n == max || m == max || n + 1 > max / (m + 1) || n > max - m)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCS: input/table capacity");
  const size_t cells = (n + 1) * (m + 1);
  if (o.max_cells && cells > o.max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCS: intrinsic table policy");
  size_t retained = 0;
  if (capture) {
    if (cells > max - n - m) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCS: capture capacity");
    const size_t count = cells + n + m;
    if (o.max_trace_entries && count > o.max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCS: history policy");
    retained = count;
  }
  memset(out, 0, sizeof *out);
  const size_t cols = m + 1;
  int* table = (int*)datamunge_alloc(cells * sizeof(int));
  out->sequence = (int*)datamunge_alloc((n + m ? n + m : 1) * sizeof(int));
  if (capture && n + m) out->steps = (datamunge_algorithms_SCSStep*)datamunge_alloc((n + m) * sizeof *out->steps);
  if (!table || !out->sequence || (capture && n + m && !out->steps)) {
    datamunge_free(table);
    datamunge_algorithms_SCSRun_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memset(table, 0, cells * sizeof(int));
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j) {
      ++out->equality_tests;
      if (a[i - 1] == b[j - 1])
        table[i * cols + j] = table[(i - 1) * cols + (j - 1)] + 1;
      else {
        ++out->score_comparisons;
        const int up = table[(i - 1) * cols + j], left = table[i * cols + (j - 1)];
        table[i * cols + j] = up < left ? left : up;
      }
    }
  out->lcs_length = (size_t)table[n * cols + m];
  size_t i = n, j = m;
  while (i || j) {
    if (capture) {
      if (1 > max - retained || (o.max_trace_entries && (retained > o.max_trace_entries || 1 > o.max_trace_entries - retained))) {
        datamunge_free(table);
        datamunge_algorithms_SCSRun_free(out);
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCS: history policy");
      }
      ++retained;
    }
    datamunge_algorithms_SCSStep event;
    event.first_size = i;
    event.second_size = j;
    int shared = 0;
    if (i && j) {
      ++out->equality_tests;
      shared = a[i - 1] == b[j - 1];
    }
    if (shared) {
      event.choice = DATAMUNGE_ALGORITHMS_SCS_SHARED;
      event.value = a[--i];
      --j;
    } else {
      int take_first = i && !j;
      if (i && j) {
        ++out->score_comparisons;
        take_first = table[(i - 1) * cols + j] >= table[i * cols + (j - 1)];
      }
      if (take_first) {
        event.choice = DATAMUNGE_ALGORITHMS_SCS_FIRST;
        event.value = a[--i];
      } else {
        event.choice = DATAMUNGE_ALGORITHMS_SCS_SECOND;
        event.value = b[--j];
      }
    }
    out->sequence[out->sequence_size++] = event.value;
    if (capture) out->steps[out->steps_size++] = event;
  }
  for (size_t lo = 0, hi = out->sequence_size; lo + 1 < hi; ++lo, --hi) {
    const int t = out->sequence[lo];
    out->sequence[lo] = out->sequence[hi - 1];
    out->sequence[hi - 1] = t;
  }
  if (capture) {
    out->table = table;
    out->table_rows = n + 1;
    out->table_cols = cols;
  } else {
    datamunge_free(table);
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SCSRun_free(datamunge_algorithms_SCSRun* run) {
  if (!run) return;
  datamunge_free(run->sequence);
  datamunge_free(run->table);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}
