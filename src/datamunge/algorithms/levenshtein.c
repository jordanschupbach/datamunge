/** @file levenshtein.c
 *  @brief Rolling-row byte distance with captured rows and an optimal path (see levenshtein.h). */
#include <datamunge/algorithms/levenshtein.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Validates row, work and increment geometry. */
static datamunge_status lev_geometry(size_t a, size_t b) {
  const size_t max = SIZE_MAX;
  const size_t shorter = a < b ? a : b;
  if (a >= max - 1 || b >= max - 1 || a > max - b || (a && b > max / a) ||
      shorter + 1 > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levenshtein complete geometry");
  return DATAMUNGE_OK;
}

/** @brief Runs the rolling rows; @p table ((|t|+1) x (|s|+1)) receives every row when non-NULL. */
static datamunge_status lev_run(datamunge_text a, datamunge_text b, size_t* table,
                                datamunge_algorithms_LevenshteinAnalysis* out) {
  const datamunge_text s = a.size <= b.size ? a : b, t = a.size <= b.size ? b : a;
  const size_t w = s.size + 1;
  size_t* buf = datamunge_alloc(2 * w * sizeof(size_t));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  size_t *prev = buf, *curr = buf + w;
  memset(out, 0, sizeof *out);
  for (size_t j = 0; j <= s.size; ++j) prev[j] = j;
  if (table) memcpy(table, prev, w * sizeof(size_t));
  for (size_t i = 1; i <= t.size; ++i) {
    curr[0] = i;
    for (size_t j = 1; j <= s.size; ++j) {
      const size_t cost = t.data[i - 1] == s.data[j - 1] ? 0 : 1;
      out->work.equalities += cost == 0;
      size_t best = prev[j] + 1;
      const size_t ins = curr[j - 1] + 1, sub = prev[j - 1] + cost;
      if (ins < best) best = ins;
      if (sub < best) best = sub;
      curr[j] = best;
      ++out->work.cells;
    }
    size_t* swap = prev;
    prev = curr;
    curr = swap;
    ++out->work.rows;
    if (table) memcpy(table + i * w, prev, w * sizeof(size_t));
  }
  out->distance = prev[s.size];
  datamunge_free(buf);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levenshtein_analyze(datamunge_text a, datamunge_text b,
                                                          datamunge_algorithms_LevenshteinAnalysis* out) {
  DATAMUNGE_TRY(lev_geometry(a.size, b.size));
  return lev_run(a, b, NULL, out);
}

datamunge_status datamunge_algorithms_levenshtein_trace(datamunge_text a, datamunge_text b, size_t max_entries,
                                                        datamunge_algorithms_LevenshteinTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lev_geometry(a.size, b.size));
  const size_t n = a.size < b.size ? b.size : a.size, m = a.size < b.size ? a.size : b.size, max = SIZE_MAX;
  if (n + 1 > max / (m + 1)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levenshtein full table geometry");
  const size_t cells = (n + 1) * (m + 1), sum = n + m;
  if (sum > (max - cells) / 2 || n + 1 > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) ||
      cells > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levenshtein capture geometry");
  if (max_entries && cells + 2 * sum > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levenshtein conservative capture quota");
  out->rows_are_a = a.size > b.size;
  const datamunge_text rb = out->rows_are_a ? a : b, cb = out->rows_are_a ? b : a;
  out->table = datamunge_alloc(cells * sizeof(size_t));
  out->path = datamunge_alloc(sum ? sum * sizeof *out->path : 1);
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (out->table && out->path) st = lev_run(a, b, out->table, &out->analysis);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LevenshteinTrace_free(out);
    return st;
  }
  out->rows = n + 1;
  out->cols = m + 1;
  const size_t w = m + 1;
  const size_t* T = out->table;
  size_t i = n, j = m;
  while (i || j) {
    datamunge_algorithms_LevenshteinEdit e;
    memset(&e, 0, sizeof e);
    e.row = i;
    e.column = j;
    const size_t cost = i && j && rb.data[i - 1] == cb.data[j - 1] ? 0 : 1;
    if (i && j && T[i * w + j] == T[(i - 1) * w + j - 1] + cost) {
      --i;
      --j;
      e.cost = cost;
    } else if (i && T[i * w + j] == T[(i - 1) * w + j] + 1) {
      --i;
      e.cost = 1;
    } else {
      --j;
      e.cost = 1;
    }
    e.next_row = i;
    e.next_column = j;
    out->path[out->path_length++] = e;
    ++out->analysis.work.traceback_moves;
  }
  out->captured_entries = sum + cells + out->path_length;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LevenshteinTrace_free(datamunge_algorithms_LevenshteinTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->table);
  datamunge_free(trace->path);
  memset(trace, 0, sizeof *trace);
}
