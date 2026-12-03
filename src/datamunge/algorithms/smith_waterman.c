/** @file smith_waterman.c
 *  @brief Checked local recurrence and maximum-to-zero traceback (see smith_waterman.h).
 */
#include <datamunge/algorithms/smith_waterman.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_SmithWatermanRun_free(datamunge_algorithms_SmithWatermanRun* r) {
  if (!r) return;
  datamunge_algorithms_Alignment_free(&r->alignment);
  datamunge_free(r->table);
  datamunge_free(r->traceback);
  memset(r, 0, sizeof *r);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "smith waterman: out of memory"); }

static datamunge_status run(const char* a, size_t n, const char* b, size_t m,
                            datamunge_algorithms_AlignmentScoring scoring,
                            datamunge_algorithms_SmithWatermanOptions o, bool capture,
                            datamunge_algorithms_SmithWatermanRun* r) {
  memset(r, 0, sizeof *r);
  if (scoring.gap > 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "smith waterman: nonpositive gap");
  const size_t limit = SIZE_MAX;
  if (n == limit || m == limit || (n + 1) > limit / (m + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "smith waterman: cells capacity");
  const size_t cells = (n + 1) * (m + 1);
  /* The bounds are libstdc++'s std::vector<std::vector<int>> / std::vector<int> max_size(). */
  if ((o.max_cells && cells > o.max_cells) || (n + 1) > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) ||
      (m + 1) > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "smith waterman: DP policy");
  if (cells > SIZE_MAX / sizeof(int) || n > SIZE_MAX - m - 1) return no_memory();
  const size_t columns = m + 1;
  int* h = datamunge_calloc(cells, sizeof *h);
  r->alignment.a_aligned = datamunge_alloc(n + m + 1);
  r->alignment.b_aligned = datamunge_alloc(n + m + 1);
  if (capture && n + m) {
    r->traceback = datamunge_alloc((n + m) * sizeof *r->traceback);
    if (!r->traceback) {
      datamunge_free(h);
      return no_memory();
    }
  }
  if (!h || !r->alignment.a_aligned || !r->alignment.b_aligned) {
    datamunge_free(h);
    return no_memory();
  }
#define H(i, j) h[(i) * columns + (j)]
  size_t bi = 0, bj = 0;
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j) {
      const int pair = a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch;
      const int64_t diag = (int64_t)H(i - 1, j - 1) + pair, up = (int64_t)H(i - 1, j) + scoring.gap,
                    left = (int64_t)H(i, j - 1) + scoring.gap;
      int64_t value = 0;
      if (value < diag) value = diag;
      if (value < up) value = up;
      if (value < left) value = left;
      if (value > INT_MAX) {
        datamunge_free(h);
        return datamunge_error(DATAMUNGE_OVERFLOW, "smith waterman: score capacity");
      }
      H(i, j) = (int)value;
      ++r->evaluated_cells;
      if (value > r->alignment.score) {
        r->alignment.score = (int)value;
        bi = i;
        bj = j;
      }
    }
  r->end_a = bi;
  r->end_b = bj;
  size_t i = bi, j = bj, k = 0;
  while (i && j && H(i, j) > 0) {
    const size_t row = i, col = j;
    const int score = H(i, j);
    char move;
    const int pair = a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch;
    if ((int64_t)score == (int64_t)H(i - 1, j - 1) + pair) {
      move = 'D';
      r->alignment.a_aligned[k] = a[--i];
      r->alignment.b_aligned[k++] = b[--j];
    } else if ((int64_t)score == (int64_t)H(i - 1, j) + scoring.gap) {
      move = 'U';
      r->alignment.a_aligned[k] = a[--i];
      r->alignment.b_aligned[k++] = '-';
    } else {
      move = 'L';
      r->alignment.a_aligned[k] = '-';
      r->alignment.b_aligned[k++] = b[--j];
    }
    ++r->traceback_steps;
    if (capture) {
      if (o.max_trace_steps && r->traceback_steps > o.max_trace_steps) {
        datamunge_free(h);
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "smith waterman: trace policy");
      }
      datamunge_algorithms_SmithWatermanStep* s = &r->traceback[r->traceback_count++];
      s->row = row;
      s->column = col;
      s->score = score;
      s->move = move;
    }
  }
#undef H
  r->begin_a = i;
  r->begin_b = j;
  for (size_t x = 0, y = k; x + 1 < y; ++x, --y) {
    char t = r->alignment.a_aligned[x];
    r->alignment.a_aligned[x] = r->alignment.a_aligned[y - 1];
    r->alignment.a_aligned[y - 1] = t;
    t = r->alignment.b_aligned[x];
    r->alignment.b_aligned[x] = r->alignment.b_aligned[y - 1];
    r->alignment.b_aligned[y - 1] = t;
  }
  r->alignment.a_aligned[k] = '\0';
  r->alignment.b_aligned[k] = '\0';
  r->alignment.a_size = k;
  r->alignment.b_size = k;
  if (capture) {
    r->table = h;
    r->table_rows = n + 1;
    r->table_columns = columns;
  } else {
    datamunge_free(h);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_smith_waterman_run(const char* a, size_t a_size, const char* b, size_t b_size,
                                                         datamunge_algorithms_AlignmentScoring scoring,
                                                         datamunge_algorithms_SmithWatermanOptions options,
                                                         datamunge_algorithms_SmithWatermanRun* out) {
  const datamunge_status st = run(a, a_size, b, b_size, scoring, options, false, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SmithWatermanRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_smith_waterman_trace(const char* a, size_t a_size, const char* b, size_t b_size,
                                                           datamunge_algorithms_AlignmentScoring scoring,
                                                           datamunge_algorithms_SmithWatermanOptions options,
                                                           datamunge_algorithms_SmithWatermanRun* out) {
  const datamunge_status st = run(a, a_size, b, b_size, scoring, options, true, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SmithWatermanRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_smith_waterman(const char* a, size_t a_size, const char* b, size_t b_size,
                                                     datamunge_algorithms_AlignmentScoring scoring,
                                                     datamunge_algorithms_Alignment* out) {
  const datamunge_algorithms_SmithWatermanOptions defaults = {1000000, 1000000};
  datamunge_algorithms_SmithWatermanRun r;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_smith_waterman_run(a, a_size, b, b_size, scoring, defaults, &r));
  *out = r.alignment;
  memset(&r.alignment, 0, sizeof r.alignment);
  datamunge_algorithms_SmithWatermanRun_free(&r);
  return DATAMUNGE_OK;
}
