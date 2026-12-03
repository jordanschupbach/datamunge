/** @file needleman_wunsch.c
 *  @brief Checked global alignment with fill and traceback records (see needleman_wunsch.h).
 */
#include <datamunge/algorithms/needleman_wunsch.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

const char* datamunge_algorithms_needleman_wunsch_move_name(int move) {
  switch (move) {
    case DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_DIAGONAL: return "diagonal";
    case DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_UP: return "up";
    case DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_LEFT: return "left";
    default: return "unknown";
  }
}

void datamunge_algorithms_NeedlemanWunschRun_free(datamunge_algorithms_NeedlemanWunschRun* r) {
  if (!r) return;
  datamunge_algorithms_Alignment_free(&r->alignment);
  datamunge_free(r->scores);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_NeedlemanWunschTrace_free(datamunge_algorithms_NeedlemanWunschTrace* t) {
  if (!t) return;
  datamunge_free(t->a);
  datamunge_free(t->b);
  datamunge_algorithms_NeedlemanWunschRun_free(&t->run);
  datamunge_free(t->cells);
  datamunge_free(t->traceback);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Needleman-Wunsch: out of memory");
}

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static uint64_t magnitude(int value) { return value < 0 ? (uint64_t)(-(int64_t)value) : (uint64_t)value; }

static datamunge_status admit(datamunge_algorithms_NeedlemanWunschTrace* t, size_t limit, size_t amount) {
  if (!t) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(add(t->captured_entries, amount, &next));
  if (limit && next > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: capture quota exceeded");
  t->captured_entries = next;
  return DATAMUNGE_OK;
}

static char* dup_bytes(const char* s, size_t n) {
  char* d = datamunge_alloc(n + 1);
  if (d) {
    if (n) memcpy(d, s, n);
    d[n] = '\0';
  }
  return d;
}

static datamunge_status run(const char* a, size_t n, const char* b, size_t m,
                            datamunge_algorithms_AlignmentScoring scoring,
                            datamunge_algorithms_NeedlemanWunschOptions options,
                            datamunge_algorithms_NeedlemanWunschRun* r, datamunge_algorithms_NeedlemanWunschTrace* out) {
  memset(r, 0, sizeof *r);
  if ((n && memchr(a, '-', n)) || (m && memchr(b, '-', m)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Needleman-Wunsch: input '-' reserved for inserted gaps");
  size_t length = 0, rows = 0, columns = 0, count = 0, interior = 0;
  DATAMUNGE_TRY(add(n, m, &length));
  if (length > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: input/output length limit");
  uint64_t largest = magnitude(scoring.match);
  if (largest < magnitude(scoring.mismatch)) largest = magnitude(scoring.mismatch);
  if (largest < magnitude(scoring.gap)) largest = magnitude(scoring.gap);
  if (largest && length > (uint64_t)INT_MAX / largest)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Needleman-Wunsch: conservative int score domain");
  DATAMUNGE_TRY(add(n, 1, &rows));
  DATAMUNGE_TRY(add(m, 1, &columns));
  DATAMUNGE_TRY(product(rows, columns, &count));
  DATAMUNGE_TRY(product(n, m, &interior));
  if (count > SIZE_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: table byte geometry overflow");
  if (options.max_cells && count > options.max_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Needleman-Wunsch: complete cell cap exceeded");
  datamunge_status st = DATAMUNGE_OK;
  if (out) {
    size_t units = 0;
    DATAMUNGE_TRY(add(count, interior, &units));
    DATAMUNGE_TRY(add(rows, units, &units));
    DATAMUNGE_TRY(add(length, units, &units));
    DATAMUNGE_TRY(add(3, units, &units));
    DATAMUNGE_TRY(admit(out, options.max_trace_entries, units));
    out->a = dup_bytes(a, n);
    out->b = dup_bytes(b, m);
    out->a_size = n;
    out->b_size = m;
    out->scoring = scoring;
    if (interior > SIZE_MAX / sizeof *out->cells || length > SIZE_MAX / sizeof *out->traceback) return no_memory();
    out->cells = datamunge_alloc((interior ? interior : 1) * sizeof *out->cells);
    out->traceback = datamunge_alloc((length ? length : 1) * sizeof *out->traceback);
    if (!out->a || !out->b || !out->cells || !out->traceback) return no_memory();
  }
  r->cells = count;
  r->rows = rows;
  r->columns = columns;
  r->scores = datamunge_alloc(count * sizeof *r->scores);
  r->alignment.a_aligned = datamunge_alloc(length + 1);
  r->alignment.b_aligned = datamunge_alloc(length + 1);
  if (!r->scores || !r->alignment.a_aligned || !r->alignment.b_aligned) return no_memory();
  int* h = r->scores;
#define H(i, j) h[(i) * columns + (j)]
  for (size_t i = 0; i <= n; ++i) {
    H(i, 0) = (int)i * scoring.gap;
    ++r->boundary_assignments;
  }
  for (size_t j = 0; j <= m; ++j) {
    H(0, j) = (int)j * scoring.gap;
    ++r->boundary_assignments;
  }
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j) {
      const int diagonal = H(i - 1, j - 1) + (a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch),
                up = H(i - 1, j) + scoring.gap, left = H(i, j - 1) + scoring.gap;
      int best = diagonal;
      datamunge_algorithms_NeedlemanWunschMove chosen = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_DIAGONAL;
      if (up > best) {
        best = up;
        chosen = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_UP;
      }
      if (left > best) {
        best = left;
        chosen = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_LEFT;
      }
      H(i, j) = best;
      ++r->interior_cells;
      if (out) {
        datamunge_algorithms_NeedlemanWunschCell* c = &out->cells[out->cell_count++];
        c->i = i;
        c->j = j;
        c->diagonal = diagonal;
        c->up = up;
        c->left = left;
        c->score = best;
        c->chosen = chosen;
      }
    }
  r->alignment.score = H(n, m);
  size_t i = n, j = m, k = 0;
  while (i || j) {
    datamunge_algorithms_NeedlemanWunschTraceback step;
    memset(&step, 0, sizeof step);
    step.i_before = i;
    step.j_before = j;
    if (i && j && H(i, j) == H(i - 1, j - 1) + (a[i - 1] == b[j - 1] ? scoring.match : scoring.mismatch)) {
      step.move = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_DIAGONAL;
      step.a = a[--i];
      step.b = b[--j];
      ++r->diagonal_steps;
    } else if (i && H(i, j) == H(i - 1, j) + scoring.gap) {
      step.move = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_UP;
      step.a = a[--i];
      step.b = '-';
      ++r->up_steps;
    } else {
      step.move = DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_LEFT;
      step.a = '-';
      step.b = b[--j];
      ++r->left_steps;
    }
    step.i_after = i;
    step.j_after = j;
    if (out) {
      if ((st = admit(out, options.max_trace_entries, 3)) != DATAMUNGE_OK) return st;
      out->traceback[out->traceback_count++] = step;
    }
    r->alignment.a_aligned[k] = step.a;
    r->alignment.b_aligned[k++] = step.b;
    ++r->traceback_steps;
  }
#undef H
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
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_needleman_wunsch(const char* a, size_t a_size, const char* b, size_t b_size,
                                                       datamunge_algorithms_AlignmentScoring scoring,
                                                       datamunge_algorithms_Alignment* out) {
  const datamunge_algorithms_NeedlemanWunschOptions none = {0, 0};
  datamunge_algorithms_NeedlemanWunschRun r;
  memset(out, 0, sizeof *out);
  const datamunge_status st = run(a, a_size, b, b_size, scoring, none, &r, NULL);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_NeedlemanWunschRun_free(&r);
    return st;
  }
  *out = r.alignment;
  memset(&r.alignment, 0, sizeof r.alignment);
  datamunge_algorithms_NeedlemanWunschRun_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_needleman_wunsch_run(const char* a, size_t a_size, const char* b, size_t b_size,
                                                           datamunge_algorithms_AlignmentScoring scoring,
                                                           datamunge_algorithms_NeedlemanWunschOptions options,
                                                           datamunge_algorithms_NeedlemanWunschRun* out) {
  const datamunge_status st = run(a, a_size, b, b_size, scoring, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NeedlemanWunschRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_needleman_wunsch_trace(const char* a, size_t a_size, const char* b,
                                                             size_t b_size,
                                                             datamunge_algorithms_AlignmentScoring scoring,
                                                             datamunge_algorithms_NeedlemanWunschOptions options,
                                                             datamunge_algorithms_NeedlemanWunschTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = run(a, a_size, b, b_size, scoring, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NeedlemanWunschTrace_free(out);
  return st;
}

static const char* const demo_first[] = {"GATTACA", "HELLO", "ALIGN"};
static const char* const demo_second[] = {"GCATGCU", "HELP", "ALIGNMENT"};

size_t datamunge_algorithms_needleman_wunsch_demo_pairs(const char* const** first, const char* const** second) {
  if (first) *first = demo_first;
  if (second) *second = demo_second;
  return sizeof demo_first / sizeof *demo_first;
}
