/** @file hirschberg.c
 *  @brief Rolling-row Hirschberg recursion with constant-space base ties (see hirschberg.h).
 */
#include <datamunge/algorithms/hirschberg.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_HirschbergRun_free(datamunge_algorithms_HirschbergRun* r) {
  if (!r) return;
  datamunge_algorithms_Alignment_free(&r->alignment);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_HirschbergTrace_free(datamunge_algorithms_HirschbergTrace* t) {
  if (!t) return;
  datamunge_algorithms_HirschbergRun_free(&t->run);
  datamunge_free(t->splits);
  datamunge_free(t->values);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Hirschberg: out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

typedef struct context {
  datamunge_algorithms_AlignmentScoring scoring;
  datamunge_algorithms_HirschbergOptions options;
  datamunge_algorithms_HirschbergRun* run;
  datamunge_algorithms_HirschbergTrace* trace; /* NULL unless tracing */
  size_t a_fill, b_fill;                       /* appended output lengths */
  size_t splits_capacity, values_capacity;
} context;

static datamunge_status admit_work(context* c, size_t cells) {
  size_t total = 0;
  DATAMUNGE_TRY(add(c->run->work.rolling_cells, c->run->work.base_pairs, &total));
  DATAMUNGE_TRY(add(total, cells, &total));
  if (c->options.max_work_cells && total > c->options.max_work_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg online work limit");
  return DATAMUNGE_OK;
}

static int pair(char a, char b, datamunge_algorithms_AlignmentScoring s) { return a == b ? s.match : s.mismatch; }

static int max3(int x, int y, int z) {
  int m = x;
  if (m < y) m = y;
  if (m < z) m = z;
  return m;
}

/* Last DP row of a against b (both traversed backwards when reverse); *out is library-owned. */
static datamunge_status row(const char* a, size_t na, const char* b, size_t nb, bool reverse, size_t held, context* c,
                            int** out) {
  size_t cells = 0, columns = 0, slots = 0;
  DATAMUNGE_TRY(multiply(na, nb, &cells));
  DATAMUNGE_TRY(admit_work(c, cells));
  DATAMUNGE_TRY(add(nb, 1, &columns));
  if (columns > SIZE_MAX / sizeof(int)) return no_memory();
  int* previous = datamunge_alloc(columns * sizeof(int));
  int* current = datamunge_alloc(columns * sizeof(int));
  if (!previous || !current) {
    datamunge_free(previous);
    datamunge_free(current);
    return no_memory();
  }
  datamunge_status st = add(columns, columns, &slots);
  if (st == DATAMUNGE_OK) st = add(held, slots, &slots);
  if (st != DATAMUNGE_OK) {
    datamunge_free(previous);
    datamunge_free(current);
    return st;
  }
  if (c->run->work.peak_score_slots < slots) c->run->work.peak_score_slots = slots;
  for (size_t j = 0; j <= nb; ++j) previous[j] = (int)j * c->scoring.gap;
  for (size_t i = 1; i <= na; ++i) {
    current[0] = (int)i * c->scoring.gap;
    for (size_t j = 1; j <= nb; ++j) {
      const char x = reverse ? a[na - i] : a[i - 1], y = reverse ? b[nb - j] : b[j - 1];
      current[j] = max3(previous[j - 1] + pair(x, y, c->scoring), previous[j] + c->scoring.gap,
                        current[j - 1] + c->scoring.gap);
      ++c->run->work.rolling_cells;
    }
    int* t = previous;
    previous = current;
    current = t;
  }
  datamunge_free(current);
  *out = previous;
  return DATAMUNGE_OK;
}

static void put_a(context* c, char ch) { c->run->alignment.a_aligned[c->a_fill++] = ch; }
static void put_b(context* c, char ch) { c->run->alignment.b_aligned[c->b_fill++] = ch; }
static void fill_a(context* c, char ch, size_t n) {
  for (size_t k = 0; k < n; ++k) put_a(c, ch);
}
static void fill_b(context* c, char ch, size_t n) {
  for (size_t k = 0; k < n; ++k) put_b(c, ch);
}
static void copy_a(context* c, const char* s, size_t n) {
  for (size_t k = 0; k < n; ++k) put_a(c, s[k]);
}
static void copy_b(context* c, const char* s, size_t n) {
  for (size_t k = 0; k < n; ++k) put_b(c, s[k]);
}

/* One-character base alignment with Needleman-Wunsch diagonal/up/left ties. */
static datamunge_status base(const char* a, size_t na, const char* b, size_t nb, context* c) {
  const bool single_a = na == 1;
  const size_t length = single_a ? nb : na;
  DATAMUNGE_TRY(admit_work(c, length));
  int best_pair = INT_MIN, last_pair = 0;
  size_t at = 0;
  for (size_t i = 0; i < length; ++i) {
    const int value = single_a ? pair(a[0], b[i], c->scoring) : pair(a[i], b[0], c->scoring);
    ++c->run->work.base_pairs;
    if (value >= best_pair) {
      best_pair = value;
      at = i;
    }
    last_pair = value;
  }
  const int gap_only = (int)(length + 1) * c->scoring.gap, diagonal = best_pair + (int)(length - 1) * c->scoring.gap;
  const int score = gap_only < diagonal ? diagonal : gap_only;
  /* At a single-a traceback, up beats an earlier tied diagonal unless the last diagonal ties. */
  const bool use_diagonal = single_a ? (last_pair + (int)(length - 1) * c->scoring.gap == score || diagonal > gap_only)
                                     : (diagonal >= gap_only);
  if (single_a) {
    if (use_diagonal) {
      fill_a(c, '-', at);
      put_a(c, a[0]);
      fill_a(c, '-', length - at - 1);
      copy_b(c, b, nb);
    } else {
      fill_a(c, '-', length);
      put_a(c, a[0]);
      copy_b(c, b, nb);
      put_b(c, '-');
    }
  } else {
    if (use_diagonal) {
      copy_a(c, a, na);
      fill_b(c, '-', at);
      put_b(c, b[0]);
      fill_b(c, '-', length - at - 1);
    } else {
      put_a(c, '-');
      copy_a(c, a, na);
      put_b(c, b[0]);
      fill_b(c, '-', length);
    }
  }
  c->run->alignment.score += score;
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* grown = datamunge_realloc(*data, cap * elem);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

/* Size of the C++ HirschbergSplit record (7 size_t plus 3 std::vector<int>), whose
 * std::vector::max_size() bounds the number of split records in the C++ API. */
#define CXX_SPLIT_RECORD_BYTES (7 * sizeof(size_t) + 9 * sizeof(void*))

static datamunge_status recurse(const char* a, size_t na, const char* b, size_t nb, size_t a0, size_t b0, size_t depth,
                                context* c) {
  DATAMUNGE_TRY(add(c->run->work.calls, 1, &c->run->work.calls));
  if (c->run->work.max_depth < depth) c->run->work.max_depth = depth;
  if (!na) {
    fill_a(c, '-', nb);
    copy_b(c, b, nb);
    c->run->alignment.score += (int)nb * c->scoring.gap;
    return DATAMUNGE_OK;
  }
  if (!nb) {
    copy_a(c, a, na);
    fill_b(c, '-', na);
    c->run->alignment.score += (int)na * c->scoring.gap;
    return DATAMUNGE_OK;
  }
  if (na == 1 || nb == 1) return base(a, na, b, nb, c);
  const size_t mid = na / 2;
  size_t split = 0;
  {
    datamunge_algorithms_HirschbergTrace* t = c->trace;
    size_t record = 0;
    if (t) {
      size_t units = 0, total = 0;
      DATAMUNGE_TRY(add(nb, 1, &units));
      DATAMUNGE_TRY(multiply(3, units, &units));
      DATAMUNGE_TRY(add(1, units, &units));
      DATAMUNGE_TRY(add(t->captured_entries, units, &total));
      if ((c->options.max_trace_entries && total > c->options.max_trace_entries) ||
          t->split_count == (size_t)PTRDIFF_MAX / CXX_SPLIT_RECORD_BYTES)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg online split limit");
      t->captured_entries = total;
      record = t->split_count;
      DATAMUNGE_TRY(grow((void**)&t->splits, &c->splits_capacity, t->split_count + 1, sizeof *t->splits));
      memset(&t->splits[record], 0, sizeof t->splits[record]);
      ++t->split_count;
    }
    int *forward = NULL, *reverse = NULL;
    DATAMUNGE_TRY(row(a, mid, b, nb, false, 0, c, &forward));
    datamunge_status st = row(a + mid, na - mid, b, nb, true, nb + 1, c, &reverse);
    if (st == DATAMUNGE_OK && t) {
      const size_t width = nb + 1;
      if (3 * width > SIZE_MAX - t->values_size) st = no_memory();
      if (st == DATAMUNGE_OK)
        st = grow((void**)&t->values, &c->values_capacity, t->values_size + 3 * width, sizeof *t->values);
      if (st == DATAMUNGE_OK) {
        datamunge_algorithms_HirschbergSplit* r = &t->splits[record];
        r->a_begin = a0;
        r->a_end = a0 + na;
        r->b_begin = b0;
        r->b_end = b0 + nb;
        r->depth = depth;
        r->a_mid = a0 + mid;
        r->values_offset = t->values_size;
        r->width = width;
        memcpy(t->values + t->values_size, forward, width * sizeof(int));
        t->values_size += 3 * width;
      }
    }
    int best = INT_MIN;
    for (size_t j = 0; st == DATAMUNGE_OK && j <= nb; ++j) {
      const int score = forward[j] + reverse[nb - j];
      st = add(c->run->work.profile_positions, 1, &c->run->work.profile_positions);
      if (st != DATAMUNGE_OK) break;
      if (score > best) {
        best = score;
        split = j;
      }
      if (t) {
        const datamunge_algorithms_HirschbergSplit* r = &t->splits[record];
        t->values[r->values_offset + r->width + j] = reverse[nb - j];
        t->values[r->values_offset + 2 * r->width + j] = score;
      }
    }
    if (st == DATAMUNGE_OK && t) t->splits[record].b_mid = b0 + split;
    datamunge_free(forward);
    datamunge_free(reverse);
    if (st != DATAMUNGE_OK) return st;
  }
  DATAMUNGE_TRY(recurse(a, mid, b, split, a0, b0, depth + 1, c));
  return recurse(a + mid, na - mid, b + split, nb - split, a0 + mid, b0 + split, depth + 1, c);
}

static uint64_t magnitude(int x) { return x < 0 ? (uint64_t)(-(int64_t)x) : (uint64_t)(int64_t)x; }

static datamunge_status execute(const char* a, size_t na, const char* b, size_t nb,
                                datamunge_algorithms_AlignmentScoring scoring,
                                datamunge_algorithms_HirschbergOptions options, datamunge_algorithms_HirschbergRun* run,
                                datamunge_algorithms_HirschbergTrace* trace) {
  memset(run, 0, sizeof *run);
  if ((na && memchr(a, '-', na)) || (nb && memchr(b, '-', nb)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hirschberg input '-' reserved for inserted gaps");
  size_t length = 0;
  DATAMUNGE_TRY(add(na, nb, &length));
  if (length > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg input/output length limit");
  uint64_t largest = magnitude(scoring.match);
  if (largest < magnitude(scoring.mismatch)) largest = magnitude(scoring.mismatch);
  if (largest < magnitude(scoring.gap)) largest = magnitude(scoring.gap);
  if (largest && length > (uint64_t)INT_MAX / largest)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Hirschberg conservative int score domain");
  if (options.max_input_bytes && length > options.max_input_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hirschberg complete input limit");
  run->transposed = options.orient_shorter && na < nb;
  run->alignment.a_aligned = datamunge_alloc(length + 1);
  run->alignment.b_aligned = datamunge_alloc(length + 1);
  if (!run->alignment.a_aligned || !run->alignment.b_aligned) {
    datamunge_algorithms_HirschbergRun_free(run);
    return no_memory();
  }
  context c;
  memset(&c, 0, sizeof c);
  c.scoring = scoring;
  c.options = options;
  c.run = run;
  c.trace = trace;
  const datamunge_status st =
      run->transposed ? recurse(b, nb, a, na, 0, 0, 1, &c) : recurse(a, na, b, nb, 0, 0, 1, &c);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HirschbergRun_free(run);
    return st;
  }
  run->alignment.a_aligned[c.a_fill] = '\0';
  run->alignment.b_aligned[c.b_fill] = '\0';
  run->alignment.a_size = c.a_fill;
  run->alignment.b_size = c.b_fill;
  if (run->transposed) {
    char* s = run->alignment.a_aligned;
    run->alignment.a_aligned = run->alignment.b_aligned;
    run->alignment.b_aligned = s;
    const size_t n = run->alignment.a_size;
    run->alignment.a_size = run->alignment.b_size;
    run->alignment.b_size = n;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hirschberg(const char* a, size_t a_size, const char* b, size_t b_size,
                                                 datamunge_algorithms_AlignmentScoring scoring,
                                                 datamunge_algorithms_Alignment* out) {
  const datamunge_algorithms_HirschbergOptions options = {false, 0, 0, 0};
  datamunge_algorithms_HirschbergRun run;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(execute(a, a_size, b, b_size, scoring, options, &run, NULL));
  *out = run.alignment;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hirschberg_run(const char* a, size_t a_size, const char* b, size_t b_size,
                                                     datamunge_algorithms_AlignmentScoring scoring,
                                                     datamunge_algorithms_HirschbergOptions options,
                                                     datamunge_algorithms_HirschbergRun* out) {
  return execute(a, a_size, b, b_size, scoring, options, out, NULL);
}

datamunge_status datamunge_algorithms_hirschberg_trace(const char* a, size_t a_size, const char* b, size_t b_size,
                                                       datamunge_algorithms_AlignmentScoring scoring,
                                                       datamunge_algorithms_HirschbergOptions options,
                                                       datamunge_algorithms_HirschbergTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = execute(a, a_size, b, b_size, scoring, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HirschbergTrace_free(out);
  return st;
}
