/* Canonical stable merge sort with optional complete capture. */
#include <datamunge/algorithms/merge_sort.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_MergeSortItem Item;
typedef datamunge_algorithms_MergeSortPair Pair;
typedef datamunge_algorithms_MergeSortTrace Trace;
typedef datamunge_algorithms_MergeSortWork Work;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status advance(size_t* value) {
  if (*value == SIZE_MAX)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge-sort count geometry"), DATAMUNGE_LENGTH_ERROR;
  ++*value;
  return DATAMUNGE_OK;
}

typedef struct capture {
  Trace* trace;
  size_t limit;
  size_t comparison_cap, write_cap, merge_cap;
} capture;

static datamunge_status admit(capture* c) {
  if (!c) return DATAMUNGE_OK;
  size_t next = c->trace->captured_entries;
  DATAMUNGE_TRY(advance(&next));
  if (c->limit && next > c->limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge-sort complete capture");
  c->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** data, size_t* cap, size_t count, size_t elem) {
  if (count < *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? 2 * *cap : 16;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status record_write(capture* c, bool copyback, size_t source, size_t destination, Item item) {
  Trace* t = c->trace;
  DATAMUNGE_TRY(grow((void**)&t->writes, &c->write_cap, t->write_count, sizeof *t->writes));
  datamunge_algorithms_MergeSortWrite w = {copyback, source, destination, item};
  t->writes[t->write_count++] = w;
  return DATAMUNGE_OK;
}

static datamunge_status record_comparison(capture* c, size_t lo, size_t mid, size_t hi, size_t i, size_t j,
                                          int64_t left_key, int64_t right_key, bool right) {
  Trace* t = c->trace;
  DATAMUNGE_TRY(grow((void**)&t->comparisons, &c->comparison_cap, t->comparison_count, sizeof *t->comparisons));
  datamunge_algorithms_MergeSortComparison r = {lo, mid, hi, i, j, left_key, right_key, right};
  t->comparisons[t->comparison_count++] = r;
  return DATAMUNGE_OK;
}

static datamunge_status record_merge(capture* c, size_t lo, size_t mid, size_t hi, size_t first) {
  Trace* t = c->trace;
  DATAMUNGE_TRY(grow((void**)&t->merges, &c->merge_cap, t->merge_count, sizeof *t->merges));
  datamunge_algorithms_MergeSortCommit r = {lo, mid, hi, first, t->write_count};
  t->merges[t->merge_count++] = r;
  return DATAMUNGE_OK;
}

static int64_t key_i64(int64_t v) { return v; }
static Item item_i64(int64_t v) {
  Item it = {v, 0};
  return it;
}
static int64_t key_pair(Pair v) { return v.first; }
static Item item_pair(Pair v) {
  Item it = {v.first, v.second};
  return it;
}
static int64_t key_item(Item v) { return v.key; }
static Item item_item(Item v) { return v; }

/* One stable recursive body per element type (KEY/ITEM select the type's adapters). */
#define DEFINE_SORT(NAME, T, KEY, ITEM)                                                                        \
  static datamunge_status NAME##_write(T* data, T* buffer, size_t source, size_t* k, Work* work, capture* c) { \
    DATAMUNGE_TRY(admit(c));                                                                                   \
    buffer[*k] = data[source];                                                                                 \
    DATAMUNGE_TRY(advance(&work->scratch_writes));                                                             \
    if (c) DATAMUNGE_TRY(record_write(c, false, source, *k, ITEM(data[source])));                              \
    ++*k;                                                                                                      \
    return DATAMUNGE_OK;                                                                                       \
  }                                                                                                            \
  static datamunge_status NAME(T* data, T* buffer, size_t lo, size_t hi, size_t depth, Work* work, capture* c) { \
    if (work->max_depth < depth) work->max_depth = depth;                                                      \
    if (hi - lo <= 1) return DATAMUNGE_OK;                                                                     \
    const size_t mid = lo + (hi - lo) / 2;                                                                     \
    DATAMUNGE_TRY(NAME(data, buffer, lo, mid, depth + 1, work, c));                                            \
    DATAMUNGE_TRY(NAME(data, buffer, mid, hi, depth + 1, work, c));                                            \
    const size_t first = c ? c->trace->write_count : 0;                                                       \
    size_t i = lo, j = mid, k = lo;                                                                            \
    while (i < mid && j < hi) {                                                                                \
      DATAMUNGE_TRY(admit(c));                                                                                 \
      const bool right = KEY(data[j]) < KEY(data[i]);                                                          \
      DATAMUNGE_TRY(advance(&work->comparisons));                                                              \
      if (c) DATAMUNGE_TRY(record_comparison(c, lo, mid, hi, i, j, KEY(data[i]), KEY(data[j]), right));       \
      if (right) DATAMUNGE_TRY(NAME##_write(data, buffer, j++, &k, work, c));                                  \
      else DATAMUNGE_TRY(NAME##_write(data, buffer, i++, &k, work, c));                                        \
    }                                                                                                          \
    while (i < mid) DATAMUNGE_TRY(NAME##_write(data, buffer, i++, &k, work, c));                               \
    while (j < hi) DATAMUNGE_TRY(NAME##_write(data, buffer, j++, &k, work, c));                                \
    for (size_t t = lo; t < hi; ++t) {                                                                         \
      DATAMUNGE_TRY(admit(c));                                                                                 \
      data[t] = buffer[t];                                                                                     \
      DATAMUNGE_TRY(advance(&work->copy_writes));                                                              \
      if (c) DATAMUNGE_TRY(record_write(c, true, t, t, ITEM(buffer[t])));                                      \
    }                                                                                                          \
    DATAMUNGE_TRY(admit(c));                                                                                   \
    DATAMUNGE_TRY(advance(&work->merges));                                                                     \
    if (c) DATAMUNGE_TRY(record_merge(c, lo, mid, hi, first));                                                 \
    return DATAMUNGE_OK;                                                                                       \
  }                                                                                                            \
  static datamunge_status NAME##_produce(T* data, size_t n, Work* work, capture* c) {                         \
    memset(work, 0, sizeof *work);                                                                             \
    T* buffer = (T*)datamunge_alloc((n > 1 ? n : 0) * sizeof(T));                                              \
    if (!buffer) return no_memory();                                                                           \
    datamunge_status st = NAME(data, buffer, 0, n, 1, work, c);                                                \
    datamunge_free(buffer);                                                                                    \
    return st;                                                                                                 \
  }

DEFINE_SORT(sort_i64, int64_t, key_i64, item_i64)
DEFINE_SORT(sort_pair, Pair, key_pair, item_pair)
DEFINE_SORT(sort_item, Item, key_item, item_item)

datamunge_status datamunge_algorithms_merge_sort_i64(int64_t* data, size_t n, Work* work) {
  Work w;
  DATAMUNGE_TRY(sort_i64_produce(data, n, &w, NULL));
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_merge_sort_pairs(Pair* data, size_t n, Work* work) {
  Work w;
  DATAMUNGE_TRY(sort_pair_produce(data, n, &w, NULL));
  if (work) *work = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MergeSortTrace_free(Trace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->output);
  datamunge_free(p->comparisons);
  datamunge_free(p->writes);
  datamunge_free(p->merges);
  memset(p, 0, sizeof *p);
}

/* Admits the endpoints and allocates input/output; the caller fills input. */
static datamunge_status begin_trace(size_t n, size_t limit, Trace* out) {
  if (n > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge-sort endpoint geometry");
  out->captured_entries = 2 * n;
  if (limit && out->captured_entries > limit) {
    out->captured_entries = 0;
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge-sort endpoint capture");
  }
  if (n > SIZE_MAX / sizeof(Item)) return no_memory();
  out->input = (Item*)datamunge_alloc(n * sizeof(Item));
  out->output = (Item*)datamunge_alloc(n * sizeof(Item));
  if (!out->input || !out->output) return no_memory();
  out->item_count = n;
  return DATAMUNGE_OK;
}

static datamunge_status finish_trace(size_t n, size_t limit, Trace* out) {
  if (n) memcpy(out->output, out->input, n * sizeof(Item));
  capture c = {out, limit, 0, 0, 0};
  return sort_item_produce(out->output, n, &out->work, &c);
}

datamunge_status datamunge_algorithms_merge_sort_trace(const int64_t* data, size_t n, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  if ((uint64_t)n > (uint64_t)INT64_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge-sort original tag geometry");
  datamunge_status st = begin_trace(n, max_entries, out);
  if (!st) {
    for (size_t i = 0; i < n; ++i) {
      Item it = {data[i], (int64_t)i};
      out->input[i] = it;
    }
    st = finish_trace(n, max_entries, out);
  }
  if (st) datamunge_algorithms_MergeSortTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_merge_sort_pairs_trace(const Pair* data, size_t n, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = begin_trace(n, max_entries, out);
  if (!st) {
    for (size_t i = 0; i < n; ++i) out->input[i] = item_pair(data[i]);
    st = finish_trace(n, max_entries, out);
  }
  if (st) datamunge_algorithms_MergeSortTrace_free(out);
  return st;
}

static unsigned bit_width(size_t n) {
  unsigned w = 0;
  while (n) {
    ++w;
    n >>= 1;
  }
  return w;
}

datamunge_status datamunge_algorithms_merge_sort_comparison_bound(size_t n, size_t* out) {
  if (n <= 1) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const unsigned height = bit_width(n - 1);
  /* n*height - 2^height + 1 = (high:low) - (2^height - 1); the result is nonnegative. */
  uint64_t low = 0;
  uint64_t high = datamunge_mul64((uint64_t)n, height, &low);
  const uint64_t sub = height >= 64 ? UINT64_MAX : (((uint64_t)1 << height) - 1);
  if (low < sub) --high;
  low -= sub;
  if (high || low > SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "merge-sort comparison bound");
  *out = (size_t)low;
  return DATAMUNGE_OK;
}

static const int64_t demo_values[] = {4, 1, 3, 2, 6, 5, 2, 6};
static const Pair demo_pairs[] = {{3, 0}, {1, 1}, {3, 2}, {2, 3}, {1, 4}, {3, 5}, {2, 6}};

const int64_t* datamunge_algorithms_merge_sort_demo_values(size_t* count) {
  *count = sizeof demo_values / sizeof demo_values[0];
  return demo_values;
}

const Pair* datamunge_algorithms_merge_sort_demo_pairs(size_t* count) {
  *count = sizeof demo_pairs / sizeof demo_pairs[0];
  return demo_pairs;
}
