/** @file patience_sort.c
 *  @brief Pile dealing (binary search on tops), CSR piles and a (value, pile) min-heap merge
 *         generated per element type (see patience_sort.h). */
#include <datamunge/algorithms/patience_sort.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Allocates @p count elements of @p size bytes (at least one byte). */
static void* ps_alloc(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count * size);
}

/** @brief Retained-history accounting of the trace. */
typedef struct ps_budget {
  size_t retained, cap;
} ps_budget;

/** @brief Admits @p n retained entries before they are stored. */
static datamunge_status ps_admit(ps_budget* b, size_t n) {
  if (n > SIZE_MAX - b->retained || (b->cap && (b->retained > b->cap || n > b->cap - b->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "patience history cap");
  b->retained += n;
  return DATAMUNGE_OK;
}

/** @brief Defines the deal and merge kernel for element type T with suffix S.
 *
 *  Deal: each value goes to the leftmost pile whose top is >= it (binary search over the
 *  nondecreasing tops), or to a new pile. Merge: a min-heap of (top, pile) pairs ordered
 *  lexicographically, popping one value at a time. */
#define PS_DEFINE(T, S)                                                                         \
  typedef struct ps_item_##S {                                                                  \
    T value;                                                                                    \
    size_t pile;                                                                                \
  } ps_item_##S;                                                                                \
  /** @brief Pair order (value, then pile). */                                                  \
  static bool ps_less_##S(const ps_item_##S* x, const ps_item_##S* y) {                         \
    return x->value < y->value || (!(y->value < x->value) && x->pile < y->pile);                \
  }                                                                                             \
  static void ps_push_##S(ps_item_##S* h, size_t* size, ps_item_##S item) {                     \
    size_t i = (*size)++;                                                                       \
    while (i > 0) {                                                                             \
      const size_t parent = (i - 1) / 2;                                                        \
      if (!ps_less_##S(&item, &h[parent])) break;                                               \
      h[i] = h[parent];                                                                         \
      i = parent;                                                                               \
    }                                                                                           \
    h[i] = item;                                                                                \
  }                                                                                             \
  static ps_item_##S ps_pop_##S(ps_item_##S* h, size_t* size) {                                 \
    const ps_item_##S top = h[0];                                                               \
    const ps_item_##S last = h[--*size];                                                        \
    const size_t m = *size;                                                                     \
    size_t i = 0;                                                                               \
    for (;;) {                                                                                  \
      size_t c = 2 * i + 1;                                                                     \
      if (c >= m) break;                                                                        \
      if (c + 1 < m && ps_less_##S(&h[c + 1], &h[c])) ++c;                                      \
      if (!ps_less_##S(&h[c], &last)) break;                                                    \
      h[i] = h[c];                                                                              \
      i = c;                                                                                    \
    }                                                                                           \
    if (m) h[i] = last;                                                                         \
    return top;                                                                                 \
  }                                                                                             \
  /** @brief Sorts @p a; tops/pile ids/heap scratch are provided by the caller. */              \
  static datamunge_status ps_kernel_##S(T* a, size_t n, ps_budget* budget,                      \
                                        datamunge_algorithms_PatienceTrace* trace) {            \
    datamunge_status st = DATAMUNGE_OK;                                                         \
    T* tops = (T*)ps_alloc(n, sizeof(T));                                                       \
    size_t* pile_of = (size_t*)ps_alloc(n, sizeof(size_t));                                     \
    size_t* offsets = (size_t*)ps_alloc(n + 2, sizeof(size_t));                                 \
    T* values = (T*)ps_alloc(n, sizeof(T));                                                     \
    ps_item_##S* heap = (ps_item_##S*)ps_alloc(n, sizeof(ps_item_##S));                         \
    T* out = (T*)ps_alloc(n, sizeof(T));                                                        \
    if (!tops || !pile_of || !offsets || !values || !heap || !out) {                            \
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "patience_sort: out of memory");                \
      goto done;                                                                                \
    }                                                                                           \
    size_t piles = 0;                                                                           \
    size_t tops_cap = 0;                                                                        \
    for (size_t k = 0; k < n; ++k) {                                                            \
      const T x = a[k];                                                                         \
      size_t lo = 0, hi = piles, comparisons = 0;                                               \
      while (lo < hi) {                                                                         \
        const size_t mid = lo + (hi - lo) / 2;                                                  \
        ++comparisons;                                                                          \
        if (tops[mid] >= x) hi = mid;                                                           \
        else lo = mid + 1;                                                                      \
      }                                                                                         \
      if (lo == piles) ++piles;                                                                 \
      tops[lo] = x;                                                                             \
      pile_of[k] = lo;                                                                          \
      if (trace) {                                                                              \
        if ((st = ps_admit(budget, 1)) != DATAMUNGE_OK) goto done;                              \
        if ((st = ps_admit(budget, piles)) != DATAMUNGE_OK) goto done;                          \
        if (trace->tops_size + piles > tops_cap) {                                              \
          size_t grow = tops_cap ? tops_cap * 2 : 16;                                           \
          if (grow < trace->tops_size + piles) grow = trace->tops_size + piles;                 \
          int* p = grow > SIZE_MAX / sizeof(int) ? NULL                                         \
                                                 : (int*)datamunge_realloc(trace->tops, grow * sizeof(int)); \
          if (!p) {                                                                             \
            st = datamunge_error(DATAMUNGE_NO_MEMORY, "patience_sort: out of memory");          \
            goto done;                                                                          \
          }                                                                                     \
          trace->tops = p;                                                                      \
          tops_cap = grow;                                                                      \
        }                                                                                       \
        const datamunge_algorithms_PatienceDeal d = {(int)x, lo, comparisons, trace->tops_size, piles}; \
        trace->deals[k] = d;                                                                    \
        for (size_t p = 0; p < piles; ++p) trace->tops[trace->tops_size++] = (int)tops[p];      \
      }                                                                                         \
    }                                                                                           \
    /* CSR layout: offsets[p + 1] counts pile p, then prefix sums; values bottom to top. */     \
    memset(offsets, 0, (n + 2) * sizeof(size_t));                                               \
    for (size_t k = 0; k < n; ++k) ++offsets[pile_of[k] + 1];                                   \
    for (size_t p = 0; p < piles; ++p) offsets[p + 1] += offsets[p];                            \
    for (size_t k = 0; k < n; ++k) values[offsets[pile_of[k]]++] = a[k];                        \
    for (size_t p = piles; p > 0; --p) offsets[p] = offsets[p - 1];                             \
    offsets[0] = 0;                                                                             \
    if (trace) {                                                                                \
      if ((st = ps_admit(budget, n)) != DATAMUNGE_OK) goto done;                                \
      if ((st = ps_admit(budget, piles)) != DATAMUNGE_OK) goto done;                            \
      for (size_t k = 0; k < n; ++k) trace->pile_values[k] = (int)values[k];                    \
      memcpy(trace->pile_offsets, offsets, (piles + 1) * sizeof(size_t));                       \
      trace->pile_count = piles;                                                                \
    }                                                                                           \
    /* ends[p]: one past the current top of pile p (reuses pile_of). */                         \
    size_t* ends = pile_of;                                                                     \
    size_t heap_size = 0;                                                                       \
    for (size_t p = 0; p < piles; ++p) {                                                        \
      ends[p] = offsets[p + 1];                                                                 \
      const ps_item_##S item = {values[ends[p] - 1], p};                                        \
      ps_push_##S(heap, &heap_size, item);                                                      \
    }                                                                                           \
    size_t produced = 0;                                                                        \
    while (heap_size) {                                                                         \
      const ps_item_##S top = ps_pop_##S(heap, &heap_size);                                     \
      out[produced] = top.value;                                                                \
      if (trace) {                                                                              \
        if ((st = ps_admit(budget, 1)) != DATAMUNGE_OK) goto done;                              \
        trace->extracted_piles[produced] = top.pile;                                            \
      }                                                                                         \
      ++produced;                                                                               \
      const size_t i = top.pile;                                                                \
      if (--ends[i] > offsets[i]) {                                                             \
        const ps_item_##S item = {values[ends[i] - 1], i};                                      \
        ps_push_##S(heap, &heap_size, item);                                                    \
      }                                                                                         \
    }                                                                                           \
    if (n) memcpy(a, out, n * sizeof(T));                                                       \
    if (trace) {                                                                                \
      if ((st = ps_admit(budget, n)) != DATAMUNGE_OK) goto done;                                \
      for (size_t k = 0; k < n; ++k) trace->sorted[k] = (int)a[k];                              \
    }                                                                                           \
  done:                                                                                         \
    datamunge_free(tops);                                                                       \
    datamunge_free(pile_of);                                                                    \
    datamunge_free(offsets);                                                                    \
    datamunge_free(values);                                                                     \
    datamunge_free(heap);                                                                       \
    datamunge_free(out);                                                                        \
    return st;                                                                                  \
  }                                                                                             \
  datamunge_status datamunge_algorithms_patience_sort_##S(T* a, size_t n) {                     \
    return ps_kernel_##S(a, n, NULL, NULL);                                                     \
  }

PS_DEFINE(int, i32)
PS_DEFINE(int64_t, i64)
PS_DEFINE(double, f64)
PS_DEFINE(float, f32)

void datamunge_algorithms_PatienceTrace_free(datamunge_algorithms_PatienceTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->sorted);
  datamunge_free(trace->deals);
  datamunge_free(trace->tops);
  datamunge_free(trace->pile_values);
  datamunge_free(trace->pile_offsets);
  datamunge_free(trace->extracted_piles);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_patience_sort_trace(const int* a, size_t n, size_t max_entries,
                                                          datamunge_algorithms_PatienceTrace* out) {
  memset(out, 0, sizeof *out);
  int* work = (int*)ps_alloc(n, sizeof(int));
  out->sorted = (int*)ps_alloc(n, sizeof(int));
  out->deals = (datamunge_algorithms_PatienceDeal*)ps_alloc(n, sizeof(datamunge_algorithms_PatienceDeal));
  out->pile_values = (int*)ps_alloc(n, sizeof(int));
  out->pile_offsets = (size_t*)ps_alloc(n + 1, sizeof(size_t));
  out->extracted_piles = (size_t*)ps_alloc(n, sizeof(size_t));
  datamunge_status st;
  if (!work || !out->sorted || !out->deals || !out->pile_values || !out->pile_offsets || !out->extracted_piles) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "patience_sort: out of memory");
  } else {
    if (n) memcpy(work, a, n * sizeof(int));
    out->size = n;
    out->pile_offsets[0] = 0;
    ps_budget budget = {0, max_entries};
    st = ps_kernel_i32(work, n, &budget, out);
  }
  datamunge_free(work);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PatienceTrace_free(out);
  return st;
}
