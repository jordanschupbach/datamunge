/** @file subsample_detail.c
 *  @brief Uniform row subsampling without replacement. */
#include "subsample_detail.h"

/* Heap sort of distinct indices, ascending. */
static void sift_down(size_t* a, size_t start, size_t end) {
  size_t root = start;
  while (2 * root + 1 < end) {
    size_t child = 2 * root + 1;
    if (child + 1 < end && a[child] < a[child + 1]) ++child;
    if (!(a[root] < a[child])) return;
    const size_t t = a[root];
    a[root] = a[child];
    a[child] = t;
    root = child;
  }
}

static void heap_sort(size_t* a, size_t n) {
  if (n < 2) return;
  for (size_t start = n / 2; start-- > 0;) sift_down(a, start, n);
  for (size_t end = n - 1; end > 0; --end) {
    const size_t t = a[0];
    a[0] = a[end];
    a[end] = t;
    sift_down(a, 0, end);
  }
}

datamunge_status datamunge_stats_subsample_draw_rows(size_t* indices, size_t count, size_t size,
                                                     datamunge_random_Source* source) {
  if (size > count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "draw_rows: size exceeds the row count");
  for (size_t i = 0; i < count; ++i) indices[i] = i;
  if (size == count) return DATAMUNGE_OK;
  for (size_t i = 0; i < size; ++i) {
    uint64_t j = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(source, i, count - 1, &j));
    const size_t t = indices[i];
    indices[i] = indices[j];
    indices[j] = t;
  }
  heap_sort(indices, size);
  return DATAMUNGE_OK;
}
