/** @file union_merge_analysis.c
 *  @brief Seeded sorted overlapping runs (C port of the union_merge_analysis.hpp generator). */
#include <datamunge/algorithms/union_merge_analysis.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/** @brief Bottom-up merge sort of ints. */
static void sort_ints(int* a, int* tmp, size_t n) {
  for (size_t w = 1; w < n; w *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * w) {
      const size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

datamunge_status datamunge_algorithms_union_overlap_lists(int range, size_t rows, size_t length, uint32_t seed,
                                                          int* out) {
  if (range <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "overlap range");
  if (rows > 10000 || (rows && length > 1000000 / rows)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "overlap budget");
  if (!rows || !length) return DATAMUNGE_OK;
  int* tmp = (int*)datamunge_alloc(length * sizeof(int));
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "overlap: out of memory");
  for (size_t r = 0; r < rows; ++r) {
    int* row = out + r * length;
    for (size_t j = 0; j < length; ++j) {
      seed = (seed * UINT32_C(1103515245) + 12345) & UINT32_C(0x7fffffff);
      row[j] = (int)(seed % (uint32_t)range);
    }
    sort_ints(row, tmp, length);
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}
