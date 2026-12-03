/** @file ranking.c
 *  @brief Fractional ranks and tie-correction sums. */
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/* Stable merge sort of indices by x[index] (ascending, by `<`). */
static void merge_sort_index(size_t* a, size_t* tmp, size_t n, const double* x) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort_index(a, tmp, h, x);
  merge_sort_index(a + h, tmp, n - h, x);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = x[a[j]] < x[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_stats_rank_with_ties(const double* x, size_t n, double* ranks) {
  if (n == 0) return DATAMUNGE_OK;
  size_t* order = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort_index(order, order + n, n, x);
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    while (j + 1 < n && x[order[j + 1]] == x[order[i]]) ++j;
    const double average_rank = 0.5 * ((double)(i + 1) + (double)(j + 1));
    for (size_t k = i; k <= j; ++k) ranks[order[k]] = average_rank;
    i = j + 1;
  }
  datamunge_free(order);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_tie_correction_sum(const double* x, size_t n, double* out) {
  *out = 0.0;
  if (n == 0) return DATAMUNGE_OK;
  size_t* order = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort_index(order, order + n, n, x);
  double sum = 0.0;
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    while (j + 1 < n && x[order[j + 1]] == x[order[i]]) ++j;
    const double t = (double)(j - i + 1);
    sum += t * t * t - t;
    i = j + 1;
  }
  datamunge_free(order);
  *out = sum;
  return DATAMUNGE_OK;
}
