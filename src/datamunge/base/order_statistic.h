/** @file order_statistic.h
 *  @brief Shared in-place order statistics of NaN-free doubles.
 */
#ifndef DATAMUNGE_BASE_ORDER_STATISTIC_H
#define DATAMUNGE_BASE_ORDER_STATISTIC_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Orders two NaN-free doubles for the selection fallback. */
static inline int datamunge_compare_ordered_f64(const void* first, const void* second) {
  const double a = *(const double*)first, b = *(const double*)second;
  return (a > b) - (a < b);
}

/** @brief Puts the zero-based kth smallest value at its final index.
 *
 *  Elements on either side of k are partitioned by value. The input contains
 *  no NaNs and k is less than n. A work limit avoids quadratic partitioning.
 */
static inline double datamunge_select_kth_f64(double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n, budget = n <= SIZE_MAX / 4 ? 4 * n : SIZE_MAX;
  while (hi - lo > 1) {
    const size_t span = hi - lo;
    if (span > budget) {
      qsort(v + lo, span, sizeof(*v), datamunge_compare_ordered_f64);
      break;
    }
    budget -= span;
    const double pivot = v[lo + span / 2];
    size_t lt = lo, i = lo, gt = hi;
    while (i < gt) {
      if (v[i] < pivot) {
        const double t = v[lt];
        v[lt++] = v[i];
        v[i++] = t;
      } else if (pivot < v[i]) {
        const double t = v[--gt];
        v[gt] = v[i];
        v[i] = t;
      } else {
        ++i;
      }
    }
    if (k < lt)
      hi = lt;
    else if (k >= gt)
      lo = gt;
    else
      return v[k];
  }
  return v[k];
}

/** @brief Stably sorts NaN-free doubles using n elements of merge scratch. */
static inline void datamunge_sort_ordered_f64(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const double v = a[i];
      size_t j = i;
      while (j > 0 && v < a[j - 1]) {
        a[j] = a[j - 1];
        --j;
      }
      a[j] = v;
    }
    return;
  }
  const size_t h = n / 2;
  datamunge_sort_ordered_f64(a, tmp, h);
  datamunge_sort_ordered_f64(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}


#endif
