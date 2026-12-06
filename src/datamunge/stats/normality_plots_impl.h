/** @file normality_plots_impl.h
 *  @brief In-place coordinate ordering for normal Q-Q plots and residual summaries.
 */
#ifndef DATAMUNGE_STATS_NORMALITY_PLOTS_IMPL_H
#define DATAMUNGE_STATS_NORMALITY_PLOTS_IMPL_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

/** @brief Orders finite and infinite coordinates before NaNs.
 *  @param lhs,rhs Pointers to the compared doubles.
 *  @return Negative, zero or positive according to the ordering. */
static inline int diagnostic_compare_double(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs, b = *(const double*)rhs;
  if (isnan(a) || isnan(b))
    return !!isnan(a) - !!isnan(b);
  return (a > b) - (a < b);
}

/** @brief Sorts non-NaN coordinates in place, recursing only on the smaller side.
 *  @param values Array to sort.
 *  @param size Number of coordinates.
 *  @param budget Partition depth before falling back to the standard library sort. */
static void diagnostic_sort_finite(double* values, size_t size, unsigned budget) {
  while (size > 16 && budget) {
    --budget;
    const double a = values[0], b = values[size / 2], c = values[size - 1];
    const double lo = a < c ? a : c, hi = a < c ? c : a;
    const double pivot = b < lo ? lo : b > hi ? hi : b;
    size_t left = 0, right = size - 1;
    for (;;) {
      while (values[left] < pivot) ++left;
      while (pivot < values[right]) --right;
      if (left >= right) break;
      const double saved = values[left];
      values[left++] = values[right];
      values[right--] = saved;
    }
    const size_t split = right + 1;
    if (split == size)
      break;
    if (split <= size - split) {
      diagnostic_sort_finite(values, split, budget);
      values += split;
      size -= split;
    } else {
      diagnostic_sort_finite(values + split, size - split, budget);
      size = split;
    }
  }
  if (size > 16) {
    qsort(values, size, sizeof *values, diagnostic_compare_double);
    return;
  }
  for (size_t i = 1; i < size; ++i) {
    const double value = values[i];
    size_t j = i;
    while (j && value < values[j - 1]) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = value;
  }
}

/** @brief Sorts coordinates and puts NaNs last.
 *  @param values Array to sort.
 *  @param size Number of coordinates. */
static inline void diagnostic_sort(double* values, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    if (isnan(values[i])) {
      qsort(values, size, sizeof *values, diagnostic_compare_double);
      return;
    }
  }
  diagnostic_sort_finite(values, size, 2 * sizeof(size_t) * CHAR_BIT);
}

#endif /* DATAMUNGE_STATS_NORMALITY_PLOTS_IMPL_H */
