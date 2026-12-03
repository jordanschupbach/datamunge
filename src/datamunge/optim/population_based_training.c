/** @file population_based_training.c
 *  @brief Donor/recipient pairing for population-based training. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/population_based_training.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Stable merge sort of indices by ascending loss. */
static void merge_sort(size_t* a, size_t* tmp, size_t n, const double* losses) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = losses[a[j]] < losses[a[i]] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
    if (width > SIZE_MAX / 2) break;
  }
}

datamunge_status datamunge_optim_population_sources(const double* losses, size_t size, size_t replacements,
                                                    size_t* sources) {
  int finite = 1;
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(losses[i])) {
      finite = 0;
      break;
    }
  if (size == 0 || replacements > size / 2 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid population losses or replacement count");
  if (size > SIZE_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "population_sources: out of memory");
  size_t* order = (size_t*)datamunge_alloc(2 * size * sizeof(size_t));
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "population_sources: out of memory");
  for (size_t i = 0; i < size; ++i) order[i] = sources[i] = i;
  merge_sort(order, order + size, size, losses);
  for (size_t i = 0; i < replacements; ++i) sources[order[size - replacements + i]] = order[i];
  datamunge_free(order);
  return DATAMUNGE_OK;
}
