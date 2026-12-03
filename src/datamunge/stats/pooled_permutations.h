/** @file pooled_permutations.h
 *  @brief Private fixed-group-size assignment enumeration and sampling for the pooled
 *         permutation tests: exact subset counts with a cap, lexicographic subset successor,
 *         and a uniform subset as the prefix of a partial Fisher-Yates pass.
 *  Library-internal (not installed). C++: pooled_permutations.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_POOLED_PERMUTATIONS_H
#define DATAMUNGE_STATS_POOLED_PERMUTATIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Greatest common divisor (gcd(0, b) = b). */
static inline size_t datamunge_stats_pooled_gcd(size_t a, size_t b) {
  while (b) {
    const size_t r = a % b;
    a = b;
    b = r;
  }
  return a;
}

/** @brief C(total, selected) by integer cancellation, refusing results above @p limit.
 *  @param total Number of pooled rows (at least @p selected).
 *  @param selected Size of the smaller group.
 *  @param limit Largest allowed count.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("pooled permutation: exact assignment cap
 *          exceeded"). */
static inline datamunge_status datamunge_stats_fixed_assignment_count(size_t total, size_t selected, size_t limit,
                                                                      size_t* out) {
  size_t count = 1;
  for (size_t i = 1; i <= selected; ++i) {
    const size_t factor = total - selected + i;
    const size_t divisor = datamunge_stats_pooled_gcd(factor, i);
    const size_t numerator = factor / divisor;
    count /= i / divisor;
    if (count > limit / numerator)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pooled permutation: exact assignment cap exceeded");
    count *= numerator;
  }
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief Advances a sorted subset of {0, ..., total - 1} to its lexicographic successor.
 *  @param group Sorted subset of @p size indices (overwritten when a successor exists).
 *  @param size Subset size.
 *  @param total Pool size.
 *  @return Whether a successor exists. */
static inline bool datamunge_stats_next_fixed_assignment(size_t* group, size_t size, size_t total) {
  for (size_t i = size; i > 0; --i) {
    if (group[i - 1] == total - size + i - 1) continue;
    ++group[i - 1];
    for (size_t j = i; j < size; ++j) group[j] = group[j - 1] + 1;
    return true;
  }
  return false;
}

/** @brief Partial Fisher-Yates pass: the first @p selected entries become a uniform subset.
 *  @param order Permutation of @p n entries (overwritten).
 *  @param n Length.
 *  @param selected Prefix size (at most @p n).
 *  @param rng Caller's source (one uniform_u64(i, n - 1) per position).
 *  @return DATAMUNGE_OK or the source's failure status. */
static inline datamunge_status datamunge_stats_shuffle_assignment(size_t* order, size_t n, size_t selected,
                                                                  datamunge_random_Source* rng) {
  for (size_t i = 0; i < selected; ++i) {
    uint64_t j = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, i, n - 1, &j));
    const size_t t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POOLED_PERMUTATIONS_H */
