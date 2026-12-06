/** @file forest_sampling.h
 *  @brief Shared deterministic sampling for bagged tree ensembles.
 */
#ifndef DATAMUNGE_STATS_DETAIL_FOREST_SAMPLING_H
#define DATAMUNGE_STATS_DETAIL_FOREST_SAMPLING_H

#include <datamunge/random/random.h>

/** @brief Draws a bag in sampling order with replacement or using a partial Fisher–Yates shuffle.
 *  @param indices Writable sample indices.
 *  @param pool Scratch with n elements for sampling without replacement, or NULL for replacement.
 *  @param n Complete training rows, at least one.
 *  @param size Sample size, at most n when pool is supplied.
 *  @param rng Mutable sampling stream.
 */
static inline void datamunge_stats_detail_draw_bag(size_t* indices, size_t* pool, size_t n, size_t size,
    datamunge_random_SplitMix64* rng) {
  if (pool) {
    for (size_t i = 0; i < n; ++i) pool[i] = i;
    for (size_t i = 0; i < size; ++i) {
      const size_t j = i + (size_t)(datamunge_random_SplitMix64_next(rng) % (n - i));
      const size_t value = pool[j];
      pool[j] = pool[i];
      pool[i] = value;
      indices[i] = value;
    }
  } else {
    for (size_t i = 0; i < size; ++i) indices[i] = (size_t)(datamunge_random_SplitMix64_next(rng) % n);
  }
}

#endif /* DATAMUNGE_STATS_DETAIL_FOREST_SAMPLING_H */
