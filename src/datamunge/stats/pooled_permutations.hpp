#pragma once
/// @file pooled_permutations.hpp
/// @brief Internal fixed-group-size assignment enumeration and sampling.
/// @details Inline C++ wrappers over the C helpers in pooled_permutations.h.

#include "pooled_permutations.h"

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/random.hpp>
#include <cstddef>
#include <vector>

namespace datamunge::stats::detail {

/// @brief Counts distinct fixed-size subsets using integer cancellation and a caller-supplied limit.
/// @param total Number of distinct pooled rows.
/// @param selected Size of the smaller group.
/// @param limit Largest allowed number of assignments.
/// @return Binomial coefficient C(total, selected).
/// @throws std::length_error The exact reference exceeds the allowed size.
inline std::size_t fixed_assignment_count(std::size_t total, std::size_t selected, std::size_t limit) {
  std::size_t count = 0;
  base::check(datamunge_stats_fixed_assignment_count(total, selected, limit, &count));
  return count;
}

/// @brief Advances a sorted subset to its lexicographic successor.
/// @param group Current sorted subset, overwritten when a successor exists.
/// @param total Size of the pooled set.
/// @return True if a successor exists.
inline bool next_fixed_assignment(std::vector<std::size_t>& group, std::size_t total) {
  return datamunge_stats_next_fixed_assignment(group.data(), group.size(), total);
}

/// @brief Selects a uniform subset as the prefix of an existing permutation.
/// @param order Current permutation, overwritten by a partial Fisher–Yates pass.
/// @param selected Desired prefix size, no larger than order.size().
/// @param rng Source of unbiased bounded integer draws.
inline void shuffle_assignment(std::vector<std::size_t>& order, std::size_t selected,
                               random::RandomGenerator& rng) {
  datamunge_status status = DATAMUNGE_OK;
  {
    random::RandomSource source(rng);
    status = datamunge_stats_shuffle_assignment(order.data(), order.size(), selected, source.get());
  }
  base::check(status);
}

} // namespace datamunge::stats::detail
