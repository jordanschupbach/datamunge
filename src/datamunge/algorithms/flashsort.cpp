/// @file
/// @brief C++ API over the C implementation (datamunge/algorithms/flashsort.h).
#include <datamunge/algorithms/flashsort.hpp>

/// @brief Canonical numerical and combinatorial algorithms.
namespace datamunge::algorithms {
std::size_t flashsort_class_count(std::size_t n) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_flashsort_class_count(n, &out));
  return out;
}

std::vector<FlashsortClassGroup> flashsort_class_groups(
    const std::vector<std::size_t>& counts,
    std::size_t                     groups,
    std::size_t                     max_groups) {
  datamunge_algorithms_FlashsortClassGroup* out = nullptr;
  base::check(datamunge_algorithms_flashsort_class_groups(counts.data(), counts.size(), groups, max_groups, &out));
  base::CBuffer<datamunge_algorithms_FlashsortClassGroup> owned(out);
  std::vector<FlashsortClassGroup> result;
  result.reserve(groups);
  for (std::size_t g = 0; g < groups; ++g) result.push_back({out[g].begin, out[g].end, out[g].count});
  return result;
}

std::vector<int> flashsort_uniform_sample(std::size_t count, std::uint64_t seed, int lower, int upper) {
  int* out = nullptr;
  base::check(datamunge_algorithms_flashsort_uniform_sample(count, seed, lower, upper, &out));
  base::CBuffer<int> owned(out);
  return std::vector<int>(out, out + count);
}
} // namespace datamunge::algorithms
