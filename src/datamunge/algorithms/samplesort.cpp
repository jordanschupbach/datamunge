/// @file samplesort.cpp
/// @brief C++ wrapper over the C reproducible distribution-sort workload (samplesort.h).
#include <datamunge/algorithms/samplesort.hpp>
/// @brief Canonical checked native algorithm producers and owned outputs.
namespace datamunge::algorithms {
std::vector<int> samplesort_example_values(std::size_t n, std::uint64_t seed, std::size_t cap) {
  if ((cap && n > cap) || n > std::vector<int>().max_size())
    base::check(datamunge_algorithms_samplesort_example_values(n, seed, cap, nullptr));
  std::vector<int> a(n);
  base::check(datamunge_algorithms_samplesort_example_values(n, seed, cap, a.data()));
  return a;
}
} // namespace datamunge::algorithms
