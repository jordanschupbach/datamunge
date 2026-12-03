/// @file strand_sort.cpp
/// @brief C++ wrapper over the C prefix-shuffle workload; sort kernels dispatch in the header.
#include <datamunge/algorithms/strand_sort.h>
#include <datamunge/algorithms/strand_sort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
std::vector<std::vector<int>> strand_sort_example_arrays() {
  int*        data   = nullptr;
  std::size_t arrays = 0, size = 0;
  base::check(datamunge_algorithms_strand_sort_example_arrays(&data, &arrays, &size));
  base::CBuffer<int>            owned(data);
  std::vector<std::vector<int>> out;
  out.reserve(arrays);
  for (std::size_t a = 0; a < arrays; ++a) out.emplace_back(data + a * size, data + (a + 1) * size);
  return out;
}
} // namespace datamunge::algorithms
