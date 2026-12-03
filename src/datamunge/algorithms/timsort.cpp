/// @file timsort.cpp
/// @brief C++ wrapper over the C prefix-shuffle fixture (timsort.h); sorting dispatches in the public header.
#include <datamunge/algorithms/timsort.h>
#include <datamunge/algorithms/timsort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
std::vector<std::vector<int>> timsort_example_arrays() {
  int*        data   = nullptr;
  std::size_t arrays = 0, size = 0;
  base::check(datamunge_algorithms_timsort_example_arrays(&data, &arrays, &size));
  base::CBuffer<int>            owned(data);
  std::vector<std::vector<int>> out;
  out.reserve(arrays);
  for (std::size_t a = 0; a < arrays; ++a) out.emplace_back(data + a * size, data + (a + 1) * size);
  return out;
}
} // namespace datamunge::algorithms
