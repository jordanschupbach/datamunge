/// @file string_metrics.cpp
/// @brief C++ API over the C Hamming distance (datamunge/algorithms/string_metrics.h).
#include <datamunge/algorithms/string_metrics.h>
#include <datamunge/algorithms/string_metrics.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

std::size_t hamming_distance(const std::string& a, const std::string& b) {
  std::size_t d = 0;
  base::check(datamunge_algorithms_hamming_distance(base::text(a), base::text(b), &d));
  return d;
}

} // namespace datamunge::algorithms
