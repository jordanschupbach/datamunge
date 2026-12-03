/// @file binary_search.cpp
/// @brief C++ wrapper over the C binary search (binary_search.h).
#include <datamunge/algorithms/binary_search.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts a C search result.
SearchResult convert(const datamunge_algorithms_SearchResult& r) { return {r.found, r.index, r.probes}; }
} // namespace

SearchResult binary_search(const std::vector<int>& a,int key) {
  return convert(datamunge_algorithms_binary_search(a.data(), a.size(), key));
}

BinarySearchTrace binary_search_trace(const std::vector<int>& a,int key) {
  datamunge_algorithms_BinarySearchTrace t{};
  base::check(datamunge_algorithms_binary_search_trace(a.data(), a.size(), key, &t));
  base::CBuffer<datamunge_algorithms_BinarySearchProbe> hold(t.probes);
  BinarySearchTrace trace;
  trace.result = convert(t.result);
  trace.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i)
    trace.probes.push_back({t.probes[i].lo, t.probes[i].hi, t.probes[i].index, t.probes[i].value});
  return trace;
}
} // namespace datamunge::algorithms
