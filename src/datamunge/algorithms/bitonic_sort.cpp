/// @file bitonic_sort.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/bitonic_sort.h).
#include <datamunge/algorithms/bitonic_sort.h>
#include <datamunge/algorithms/bitonic_sort.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
/// @brief Private conversion helpers.
namespace {
/// @brief C++ copy of a C comparator.
BitonicComparator from_c(const datamunge_algorithms_BitonicComparator& c) {
  return {c.first,c.second,c.ascending,c.stage};
}
} // namespace

BitonicNetwork bitonic_network(std::size_t wires) {
  datamunge_algorithms_BitonicComparator* comparators=nullptr;
  std::size_t count=0,stages=0;
  base::check(datamunge_algorithms_bitonic_network(wires,&comparators,&count,&stages));
  base::CBuffer<datamunge_algorithms_BitonicComparator> owned(comparators);
  BitonicNetwork result;
  result.wires=wires;
  result.stages=stages;
  result.comparators.reserve(count);
  for (std::size_t k=0;k<count;++k) result.comparators.push_back(from_c(comparators[k]));
  return result;
}

BitonicTrace bitonic_sort_trace(std::vector<int> values) {
  struct Owner {
    datamunge_algorithms_BitonicTrace c{};
    ~Owner() { datamunge_algorithms_BitonicTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_bitonic_sort_trace(values.data(),values.size(),&owner.c));
  const auto& c=owner.c;
  BitonicTrace result;
  result.output.assign(c.output,c.output+c.size);
  result.input=std::move(values);
  result.stages=c.stages;
  result.steps.reserve(c.step_count);
  for (std::size_t k=0;k<c.step_count;++k) {
    const auto& s=c.steps[k];
    result.steps.push_back({from_c(s.comparator),s.first_before,s.second_before,s.first_after,s.second_after,s.swapped});
  }
  return result;
}
} // namespace datamunge::algorithms
