/// @file cycle_sort.cpp
/// @brief C++ API over the C cycle sort (datamunge/algorithms/cycle_sort.h).
#include <datamunge/algorithms/cycle_sort.h>
#include <datamunge/algorithms/cycle_sort.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>

namespace datamunge::algorithms {
namespace {
/// @brief Copies C counts into a C++ work record.
/// @param w The C counts.
/// @param out The C++ record (output untouched).
void counts(const datamunge_algorithms_CycleSortWork& w,CycleSortWork& out) {
  out.array_writes=w.array_writes;out.rank_comparisons=w.rank_comparisons;out.equality_comparisons=w.equality_comparisons;
  out.duplicate_skips=w.duplicate_skips;out.rank_scans=w.rank_scans;out.outer_starts=w.outer_starts;out.cycle_count=w.cycle_count;
}
} // namespace

std::vector<int> cycle_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_cycle_sort(a.data(),a.size(),nullptr));
  return a;
}
CycleSortWork cycle_sort_work(std::vector<int> a) {
  datamunge_algorithms_CycleSortWork w{};
  base::check(datamunge_algorithms_cycle_sort(a.data(),a.size(),&w));
  CycleSortWork r;counts(w,r);r.output=std::move(a);
  return r;
}
CycleSortTrace cycle_sort_trace(const std::vector<int>& values,std::size_t max_elements) {
  datamunge_algorithms_CycleSortTrace t{};
  base::check(datamunge_algorithms_cycle_sort_trace(values.data(),values.size(),max_elements,&t));
  struct Owner {datamunge_algorithms_CycleSortTrace* p;~Owner(){datamunge_algorithms_CycleSortTrace_free(p);}} owner{&t};
  CycleSortTrace r;
  r.input=values;r.work.output.assign(t.output,t.output+t.size);counts(t.work,r.work);
  r.original_indices.assign(t.original_indices,t.original_indices+t.size);
  r.placements.reserve(t.placement_count);
  for(std::size_t i=0;i<t.placement_count;++i) {
    const auto& p=t.placements[i];
    r.placements.push_back({p.cycle_start,p.rank_begin,p.target,p.value,p.displaced_value,p.original_index,
                            p.displaced_original_index,p.duplicate_skips,p.rank_comparisons,p.closes_cycle});
  }
  return r;
}
std::size_t cycle_sort_write_lower_bound(const std::vector<int>& values) {
  std::size_t out=0;
  base::check(datamunge_algorithms_cycle_sort_write_lower_bound(values.data(),values.size(),&out));
  return out;
}
} // namespace datamunge::algorithms
