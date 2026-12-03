/// @file counting_sort.cpp
/// @brief C++ API over the C counting sort (datamunge/algorithms/counting_sort.h).
#include <datamunge/algorithms/counting_sort.h>
#include <datamunge/algorithms/counting_sort.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_CountingSortTrace t{};
  ~TraceOwner() {datamunge_algorithms_CountingSortTrace_free(&t);}
};

/// @brief Copies a C analysis into the owned C++ form.
/// @param a The C analysis.
/// @return The C++ analysis.
CountingSortAnalysis convert(const datamunge_algorithms_CountingSortAnalysis& a) {
  CountingSortAnalysis out;
  out.min_value=a.min_value;out.max_value=a.max_value;
  out.output.assign(a.output,a.output+a.size);
  out.original_indices.assign(a.original_indices,a.original_indices+a.size);
  out.counts.assign(a.counts,a.counts+a.buckets);
  out.starts.assign(a.starts,a.starts+a.buckets);
  out.ends.assign(a.ends,a.ends+a.buckets);
  out.work={a.work.range_items,a.work.count_increments,a.work.prefix_steps,a.work.placements};
  return out;
}
} // namespace

void counting_sort(std::vector<std::int64_t>& data) {
  base::check(datamunge_algorithms_counting_sort(data.data(),data.size()));
}
void counting_sort(std::vector<std::int64_t>& data,std::int64_t min_value,std::int64_t max_value) {
  base::check(datamunge_algorithms_counting_sort_range(data.data(),data.size(),min_value,max_value));
}
CountingSortAnalysis counting_sort_analyze(const std::vector<std::int64_t>& data,std::size_t max_buckets) {
  TraceOwner owner;
  base::check(datamunge_algorithms_counting_sort_analyze(data.data(),data.size(),max_buckets,&owner.t.analysis));
  return convert(owner.t.analysis);
}
CountingSortAnalysis counting_sort_analyze(const std::vector<std::int64_t>& data,
    std::int64_t min_value,std::int64_t max_value,std::size_t max_buckets) {
  TraceOwner owner;
  base::check(datamunge_algorithms_counting_sort_analyze_range(data.data(),data.size(),min_value,max_value,
      max_buckets,&owner.t.analysis));
  return convert(owner.t.analysis);
}
CountingSortTrace counting_sort_trace(const std::vector<std::int64_t>& data,
    std::int64_t min_value,std::int64_t max_value,std::size_t max_buckets,std::size_t max_placements) {
  TraceOwner owner;
  base::check(datamunge_algorithms_counting_sort_trace(data.data(),data.size(),min_value,max_value,max_buckets,
      max_placements,&owner.t));
  CountingSortTrace result;
  result.analysis=convert(owner.t.analysis);
  result.placements.reserve(owner.t.analysis.size);
  for(std::size_t i=0;i<owner.t.analysis.size;++i) {
    const auto& p=owner.t.placements[i];
    result.placements.push_back({p.input_index,p.key,p.bucket,p.cursor_before,p.output_index});
  }
  return result;
}
} // namespace datamunge::algorithms
