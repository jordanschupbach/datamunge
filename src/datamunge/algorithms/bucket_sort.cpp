/// @file bucket_sort.cpp
/// @brief C++ API over the C bucket sort (datamunge/algorithms/bucket_sort.h).
#include <datamunge/algorithms/bucket_sort.h>
#include <datamunge/algorithms/bucket_sort.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_BucketSortTrace t{};
  ~TraceOwner() {datamunge_algorithms_BucketSortTrace_free(&t);}
};
} // namespace

std::size_t bucket_sort_index(int value,int minimum,int maximum,std::size_t bucket_count) {
  std::size_t index=0;
  base::check(datamunge_algorithms_bucket_sort_index(value,minimum,maximum,bucket_count,&index));
  return index;
}

std::vector<int> bucket_sort(std::vector<int> a) {
  base::check(datamunge_algorithms_bucket_sort(a.data(),a.size()));
  return a;
}

BucketSortTrace bucket_sort_trace(std::vector<int> a) {
  TraceOwner owner;
  base::check(datamunge_algorithms_bucket_sort_trace(a.data(),a.size(),&owner.t));
  const auto& t=owner.t;
  BucketSortTrace out;
  out.input=std::move(a);
  out.output.assign(t.output,t.output+t.size);
  out.minimum=t.minimum;out.maximum=t.maximum;out.span=t.span;out.shortcut=t.shortcut;
  out.bucket_count=t.bucket_count;
  out.bucket_of_input.assign(t.bucket_of_input,t.bucket_of_input+(t.shortcut?0:t.size));
  out.buckets.reserve(t.bucket_count);
  for (std::size_t b=0;b<t.bucket_count;++b) {
    const auto& r=t.buckets[b];
    BucketSortBucket bucket;
    bucket.input.assign(t.scattered+r.offset,t.scattered+r.offset+r.size);
    bucket.output.assign(t.output+r.offset,t.output+r.offset+r.size);
    bucket.key_comparisons=r.key_comparisons;bucket.shifts=r.shifts;bucket.placements=r.placements;
    out.buckets.push_back(std::move(bucket));
  }
  out.nonempty_buckets=t.nonempty_buckets;out.max_occupancy=t.max_occupancy;
  out.occupancy_square_sum=t.occupancy_square_sum;
  out.key_comparisons=t.key_comparisons;out.shifts=t.shifts;out.placements=t.placements;
  return out;
}

BucketSortWorkloads bucket_sort_workloads(std::size_t count,std::uint32_t seed) {
  BucketSortWorkloads result;
  result.uniform.resize(count);
  result.clustered.resize(count);
  base::check(datamunge_algorithms_bucket_sort_workloads(count,seed,result.uniform.data(),result.clustered.data()));
  return result;
}

std::vector<int> bucket_sort_collision_input(std::size_t cluster_size,bool descending) {
  int* values=nullptr;std::size_t count=0;
  base::check(datamunge_algorithms_bucket_sort_collision_input(cluster_size,descending,&values,&count));
  base::CBuffer<int> owned(values);
  return std::vector<int>(values,values+count);
}

} // namespace datamunge::algorithms
