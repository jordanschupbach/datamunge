/// @file radix_sort.cpp
/// @brief C++ API over the C radix sort (datamunge/algorithms/radix_sort.h).
#include <algorithm>
#include <datamunge/algorithms/radix_sort.h>
#include <datamunge/algorithms/radix_sort.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical signed sorting implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Runs the C producer and converts its result.
/// @param data Signed input.
/// @param o Allocation/history policies.
/// @param capture Retain actual passes.
/// @return Owned stable ordering and selected work.
RadixSortResult solve(const std::vector<std::int64_t>& data, const RadixSortOptions& o, bool capture) {
  const datamunge_algorithms_RadixSortOptions c{o.max_keys, o.max_trace_entries};
  datamunge_algorithms_RadixSortResult        r{};
  base::check(datamunge_algorithms_radix_sort_run(data.data(), data.size(), &c, capture, &r));
  struct Owner {
    datamunge_algorithms_RadixSortResult* p;
    ~Owner() { datamunge_algorithms_RadixSortResult_free(p); }
  } owner{&r};
  const std::size_t n = r.size;
  RadixSortResult   out;
  out.values.assign(r.values, r.values + n);
  out.origins.assign(r.origins, r.origins + n);
  out.passes.reserve(r.pass_count);
  for (std::size_t k = 0; k < r.pass_count; ++k) {
    const auto&   p = r.passes[k];
    RadixSortPass pass;
    pass.shift = p.shift;
    std::copy(p.counts, p.counts + 256, pass.counts.begin());
    std::copy(p.offsets, p.offsets + 257, pass.offsets.begin());
    pass.values.assign(r.pass_values + k * n, r.pass_values + (k + 1) * n);
    pass.origins.assign(r.pass_origins + k * n, r.pass_origins + (k + 1) * n);
    out.passes.push_back(std::move(pass));
  }
  out.digit_reads  = r.digit_reads;
  out.scatters     = r.scatters;
  out.prefix_steps = r.prefix_steps;
  return out;
}
} // namespace
RadixSortResult radix_sort_run(std::vector<std::int64_t> a, const RadixSortOptions& o) {
  return solve(a, o, false);
}
RadixSortResult radix_sort_trace(std::vector<std::int64_t> a, const RadixSortOptions& o) {
  return solve(a, o, true);
}
void radix_sort(std::vector<std::int64_t>& a) {
  base::check(datamunge_algorithms_radix_sort(a.data(), a.size()));
}
} // namespace datamunge::algorithms
