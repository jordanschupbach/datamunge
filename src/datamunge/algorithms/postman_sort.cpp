/// @file postman_sort.cpp
/// @brief C++ API over the C postman's sort (datamunge/algorithms/postman_sort.h).
#include <algorithm>
#include <datamunge/algorithms/postman_sort.h>
#include <datamunge/algorithms/postman_sort.hpp>
#include <datamunge/base/bridge.hpp>
#include <utility>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C options.
/// @param o The C++ options.
/// @return The C options.
datamunge_algorithms_PostmanOptions copts(const PostmanOptions& o) {
  return {o.max_operations, o.max_trace_entries, o.insertion_cutoff};
}
/// @brief Builds a C++ run from C counts and the sorted keys.
/// @param c The counts.
/// @param sorted The sorted keys (moved).
/// @return The run.
PostmanRun to_run(const datamunge_algorithms_PostmanRun& c, std::vector<std::uint32_t>&& sorted) {
  PostmanRun r;
  r.sorted        = std::move(sorted);
  r.nodes         = c.nodes;
  r.radix_nodes   = c.radix_nodes;
  r.key_scans     = c.key_scans;
  r.distributions = c.distributions;
  r.copybacks     = c.copybacks;
  r.comparisons   = c.comparisons;
  r.moves         = c.moves;
  r.prefix_steps  = c.prefix_steps;
  r.operations    = c.operations;
  return r;
}
} // namespace
PostmanRun postman_sort_run(std::vector<std::uint32_t> a, PostmanOptions o) {
  datamunge_algorithms_PostmanRun c{};
  base::check(datamunge_algorithms_postman_sort(a.data(), a.size(), copts(o), &c));
  return to_run(c, std::move(a));
}
PostmanTrace postman_sort_trace(std::vector<std::uint32_t> a, PostmanOptions o) {
  datamunge_algorithms_PostmanTrace c{};
  base::check(datamunge_algorithms_postman_sort_trace(a.data(), a.size(), copts(o), &c));
  struct Owner {
    datamunge_algorithms_PostmanTrace* p;
    ~Owner() { datamunge_algorithms_PostmanTrace_free(p); }
  } owner{&c};
  PostmanTrace t;
  t.run = to_run(c.run, std::move(a));
  t.nodes.reserve(c.node_count);
  for (std::size_t i = 0; i < c.node_count; ++i) {
    const auto& n = c.nodes[i];
    PostmanNode node{n.lo, n.hi, n.shift, n.insertion};
    std::copy(n.counts, n.counts + 256, node.counts.begin());
    std::copy(n.offsets, n.offsets + 257, node.offsets.begin());
    t.nodes.push_back(node);
  }
  return t;
}
void postman_sort(std::vector<std::uint32_t>& a) {
  a = postman_sort_run(a).sorted;
}
std::vector<std::uint32_t>
postman_uniform_keys(std::size_t count, std::uint64_t seed, std::size_t max_keys) {
  std::uint32_t* keys = nullptr;
  base::check(datamunge_algorithms_postman_uniform_keys(count, seed, max_keys, &keys));
  base::CBuffer<std::uint32_t> owned(keys);
  return std::vector<std::uint32_t>(keys, keys + count);
}
} // namespace datamunge::algorithms
