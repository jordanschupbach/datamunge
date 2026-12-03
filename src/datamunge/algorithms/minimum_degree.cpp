/// @file minimum_degree.cpp
/// @brief C++ wrapper over the C elimination producer (datamunge/algorithms/minimum_degree.h).
#include <datamunge/algorithms/minimum_degree.h>
#include <datamunge/algorithms/minimum_degree.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Compressed copy of nested adjacency lists.
struct Csr {
  std::vector<std::size_t> offsets{0};
  std::vector<int>         entries;
  explicit Csr(const std::vector<std::vector<int>>& a) {
    offsets.reserve(a.size() + 1);
    for (auto& row : a) {
      entries.insert(entries.end(), row.begin(), row.end());
      offsets.push_back(entries.size());
    }
  }
};
/// @brief Converts and releases a C trace.
MinimumDegreeTrace convert(datamunge_algorithms_MinimumDegreeTrace& c, const std::vector<std::vector<int>>& input) {
  struct Owner {
    datamunge_algorithms_MinimumDegreeTrace* p;
    ~Owner() { datamunge_algorithms_MinimumDegreeTrace_free(p); }
  } owner{&c};
  MinimumDegreeTrace t;
  t.input = input;
  t.order.assign(c.order, c.order + c.vertex_count);
  t.steps.reserve(c.vertex_count);
  for (std::size_t i = 0; i < c.vertex_count; ++i) {
    const auto&       s = c.steps[i];
    MinimumDegreeStep r;
    r.vertex = s.vertex;
    r.neighbors.assign(c.neighbors + s.neighbor_first, c.neighbors + s.neighbor_first + s.neighbor_count);
    r.fill.reserve(s.fill_count);
    for (std::size_t k = 0; k < s.fill_count; ++k)
      r.fill.emplace_back(c.fill[2 * (s.fill_first + k)], c.fill[2 * (s.fill_first + k) + 1]);
    t.steps.push_back(std::move(r));
  }
  t.fill_edges       = c.fill_edges;
  t.pair_trials      = c.pair_trials;
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace
std::vector<int> minimum_degree_ordering(const std::vector<std::vector<int>>& a) {
  Csr              g(a);
  std::vector<int> order(a.size());
  base::check(datamunge_algorithms_minimum_degree_ordering(g.entries.data(), g.offsets.data(), a.size(), order.data()));
  return order;
}
MinimumDegreeTrace minimum_degree_trace(const std::vector<std::vector<int>>& a, std::size_t cap) {
  Csr                                     g(a);
  datamunge_algorithms_MinimumDegreeTrace c{};
  base::check(datamunge_algorithms_minimum_degree_trace(g.entries.data(), g.offsets.data(), a.size(), cap, &c));
  return convert(c, a);
}
MinimumDegreeTrace elimination_trace(
    const std::vector<std::vector<int>>& a,
    const std::vector<int>&              o,
    std::size_t                          cap) {
  Csr                                     g(a);
  datamunge_algorithms_MinimumDegreeTrace c{};
  base::check(datamunge_algorithms_elimination_trace(g.entries.data(), g.offsets.data(), a.size(), o.data(), o.size(),
                                                     cap, &c));
  return convert(c, a);
}
std::vector<int> elimination_natural_order(int n) {
  base::check(datamunge_algorithms_elimination_natural_order(n < 0 ? n : 0, nullptr));
  std::vector<int> o(n);
  base::check(datamunge_algorithms_elimination_natural_order(n, o.data()));
  return o;
}
std::vector<std::vector<int>> minimum_degree_arrow(int n) {
  base::check(datamunge_algorithms_minimum_degree_arrow_check(n));
  std::vector<std::size_t> offsets(static_cast<std::size_t>(n) + 1);
  std::vector<int>         entries(n > 1 ? 2 * static_cast<std::size_t>(n - 1) : 0);
  base::check(datamunge_algorithms_minimum_degree_arrow(n, offsets.data(), entries.data()));
  std::vector<std::vector<int>> a(n);
  for (int i = 0; i < n; ++i)
    a[i].assign(entries.begin() + offsets[i], entries.begin() + offsets[i + 1]);
  return a;
}
} // namespace datamunge::algorithms
