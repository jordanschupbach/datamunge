/// @file kosaraju.cpp
/// @brief C++ API over the C Kosaraju kernel (datamunge/algorithms/kosaraju.h).
#include <datamunge/algorithms/kosaraju.h>
#include <datamunge/algorithms/kosaraju.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Compressed-row copy of an adjacency list.
struct Csr {
  std::vector<std::size_t> offsets{0}; ///< Row offsets (rows + 1).
  std::vector<int>         targets;    ///< Entries in row order.
  /// @brief Flattens @p adj.
  /// @param adj The rows.
  explicit Csr(const std::vector<std::vector<int>>& adj) {
    offsets.reserve(adj.size() + 1);
    for (const auto& row : adj) {
      targets.insert(targets.end(), row.begin(), row.end());
      offsets.push_back(targets.size());
    }
  }
  /// @brief Number of rows.
  /// @return Rows.
  std::size_t rows() const { return offsets.size() - 1; }
};
/// @brief Converts C work counters.
/// @param w The C counters.
/// @return The C++ counters.
KosarajuWork convert(const datamunge_algorithms_KosarajuWork& w) {
  return {w.first_roots, w.first_edge_tests, w.finishes, w.second_roots, w.second_edge_tests, w.assignments};
}
} // namespace
std::vector<int> kosaraju_scc(int n, const std::vector<std::vector<int>>& adjacency) {
  return kosaraju_analyze(n, adjacency).component;
}
KosarajuAnalysis kosaraju_analyze(int n, const std::vector<std::vector<int>>& adjacency) {
  const Csr                         g(adjacency);
  std::vector<int>                  comp(n > 0 && adjacency.size() == static_cast<std::size_t>(n) ? n : 0);
  datamunge_algorithms_KosarajuWork w{};
  base::check(datamunge_algorithms_kosaraju_scc(n, g.offsets.data(), g.rows(), g.targets.data(), comp.data(), &w));
  KosarajuAnalysis out;
  out.component = std::move(comp);
  out.work      = convert(w);
  return out;
}
KosarajuTrace
kosaraju_trace(int n, const std::vector<std::vector<int>>& adjacency, std::size_t max_entries) {
  const Csr                          g(adjacency);
  datamunge_algorithms_KosarajuTrace t{};
  base::check(
      datamunge_algorithms_kosaraju_trace(n, g.offsets.data(), g.rows(), g.targets.data(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_KosarajuTrace* p;
    ~Owner() { datamunge_algorithms_KosarajuTrace_free(p); }
  } owner{&t};
  KosarajuTrace out;
  const std::size_t nv = t.vertex_count;
  out.adjacency        = adjacency;
  out.transpose.resize(nv);
  for (std::size_t v = 0; v < nv; ++v)
    out.transpose[v].assign(t.transpose_targets + t.transpose_offsets[v], t.transpose_targets + t.transpose_offsets[v + 1]);
  out.finish_order.assign(t.finish_order, t.finish_order + nv);
  out.component.assign(t.component, t.component + nv);
  out.work = convert(t.work);
  out.events.reserve(t.event_count);
  for (std::size_t i = 0; i < t.event_count; ++i) {
    const auto& e = t.events[i];
    out.events.push_back({static_cast<SCCEventKind>(e.kind), e.u, e.v, e.component});
  }
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
