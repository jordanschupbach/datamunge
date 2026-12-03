/// @file lex_bfs.cpp
/// @brief C++ API over the C Lex-BFS kernels (datamunge/algorithms/lex_bfs.h).
#include <datamunge/algorithms/lex_bfs.h>
#include <datamunge/algorithms/lex_bfs.hpp>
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
LexBFSWork convert(const datamunge_algorithms_LexBFSWork& w) {
  return {w.matrix_cells, w.adjacency_entries, w.emitted, w.blocks_scanned, w.neighbor_tests};
}
} // namespace
std::vector<int> lex_bfs(int n, const std::vector<std::vector<int>>& adj) {
  return lex_bfs_analyze(n, adj).order;
}
LexBFSAnalysis lex_bfs_analyze(int n, const std::vector<std::vector<int>>& adj) {
  const Csr                       g(adj);
  std::vector<int>                order(g.rows());
  datamunge_algorithms_LexBFSWork w{};
  base::check(datamunge_algorithms_lex_bfs_analyze(
      n, g.offsets.data(), g.rows(), g.targets.data(), order.data(), &w));
  return {std::move(order), convert(w)};
}
LexBFSTrace
lex_bfs_trace(int n, const std::vector<std::vector<int>>& adj, std::size_t max_entries) {
  const Csr                        g(adj);
  datamunge_algorithms_LexBFSTrace t{};
  base::check(datamunge_algorithms_lex_bfs_trace(
      n, g.offsets.data(), g.rows(), g.targets.data(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LexBFSTrace* p;
    ~Owner() { datamunge_algorithms_LexBFSTrace_free(p); }
  } owner{&t};
  LexBFSTrace out;
  out.captured_entries = t.captured_entries;
  out.input_adjacency  = adj;
  out.matrix.reserve(t.n);
  for (std::size_t i = 0; i < t.n; ++i)
    out.matrix.emplace_back(t.matrix + i * t.n, t.matrix + (i + 1) * t.n);
  out.stages.reserve(t.stage_count);
  for (std::size_t s = 0; s < t.stage_count; ++s) {
    LexBFSStage stage;
    stage.selected = t.stages[s].selected;
    for (std::size_t b = 0; b < t.stages[s].block_count; ++b) {
      const auto& blk = t.blocks[t.stages[s].block_offset + b];
      stage.blocks.emplace_back(t.members + blk.member_offset, t.members + blk.member_offset + blk.member_count);
    }
    out.stages.push_back(std::move(stage));
  }
  out.classifications.reserve(t.classification_count);
  for (std::size_t i = 0; i < t.classification_count; ++i) {
    const auto& c = t.classifications[i];
    out.classifications.push_back({c.step, c.block, c.selected, c.vertex, c.neighbor});
  }
  out.analysis.order.assign(t.order, t.order + t.n);
  out.analysis.work = convert(t.work);
  return out;
}
PerfectEliminationCheck check_perfect_elimination_order(
    int                                  n,
    const std::vector<std::vector<int>>& adj,
    const std::vector<int>&              order) {
  const Csr                                    g(adj);
  datamunge_algorithms_PerfectEliminationCheck r{};
  base::check(datamunge_algorithms_check_perfect_elimination_order(
      n, g.offsets.data(), g.rows(), g.targets.data(), order.data(), order.size(), &r));
  return {r.valid, r.vertex, r.left, r.right, r.neighbor_pairs};
}
} // namespace datamunge::algorithms
