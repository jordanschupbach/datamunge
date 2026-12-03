/// @file symbolic_cholesky.cpp
/// @brief C++ wrapper over the C structural elimination (symbolic_cholesky.h).
#include <datamunge/algorithms/symbolic_cholesky.h>
#include <datamunge/algorithms/symbolic_cholesky.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C kernel on row views and convert its owned result.
SymbolicCholeskyRun execute(
    const std::vector<std::vector<int>>& input,
    const SymbolicCholeskyOptions&       o,
    bool                                 capture) {
  std::vector<const int*>  rows(input.size());
  std::vector<std::size_t> sizes(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    rows[i]  = input[i].data();
    sizes[i] = input[i].size();
  }
  const datamunge_algorithms_SymbolicCholeskyAdjacency adj{rows.data(), sizes.data(), input.size()};
  const datamunge_algorithms_SymbolicCholeskyOptions   co{o.max_vertices, o.max_edges, o.max_pair_tests,
                                                          o.max_history_values};
  datamunge_algorithms_SymbolicCholeskyRun             c{};
  base::check(capture ? datamunge_algorithms_symbolic_cholesky_trace(adj, &co, &c)
                      : datamunge_algorithms_symbolic_cholesky_run(adj, &co, &c));
  struct Guard {
    datamunge_algorithms_SymbolicCholeskyRun* p;
    ~Guard() { datamunge_algorithms_SymbolicCholeskyRun_free(p); }
  } guard{&c};
  SymbolicCholeskyRun r;
  r.lower.resize(c.vertex_count);
  for (std::size_t i = 0; i < c.vertex_count; ++i)
    r.lower[i].assign(c.lower_values + c.lower_offsets[i], c.lower_values + c.lower_offsets[i + 1]);
  r.fill.reserve(c.fill_count);
  for (std::size_t k = 0; k < c.fill_count; ++k) r.fill.emplace_back(c.fill[k].u, c.fill[k].v);
  r.input_edges    = c.input_edges;
  r.pair_tests     = c.pair_tests;
  r.factor_entries = c.factor_entries;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto&          s = c.steps[k];
    SymbolicCholeskyStep step;
    step.column = s.column;
    step.higher.assign(c.step_higher + s.higher_begin, c.step_higher + s.higher_begin + s.higher_count);
    step.fill.assign(r.fill.begin() + static_cast<std::ptrdiff_t>(s.fill_begin),
                     r.fill.begin() + static_cast<std::ptrdiff_t>(s.fill_begin + s.fill_count));
    step.cumulative_pairs = s.cumulative_pairs;
    r.steps.push_back(std::move(step));
  }
  return r;
}
} // namespace
SymbolicCholeskyRun symbolic_cholesky_run(
    const std::vector<std::vector<int>>& adjacency,
    const SymbolicCholeskyOptions&       options) {
  return execute(adjacency, options, false);
}
SymbolicCholeskyRun symbolic_cholesky_trace(
    const std::vector<std::vector<int>>& adjacency,
    const SymbolicCholeskyOptions&       options) {
  return execute(adjacency, options, true);
}
std::vector<std::vector<int>> symbolic_cholesky(const std::vector<std::vector<int>>& adjacency) {
  return symbolic_cholesky_run(adjacency).lower;
}
std::vector<std::vector<int>> symbolic_cholesky_grid(std::size_t side) {
  std::size_t* offsets = nullptr;
  int*         values  = nullptr;
  base::check(datamunge_algorithms_symbolic_cholesky_grid(side, &offsets, &values));
  base::CBuffer<std::size_t>    owned_offsets(offsets);
  base::CBuffer<int>            owned_values(values);
  std::vector<std::vector<int>> r(side * side);
  for (std::size_t i = 0; i < r.size(); ++i) r[i].assign(values + offsets[i], values + offsets[i + 1]);
  return r;
}
} // namespace datamunge::algorithms
