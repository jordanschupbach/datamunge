/// @file smith_waterman.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/smith_waterman.h).
#include <datamunge/algorithms/smith_waterman.h>
#include <datamunge/algorithms/smith_waterman.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for smith_waterman.cpp.
namespace {
/// @brief Runs a C producer and converts (and releases) its run.
/// @param fn Producer taking the output run.
/// @return Owned C++ run.
template <class Fn>
SmithWatermanRun convert(Fn&& fn) {
  struct Owner {
    datamunge_algorithms_SmithWatermanRun c{};
    ~Owner() { datamunge_algorithms_SmithWatermanRun_free(&c); }
  } owner;
  base::check(fn(&owner.c));
  const auto&      c = owner.c;
  SmithWatermanRun r;
  r.alignment.score = c.alignment.score;
  r.alignment.a_aligned.assign(c.alignment.a_aligned, c.alignment.a_size);
  r.alignment.b_aligned.assign(c.alignment.b_aligned, c.alignment.b_size);
  r.begin_a         = c.begin_a;
  r.end_a           = c.end_a;
  r.begin_b         = c.begin_b;
  r.end_b           = c.end_b;
  r.evaluated_cells = c.evaluated_cells;
  r.traceback_steps = c.traceback_steps;
  r.table.reserve(c.table_rows);
  for (std::size_t i = 0; i < c.table_rows; ++i)
    r.table.emplace_back(c.table + i * c.table_columns, c.table + (i + 1) * c.table_columns);
  r.traceback.reserve(c.traceback_count);
  for (std::size_t k = 0; k < c.traceback_count; ++k) {
    const auto& s = c.traceback[k];
    r.traceback.push_back({s.row, s.column, s.score, s.move});
  }
  return r;
}
/// @brief C scoring of @p s.
/// @param s C++ scoring.
/// @return Same values.
datamunge_algorithms_AlignmentScoring cscoring(AlignmentScoring s) { return {s.match, s.mismatch, s.gap}; }
} // namespace
SmithWatermanRun smith_waterman_run(
    const std::string&          a,
    const std::string&          b,
    AlignmentScoring            s,
    const SmithWatermanOptions& o) {
  return convert([&](datamunge_algorithms_SmithWatermanRun* out) {
    return datamunge_algorithms_smith_waterman_run(
        a.data(), a.size(), b.data(), b.size(), cscoring(s), {o.max_cells, o.max_trace_steps}, out);
  });
}
SmithWatermanRun smith_waterman_trace(
    const std::string&          a,
    const std::string&          b,
    AlignmentScoring            s,
    const SmithWatermanOptions& o) {
  return convert([&](datamunge_algorithms_SmithWatermanRun* out) {
    return datamunge_algorithms_smith_waterman_trace(
        a.data(), a.size(), b.data(), b.size(), cscoring(s), {o.max_cells, o.max_trace_steps}, out);
  });
}
Alignment smith_waterman(const std::string& a, const std::string& b, AlignmentScoring s) {
  return smith_waterman_run(a, b, s).alignment;
}
} // namespace datamunge::algorithms
