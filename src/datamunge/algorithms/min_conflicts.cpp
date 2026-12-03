/// @file min_conflicts.cpp
/// @brief C++ wrapper over the C min-conflicts n-queens producer (datamunge/algorithms/min_conflicts.h).
#include <datamunge/algorithms/min_conflicts.h>
#include <datamunge/algorithms/min_conflicts.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies an int array.
std::vector<int> ints(const int* p, std::size_t n) {
  return n ? std::vector<int>(p, p + n) : std::vector<int>();
}
/// @brief Copies a C result.
NQueensResult from_c(const datamunge_algorithms_NQueensResult& r) {
  return {ints(r.queens, r.queen_count), r.solved, r.steps};
}
} // namespace
NQueensResult min_conflicts_nqueens(int n, int steps, unsigned long long seed) {
  struct Owner {
    datamunge_algorithms_NQueensResult r{};
    ~Owner() { datamunge_algorithms_NQueensResult_free(&r); }
  } o;
  base::check(datamunge_algorithms_min_conflicts_nqueens(n, steps, seed, &o.r));
  return from_c(o.r);
}
NQueensTrace
min_conflicts_nqueens_trace(int n, int steps, unsigned long long seed, std::size_t cap) {
  struct Owner {
    datamunge_algorithms_NQueensTrace t{};
    ~Owner() { datamunge_algorithms_NQueensTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_min_conflicts_nqueens_trace(n, steps, seed, cap, &o.t));
  NQueensTrace t;
  t.n         = o.t.n;
  t.max_steps = o.t.max_steps;
  t.seed      = o.t.seed;
  t.result    = from_c(o.t.result);
  t.moves.reserve(o.t.move_count);
  for (std::size_t k = 0; k < o.t.move_count; ++k) {
    const auto& m = o.t.moves[k];
    t.moves.push_back({m.initialization, m.row, m.column_before, m.column_after,
                       ints(m.conflicted, m.conflicted_count), ints(m.costs, m.cost_count),
                       ints(m.candidates, m.candidate_count), m.row_draw, m.column_draw, m.conflicts_before,
                       m.conflicts_after});
  }
  t.captured_entries = o.t.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
