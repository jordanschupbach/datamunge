/// @file needleman_wunsch.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/needleman_wunsch.h).
#include <datamunge/algorithms/needleman_wunsch.h>
#include <datamunge/algorithms/needleman_wunsch.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for needleman_wunsch.cpp.
namespace {
/// @brief C scoring of @p s.
/// @param s C++ scoring.
/// @return Same values.
datamunge_algorithms_AlignmentScoring cscoring(AlignmentScoring s) { return {s.match, s.mismatch, s.gap}; }
/// @brief Converts a C alignment.
/// @param c Borrowed C alignment.
/// @return Owned C++ alignment.
Alignment convert(const datamunge_algorithms_Alignment& c) {
  Alignment out;
  out.score = c.score;
  out.a_aligned.assign(c.a_aligned, c.a_size);
  out.b_aligned.assign(c.b_aligned, c.b_size);
  return out;
}
/// @brief Converts a C run.
/// @param c Borrowed C run.
/// @return Owned C++ run.
NeedlemanWunschRun convert(const datamunge_algorithms_NeedlemanWunschRun& c) {
  NeedlemanWunschRun out;
  out.alignment = convert(c.alignment);
  out.scores.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i)
    out.scores.emplace_back(c.scores + i * c.columns, c.scores + (i + 1) * c.columns);
  out.cells                = c.cells;
  out.boundary_assignments = c.boundary_assignments;
  out.interior_cells       = c.interior_cells;
  out.traceback_steps      = c.traceback_steps;
  out.diagonal_steps       = c.diagonal_steps;
  out.up_steps             = c.up_steps;
  out.left_steps           = c.left_steps;
  return out;
}
} // namespace
std::string_view needleman_wunsch_move_name(NeedlemanWunschMove move) noexcept {
  return datamunge_algorithms_needleman_wunsch_move_name(static_cast<int>(move));
}
Alignment needleman_wunsch(const std::string& a, const std::string& b, AlignmentScoring s) {
  struct Owner {
    datamunge_algorithms_Alignment c{};
    ~Owner() { datamunge_algorithms_Alignment_free(&c); }
  } owner;
  base::check(
      datamunge_algorithms_needleman_wunsch(a.data(), a.size(), b.data(), b.size(), cscoring(s), &owner.c));
  return convert(owner.c);
}
NeedlemanWunschRun needleman_wunsch_run(
    const std::string&     a,
    const std::string&     b,
    AlignmentScoring       s,
    NeedlemanWunschOptions o) {
  struct Owner {
    datamunge_algorithms_NeedlemanWunschRun c{};
    ~Owner() { datamunge_algorithms_NeedlemanWunschRun_free(&c); }
  } owner;
  base::check(datamunge_algorithms_needleman_wunsch_run(
      a.data(), a.size(), b.data(), b.size(), cscoring(s), {o.max_cells, o.max_trace_entries}, &owner.c));
  return convert(owner.c);
}
NeedlemanWunschTrace needleman_wunsch_trace(
    const std::string&     a,
    const std::string&     b,
    AlignmentScoring       s,
    NeedlemanWunschOptions o) {
  struct Owner {
    datamunge_algorithms_NeedlemanWunschTrace c{};
    ~Owner() { datamunge_algorithms_NeedlemanWunschTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_needleman_wunsch_trace(
      a.data(), a.size(), b.data(), b.size(), cscoring(s), {o.max_cells, o.max_trace_entries}, &owner.c));
  const auto&          c = owner.c;
  NeedlemanWunschTrace t;
  t.a.assign(c.a, c.a_size);
  t.b.assign(c.b, c.b_size);
  t.scoring = {c.scoring.match, c.scoring.mismatch, c.scoring.gap};
  t.run     = convert(c.run);
  t.cells.reserve(c.cell_count);
  for (std::size_t k = 0; k < c.cell_count; ++k) {
    const auto& e = c.cells[k];
    t.cells.push_back(
        {e.i, e.j, e.diagonal, e.up, e.left, e.score, static_cast<NeedlemanWunschMove>(e.chosen)});
  }
  t.traceback.reserve(c.traceback_count);
  for (std::size_t k = 0; k < c.traceback_count; ++k) {
    const auto& e = c.traceback[k];
    t.traceback.push_back(
        {e.i_before, e.j_before, e.i_after, e.j_after, static_cast<NeedlemanWunschMove>(e.move), e.a, e.b});
  }
  t.captured_entries = c.captured_entries;
  return t;
}
std::vector<std::pair<std::string, std::string>> needleman_wunsch_demo_pairs() {
  const char* const* first  = nullptr;
  const char* const* second = nullptr;
  const std::size_t  n      = datamunge_algorithms_needleman_wunsch_demo_pairs(&first, &second);
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(n);
  for (std::size_t k = 0; k < n; ++k)
    out.emplace_back(first[k], second[k]);
  return out;
}
} // namespace datamunge::algorithms
