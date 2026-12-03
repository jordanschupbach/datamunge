/// @file hirschberg.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/hirschberg.h).
#include <datamunge/algorithms/hirschberg.h>
#include <datamunge/algorithms/hirschberg.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for hirschberg.cpp.
namespace {
/// @brief C scoring of @p s.
/// @param s C++ scoring.
/// @return Same values.
datamunge_algorithms_AlignmentScoring cscoring(AlignmentScoring s) { return {s.match, s.mismatch, s.gap}; }
/// @brief C options of @p o.
/// @param o C++ options.
/// @return Same values.
datamunge_algorithms_HirschbergOptions coptions(HirschbergOptions o) {
  return {o.orient_shorter, o.max_input_bytes, o.max_work_cells, o.max_trace_entries};
}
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
HirschbergRun convert(const datamunge_algorithms_HirschbergRun& c) {
  HirschbergRun out;
  out.alignment  = convert(c.alignment);
  out.work       = {c.work.calls,
                    c.work.rolling_cells,
                    c.work.base_pairs,
                    c.work.profile_positions,
                    c.work.peak_score_slots,
                    c.work.max_depth};
  out.transposed = c.transposed;
  return out;
}
} // namespace
Alignment hirschberg(const std::string& a, const std::string& b, AlignmentScoring scoring) {
  struct Owner {
    datamunge_algorithms_Alignment c{};
    ~Owner() { datamunge_algorithms_Alignment_free(&c); }
  } owner;
  base::check(
      datamunge_algorithms_hirschberg(a.data(), a.size(), b.data(), b.size(), cscoring(scoring), &owner.c));
  return convert(owner.c);
}
HirschbergRun hirschberg_run(
    const std::string& a,
    const std::string& b,
    AlignmentScoring   scoring,
    HirschbergOptions  options) {
  struct Owner {
    datamunge_algorithms_HirschbergRun c{};
    ~Owner() { datamunge_algorithms_HirschbergRun_free(&c); }
  } owner;
  base::check(datamunge_algorithms_hirschberg_run(
      a.data(), a.size(), b.data(), b.size(), cscoring(scoring), coptions(options), &owner.c));
  return convert(owner.c);
}
HirschbergTrace hirschberg_trace(
    const std::string& a,
    const std::string& b,
    AlignmentScoring   scoring,
    HirschbergOptions  options) {
  struct Owner {
    datamunge_algorithms_HirschbergTrace c{};
    ~Owner() { datamunge_algorithms_HirschbergTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_hirschberg_trace(
      a.data(), a.size(), b.data(), b.size(), cscoring(scoring), coptions(options), &owner.c));
  const auto&     c = owner.c;
  HirschbergTrace out;
  out.run = convert(c.run);
  out.splits.reserve(c.split_count);
  for (std::size_t k = 0; k < c.split_count; ++k) {
    const auto&     s = c.splits[k];
    const int*      v = c.values + s.values_offset;
    HirschbergSplit r;
    r.a_begin = s.a_begin;
    r.a_end   = s.a_end;
    r.b_begin = s.b_begin;
    r.b_end   = s.b_end;
    r.depth   = s.depth;
    r.a_mid   = s.a_mid;
    r.b_mid   = s.b_mid;
    r.forward.assign(v, v + s.width);
    r.reverse.assign(v + s.width, v + 2 * s.width);
    r.total.assign(v + 2 * s.width, v + 3 * s.width);
    out.splits.push_back(std::move(r));
  }
  out.captured_entries = c.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
