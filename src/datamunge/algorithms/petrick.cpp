/// @file petrick.cpp
/// @brief C++ API over the C Petrick's method (datamunge/algorithms/petrick.h).
#include <datamunge/algorithms/petrick.h>
#include <datamunge/algorithms/petrick.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Clause pointers and sizes of a nested chart (no copy).
struct Clauses {
  std::vector<const int*>  data;  ///< Clause pointers.
  std::vector<std::size_t> sizes; ///< Clause sizes.
  /// @brief Views @p chart.
  /// @param chart The clauses.
  explicit Clauses(const std::vector<std::vector<int>>& chart) {
    data.reserve(chart.size());
    sizes.reserve(chart.size());
    for (const auto& c : chart) {
      data.push_back(c.data());
      sizes.push_back(c.size());
    }
  }
};
/// @brief Copies terms [begin, begin + count) of a C term list.
/// @param t The term list.
/// @param begin First term.
/// @param count Number of terms.
/// @return The terms.
std::vector<std::vector<int>> terms(const datamunge_algorithms_PetrickTerms& t, std::size_t begin, std::size_t count) {
  std::vector<std::vector<int>> out;
  out.reserve(count);
  for (std::size_t k = begin; k < begin + count; ++k)
    out.emplace_back(t.ids + t.offsets[k], t.ids + t.offsets[k + 1]);
  return out;
}
/// @brief Runs the C solver and converts its trace.
/// @param chart The clauses.
/// @param o Caps.
/// @param capture Whether to record stages.
/// @return The C++ trace.
PetrickTrace solve(const std::vector<std::vector<int>>& chart, PetrickOptions o, bool capture) {
  const Clauses c(chart);
  datamunge_algorithms_PetrickTrace t{};
  if (capture)
    base::check(datamunge_algorithms_petrick_trace(c.data.data(), c.sizes.data(), chart.size(),
                                                   {o.max_candidates, o.max_trace_entries}, &t));
  else
    base::check(datamunge_algorithms_petrick(c.data.data(), c.sizes.data(), chart.size(), &t));
  struct Owner {
    datamunge_algorithms_PetrickTrace* p;
    ~Owner() { datamunge_algorithms_PetrickTrace_free(p); }
  } owner{&t};
  PetrickTrace r;
  r.result.minimal_covers = terms(t.minimal_covers, 0, t.minimal_covers.count);
  r.generated             = t.generated;
  r.stages.reserve(t.stage_count);
  for (std::size_t k = 0; k < t.stage_count; ++k) {
    const auto& s = t.stages[k];
    r.stages.push_back({s.clause, s.generated, s.absorbed, terms(t.stage_terms, s.term_begin, s.term_count)});
  }
  return r;
}
} // namespace
PetrickResult petrick(const std::vector<std::vector<int>>& chart) {
  return solve(chart, {}, false).result;
}
PetrickTrace petrick_trace(const std::vector<std::vector<int>>& chart, PetrickOptions o) {
  return solve(chart, o, true);
}
} // namespace datamunge::algorithms
