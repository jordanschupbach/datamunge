/// @file todd_coxeter.cpp
/// @brief C++ wrapper over the C coset enumeration (todd_coxeter.h).
#include <datamunge/algorithms/todd_coxeter.h>
#include <datamunge/algorithms/todd_coxeter.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed word views over nested vectors.
struct Words {
  std::vector<const int*>        ptrs;  ///< Word pointers.
  std::vector<std::size_t>       sizes; ///< Word lengths.
  datamunge_algorithms_ToddWords view{}; ///< The C view.
  explicit Words(const std::vector<std::vector<int>>& w) : ptrs(w.size()), sizes(w.size()) {
    for (std::size_t i = 0; i < w.size(); ++i) {
      ptrs[i]  = w[i].data();
      sizes[i] = w[i].size();
    }
    view = {ptrs.data(), sizes.data(), w.size()};
  }
};
/// @brief Run the C enumeration and convert its owned result.
ToddRun execute(
    int                                  ngen,
    const std::vector<std::vector<int>>& relators,
    const std::vector<std::vector<int>>& subgroup,
    const ToddOptions&                   o,
    bool                                 capture) {
  const Words                            rel(relators), sub(subgroup);
  const datamunge_algorithms_ToddOptions co{o.max_cosets, o.max_table_cells, o.max_operations,
                                            o.max_word_symbols, o.max_history_values};
  datamunge_algorithms_ToddRun           c{};
  base::check(capture ? datamunge_algorithms_todd_coxeter_trace(ngen, rel.view, sub.view, &co, &c)
                      : datamunge_algorithms_todd_coxeter_run(ngen, rel.view, sub.view, &co, &c));
  struct Guard {
    datamunge_algorithms_ToddRun* p;
    ~Guard() { datamunge_algorithms_ToddRun_free(p); }
  } guard{&c};
  ToddRun r;
  r.index  = c.index;
  r.closed = c.closed;
  r.stop   = c.stop ? c.stop : "";
  r.table.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i)
    r.table.emplace_back(c.table + i * c.columns, c.table + (i + 1) * c.columns);
  r.representatives.assign(c.representatives, c.representatives + c.rows);
  r.live.assign(c.live, c.live + c.live_count);
  if (c.compact_table)
    for (std::size_t i = 0; i < c.live_count; ++i)
      r.compact_table.emplace_back(c.compact_table + i * c.columns, c.compact_table + (i + 1) * c.columns);
  r.definitions   = c.definitions;
  r.coincidences  = c.coincidences;
  r.word_scans    = c.word_scans;
  r.symbol_visits = c.symbol_visits;
  r.operations    = c.operations;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.action, s.coset, s.other, s.symbol, s.defined, s.live,
                       std::vector<int>(s.word, s.word + s.word_size)});
  }
  return r;
}
} // namespace
ToddRun todd_coxeter_run(
    int                                  ngen,
    const std::vector<std::vector<int>>& relators,
    const std::vector<std::vector<int>>& subgroup_gens,
    const ToddOptions&                   options) {
  return execute(ngen, relators, subgroup_gens, options, false);
}
ToddRun todd_coxeter_trace(
    int                                  ngen,
    const std::vector<std::vector<int>>& relators,
    const std::vector<std::vector<int>>& subgroup_gens,
    const ToddOptions&                   options) {
  return execute(ngen, relators, subgroup_gens, options, true);
}
long long todd_coxeter_index(
    int                                  ngen,
    const std::vector<std::vector<int>>& relators,
    const std::vector<std::vector<int>>& subgroup_gens,
    long long                            max_cosets) {
  const Words rel(relators), sub(subgroup_gens);
  long long   index = -1;
  base::check(datamunge_algorithms_todd_coxeter_index(ngen, rel.view, sub.view, max_cosets, &index));
  return index;
}
} // namespace datamunge::algorithms
