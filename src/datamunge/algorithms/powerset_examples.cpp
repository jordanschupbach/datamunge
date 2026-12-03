/// @file powerset_examples.cpp
/// @brief C++ wrapper over the C suffix-position NFA generator (powerset_examples.h).
#include <datamunge/algorithms/powerset_examples.h>
#include <datamunge/algorithms/powerset_examples.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
NFA nth_from_end_nfa(int n, std::size_t max_states) {
  datamunge_algorithms_OwnedNFA c{};
  base::check(datamunge_algorithms_nth_from_end_nfa(n, max_states, &c));
  base::Handle<datamunge_algorithms_OwnedNFA, datamunge_algorithms_OwnedNFA_free> owned(&c);
  const auto& v = c.nfa;
  NFA         a;
  a.num_states  = v.num_states;
  a.num_symbols = v.num_symbols;
  a.delta.resize(v.row_count);
  std::size_t list = 0, target = 0;
  for (std::size_t r = 0; r < v.row_count; ++r) {
    a.delta[r].resize(v.row_widths[r]);
    for (auto& dest : a.delta[r]) {
      dest.assign(v.targets + target, v.targets + target + v.list_sizes[list]);
      target += v.list_sizes[list++];
    }
  }
  a.start_states.assign(v.start_states, v.start_states + v.start_count);
  a.accept.assign(v.accept, v.accept + v.accept_size);
  return a;
}
} // namespace datamunge::algorithms
