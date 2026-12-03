#pragma once
/// @file dfa_minimization_analysis.hpp
/// @brief Public six-state minimization fixture and bounded unary threshold languages.
#include <datamunge/algorithms/dfa_minimization.hpp>
#include <datamunge/algorithms/dfa_minimization_analysis.h>
namespace datamunge::algorithms {
/// @brief Return the original six-state, two-symbol Hopcroft report fixture.
/// Accepting states 2,3,4 have identical future behavior; states 0,1 are equivalent
/// and state 5 is a rejecting sink. All six input states are reachable from 0.
/// The reachable minimal quotient has three states. Fixed owned storage; no
/// shared/input state, randomness or retained references.
/// @return Owned complete DFA over symbols 0,1.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto d=dm::algorithms::hopcroft_example_dfa();
/// std::print("{} {}\n",d.num_states,dm::algorithms::hopcroft_minimize(d).num_states); // 6 3
/// @endcode
/// @see hopcroft_minimize_trace()
inline DFA hopcroft_example_dfa() {
  datamunge_algorithms_CompleteDfa c{};
  base::check(datamunge_algorithms_hopcroft_example_dfa(&c));
  struct Guard {
    datamunge_algorithms_CompleteDfa* d;
    ~Guard() { datamunge_algorithms_CompleteDfa_free(d); }
  } guard{&c};
  return detail::dfa_of(c);
}
/// @brief Build the minimal unary DFA accepting words of length at least a threshold.
/// States 0..minimum_length advance on symbol0, and the last state accepts and
/// self-loops. Every state is reachable; any pair is distinguished by reaching
/// the accepting threshold from the later one first. Threshold 0 accepts epsilon
/// and every unary word. Full state/count policy admitted before allocation.
/// O(minimum_length+1) time and owned storage, no randomness/shared state.
/// @param minimum_length Minimum accepted word length, zero allowed.
/// @param max_states Complete threshold+1 state cap, default 100000; zero disables.
/// @return Owned complete one-symbol DFA with threshold+1 states and start0.
/// @throws std::length_error On state cap, int/count/container representation limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto d=dm::algorithms::dfa_unary_threshold(2);
/// std::print("{} {}\n",dm::algorithms::dfa_accepts(d,{0}),dm::algorithms::dfa_accepts(d,{0,0})); // false true
/// @endcode
/// @see hopcroft_minimize_run(), moore_minimize()
inline DFA dfa_unary_threshold(std::size_t minimum_length, std::size_t max_states = 100000) {
  datamunge_algorithms_CompleteDfa c{};
  base::check(datamunge_algorithms_dfa_unary_threshold(minimum_length, max_states, &c));
  struct Guard {
    datamunge_algorithms_CompleteDfa* d;
    ~Guard() { datamunge_algorithms_CompleteDfa_free(d); }
  } guard{&c};
  return detail::dfa_of(c);
}
} // namespace datamunge::algorithms
