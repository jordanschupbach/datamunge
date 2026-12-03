#pragma once
/// @file automaton_operations.hpp
/// @brief Validated reversal, completion, reachability and exact DFA language comparison.
#include <datamunge/algorithms/automaton.hpp>
#include <datamunge/algorithms/automaton_operations.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief Reverse every explicit DFA edge and swap initial/accepting roles into an NFA.
/// Multiple accepting states become starts in ascending state order; the old
/// explicit start is the sole accepting state. Missing moves are omitted, and
/// start=-1 yields no accepting NFA state. Represents exactly the reversed word
/// language, without epsilon transitions. O(n*(k+1)) work/storage for n states
/// and k symbols. Validates before allocation, borrows only during the call and
/// returns owned containers, without input/shared-state mutation.
/// @param d Borrowed possibly partial DFA, including a valid zero-state machine.
/// @return Owned epsilon-free NFA accepting the reversed language.
/// @throws std::invalid_argument If the source machine is malformed; allocation failures propagate.
/// @par Example
/// @code
/// const dm::algorithms::DFA d{2,1,{{1},{1}},0,{0,1}};
/// const auto reversed=dm::algorithms::reverse_dfa(d);
/// std::print("{} {}\n",reversed.start_states,reversed.delta[1][0]); // [1] [0, 1]
/// @endcode
/// @par References
/// - J. A. Brzozowski, Canonical regular expressions and minimal state graphs for
///   definite events, Mathematical Theory of Automata (1963), 529-561, Theorem 13.
/// @see complete_dfa(), powerset_construction(), brzozowski_minimize()
inline NFA reverse_dfa(const DFA& d) {
    const detail::DfaView view(d);datamunge_algorithms_ReversedDfa r{};
    base::check(datamunge_algorithms_reverse_dfa(&view.c,&r));
    struct Guard{datamunge_algorithms_ReversedDfa* r;~Guard(){datamunge_algorithms_ReversedDfa_free(r);}}guard{&r};
    NFA reversed;reversed.num_states=r.num_states;reversed.num_symbols=r.num_symbols;
    const auto n=static_cast<std::size_t>(r.num_states),k=static_cast<std::size_t>(r.num_symbols);
    reversed.delta.assign(n,std::vector<std::vector<int>>(k));
    for (std::size_t s=0;s<n;++s) for (std::size_t a=0;a<k;++a)
        reversed.delta[s][a].assign(r.sources+r.list_offsets[s*k+a],r.sources+r.list_offsets[s*k+a+1]);
    reversed.start_states.assign(r.start_states,r.start_states+r.start_count);
    reversed.accept.assign(r.accept,r.accept+n);
    return reversed;
}

/// @brief Materialise an implicit rejecting sink when any move or the start is -1.
/// Retains all original states, acceptance bytes and numbering, including
/// unreachable states; it does not minimise. Adds one fresh rejecting self-loop
/// state only when needed and redirects missing entries/start there. A valid
/// zero-state machine therefore becomes one rejecting state. O(n*(k+1)) work
/// and owned output storage, without input/shared-state mutation.
/// @param d Borrowed validated-or-validatable possibly partial DFA.
/// @return Owned complete DFA with unchanged language and alphabet.
/// @throws std::invalid_argument If d is malformed.
/// @throws std::overflow_error If adding a sink would exceed int state counts.
/// Allocation failures propagate.
/// @par Example
/// @code
/// const auto complete=dm::algorithms::complete_dfa(dm::algorithms::DFA{1,1,{{-1}},0,{1}});
/// std::print("{} {}\n",complete.num_states,complete.delta[0][0]); // 2 1
/// @endcode
/// @see reverse_dfa(), validate_dfa()
inline DFA complete_dfa(const DFA& d) {
    const detail::DfaView view(d);datamunge_algorithms_CompleteDfa r{};
    base::check(datamunge_algorithms_complete_dfa(&view.c,&r));
    struct Guard{datamunge_algorithms_CompleteDfa* r;~Guard(){datamunge_algorithms_CompleteDfa_free(r);}}guard{&r};
    if (!r.added_sink) return d;
    DFA complete;complete.num_states=r.num_states;complete.num_symbols=r.num_symbols;complete.start=r.start;
    const auto n=static_cast<std::size_t>(r.num_states),k=static_cast<std::size_t>(r.num_symbols);
    complete.delta.resize(n);
    for (std::size_t s=0;s<n;++s) complete.delta[s].assign(r.targets+s*k,r.targets+(s+1)*k);
    complete.accept.assign(r.accept,r.accept+n);
    return complete;
}

/// @brief List reachable explicit DFA states in BFS order, scanning symbols ascending.
/// Missing targets and the implicit sink are not returned. start=-1 yields an
/// empty list. O(n*(k+1)) work including validation and O(n) auxiliary/output
/// storage. Inputs are borrowed only for the call and never modified.
/// @param d Borrowed possibly partial DFA.
/// @return Owned reachable original state labels, with the start first when present.
/// @throws std::invalid_argument If d is malformed; allocation failures propagate.
/// @par Example
/// @code
/// const dm::algorithms::DFA d{3,1,{{1},{1},{2}},0,{0,1,1}};
/// std::print("{}\n",dm::algorithms::dfa_reachable_states(d)); // [0, 1]
/// @endcode
/// @see validate_dfa(), brzozowski_minimize_trace()
inline std::vector<int> dfa_reachable_states(const DFA& d) {
    const detail::DfaView view(d);int* order=nullptr;std::size_t count=0;
    base::check(datamunge_algorithms_dfa_reachable_states(&view.c,&order,&count));
    std::vector<int> out(order,order+count);datamunge_free(order);return out;
}

/// @brief Exact whole-language comparison result, optionally with a shortest counterexample.
/// equivalent=true means all reachable product pairs were exhausted, not a
/// bounded word test. If false, witness is a shortest distinguishing word,
/// lexicographically first among that length; an empty witness then denotes
/// epsilon. No witness is provided when equivalent=true. Counters include the
/// implicit rejecting sinks when reached. Containers own their storage.
/// @par Example
/// @code
/// const auto result=dm::algorithms::dfa_equivalence(
///     dm::algorithms::DFA{1,1,{{0}},0,{1}},dm::algorithms::DFA{1,1,{{0}},0,{0}});
/// std::print("{} {}\n",result.equivalent,result.witness.size()); // false 0
/// @endcode
/// @see dfa_equivalence()
struct DFAEquivalenceResult {
    bool equivalent{true}; ///< True iff reachable-product exhaustion proves equality of all words.
    std::vector<int> witness; ///< Shortest differing word when false; empty may be epsilon.
    std::size_t pairs_examined{0}; ///< Product pairs dequeued, including a distinguishing pair if found.
    std::size_t pairs_reached{0}; ///< Distinct product pairs discovered before returning.
};

/// @brief Decide exact DFA language equivalence with sparse BFS over reachable state pairs.
/// Requires the same indexed alphabet size. Each missing move/start behaves as
/// an implicit rejecting sink. A mismatch yields a shortest differing word, with
/// ascending-symbol lexicographic ties; epsilon can distinguish the starts.
/// Otherwise exhausting the finite product proves equivalence for every word.
/// For P reached pairs and alphabet size k, O(input sizes+k*P*log(P+1)) work and
/// O(P) auxiliary storage, rather than preallocating the full Cartesian product.
/// Inputs are borrowed only during the call; no shared/input data are changed.
/// A positive pair budget throws before discovering an excess pair, never
/// returning a truncated search as equivalent. Zero (default) is unlimited.
/// @param left Borrowed possibly partial DFA.
/// @param right Borrowed DFA over the same indexed alphabet.
/// @param max_pairs Maximum discovered product pairs, or zero for no caller limit.
/// @return Exact equality flag, actual product counts and shortest counterexample when unequal.
/// @throws std::invalid_argument For malformed machines or unequal alphabet sizes.
/// @throws std::runtime_error If a positive product-pair budget is exhausted.
/// @throws std::overflow_error If a reached-pair index cannot fit size_t; allocation failures propagate.
/// @par Example
/// @code
/// const dm::algorithms::DFA ends_in_one{2,2,{{0,1},{0,1}},0,{0,1}};
/// const auto result=dm::algorithms::dfa_equivalence(ends_in_one,dm::algorithms::DFA{1,2,{{0,0}},0,{0}});
/// std::print("{} {}\n",result.equivalent,result.witness); // false [1]
/// @endcode
/// @par References
/// - M. O. Rabin and D. Scott (1959), Finite Automata and Their Decision Problems,
///   doi:10.1147/rd.32.0114, language-decision background; this implementation
///   explores the reachable product by BFS and retains a shortest witness.
/// @see DFAEquivalenceResult, dfa_accepts()
inline DFAEquivalenceResult dfa_equivalence(const DFA& left,const DFA& right,std::size_t max_pairs=0) {
    const detail::DfaView l(left),r(right);datamunge_algorithms_DfaEquivalence c{};
    base::check(datamunge_algorithms_dfa_equivalence(&l.c,&r.c,max_pairs,&c));
    DFAEquivalenceResult result;result.equivalent=c.equivalent;result.witness.assign(c.witness,c.witness+c.witness_count);
    result.pairs_examined=c.pairs_examined;result.pairs_reached=c.pairs_reached;
    datamunge_algorithms_DfaEquivalence_free(&c);return result;
}
} // namespace datamunge::algorithms
