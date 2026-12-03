#pragma once
/// @file powerset_construction.hpp
/// @brief Validated reachable-subset determinisation, optional completion and actual subset provenance.
#include <datamunge/algorithms/automaton.hpp>
#include <datamunge/algorithms/powerset_construction.h>
#include <vector>
namespace datamunge::algorithms {
/// @brief Owned determinised DFA and the actual NFA subset represented by each state.
/// Subsets are sorted/unique and indexed exactly like dfa states; numbering is
/// discovery order, scanning symbols ascending. Only reachable subsets are
/// created. complete records the requested policy, not whether a partial-policy
/// result happens to have every move. The empty initial subset is omitted in
/// partial mode, yielding zero states/start=-1, or retained in complete mode.
/// @par Example
/// @code
/// const dm::algorithms::NFA n{2,1,{{{0,1}},{{}}},{0},{0,1}};
/// const auto trace=dm::algorithms::powerset_construction_trace(n,true);
/// std::print("{}\n",trace.subsets); // [[0], [0, 1]]
/// @endcode
/// @see powerset_construction_trace()
struct PowersetTrace {
    DFA dfa; ///< Owned reachable-subset deterministic machine, with start zero when a subset exists.
    std::vector<std::vector<int>> subsets; ///< Actual sorted source-NFA state ids, one vector per output state.
    std::size_t transition_unions{0}; ///< Output-state/symbol unions processed, including missing/empty targets.
    std::size_t nfa_arcs_examined{0}; ///< Source destination entries scanned during those unions, including duplicates.
    std::size_t max_subset_size{0}; ///< Largest created subset cardinality, zero when none is created.
    bool complete{false}; ///< Requested explicit-empty-trap policy.
};

/// @brief Private C-to-C++ conversion over datamunge_algorithms_powerset_construction().
namespace powerset_detail {
/// @brief Run the C determinisation and convert its owned result.
/// @param nfa Borrowed NFA (validated by the C producer).
/// @param complete Retain an explicit empty trap.
/// @param max_states Optional cap on created output subsets, zero meaning unlimited.
/// @return Owned DFA plus subset provenance.
/// @throws std::invalid_argument, std::runtime_error, std::overflow_error, std::bad_alloc As the C status.
inline PowersetTrace construct(const NFA& nfa,bool complete,std::size_t max_states) {
    const detail::NfaView view(nfa);
    datamunge_algorithms_PowersetTrace c{};
    base::check(datamunge_algorithms_powerset_construction(&view.c,complete,max_states,&c));
    base::Handle<datamunge_algorithms_PowersetTrace,datamunge_algorithms_PowersetTrace_free> owned(&c);
    PowersetTrace trace;
    const auto states=static_cast<std::size_t>(c.num_states),symbols=static_cast<std::size_t>(c.num_symbols);
    trace.dfa.num_states=c.num_states;trace.dfa.num_symbols=c.num_symbols;trace.dfa.start=c.start;
    trace.dfa.delta.reserve(states);trace.subsets.reserve(states);
    for (std::size_t i=0;i<states;++i) {
        trace.dfa.delta.emplace_back(c.delta+i*symbols,c.delta+(i+1)*symbols);
        trace.subsets.emplace_back(c.subset_states+c.subset_offsets[i],c.subset_states+c.subset_offsets[i+1]);
    }
    trace.dfa.accept.assign(c.accept,c.accept+states);
    trace.transition_unions=c.transition_unions;trace.nfa_arcs_examined=c.nfa_arcs_examined;
    trace.max_subset_size=c.max_subset_size;trace.complete=c.complete;
    return trace;
}
} // namespace powerset_detail

/// @brief Determinise an epsilon-free NFA by constructing only reachable source subsets.
/// Retains the original signature, discovery numbering and default partial policy.
/// Each move unions source destinations; a subset accepts iff any source state
/// accepts. Duplicates are collapsed. With complete=true the empty subset is a
/// rejecting trap; otherwise empty moves are -1. No initial states in partial
/// mode yields a valid zero-state DFA with start=-1. Validates every source row,
/// start and target before allocation. The vector/map implementation can require
/// exponentially many subsets and stores their explicit members while building;
/// costs depend on generated subsets, union sizes, sorting and map comparisons,
/// not just the number of source states. Results own storage; inputs/shared data
/// are unchanged. There are no epsilon-closure operations.
/// @param nfa Borrowed valid-or-validatable epsilon-free NFA.
/// @param complete Retain an explicit empty trap (default false: use -1 missing moves).
/// @return Owned reachable-subset DFA, start zero when its initial subset is retained.
/// @throws std::invalid_argument If nfa is malformed.
/// @throws std::overflow_error Before state/work-counter overflow; allocation failures propagate.
/// @par Example
/// @code
/// const dm::algorithms::NFA n{2,1,{{{1}},{{}}},{0},{0,1}};
/// const auto d=dm::algorithms::powerset_construction(n,true);
/// std::print("{} {}\n",d.num_states,dm::algorithms::dfa_accepts(d,{0})); // 3 true
/// @endcode
/// @par References
/// - M. O. Rabin and D. Scott (1959), Finite Automata and Their Decision Problems,
///   IBM Journal of Research and Development 3(2), 114-125, doi:10.1147/rd.32.0114.
/// @see powerset_construction_trace(), validate_nfa()
inline DFA powerset_construction(const NFA& nfa,bool complete=false) {
    return powerset_detail::construct(nfa,complete,0).dfa;
}

/// @brief Retain the ordinary construction's actual source subsets and logical work.
/// Shares the ordinary kernel; adds no second determinisation or provenance replay.
/// Retaining subsets extends their lifetime into the owned result. A positive
/// max_states throws before adding an excess subset, with no partial returned DFA;
/// zero is unlimited. This cap is not a byte limit and cannot prevent large union
/// temporaries or validation of the source. Numbering and completion match the
/// ordinary overload, including zero-state partial empty-language output.
/// @param nfa Borrowed epsilon-free NFA.
/// @param complete Requested explicit-empty-trap policy, default false.
/// @param max_states Maximum created DFA subsets, or zero for no caller limit.
/// @return Owned DFA, actual subset provenance and completed-work counts.
/// @throws std::invalid_argument If nfa is malformed.
/// @throws std::runtime_error If a positive output-state cap is exhausted.
/// @throws std::overflow_error Before state/counter overflow; allocation failures propagate.
/// @par Example
/// @code
/// const auto trace=dm::algorithms::powerset_construction_trace(dm::algorithms::NFA{0,1,{}, {},{}},true,1);
/// std::print("{} {}\n",trace.dfa.num_states,trace.subsets[0].empty()); // 1 true
/// @endcode
/// @par References
/// - M. O. Rabin and D. Scott (1959), doi:10.1147/rd.32.0114; actual reachable-subset records.
/// @see PowersetTrace, powerset_construction()
inline PowersetTrace powerset_construction_trace(const NFA& nfa,bool complete=false,std::size_t max_states=0) {
    return powerset_detail::construct(nfa,complete,max_states);
}
} // namespace datamunge::algorithms
