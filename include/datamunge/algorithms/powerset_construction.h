/** @file powerset_construction.h
 *  @brief Reachable-subset determinisation of an epsilon-free NFA with optional completion and the
 *         NFA subset behind every output state.
 *
 *  Subsets are sorted and duplicate-free and are numbered in discovery order (breadth-first over
 *  output states, symbols ascending). A subset accepts iff any member accepts. With complete the
 *  empty subset is an explicit rejecting trap; otherwise empty moves are -1, and an NFA without
 *  start states yields zero states with start -1.
 *
 *  C++: datamunge/algorithms/powerset_construction.hpp wraps this API.
 *
 *  Reference: Rabin and Scott (1959), Finite Automata and Their Decision Problems,
 *  doi:10.1147/rd.32.0114.
 */
#ifndef DATAMUNGE_ALGORITHMS_POWERSET_CONSTRUCTION_H
#define DATAMUNGE_ALGORITHMS_POWERSET_CONSTRUCTION_H

#include <datamunge/algorithms/automaton.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Owned determinised DFA plus subset provenance.
 *  Release with datamunge_algorithms_PowersetTrace_free(). */
typedef struct datamunge_algorithms_PowersetTrace {
  int num_states;           /**< Output states (= subsets). */
  int num_symbols;          /**< Alphabet size. */
  int start;                /**< Initial state, or -1. */
  int* delta;               /**< num_states x num_symbols targets, -1 for a missing move. */
  char* accept;             /**< Accepting flag per state. */
  int* subset_states;       /**< Pooled sorted NFA state ids of all subsets. */
  size_t* subset_offsets;   /**< num_states + 1 offsets into subset_states. */
  size_t transition_unions; /**< Output-state/symbol unions processed. */
  size_t nfa_arcs_examined; /**< NFA destination entries scanned, duplicates included. */
  size_t max_subset_size;   /**< Largest created subset cardinality. */
  bool complete;            /**< Requested explicit-empty-trap policy. */
} datamunge_algorithms_PowersetTrace;

/** @brief Releases a trace (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_PowersetTrace_free(datamunge_algorithms_PowersetTrace* t);

/** @brief Determinises @p nfa.
 *  @param nfa The NFA (validated first).
 *  @param complete Keep an explicit empty trap state.
 *  @param max_states Cap on created subsets (0 = unlimited).
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a malformed NFA; DATAMUNGE_RUNTIME_ERROR
 *          ("powerset state budget exhausted"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_powerset_construction(const datamunge_algorithms_NFA* nfa,
                                                                           bool complete, size_t max_states,
                                                                           datamunge_algorithms_PowersetTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POWERSET_CONSTRUCTION_H */
