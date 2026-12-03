/** @file automaton_operations.h
 *  @brief Elementary DFA operations: reversal to an NFA, completion with an explicit dead
 *         sink, breadth-first reachable states, and product-BFS equivalence with a shortest
 *         distinguishing word.
 *
 *  C++: datamunge/algorithms/automaton_operations.hpp wraps this API (reverse_dfa,
 *  complete_dfa, dfa_reachable_states, dfa_equivalence).
 */
#ifndef DATAMUNGE_ALGORITHMS_AUTOMATON_OPERATIONS_H
#define DATAMUNGE_ALGORITHMS_AUTOMATON_OPERATIONS_H

#include <datamunge/algorithms/automaton.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Reversed DFA as an owned NFA. List (s, a) is list s * num_symbols + a.
 *  Release with datamunge_algorithms_ReversedDfa_free(). */
typedef struct datamunge_algorithms_ReversedDfa {
  int num_states;      /**< States (as the input). */
  int num_symbols;     /**< Alphabet size. */
  size_t* list_offsets; /**< num_states * num_symbols + 1 offsets into sources. */
  int* sources;        /**< Predecessors, ascending within each list. */
  int* start_states;   /**< The input's accepting states, ascending. */
  size_t start_count;  /**< Their number. */
  char* accept;        /**< Only the input start accepts (num_states entries). */
} datamunge_algorithms_ReversedDfa;

/** @brief Owned complete DFA (row-major targets). Release with datamunge_algorithms_CompleteDfa_free(). */
typedef struct datamunge_algorithms_CompleteDfa {
  int num_states;   /**< States, including any added sink. */
  int num_symbols;  /**< Alphabet size. */
  int* targets;     /**< num_states * num_symbols targets. */
  int start;        /**< Start state. */
  char* accept;     /**< Accept flags (num_states entries; copied verbatim). */
  bool added_sink;  /**< Whether a dead sink was appended (otherwise the input was already complete). */
} datamunge_algorithms_CompleteDfa;

/** @brief DFA equivalence result. Release with datamunge_algorithms_DfaEquivalence_free(). */
typedef struct datamunge_algorithms_DfaEquivalence {
  bool equivalent;        /**< Whether the languages agree. */
  int* witness;           /**< Shortest differing word when not equivalent. */
  size_t witness_count;   /**< Its length. */
  size_t pairs_examined;  /**< Product pairs dequeued. */
  size_t pairs_reached;   /**< Distinct product pairs discovered. */
} datamunge_algorithms_DfaEquivalence;

/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_ReversedDfa_free(datamunge_algorithms_ReversedDfa* r);
/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_CompleteDfa_free(datamunge_algorithms_CompleteDfa* r);
/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_DfaEquivalence_free(datamunge_algorithms_DfaEquivalence* r);

/** @brief Reverses every transition; accepting states become starts and the start accepts.
 *  @param dfa The machine.  @param out Receives the NFA.
 *  @return DATAMUNGE_OK; DFA validation errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reverse_dfa(const datamunge_algorithms_DFA* dfa,
                                                                 datamunge_algorithms_ReversedDfa* out);

/** @brief Redirects missing transitions (and a missing start) to a new rejecting sink.
 *  @param dfa The machine.  @param out Receives the complete machine.
 *  @return DATAMUNGE_OK; DFA validation errors; DATAMUNGE_OVERFLOW ("DFA sink exceeds int state
 *          count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_complete_dfa(const datamunge_algorithms_DFA* dfa,
                                                                  datamunge_algorithms_CompleteDfa* out);

/** @brief States reachable from the start in breadth-first discovery order.
 *  @param dfa The machine.
 *  @param out Receives a library-allocated array (release with datamunge_free(); NULL when empty).
 *  @param count Receives its length.
 *  @return DATAMUNGE_OK; DFA validation errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dfa_reachable_states(const datamunge_algorithms_DFA* dfa,
                                                                          int** out, size_t* count);

/** @brief Language equivalence by breadth-first search of the reachable product.
 *  @param left First machine.  @param right Second machine.
 *  @param max_pairs Product-pair budget (0 disables).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DFA validation errors; DATAMUNGE_INVALID_ARGUMENT ("DFA comparison:
 *          unequal alphabet sizes"); DATAMUNGE_RUNTIME_ERROR ("DFA comparison pair budget
 *          exhausted"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dfa_equivalence(const datamunge_algorithms_DFA* left,
                                                                     const datamunge_algorithms_DFA* right,
                                                                     size_t max_pairs,
                                                                     datamunge_algorithms_DfaEquivalence* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_AUTOMATON_OPERATIONS_H */
