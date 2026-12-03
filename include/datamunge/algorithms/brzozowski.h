/** @file brzozowski.h
 *  @brief Complete DFA minimisation by two reversal/determinisation stages (Brzozowski), with
 *         optional retained stages, and the binary k-th-symbol reversal-growth fixture.
 *
 *  C++: datamunge/algorithms/brzozowski.hpp wraps this API.
 *
 *  Reference: J. A. Brzozowski (1963), Canonical regular expressions and minimal state graphs
 *  for definite events, Theorem 13; J. Berstel et al., Minimization of Automata, section 3.
 */
#ifndef DATAMUNGE_ALGORITHMS_BRZOZOWSKI_H
#define DATAMUNGE_ALGORITHMS_BRZOZOWSKI_H

#include <datamunge/algorithms/automaton.h>
#include <datamunge/algorithms/automaton_operations.h>
#include <datamunge/algorithms/powerset_construction.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Retained stages. Release with datamunge_algorithms_BrzozowskiTrace_free(). */
typedef struct datamunge_algorithms_BrzozowskiTrace {
  int* reachable_input_states;                  /**< BFS-reachable explicit input states (library-allocated). */
  size_t reachable_count;                       /**< Their number. */
  datamunge_algorithms_ReversedDfa first_reversal;  /**< reverse(input). */
  datamunge_algorithms_PowersetTrace first;         /**< First complete determinisation. */
  datamunge_algorithms_ReversedDfa second_reversal; /**< reverse(first DFA). */
  datamunge_algorithms_PowersetTrace second;        /**< Second determinisation: the minimal DFA. */
} datamunge_algorithms_BrzozowskiTrace;

/** @brief Owned complete DFA of the k-th-symbol fixture. Release with
 *  datamunge_algorithms_BinaryPositionDfa_free(). */
typedef struct datamunge_algorithms_BinaryPositionDfa {
  int num_states; /**< position + 2. */
  int* targets;   /**< num_states x 2 targets. */
  char* accept;   /**< Accept flags. */
} datamunge_algorithms_BinaryPositionDfa;

/** @brief Releases every array of @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_BrzozowskiTrace_free(datamunge_algorithms_BrzozowskiTrace* t);
/** @brief Releases the arrays of @p d and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_BinaryPositionDfa_free(datamunge_algorithms_BinaryPositionDfa* d);

/** @brief Minimal complete DFA for the language of @p dfa.
 *  @param dfa The machine (validated).
 *  @param out Receives the second-stage determinisation; its delta/accept/start are the minimal
 *         DFA (release with datamunge_algorithms_PowersetTrace_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brzozowski_minimize(const datamunge_algorithms_DFA* dfa,
                                                                         datamunge_algorithms_PowersetTrace* out);

/** @brief Minimisation retaining reachability, both reversals and both determinisations.
 *  @param dfa The machine.  @param max_first_states First-stage subset cap (0 = unlimited).
 *  @param max_second_states Second-stage cap.  @param out Receives the stages.
 *  @return As datamunge_algorithms_brzozowski_minimize(), plus DATAMUNGE_RUNTIME_ERROR for an
 *          exhausted cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brzozowski_minimize_trace(
    const datamunge_algorithms_DFA* dfa, size_t max_first_states, size_t max_second_states,
    datamunge_algorithms_BrzozowskiTrace* out);

/** @brief Binary DFA accepting iff the one-based @p position-th symbol exists and is 1.
 *  @param position Positive position.  @param out Receives the machine (start 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("binary symbol position must be positive");
 *          DATAMUNGE_OVERFLOW ("binary position DFA exceeds int state count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_binary_kth_symbol_dfa(int position,
                                                                           datamunge_algorithms_BinaryPositionDfa* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BRZOZOWSKI_H */
