/** @file powerset_examples.h
 *  @brief Generator for the binary NFA accepting words whose n-th symbol from the end is 1, the
 *         classic example whose subset construction reaches 2^n states.
 *
 *  State 0 loops on both symbols and may advance to state 1 on symbol 1; states 1..n-1 advance
 *  on either symbol; state n is the sole accepting state. The generator itself is O(n).
 *
 *  C++: datamunge/algorithms/powerset_examples.hpp (nth_from_end_nfa) wraps this API.
 *
 *  Reference: Rabin and Scott (1959), Finite Automata and Their Decision Problems,
 *  doi:10.1147/rd.32.0114.
 */
#ifndef DATAMUNGE_ALGORITHMS_POWERSET_EXAMPLES_H
#define DATAMUNGE_ALGORITHMS_POWERSET_EXAMPLES_H

#include <datamunge/algorithms/automaton.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An NFA that owns its arrays; @ref nfa views them.
 *  Release with datamunge_algorithms_OwnedNFA_free(). */
typedef struct datamunge_algorithms_OwnedNFA {
  datamunge_algorithms_NFA nfa; /**< Borrowed view of the arrays below. */
  size_t* row_widths;           /**< Destination lists per row. */
  size_t* list_sizes;           /**< Targets per list. */
  int* targets;                 /**< All destinations. */
  int* start_states;            /**< Initial states. */
  char* accept;                 /**< Accepting flags. */
} datamunge_algorithms_OwnedNFA;

/** @brief Releases an owned NFA and zeroes it (NULL is ignored). @param a The NFA. */
DATAMUNGE_C_API void datamunge_algorithms_OwnedNFA_free(datamunge_algorithms_OwnedNFA* a);

/** @brief Builds the n-th-symbol-from-the-end NFA (n + 1 states, start 0, accepting n).
 *  @param n Positive suffix position with n + 1 representable as int.
 *  @param max_states State cap (C++ default 1000000); zero disables it.
 *  @param out Receives the NFA (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("suffix NFA positive representable n");
 *          DATAMUNGE_LENGTH_ERROR ("suffix NFA state cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nth_from_end_nfa(int n, size_t max_states,
                                                                       datamunge_algorithms_OwnedNFA* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POWERSET_EXAMPLES_H */
