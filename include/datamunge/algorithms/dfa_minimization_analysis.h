/** @file dfa_minimization_analysis.h
 *  @brief The six-state Hopcroft report fixture and bounded unary threshold languages as owned
 *         complete DFAs.
 *
 *  C++: datamunge/algorithms/dfa_minimization_analysis.hpp wraps this API
 *  (hopcroft_example_dfa, dfa_unary_threshold).
 */
#ifndef DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_ANALYSIS_H

#include <datamunge/algorithms/automaton_operations.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The six-state, two-symbol Hopcroft fixture (accepting states 2, 3, 4; sink 5; start 0).
 *  @param out Receives the machine (release with datamunge_algorithms_CompleteDfa_free()).
 *  @return DATAMUNGE_NO_MEMORY on allocation failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_example_dfa(datamunge_algorithms_CompleteDfa* out);

/** @brief The minimal unary DFA accepting words of length at least @p minimum_length: states
 *         0..minimum_length advance on symbol 0, the last accepts and self-loops.
 *  @param minimum_length Threshold, zero allowed.
 *  @param max_states Cap on minimum_length + 1 states; zero disables it.
 *  @param out Receives the machine (release with datamunge_algorithms_CompleteDfa_free()).
 *  @return DATAMUNGE_LENGTH_ERROR ("Hopcroft count overflow", "DFA threshold int count",
 *          "Hopcroft policy limit"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dfa_unary_threshold(size_t minimum_length, size_t max_states,
                                                                          datamunge_algorithms_CompleteDfa* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_ANALYSIS_H */
