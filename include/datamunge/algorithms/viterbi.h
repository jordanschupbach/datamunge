/** @file viterbi.h
 *  @brief Log-space Viterbi decoding of hidden Markov models with the full delta and
 *         backpointer tables.
 *
 *  Zero probabilities map to a log mass of -infinity; an impossible observation sequence gives
 *  no path. Ties keep the lowest state index.
 *
 *  C++: datamunge/algorithms/viterbi.hpp wraps this API (datamunge::algorithms::viterbi_work,
 *  viterbi).
 *
 *  Reference: A. J. Viterbi (1967), Error bounds for convolutional codes and an asymptotically
 *  optimum decoding algorithm, IEEE Transactions on Information Theory 13(2), 260-269.
 */
#ifndef DATAMUNGE_ALGORITHMS_VITERBI_H
#define DATAMUNGE_ALGORITHMS_VITERBI_H

#include <datamunge/algorithms/forward_backward.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Decoded path and tables. Release the members with datamunge_algorithms_ViterbiWork_free(). */
typedef struct datamunge_algorithms_ViterbiWork {
  size_t* states;          /**< Best path (T entries), NULL when impossible or T = 0. */
  size_t state_count;      /**< Length of @c states. */
  double log_probability;  /**< Best joint log mass (-infinity when impossible, 0 for T = 0). */
  bool possible;           /**< A positive-probability path exists (true for T = 0). */
  double* delta;           /**< Row-major T x N maximum log prefix masses. */
  size_t* predecessor;     /**< Row-major T x N maximizing predecessors (row 0 is zero). */
  size_t rows;             /**< T (0 for an empty sequence). */
  size_t cols;             /**< N (0 for an empty sequence). */
  size_t transition_terms; /**< Predecessor candidates evaluated, (T - 1) N^2. */
} datamunge_algorithms_ViterbiWork;

/** @brief Releases the members and zeroes the result (NULL is ignored).
 *  @param work The result. */
DATAMUNGE_C_API void datamunge_algorithms_ViterbiWork_free(datamunge_algorithms_ViterbiWork* work);

/** @brief Most probable state path of @p observations.
 *  @param model The HMM.
 *  @param observations Symbols.
 *  @param count Number of symbols (T).
 *  @param[out] out The decoding (release with datamunge_algorithms_ViterbiWork_free()); untouched on error.
 *  @return DATAMUNGE_OK; the errors of datamunge_algorithms_hmm_validate(); DATAMUNGE_LENGTH_ERROR
 *          ("Viterbi budget": N = 0, T N > 1000000, N^2 > 20000000 or (T - 1) N^2 > 20000000);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_viterbi_work(const datamunge_algorithms_HiddenMarkovModel* model,
                                                                   const size_t* observations, size_t count,
                                                                   datamunge_algorithms_ViterbiWork* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VITERBI_H */
