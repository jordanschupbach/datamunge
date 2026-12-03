/** @file hmm.h
 *  @brief Baum-Welch (EM) re-estimation of a discrete hidden Markov model over several
 *         observation sequences, using the scaled forward-backward pass (forward_backward.h).
 *
 *  Each iteration accumulates expected initial, transition and emission counts over the
 *  non-empty sequences, then replaces initial probabilities (when a sequence was used) and each
 *  transition/emission row whose expected count is positive. Iteration stops after
 *  max_iterations or when the total log-likelihood improves by less than the tolerance after
 *  the first iteration. The model is updated in place; with no states, no symbols or no
 *  sequences it is left untouched (and never validated).
 *
 *  C++: datamunge/algorithms/hmm.hpp (baum_welch) wraps this API.
 *
 *  Reference: Rabiner (1989), A tutorial on hidden Markov models and selected applications in
 *  speech recognition, Proceedings of the IEEE 77(2), doi:10.1109/5.18626.
 */
#ifndef DATAMUNGE_ALGORITHMS_HMM_H
#define DATAMUNGE_ALGORITHMS_HMM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A mutable model view (same shape conventions as datamunge_algorithms_HiddenMarkovModel). */
typedef struct datamunge_algorithms_BaumWelchModel {
  double* initial;                 /**< Initial-state probabilities (N). */
  size_t states;                   /**< N. */
  double* const* transition;       /**< Transition rows. */
  const size_t* transition_widths; /**< Width of each transition row. */
  size_t transition_rows;          /**< Number of transition rows. */
  double* const* emission;         /**< Emission rows. */
  const size_t* emission_widths;   /**< Width of each emission row (the first is M). */
  size_t emission_rows;            /**< Number of emission rows. */
} datamunge_algorithms_BaumWelchModel;

/** @brief Likelihood history. Release with datamunge_algorithms_BaumWelchRun_free(). */
typedef struct datamunge_algorithms_BaumWelchRun {
  double* log_likelihood_history; /**< Total log-likelihood of each iteration (before its M-step). */
  size_t history_count;           /**< Entries (equals iterations). */
  size_t iterations;              /**< EM iterations run. */
} datamunge_algorithms_BaumWelchRun;

/** @brief Releases a run and zeroes it (NULL is ignored). @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_BaumWelchRun_free(datamunge_algorithms_BaumWelchRun* r);

/** @brief Runs Baum-Welch, updating @p model in place.
 *  @param sequences @p count observation sequences.  @param lengths Their lengths.
 *  @param count Number of sequences.
 *  @param model The model to re-estimate (may be partially updated on failure).
 *  @param max_iterations Iteration cap (C++ default 100).
 *  @param tolerance Log-likelihood improvement threshold (C++ default 1e-6).
 *  @param out Receives the history (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_algorithms_forward_backward_work() status (model shape,
 *          observation range, nonfinite arithmetic), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_baum_welch(const size_t* const* sequences, const size_t* lengths,
                                                                 size_t count, datamunge_algorithms_BaumWelchModel* model,
                                                                 size_t max_iterations, double tolerance,
                                                                 datamunge_algorithms_BaumWelchRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HMM_H */
