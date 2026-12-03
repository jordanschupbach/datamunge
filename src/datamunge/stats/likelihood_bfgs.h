/** @file likelihood_bfgs.h
 *  @brief Private safeguarded BFGS maximization of a log likelihood in long double and the shared
 *         inverse-information (metric) update.
 *  Library-internal (not installed). C++: likelihood_bfgs.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_LIKELIHOOD_BFGS_H
#define DATAMUNGE_STATS_LIKELIHOOD_BFGS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Numerical stopping reason of datamunge_stats_maximize_likelihood(). */
typedef enum datamunge_stats_LikelihoodStatus {
  DATAMUNGE_STATS_LIKELIHOOD_CONVERGED = 0,        /**< Max-norm of the score reached the tolerance. */
  DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT = 1,  /**< The iteration limit was reached. */
  DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE = 2 /**< No acceptable step or an empty score. */
} datamunge_stats_LikelihoodStatus;

/** @brief Log-likelihood callbacks. The caller keeps two evaluation slots: 0 (current iterate) and
 *  1 (trial). */
typedef struct datamunge_stats_LikelihoodObjective {
  /** @brief Evaluates at @p parameters (@p d values) into @p slot: stores the log likelihood in
   *  @p value and the score in @p score (@p d values), or sets @p *has_score to zero for an empty
   *  score (numerical failure; always so for d = 0). */
  datamunge_status (*evaluate)(void* user, const long double* parameters, size_t d, int slot, long double* value,
                               long double* score, int* has_score);
  /** @brief The trial in slot 1 was accepted: it becomes the current iterate (slot 0). */
  datamunge_status (*accept)(void* user);
  void* user; /**< Passed to both callbacks. */
} datamunge_stats_LikelihoodObjective;

/** @brief Max-norm max_i |x_i| (0 for n = 0). */
DATAMUNGE_C_API long double datamunge_stats_likelihood_score_norm(const long double* x, size_t n);

/** @brief BFGS update of the inverse information @p metric (row-major rows x cols) after the step
 *  old_beta -> beta (@p d values each), skipped without sufficiently positive curvature.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DenseMatrix::operator*(vector): x.size() !=
 *          cols") when the update applies and the metric does not have d columns (or has fewer than d
 *          rows); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_update_likelihood_metric(long double* metric, size_t rows,
                                                                         size_t cols, const long double* old_beta,
                                                                         const long double* beta,
                                                                         const long double* old_score,
                                                                         const long double* score, size_t d);

/** @brief Safeguarded quasi-Newton maximization from @p parameters (updated in place to the best
 *  iterate): backtracking on an Armijo condition, two restarts with an identity metric, at most
 *  @p max_iterations accepted steps, convergence when the score max-norm is at most @p tolerance.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or the first error of a callback. */
DATAMUNGE_C_API datamunge_status datamunge_stats_maximize_likelihood(long double* parameters, size_t d,
                                                                    size_t max_iterations, long double tolerance,
                                                                    const datamunge_stats_LikelihoodObjective* objective,
                                                                    datamunge_stats_LikelihoodStatus* status);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LIKELIHOOD_BFGS_H */
