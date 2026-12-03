/** @file likelihood_newton.h
 *  @brief Private safeguarded Newton / Fisher-scoring maximization of a log likelihood in long
 *         double.
 *  Library-internal (not installed). C++: likelihood_newton.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_LIKELIHOOD_NEWTON_H
#define DATAMUNGE_STATS_LIKELIHOOD_NEWTON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping reason of datamunge_stats_maximize_likelihood_newton(). */
typedef enum datamunge_stats_NewtonStatus {
  DATAMUNGE_STATS_NEWTON_CONVERGED = 0,         /**< The step effect reached the tolerance. */
  DATAMUNGE_STATS_NEWTON_ITERATION_LIMIT = 1,   /**< The iteration limit was reached. */
  DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE = 2, /**< Non-finite step, failed factor or no acceptable step. */
  DATAMUNGE_STATS_NEWTON_SEPARATED = 3          /**< The step effect reported a recession direction. */
} datamunge_stats_NewtonStatus;

/** @brief Likelihood callbacks. The caller keeps two evaluation slots: 0 (current iterate) and
 *  1 (trial). */
typedef struct datamunge_stats_NewtonObjective {
  /** @brief Evaluates at @p beta (@p d values) into @p slot and exposes the result: the log
   *  likelihood in @p value, the score in (@p score, @p score_size) and the lower triangle of the
   *  information in @p info. The pointers stay valid until the slot is evaluated again or
   *  accept() moves it. */
  datamunge_status (*evaluate)(void* user, const long double* beta, size_t d, int slot, long double* value,
                               const long double** score, size_t* score_size, datamunge_cmat_ld* info);
  /** @brief The trial in slot 1 was accepted: it becomes the current iterate (slot 0). */
  datamunge_status (*accept)(void* user);
  /** @brief Measures a Newton @p step (@p n values): its largest predictor change in
   *  @p maximum and, when nonzero in @p separates, a recession direction. */
  datamunge_status (*step_effect)(void* user, const long double* step, size_t n, long double* maximum,
                                  int* separates);
  void* user; /**< Passed to the callbacks. */
} datamunge_stats_NewtonObjective;

/** @brief Result of datamunge_stats_maximize_likelihood_newton(). */
typedef struct datamunge_stats_NewtonFit {
  int found;                           /**< Zero when the starting information is unusable (no fit). */
  long double value;                   /**< Log likelihood at the final iterate (slot 0). */
  long double null_value;              /**< Log likelihood at the start. */
  long double* factor;                 /**< factor_size x factor_size row-major Cholesky factor of the final
                                            information (library-allocated; partial when !factor_ok). */
  size_t factor_size;                  /**< Order of the factor. */
  int factor_ok;                       /**< Nonzero when the final information was positive definite. */
  size_t iterations;                   /**< Accepted updates. */
  datamunge_stats_NewtonStatus status; /**< Stopping reason. */
} datamunge_stats_NewtonFit;

/** @brief Releases the factor of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_NewtonFit_clear(datamunge_stats_NewtonFit* fit);

/** @brief Safeguarded Newton maximization from @p beta (@p d values, updated in place to the final
 *         iterate). Steps are halved up to 64 times from a 5-unit cap until a sufficient-increase
 *         test passes; near roundoff a trial must also decrease the information-weighted score norm.
 *  @param allow_separated  Nonzero when the caller's status has a Separated value (otherwise
 *                          the separation flag of step_effect is ignored).
 *  @return DATAMUNGE_OK (with @p out->found zero when the starting value is not finite, the
 *          starting score/information do not have d entries, or the starting factor fails or is
 *          ill-conditioned); DATAMUNGE_INVALID_ARGUMENT ("cholesky: matrix must be square",
 *          "CholeskyDecomposition::solve: b size mismatch", "maximize_likelihood: information has
 *          fewer rows than coefficients"); DATAMUNGE_NO_MEMORY; or the first error of a callback. */
DATAMUNGE_C_API datamunge_status datamunge_stats_maximize_likelihood_newton(long double* beta, size_t d,
                                                                           size_t max_iterations, double tolerance,
                                                                           int allow_separated,
                                                                           const datamunge_stats_NewtonObjective* objective,
                                                                           datamunge_stats_NewtonFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LIKELIHOOD_NEWTON_H */
