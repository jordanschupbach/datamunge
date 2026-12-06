/** @file inverse_iteration.h
 *  @brief Checked fixed-shift inverse iteration and actual normalized iterates. */
#ifndef DATAMUNGE_ALGORITHMS_INVERSE_ITERATION_H
#define DATAMUNGE_ALGORITHMS_INVERSE_ITERATION_H

#include <datamunge/algorithms/conjugate_gradient.h>

DATAMUNGE_C_BEGIN

/** @brief Exact solve count and optional input/retained-vector ceilings. */
typedef struct datamunge_algorithms_InverseIterationOptions {
  size_t iterations;         /**< Exact number of normalized inverse solves. */
  size_t max_order;          /**< Complete order ceiling, or zero. */
  size_t max_history_values; /**< Complete retained-vector ceiling when observing, or zero. */
} datamunge_algorithms_InverseIterationOptions;

/** @brief One normalized iterate's Rayleigh value and original-matrix residuals. */
typedef struct datamunge_algorithms_InverseDiagnostics {
  double value;             /**< Actual Rayleigh quotient. */
  double residual;          /**< Euclidean norm of the residual. */
  double relative_residual; /**< Frobenius-scaled residual. */
} datamunge_algorithms_InverseDiagnostics;

/** @brief Owned fixed-shift result and actual work. */
typedef struct datamunge_algorithms_InverseIterationRun {
  double*                                 vector;      /**< Owned final normalized vector. */
  size_t                                  size;        /**< Number of entries in vector. */
  datamunge_algorithms_InverseDiagnostics diagnostics; /**< Matching numerical diagnostics. */
  size_t factorizations; /**< One for nonzero solve counts, otherwise zero. */
  size_t solves;         /**< Actual completed solves. */
} datamunge_algorithms_InverseIterationRun;

/** @brief Observe one actual inverse iterate, including the normalized start.
 *  @param user Caller context.
 *  @param iteration Number of completed solves, zero for the start.
 *  @param vector Borrowed normalized vector, valid only during the callback.
 *  @param diagnostics Matching numerical diagnostics.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_InverseIterationObserver)(
    void*                                   user,
    size_t                                  iteration,
    datamunge_cvec_f64                      vector,
    datamunge_algorithms_InverseDiagnostics diagnostics);

/** @brief Diagnose and refine an eigenpair using one extended-precision partial-pivot LU.
 *  @param matrix Borrowed finite square matrix.
 *  @param shift Finite fixed shift.
 *  @param options Exact solves and optional size limits.
 *  @param start Borrowed nonzero start or empty for equal entries.
 *  @param observe Optional actual-iterate callback, admitted before numerical work.
 *  @param user Observer context.
 *  @param out Receives owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_DOMAIN_ERROR, DATAMUNGE_OVERFLOW, DATAMUNGE_NO_MEMORY, or an observer error.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_inverse_iteration(
    datamunge_algorithms_IterativeMatrix          matrix,
    double                                        shift,
    datamunge_algorithms_InverseIterationOptions  options,
    datamunge_cvec_f64                            start,
    datamunge_algorithms_InverseIterationObserver observe,
    void*                                         user,
    datamunge_algorithms_InverseIterationRun*     out);

/** @brief Release the result's owned vector and reset the record.
 *  @param out Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_InverseIterationRun_free(
    datamunge_algorithms_InverseIterationRun* out);

/** @brief Solve with the historical double elimination and tiny-pivot regularization.
 *  @param matrix Square matrix with order rhs.size.
 *  @param rhs Borrowed right-hand side.
 *  @param out Disjoint destination of rhs.size values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eig_solve(
    datamunge_algorithms_IterativeMatrix matrix,
    datamunge_cvec_f64                   rhs,
    double*                              out);

/** @brief Compute a double matrix-vector product in the historical accumulation order.
 *  @param matrix Square matrix.
 *  @param vector Matching borrowed vector.
 *  @param out Disjoint destination of matrix.count values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eig_matvec(
    datamunge_algorithms_IterativeMatrix matrix,
    datamunge_cvec_f64                   vector,
    double*                              out);

/** @brief Apply the historical in-place double normalization with the tiny-norm cutoff.
 *  @param vector Mutable vector view.
 *  @return Norm before normalization. */
DATAMUNGE_C_API double datamunge_algorithms_eig_normalize(datamunge_vec_f64 vector);

DATAMUNGE_C_END
#endif
