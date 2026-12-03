/** @file levinson.h
 *  @brief Levinson-Durbin recursion for symmetric Toeplitz systems T x = b.
 *
 *  T is defined by its first row; the recursion grows leading-prefix solutions and stops at an
 *  exact-zero denominator. Also a dense matrix builder and a long-double residual observer.
 *
 *  C++: datamunge/algorithms/levinson.hpp wraps this API (datamunge::algorithms::levinson_solve,
 *  levinson_analyze, levinson_trace, symmetric_toeplitz_matrix, levinson_residual).
 *
 *  Reference: N. Levinson (1947), The Wiener RMS error criterion in filter design and prediction,
 *  Journal of Mathematics and Physics 25, 261-278.
 */
#ifndef DATAMUNGE_ALGORITHMS_LEVINSON_H
#define DATAMUNGE_ALGORITHMS_LEVINSON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_algorithms_LevinsonWork {
  size_t completed_orders; /**< Completed leading solves (order 1 included). */
  size_t dot_products;     /**< Multiply-add terms, three per index. */
  size_t vector_updates;   /**< New forward/backward/solution entries. */
} datamunge_algorithms_LevinsonWork;

/** @brief Result. Release with datamunge_algorithms_LevinsonAnalysis_free(). */
typedef struct datamunge_algorithms_LevinsonAnalysis {
  double* solution;                       /**< Last completed prefix solution (library-allocated). */
  size_t solution_size;                   /**< Its length. */
  bool solved;                            /**< Whether every order completed (true for empty input). */
  size_t breakdown_order;                 /**< First failed order, 0 if complete. */
  datamunge_algorithms_LevinsonWork work; /**< Counters. */
} datamunge_algorithms_LevinsonAnalysis;

/** @brief One extension attempt. */
typedef struct datamunge_algorithms_LevinsonAttempt {
  size_t order;          /**< Target order (at least 2). */
  double forward_error;  /**< sum row[s-i] forward[i]. */
  double backward_error; /**< sum row[i+1] backward[i]. */
  double solution_error; /**< sum row[s-i] solution[i]. */
  double denominator;    /**< 1 - backward_error forward_error. */
} datamunge_algorithms_LevinsonAttempt;

/** @brief Recursion record. Release with datamunge_algorithms_LevinsonTrace_free().
 *
 *  Completed state k (0-based) has order k + 1; its vectors start at offset k (k + 1) / 2 of
 *  forward, backward and solution. */
typedef struct datamunge_algorithms_LevinsonTrace {
  datamunge_algorithms_LevinsonAttempt* attempts; /**< Extension attempts in order. */
  size_t attempt_count;                           /**< Number of attempts. */
  size_t state_count;                             /**< Completed states. */
  double* forward;                                /**< Concatenated forward vectors. */
  double* backward;                               /**< Concatenated backward vectors. */
  double* solution;                               /**< Concatenated prefix solutions. */
  datamunge_algorithms_LevinsonAnalysis analysis; /**< Result. */
  size_t captured_entries;                        /**< Input, state, coordinate and attempt records. */
} datamunge_algorithms_LevinsonTrace;

/** @brief Residual of a candidate solution in long double. */
typedef struct datamunge_algorithms_LevinsonResidual {
  long double infinity_norm;  /**< max |T x - b|. */
  long double backward_error; /**< Norm / (|T| |x| + |b|), 0 if that is 0. */
} datamunge_algorithms_LevinsonResidual;

/** @brief Runs the recursion.
 *  @param first_row Toeplitz first row.
 *  @param rhs Right-hand side.
 *  @param n Length of both.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Levinson finite input required"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW ("Levinson nonfinite recurrence arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levinson_analyze(const double* first_row, const double* rhs,
                                                                       size_t n,
                                                                       datamunge_algorithms_LevinsonAnalysis* out);

/** @brief Solves T x = b.
 *  @param first_row Toeplitz first row.
 *  @param rhs Right-hand side.
 *  @param n Length.
 *  @param x Caller buffer for n values.
 *  @return As datamunge_algorithms_levinson_analyze(), plus DATAMUNGE_DOMAIN_ERROR ("Levinson exact-zero
 *          leading-block breakdown"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levinson_solve(const double* first_row, const double* rhs,
                                                                     size_t n, double* x);

/** @brief Runs the recursion recording attempts and states.
 *  @param first_row Toeplitz first row.
 *  @param rhs Right-hand side.
 *  @param n Length.
 *  @param max_entries Conservative record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_levinson_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Levinson conservative complete
 *          quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levinson_trace(const double* first_row, const double* rhs,
                                                                     size_t n, size_t max_entries,
                                                                     datamunge_algorithms_LevinsonTrace* out);

/** @brief Builds the dense n x n matrix (row-major).
 *  @param first_row First row.
 *  @param n Length.
 *  @param out Receives the library-allocated matrix (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("Toeplitz matrix geometry");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symmetric_toeplitz_matrix(const double* first_row, size_t n,
                                                                                double** out);

/** @brief Residual of @p x for T x = b.
 *  @param first_row First row.
 *  @param rhs Right-hand side.
 *  @param x Candidate solution.
 *  @param n Length of all three.
 *  @param out Receives the residual.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW ("Toeplitz widened residual range", "Toeplitz
 *          widened residual norm range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_levinson_residual(const double* first_row, const double* rhs,
                                                                        const double* x, size_t n,
                                                                        datamunge_algorithms_LevinsonResidual* out);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LevinsonAnalysis_free(datamunge_algorithms_LevinsonAnalysis* analysis);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LevinsonTrace_free(datamunge_algorithms_LevinsonTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LEVINSON_H */
