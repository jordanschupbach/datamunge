/** @file gaussian_elimination.h
 *  @brief Checked Gaussian elimination with earliest-tie partial pivoting, actual-time event
 *         histories, the classical growth matrix and long-double residual summaries.
 *
 *  Matrices are given as n row pointers with their widths (every row must have exactly n
 *  entries); results are dense row-major n x n arrays.
 *
 *  C++: datamunge/algorithms/gaussian_elimination.hpp wraps this API, and also
 *  gaussian_elimination() declared in datamunge/algorithms/linear_solvers.hpp.
 */
#ifndef DATAMUNGE_ALGORITHMS_GAUSSIAN_ELIMINATION_H
#define DATAMUNGE_ALGORITHMS_GAUSSIAN_ELIMINATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Completed work counts. */
typedef struct datamunge_algorithms_GaussianEliminationWork {
  size_t pivot_comparisons;   /**< Absolute-value candidate comparisons. */
  size_t row_swaps;           /**< Pivot rows different from the current row. */
  size_t eliminations;        /**< Below-pivot row updates. */
  size_t coefficient_updates; /**< Coefficient updates. */
  size_t rhs_updates;         /**< RHS updates. */
  size_t back_products;       /**< Back-substitution multiply-subtracts. */
  size_t back_divisions;      /**< Back-substitution divisions. */
} datamunge_algorithms_GaussianEliminationWork;

/** @brief Result and final state. Release with datamunge_algorithms_GaussianEliminationRun_free(). */
typedef struct datamunge_algorithms_GaussianEliminationRun {
  bool solved;                                       /**< Whether every pivot passed the cutoff. */
  double* x;                                         /**< Solution (n values when solved, else NULL). */
  size_t n;                                          /**< Order. */
  double* upper;                                     /**< Final coefficients, n x n row-major. */
  double* rhs;                                       /**< Final transformed RHS (n). */
  size_t* row_order;                                 /**< Original row ids in current order (n). */
  datamunge_algorithms_GaussianEliminationWork work; /**< Work. */
  size_t accepted_pivots;                            /**< n on success, else the failing column. */
  double cutoff;                                     /**< Absolute pivot cutoff used. */
  double initial_max;                                /**< Largest absolute input coefficient. */
  double max_coefficient;                            /**< Largest absolute stored coefficient. */
  double max_multiplier;                             /**< Largest absolute elimination factor. */
  long double growth;                                /**< max_coefficient / initial_max (1 when zero). */
} datamunge_algorithms_GaussianEliminationRun;

/** @brief One actual-time snapshot (arrays sized by the trace's n). */
typedef struct datamunge_algorithms_GaussianEliminationEvent {
  const char* kind;  /**< "pivot", "reject", "eliminate" or "back" (static string). */
  size_t column;     /**< Pivot or back-substitution column. */
  size_t row;        /**< Selected, eliminated or solved row. */
  double value;      /**< Pivot, multiplier or solution value. */
  double* matrix;    /**< Coefficient snapshot, n x n row-major. */
  double* rhs;       /**< RHS snapshot (n). */
  double* x;         /**< Solution state (n values for "back" events, else NULL). */
  size_t x_size;     /**< 0 or n. */
  size_t* row_order; /**< Row permutation (n). */
} datamunge_algorithms_GaussianEliminationEvent;

/** @brief Input, run and every event. Release with datamunge_algorithms_GaussianEliminationTrace_free(). */
typedef struct datamunge_algorithms_GaussianEliminationTrace {
  size_t n;                                              /**< Order. */
  double* input;                                         /**< Original matrix, n x n row-major. */
  double* rhs;                                           /**< Original RHS (n). */
  datamunge_algorithms_GaussianEliminationRun run;       /**< Final run. */
  datamunge_algorithms_GaussianEliminationEvent* events; /**< Events in order. */
  size_t event_count;                                    /**< Their number. */
  size_t captured_entries;                               /**< Retained history entries. */
} datamunge_algorithms_GaussianEliminationTrace;

/** @brief Residual b - A x and normwise backward error. Release with
 *  datamunge_algorithms_GaussianResidualSummary_free(). */
typedef struct datamunge_algorithms_GaussianResidualSummary {
  long double* residual;      /**< b - A x in long double (n). */
  size_t n;                   /**< Length. */
  long double residual_inf;   /**< max |residual|. */
  long double matrix_inf;     /**< Max absolute row sum. */
  long double x_inf;          /**< max |x|. */
  long double b_inf;          /**< max |b|. */
  long double backward_error; /**< residual_inf / (matrix_inf x_inf + b_inf), 0/0 defined 0. */
} datamunge_algorithms_GaussianResidualSummary;

/** @brief Releases the arrays of @p run and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GaussianEliminationRun_free(datamunge_algorithms_GaussianEliminationRun* run);
/** @brief Releases every array of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GaussianEliminationTrace_free(
    datamunge_algorithms_GaussianEliminationTrace* trace);
/** @brief Releases the residual of @p summary and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GaussianResidualSummary_free(
    datamunge_algorithms_GaussianResidualSummary* summary);

/** @brief Upper bound of retained history entries for order @p n.
 *  @param n Order.  @param out Receives the bound.
 *  @return DATAMUNGE_LENGTH_ERROR when a count exceeds size_t or container capacity. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_elimination_trace_entries(size_t n, size_t* out);

/** @brief Legacy solve with cutoff 1e-12 (C++ gaussian_elimination in linear_solvers.hpp).
 *  @param rows Row pointers.  @param widths Row lengths.  @param n Rows.
 *  @param b RHS.  @param b_size Its length.
 *  @param solved Receives whether the system was solved.
 *  @param x Receives n values when solved (caller buffer of capacity n).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_elimination(const double* const* rows,
                                                                          const size_t* widths, size_t n,
                                                                          const double* b, size_t b_size,
                                                                          bool* solved, double* x);

/** @brief Solve with a positive finite absolute pivot cutoff, keeping the final state.
 *  @param rows Row pointers.  @param widths Row lengths.  @param n Rows.  @param b RHS.  @param b_size Its length.
 *  @param cutoff Cutoff (C++ default 1e-12).
 *  @param out Receives the run (release with datamunge_algorithms_GaussianEliminationRun_free()).
 *  @return As datamunge_algorithms_gaussian_elimination(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_elimination_solve(
    const double* const* rows, const size_t* widths, size_t n, const double* b, size_t b_size, double cutoff,
    datamunge_algorithms_GaussianEliminationRun* out);

/** @brief Solve with every pivot, rejection, elimination and back step recorded.
 *  @param rows Row pointers.  @param widths Row lengths.  @param n Rows.  @param b RHS.  @param b_size Its length.
 *  @param max_entries Whole-history quota; zero disables (C++ default 1000000).
 *  @param cutoff Cutoff.
 *  @param out Receives the trace (release with datamunge_algorithms_GaussianEliminationTrace_free()).
 *  @return As datamunge_algorithms_gaussian_elimination(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_elimination_trace(
    const double* const* rows, const size_t* widths, size_t n, const double* b, size_t b_size, size_t max_entries,
    double cutoff, datamunge_algorithms_GaussianEliminationTrace* out);

/** @brief The textbook 3 x 3 example system.
 *  @param a Receives the 9 coefficients, row-major.  @param b Receives the 3 RHS values. */
DATAMUNGE_C_API void datamunge_algorithms_gaussian_elimination_example(double a[9], double b[3]);

/** @brief Wilkinson's growth matrix (1 on the diagonal and last column, -1 below the diagonal).
 *  @param n Order.  @param max_entries Quota on n + n^2; zero disables (C++ default 1000000).
 *  @param out Receives a library-allocated n x n row-major matrix (NULL for n = 0; release with datamunge_free()).
 *  @return DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_elimination_growth_matrix(size_t n, size_t max_entries,
                                                                                        double** out);

/** @brief Residual and backward error of a candidate solution, in long double.
 *  @param rows Row pointers.  @param widths Row lengths.  @param n Rows.  @param b RHS.  @param b_size Its length.
 *  @param x Candidate.  @param x_size Its length.
 *  @param out Receives the summary (release with datamunge_algorithms_GaussianResidualSummary_free()).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_residual_summary(
    const double* const* rows, const size_t* widths, size_t n, const double* b, size_t b_size, const double* x,
    size_t x_size, datamunge_algorithms_GaussianResidualSummary* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAUSSIAN_ELIMINATION_H */
