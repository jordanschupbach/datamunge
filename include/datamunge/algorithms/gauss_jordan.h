/** @file gauss_jordan.h
 *  @brief Checked Gauss-Jordan reduction with partial pivoting over the augmented
 *         [A | I | b] blocks, with work counters, optional actual-time snapshots and an
 *         independent widened inverse-residual diagnostic.
 *
 *  Matrices are passed as row views (row pointers plus row widths) so that shape, finiteness
 *  and RHS checks run in the documented order; results are row-major n x n blocks.
 *
 *  C++: datamunge/algorithms/gauss_jordan.hpp wraps this API (gauss_jordan_trace_entries,
 *  gauss_jordan_solve, gauss_jordan_trace, inverse_residual_summary) and the legacy
 *  gauss_jordan() of linear_solvers.hpp.
 *
 *  Reference: Peters and Wilkinson (1975), On the Stability of Gauss-Jordan Elimination with
 *  Pivoting, Communications of the ACM 18(1), 20-24.
 */
#ifndef DATAMUNGE_ALGORITHMS_GAUSS_JORDAN_H
#define DATAMUNGE_ALGORITHMS_GAUSS_JORDAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Completed work counters (C++ GaussJordanWork). */
typedef struct datamunge_algorithms_GaussJordanWork {
  size_t identity_diagonal_writes; /**< Initial identity diagonal assignments. */
  size_t pivot_comparisons;        /**< Strict absolute-value candidate comparisons. */
  size_t row_swaps;                /**< Nontrivial accepted pivot interchanges. */
  size_t normalizations;           /**< Completed pivot-row normalizations. */
  size_t eliminations;             /**< Completed updates of other rows. */
  size_t a_divisions;              /**< Divisions in the coefficient block. */
  size_t transform_divisions;      /**< Divisions in the transformation block. */
  size_t rhs_divisions;            /**< Pivot-row RHS divisions. */
  size_t a_updates;                /**< Coefficient multiply-subtract assignments. */
  size_t transform_updates;        /**< Transformation multiply-subtract assignments. */
  size_t rhs_updates;              /**< RHS multiply-subtract assignments. */
} datamunge_algorithms_GaussJordanWork;

/** @brief Result and final state of one reduction. Release with datamunge_algorithms_GaussJordanRun_free(). */
typedef struct datamunge_algorithms_GaussJordanRun {
  size_t n;                                /**< System order. */
  bool solved;                             /**< Whether every pivot passed the cutoff. */
  double* x;                               /**< Solution (n values; NULL unless solved and n > 0). */
  double* inverse;                         /**< Inverse (n x n; NULL unless solved and n > 0). */
  double* reduced;                         /**< Final coefficient block (n x n). */
  double* rhs;                             /**< Final transformed RHS (n). */
  size_t* row_order;                       /**< Current-to-original row IDs (n). */
  datamunge_algorithms_GaussJordanWork work; /**< Work counters. */
  size_t accepted_pivots;                  /**< Pivots accepted (n on success). */
  double cutoff;                           /**< Absolute pivot cutoff used. */
  double max_clear_factor;                 /**< Largest |f| used to clear another row. */
} datamunge_algorithms_GaussJordanRun;

/** @brief One actual-time snapshot; its arrays point into the owning trace. */
typedef struct datamunge_algorithms_GaussJordanEvent {
  const char* kind;         /**< "pivot", "normalize", "eliminate" or "reject" (static string). */
  size_t column;            /**< Pivot column. */
  size_t row;               /**< Selected, normalized or updated row. */
  double value;             /**< Pivot, divisor or raw clearing factor. */
  const double* matrix;     /**< Coefficient block (n x n). */
  const double* transform;  /**< Transformation block (n x n). */
  const double* rhs;        /**< Transformed RHS (n). */
  const size_t* row_order;  /**< Row-interchange IDs (n). */
} datamunge_algorithms_GaussJordanEvent;

/** @brief Input copy, run and snapshots. Release with datamunge_algorithms_GaussJordanTrace_free(). */
typedef struct datamunge_algorithms_GaussJordanTrace {
  size_t n;                                   /**< System order. */
  double* input;                              /**< Original coefficients (n x n). */
  double* rhs;                                /**< Original RHS (n). */
  datamunge_algorithms_GaussJordanRun run;    /**< Result of the same execution. */
  datamunge_algorithms_GaussJordanEvent* events; /**< Snapshots in order. */
  size_t event_count;                         /**< Number of snapshots. */
  size_t captured_entries;                    /**< Retained entries in documented units. */
  double* snapshot_values;                    /**< Storage behind the events' double arrays. */
  size_t* snapshot_orders;                    /**< Storage behind the events' row orders. */
} datamunge_algorithms_GaussJordanTrace;

/** @brief Widened residual products of a candidate inverse.
 *  Release with datamunge_algorithms_InverseResidualSummary_free(). */
typedef struct datamunge_algorithms_InverseResidualSummary {
  size_t n;                   /**< Order. */
  long double* left_product;  /**< A V (n x n). */
  long double* right_product; /**< V A (n x n). */
  long double left_error_inf;  /**< ||A V - I||_inf. */
  long double right_error_inf; /**< ||V A - I||_inf. */
  long double a_inf;           /**< ||A||_inf. */
  long double candidate_inf;   /**< ||V||_inf. */
  long double norm_product;    /**< ||A||_inf ||V||_inf. */
} datamunge_algorithms_InverseResidualSummary;

/** @brief Releases a run's arrays and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_GaussJordanRun_free(datamunge_algorithms_GaussJordanRun* run);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GaussJordanTrace_free(datamunge_algorithms_GaussJordanTrace* trace);
/** @brief Releases a summary and zeroes it (NULL is ignored). @param s The summary. */
DATAMUNGE_C_API void datamunge_algorithms_InverseResidualSummary_free(datamunge_algorithms_InverseResidualSummary* s);

/** @brief Retained-entry bound of a whole order-@p n trace.
 *  @param n Order.  @param out Receives the bound.
 *  @return DATAMUNGE_LENGTH_ERROR ("Gauss-Jordan dimensions", "Gauss-Jordan count product",
 *          "Gauss-Jordan count sum", "Gauss-Jordan event capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_jordan_trace_entries(size_t n, size_t* out);

/** @brief Solves A x = b and inverts A by Gauss-Jordan reduction.
 *  @param rows Coefficient rows.  @param widths Their widths.  @param n Number of rows.
 *  @param b RHS.  @param b_size Its length.  @param cutoff Positive finite absolute pivot cutoff
 *         (C++ default 1e-12; equality accepted).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Gauss-Jordan RHS length", "Gauss-Jordan square shape",
 *          "Gauss-Jordan finite coefficients", "Gauss-Jordan finite RHS", "Gauss-Jordan positive
 *          finite cutoff"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW ("Gauss-Jordan nonfinite
 *          stored arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_jordan_solve(const double* const* rows, const size_t* widths,
                                                                         size_t n, const double* b, size_t b_size,
                                                                         double cutoff,
                                                                         datamunge_algorithms_GaussJordanRun* out);

/** @brief The same reduction, keeping a snapshot at every pivot, normalization, elimination
 *         and rejection.
 *  @param rows Coefficient rows.  @param widths Their widths.  @param n Number of rows.
 *  @param b RHS.  @param b_size Its length.
 *  @param max_entries Whole-history quota (zero disables; C++ default 1000000).
 *  @param cutoff Pivot cutoff.  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_gauss_jordan_solve(), plus DATAMUNGE_LENGTH_ERROR
 *          "Gauss-Jordan whole history quota". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_jordan_trace(const double* const* rows, const size_t* widths,
                                                                         size_t n, const double* b, size_t b_size,
                                                                         size_t max_entries, double cutoff,
                                                                         datamunge_algorithms_GaussJordanTrace* out);

/** @brief Widened A V and V A products with infinity-norm residuals.
 *  @param a_rows Rows of A.  @param a_widths Their widths.  @param a_n Rows of A.
 *  @param v_rows Rows of the candidate V.  @param v_widths Their widths.  @param v_n Rows of V.
 *  @param max_entries Product-entry quota (zero disables; C++ default 1000000).
 *  @param out Receives the summary (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Inverse candidate order", "Gauss-Jordan square shape",
 *          "Gauss-Jordan finite coefficients"); DATAMUNGE_LENGTH_ERROR ("Inverse product
 *          dimensions", "Inverse product quota", ...); DATAMUNGE_OVERFLOW ("Inverse diagnostic
 *          arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_inverse_residual_summary(
    const double* const* a_rows, const size_t* a_widths, size_t a_n, const double* const* v_rows,
    const size_t* v_widths, size_t v_n, size_t max_entries, datamunge_algorithms_InverseResidualSummary* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAUSS_JORDAN_H */
