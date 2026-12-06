/** @file hungarian_analysis.h
 *  @brief Assignment fixtures, numerical primal-dual diagnostics, and matching diagrams. */
#ifndef DATAMUNGE_ALGORITHMS_HUNGARIAN_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HUNGARIAN_ANALYSIS_H

#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Borrow the original three-worker assignment fixture.
 *  @return Read-only 3 by 3 row-major matrix with static lifetime. */
DATAMUNGE_C_API datamunge_cmat_f64 datamunge_algorithms_assignment_example_costs(void);

/** @brief Allocate the diagonal or all-tied square work control.
 *  @param n Positive dimension.
 *  @param all_tied True for all zeros; false for zero diagonal and one elsewhere.
 *  @param max_cells Complete cell cap, or zero to disable it.
 *  @param out Receives n*n row-major entries, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_assignment_work_costs(size_t n, bool all_tied, size_t max_cells, double** out);

/** @brief Borrow the recorded assignment and duals of a candidate solution. */
typedef struct datamunge_algorithms_AssignmentCandidate {
  datamunge_cvec_sz  assignment;        /**< Selected column of each row. */
  datamunge_cvec_f64 row_potentials;    /**< Recorded row potentials. */
  datamunge_cvec_f64 column_potentials; /**< Recorded column potentials. */
  double             cost;              /**< Reported cost, checked only for finiteness. */
} datamunge_algorithms_AssignmentCandidate;

/** @brief Numerical primal-dual comparisons without an acceptance tolerance. */
typedef struct datamunge_algorithms_AssignmentDiagnostics {
  double primal;                   /**< Recomputed cost along selected edges. */
  double dual;                     /**< Sum of both sets of potentials. */
  double gap;                      /**< Primal minus dual. */
  double minimum_slack;            /**< Minimum reduced cost over all pairs. */
  double maximum_matched_residual; /**< Largest absolute reduced cost on selected edges. */
} datamunge_algorithms_AssignmentDiagnostics;

/** @brief Validate a candidate and compute diagnostics in widened precision.
 *  @param costs Finite borrowed rows of the complete square cost matrix.
 *  @param n Number of rows, positive.
 *  @param candidate Borrowed permutation and potentials of matching dimension.
 *  @param out Receives the finite diagnostics.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_assignment_diagnostics(
    const datamunge_cvec_f64*                   costs,
    size_t                                      n,
    datamunge_algorithms_AssignmentCandidate    candidate,
    datamunge_algorithms_AssignmentDiagnostics* out);

/** @brief Draw the actual supplied matching after checking the display budget and diagnostics.
 *  @param costs Finite borrowed rows of the complete square matrix.
 *  @param n Number of rows, positive.
 *  @param candidate Borrowed assignment and potentials.
 *  @param max_rows Complete display cap, or zero to disable.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_assignment_diagram(
    const datamunge_cvec_f64*                costs,
    size_t                                   n,
    datamunge_algorithms_AssignmentCandidate candidate,
    size_t                                   max_rows,
    datamunge_plot_Diagram**                 out);

DATAMUNGE_C_END
#endif
