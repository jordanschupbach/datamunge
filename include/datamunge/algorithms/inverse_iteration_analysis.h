/** @file inverse_iteration_analysis.h
 *  @brief Inverse-iteration fixtures and graphics of actual trace diagnostics. */
#ifndef DATAMUNGE_ALGORITHMS_INVERSE_ITERATION_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_INVERSE_ITERATION_ANALYSIS_H

#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Fill the original rounded-basis or exact-thirds control matrix.
 *  @param rounded Whether to use the original four-decimal basis.
 *  @param out Caller buffer for the nine row-major entries. */
DATAMUNGE_C_API void datamunge_algorithms_inverse_iteration_fixture(bool rounded, double out[9]);

/** @brief Borrowed actual state with the fields shown in a transition diagram. */
typedef struct datamunge_algorithms_InverseTransitionState {
  size_t             iteration; /**< Completed solves. */
  datamunge_cvec_f64 direction; /**< Normalized vector, including its full dimension. */
  double             value;     /**< Rayleigh estimate. */
  double             residual;  /**< Absolute residual. */
} datamunge_algorithms_InverseTransitionState;

/** @brief Build a diagram of one actual transition, without solving again.
 *  @param before Source state; NULL for an absent transition.
 *  @param after Destination state; NULL for an absent transition.
 *  @param step Destination index, strictly positive.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_inverse_iteration_diagram(
    const datamunge_algorithms_InverseTransitionState* before,
    const datamunge_algorithms_InverseTransitionState* after,
    size_t                                             step,
    datamunge_plot_Diagram**                           out);

/** @brief One recorded residual point in original units. */
typedef struct datamunge_algorithms_InverseResidualPoint {
  size_t iteration; /**< Actual completed solve count. */
  double residual;  /**< Recorded absolute residual. */
} datamunge_algorithms_InverseResidualPoint;

/** @brief Read only the scalar diagnostics needed for plotting.
 *  @param context Caller context.
 *  @param series Borrowed trace index.
 *  @param step Step index within that trace.
 *  @return Recorded iteration and residual. */
typedef datamunge_algorithms_InverseResidualPoint (
    *datamunge_algorithms_InverseResidualRead)(const void* context, size_t series, size_t step);

/** @brief Plot log10(max(residual, floor)) for each supplied trace.
 *  @param lengths Borrowed nonzero lengths of the supplied traces.
 *  @param count Number of traces.
 *  @param labels Borrowed nonempty labels in trace order.
 *  @param label_count Number of labels.
 *  @param floor Finite positive display floor.
 *  @param max_points Complete point cap; zero disables it.
 *  @param read Callback queried once per point after complete cap admission.
 *  @param context Passed to read.
 *  @param plot Empty scene builder. A builder error may leave earlier layers in place.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_inverse_iteration_residual_plot(
    const size_t*                            lengths,
    size_t                                   count,
    const datamunge_text*                    labels,
    size_t                                   label_count,
    double                                   floor,
    size_t                                   max_points,
    datamunge_algorithms_InverseResidualRead read,
    const void*                              context,
    datamunge_plot_PlotBuilder*              plot);

DATAMUNGE_C_END
#endif
