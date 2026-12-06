/** @file itp_analysis.h
 *  @brief Actual ITP stage diagrams and comparison plots on a callback-count axis. */
#ifndef DATAMUNGE_ALGORITHMS_ITP_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_ITP_ANALYSIS_H

#include <datamunge/algorithms/itp.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Draw the interpolation, truncation, and projection of one checked actual trial.
 *  @param step Borrowed projection trial, or NULL for an absent step.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itp_stage_diagram(
    const datamunge_algorithms_ItpStep* step,
    datamunge_plot_Diagram**            out);

/** @brief Before-evaluation bracket and actual callback value. */
typedef struct datamunge_algorithms_ItpComparisonPoint {
  double lower; /**< Pre-evaluation lower endpoint. */
  double upper; /**< Pre-evaluation upper endpoint. */
  double value; /**< Actual callback value at the candidate. */
} datamunge_algorithms_ItpComparisonPoint;

/** @brief Read one scalar record from an actual solver history.
 *  @param context Caller context.
 *  @param bisection False for ITP, true for bisection.
 *  @param index Zero-based candidate index.
 *  @return Actual scalar record. */
typedef datamunge_algorithms_ItpComparisonPoint (
    *datamunge_algorithms_ItpComparisonRead)(const void* context, bool bisection, size_t index);

/** @brief Compare real ITP/bisection residuals or half-widths against actual callback counts.
 *  @param itp_count Number of recorded ITP candidates.
 *  @param itp_evaluations Recorded ITP callback count.
 *  @param bisection_count Number of recorded bisection candidates.
 *  @param bisection_evaluations Recorded bisection callback count.
 *  @param residual Plot absolute residual if true, half-width otherwise.
 *  @param floor Finite positive display floor before applying log10.
 *  @param max_points Complete point cap, or zero to disable.
 *  @param read Callback supplying the original scalar data once per displayed point.
 *  @param context Caller context passed to read.
 *  @param plot Empty scene builder; builder failure may leave already added layers.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_OVERFLOW, DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_itp_bisection_plot(
    size_t                                 itp_count,
    size_t                                 itp_evaluations,
    size_t                                 bisection_count,
    size_t                                 bisection_evaluations,
    bool                                   residual,
    double                                 floor,
    size_t                                 max_points,
    datamunge_algorithms_ItpComparisonRead read,
    const void*                            context,
    datamunge_plot_PlotBuilder*            plot);

DATAMUNGE_C_END
#endif
