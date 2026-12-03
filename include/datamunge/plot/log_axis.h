/** @file log_axis.h
 *  @brief Decade tick marks for a logarithmic axis: plot log10 of the data and label the axis
 *         with these ticks.
 *
 *  C++: datamunge/plot/log_axis.hpp (`log10_ticks()`, `AxisTicks`).
 */
#ifndef DATAMUNGE_PLOT_LOG_AXIS_H
#define DATAMUNGE_PLOT_LOG_AXIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tick positions (log10 units) and labels (data units); library-allocated. */
typedef struct datamunge_plot_AxisTicks {
  double* positions; /**< Positions in plotted (log10) units, increasing. */
  char** labels;     /**< NUL-terminated labels, one per position. */
  size_t n;          /**< Number of ticks. */
} datamunge_plot_AxisTicks;

/** @brief Decade ticks 10^k covering [@p min_value, @p max_value], at k. Labels are plain
 *         decimals for 10^-3 ... 10^4 and "1e-5"-style otherwise; with fewer than two decades
 *         in range the ticks also include 2 x and 5 x each decade.
 *  @param min_value Smallest data value (positive).
 *  @param max_value Largest data value (>= min_value, finite).
 *  @param out Receives the ticks; release with datamunge_plot_AxisTicks_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("log10_ticks: need 0 < min <= max,
 *          finite"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_log10_ticks(double min_value, double max_value,
                                                           datamunge_plot_AxisTicks* out);

/** @brief Releases the arrays of @p t and empties it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_plot_AxisTicks_free(datamunge_plot_AxisTicks* t);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_LOG_AXIS_H */
