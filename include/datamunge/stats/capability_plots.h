/** @file capability_plots.h
 *  @brief Process-capability display: a histogram with the normal curves and specification
 *         limits, and a panel of the capability indices with their intervals.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument, "plot_process_capability: need at
 *  least one specification limit"), the errors of datamunge_stats_process_capability(), plot
 *  verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/capability_plots.hpp (plot_process_capability(), which lays the two
 *  panels out side by side in an RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CAPABILITY_PLOTS_H
#define DATAMUNGE_STATS_CAPABILITY_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/process_capability.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Draws the two panels of the C++ plot_process_capability() figure.
 *  @param histogram Builder of the histogram panel (normally an empty plot).
 *  @param indices Builder of the index panel (normally an empty plot).
 *  @param values Measurements, subgroup after subgroup.
 *  @param group_sizes Size of each subgroup.  @param group_count Number of subgroups.
 *  @param options Specification limits and capability options.
 *  @param x_label Measurement axis label (empty: "Measurement").
 *  @param benchmark Index benchmark (red line).
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_process_capability(
    datamunge_plot_PlotBuilder* histogram, datamunge_plot_PlotBuilder* indices, const double* values,
    const size_t* group_sizes, size_t group_count, const datamunge_stats_CapabilityOptions* options,
    datamunge_text x_label, double benchmark);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CAPABILITY_PLOTS_H */
