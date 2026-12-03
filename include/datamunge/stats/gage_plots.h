/** @file gage_plots.h
 *  @brief Gage R&R display: components of variation, measurements by part and by operator, and
 *         the operator-by-part interaction.
 *
 *  Errors: the errors of datamunge_stats_gage_rr(), DATAMUNGE_INVALID_ARGUMENT
 *  (std::invalid_argument, "plot_gage_rr: one name per operator"), plot verb errors,
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/gage_plots.hpp (plot_gage_rr(), which lays the four panels out in a
 *  2 x 2 RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_GAGE_PLOTS_H
#define DATAMUNGE_STATS_GAGE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/gage_rr.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Draws the four panels of the C++ plot_gage_rr() figure.
 *  @param components Builder of the components-of-variation panel (normally an empty plot).
 *  @param by_part Builder of the measurements-by-part panel.
 *  @param by_operator Builder of the measurements-by-operator panel.
 *  @param interaction Builder of the interaction panel.
 *  @param values Measurements ordered part, operator, replicate (as datamunge_stats_gage_rr()).
 *  @param n Number of measurements.
 *  @param parts Number of parts.  @param operators Number of operators.
 *  @param replicates Replicates per part and operator.
 *  @param options Study options.
 *  @param operator_names One name per operator, or none (n_names 0: "Operator A", ...).
 *  @param n_names Number of names.
 *  @param units Measurement axis label (empty: "Measurement").
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gage_rr(
    datamunge_plot_PlotBuilder* components, datamunge_plot_PlotBuilder* by_part,
    datamunge_plot_PlotBuilder* by_operator, datamunge_plot_PlotBuilder* interaction, const double* values, size_t n,
    size_t parts, size_t operators, size_t replicates, const datamunge_stats_GageOptions* options,
    const datamunge_text* operator_names, size_t n_names, datamunge_text units);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GAGE_PLOTS_H */
