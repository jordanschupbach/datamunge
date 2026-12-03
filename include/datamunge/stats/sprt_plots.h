/** @file sprt_plots.h
 *  @brief Sequential probability ratio test path plot in C, written into a plot builder.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages and those of
 *  datamunge_stats_SequentialProbabilityRatioTest_init(), DATAMUNGE_NO_MEMORY; plot verb errors
 *  pass through.
 *
 *  C++: datamunge/stats/sprt_plots.hpp (`plot_sprt()`).
 */
#ifndef DATAMUNGE_STATS_SPRT_PLOTS_H
#define DATAMUNGE_STATS_SPRT_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Cumulative log likelihood ratio paths of Wald's SPRT with its two boundaries; each path
 *         stops at its first boundary crossing. The first path is drawn in ink on top, the others
 *         in light grey; stopping points are marked red (accept H1) or blue (accept H0).
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param alpha Type I error of the design.
 *  @param beta Type II error of the design.
 *  @param increments One view per path of its log likelihood ratio increments.
 *  @param npaths Number of paths.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (bad alpha or beta, "plot_sprt: need at least
 *          one path", "plot_sprt: NaN increment"), DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_sprt(datamunge_plot_PlotBuilder* p, double alpha, double beta,
                                                           const datamunge_cvec_f64* increments, size_t npaths);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPRT_PLOTS_H */
