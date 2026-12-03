/** @file rd_plots.h
 *  @brief Regression-discontinuity figures in C: binned means with local polynomial fits and a
 *         bandwidth-sensitivity panel, and the running-variable density, written into plot
 *         builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages and those of
 *  datamunge_causal_regression_discontinuity(), DATAMUNGE_RUNTIME_ERROR ("plot_rd: singular local
 *  fit"), DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/causal/rd_plots.hpp (`plot_rd()`, which arranges the panels in an `RLayout`,
 *  and `plot_rd_density()`).
 */
#ifndef DATAMUNGE_CAUSAL_RD_PLOTS_H
#define DATAMUNGE_CAUSAL_RD_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/causal/rdd.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Regression-discontinuity panels: binned means on each side of the cutoff, the local
 *         polynomial fits of regression_discontinuity() within the bandwidth, and the jump; with
 *         bandwidth scales, a second panel of the conventional estimate and robust interval at
 *         each scaled bandwidth.
 *  @param main Receives the main panel.
 *  @param sensitivity Receives the sensitivity panel (unused, may be NULL, when @p nscales is 0).
 *  @param outcome Outcome of each observation.
 *  @param noutcome Its length.
 *  @param running Running variable of each observation.
 *  @param n Its length.
 *  @param options Estimation options (a sharp design).
 *  @param bins Bins per side (at least 1).
 *  @param scales Multiples of the selected bandwidth (positive).
 *  @param nscales Their number (0: no sensitivity panel).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_rd: need at least one bin per side",
 *          "plot_rd: bandwidth scales must be positive", or an estimation error),
 *          DATAMUNGE_RUNTIME_ERROR ("plot_rd: singular local fit"), DATAMUNGE_NO_MEMORY, or a
 *          verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_rd(datamunge_plot_PlotBuilder* main,
                                                          datamunge_plot_PlotBuilder* sensitivity,
                                                          const double* outcome, size_t noutcome,
                                                          const double* running, size_t n,
                                                          const datamunge_causal_RdOptions* options, size_t bins,
                                                          const double* scales, size_t nscales);

/** @brief Running-variable density plot of a McCrary test: the histogram, a local linear fit of
 *         the bin heights on each side (triangular kernel at the test's bandwidth) and the jump.
 *  @param p The plot to write into.
 *  @param test The test (bin_count is the number of bin centres).
 *  @param nheights Number of bin heights in test->bin_heights.
 *  @param cutoff The cutoff.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_rd_density: the test has no bins"),
 *          DATAMUNGE_RUNTIME_ERROR ("plot_rd: singular local fit"), DATAMUNGE_NO_MEMORY, or a
 *          verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_rd_density(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_causal_RdDensityTest* test,
                                                                  size_t nheights, double cutoff);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_RD_PLOTS_H */
