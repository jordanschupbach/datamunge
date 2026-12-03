/** @file power_plots.h
 *  @brief Power curves and power contour map in C, written into two plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages,
 *  DATAMUNGE_NO_MEMORY, the callback's status, or a plot verb's error.
 *
 *  C++: datamunge/stats/power_plots.hpp (`plot_power()`, which takes a `std::function` and puts
 *  the two panels side by side in an `RLayout`).
 */
#ifndef DATAMUNGE_STATS_POWER_PLOTS_H
#define DATAMUNGE_STATS_POWER_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Power of a test at an effect size and a sample size.
 *  @param effect The effect size.
 *  @param n The sample size.
 *  @param out Receives the power (must lie in [0, 1]).
 *  @param user The caller's pointer.
 *  @return DATAMUNGE_OK, or an error status that stops the plot. */
typedef datamunge_status (*datamunge_stats_PowerFunction)(double effect, size_t n, double* out, void* user);

/** @brief Power curves (power against effect, one curve per sample size, darker for larger n,
 *         labelled where each first reaches 0.95, with the target as a red line) and a power map
 *         over a grid of at most 61 integer sample sizes and 50 effects (viridis image with
 *         contours at 0.5, the target in red, and 0.95).
 *  @param curves Receives the curve panel.
 *  @param map Receives the map panel.
 *  @param power The power function, called on the 120-point effect grid for each sample size,
 *         then on the map grid (sample size outer, effect inner).
 *  @param user Passed to @p power.
 *  @param effects Effect sizes; only the first and last (the range) are used.
 *  @param neffects Their number.
 *  @param sample_sizes Sample sizes, one curve each.
 *  @param nsizes Their number.
 *  @param target Target power, in (0, 1).
 *  @param effect_label Label of the effect axis.
 *  @param n_label Label of the sample-size axis of the map.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_power: effects must be increasing with
 *          at least two values", "plot_power: sample sizes must be increasing with at least two
 *          values", "plot_power: target must lie in (0, 1)", "plot_power: power must lie in
 *          [0, 1]"), the callback's status, DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_power(datamunge_plot_PlotBuilder* curves,
                                                            datamunge_plot_PlotBuilder* map,
                                                            datamunge_stats_PowerFunction power, void* user,
                                                            const double* effects, size_t neffects,
                                                            const size_t* sample_sizes, size_t nsizes, double target,
                                                            datamunge_text effect_label, datamunge_text n_label);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POWER_PLOTS_H */
