/** @file group_sequential_plots.h
 *  @brief Group-sequential boundary and error-spending plots in C, written into two plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages and those of
 *  datamunge_stats_alpha_spent(), DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/stats/group_sequential_plots.hpp (`plot_group_sequential()`, which puts the
 *  two panels side by side in an `RLayout`).
 */
#ifndef DATAMUNGE_STATS_GROUP_SEQUENTIAL_PLOTS_H
#define DATAMUNGE_STATS_GROUP_SEQUENTIAL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/group_sequential.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The two panels of a futility design: efficacy and futility boundaries over the
 *         information fraction with shaded stop regions and the observed statistics (up to the
 *         first efficacy crossing), and both spending functions as proportions of their totals.
 *  @param boundaries Receives the boundary panel.
 *  @param spending Receives the spending panel.
 *  @param fractions Information fractions t_k.
 *  @param k Number of looks.
 *  @param efficacy Upper boundaries (at least k values).
 *  @param nefficacy Their number.
 *  @param futility Lower boundaries (at least k values).
 *  @param nfutility Their number.
 *  @param cumulative_alpha Alpha spent by each look (at least k values).
 *  @param ncumulative_alpha Their number.
 *  @param alpha_spending Efficacy spending function.
 *  @param beta_spending Futility spending function (its alpha is the total beta).
 *  @param inflation Maximum information relative to the fixed design.
 *  @param observed_z Observed Z statistics, one per look so far (may be NULL when @p nz is 0).
 *  @param nz Their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_group_sequential: more statistics than
 *          looks", "plot_group_sequential: NaN statistic", "plot_group_sequential: design arrays
 *          shorter than the fractions" for k = 0 or a short boundary or alpha array), a spending
 *          error, DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_group_sequential(
    datamunge_plot_PlotBuilder* boundaries, datamunge_plot_PlotBuilder* spending, const double* fractions, size_t k,
    const double* efficacy, size_t nefficacy, const double* futility, size_t nfutility, const double* cumulative_alpha,
    size_t ncumulative_alpha, const datamunge_stats_AlphaSpending* alpha_spending,
    const datamunge_stats_AlphaSpending* beta_spending, double inflation, const double* observed_z, size_t nz);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GROUP_SEQUENTIAL_PLOTS_H */
