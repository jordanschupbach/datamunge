/** @file acceptance_plots.h
 *  @brief Acceptance-sampling curves: operating characteristic, average outgoing quality,
 *         average total inspection and average sample number of a single plan and optionally a
 *         double plan.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument, "plot_acceptance_sampling: use the
 *  binomial or Poisson model", "plot_acceptance_sampling: lot size smaller than the sample",
 *  "plot_acceptance_sampling: maximum quality must be positive"), the errors of the
 *  acceptance-sampling functions, plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/acceptance_plots.hpp (AcceptancePlotOptions, plot_acceptance_sampling(),
 *  which lays the four panels out in a 2 x 2 RLayout) wraps this API.
 */
#ifndef DATAMUNGE_STATS_ACCEPTANCE_PLOTS_H
#define DATAMUNGE_STATS_ACCEPTANCE_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/acceptance_sampling.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of the acceptance-sampling figure (C++ AcceptancePlotOptions). */
typedef struct datamunge_stats_AcceptancePlotOptions {
  size_t lot_size;                     /**< Lot size N for AOQ and ATI (1000). */
  double aql;                          /**< Producer's quality level (NaN: not marked). */
  double producer_risk;                /**< Alpha marked at the AQL (0.05). */
  double rql;                          /**< Consumer's quality level (NaN: not marked). */
  double consumer_risk;                /**< Beta marked at the RQL (0.10). */
  double max_quality;                  /**< Right end of the quality axis (NaN: where P(accept) < 1%). */
  datamunge_stats_SamplingModel model; /**< Binomial or Poisson. */
} datamunge_stats_AcceptancePlotOptions;

/** @brief Draws the four panels of the C++ plot_acceptance_sampling() figure.
 *  @param oc Builder of the operating-characteristic panel (normally an empty plot).
 *  @param aoq Builder of the average-outgoing-quality panel.
 *  @param ati Builder of the average-total-inspection panel.
 *  @param asn Builder of the average-sample-number panel.
 *  @param single The single plan.
 *  @param double_plan A double plan to compare, or NULL.
 *  @param options Figure options.
 *  @return DATAMUNGE_OK or an error from the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_acceptance_sampling(
    datamunge_plot_PlotBuilder* oc, datamunge_plot_PlotBuilder* aoq, datamunge_plot_PlotBuilder* ati,
    datamunge_plot_PlotBuilder* asn, datamunge_stats_AttributePlan single,
    const datamunge_stats_DoublePlan* double_plan, const datamunge_stats_AcceptancePlotOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ACCEPTANCE_PLOTS_H */
