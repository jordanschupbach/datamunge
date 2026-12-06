/** @file heterogeneity_plots.h
 *  @brief Ranked conditional effects and subgroup forest plot panels.
 *
 *  C++: datamunge/causal/heterogeneity_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_HETEROGENEITY_PLOTS_H
#define DATAMUNGE_CAUSAL_HETEROGENEITY_PLOTS_H

#include <datamunge/causal/heterogeneity.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Populates the ranked CATE panel and, if supplied, the subgroup forest panel.
 *
 *  Equal fitted effects keep their input order. NaN fitted effects rank after numerical
 *  values. Subgroups retain their supplied order, displayed top to bottom. The plot
 *  builders copy the labels and plotted coordinates through their usual vtables.
 *  @param effects_panel Required builder for the left panel.
 *  @param subgroups_panel Builder for the right panel, unused when n_subgroups is zero.
 *  @param estimate Fitted unit-level CATE, with at least two units.
 *  @param lower Pointwise lower limits in the same order.
 *  @param upper Pointwise upper limits in the same order.
 *  @param subgroups Optional subgroup effects and intervals.
 *  @param n_subgroups Number of subgroup effects.
 *  @param ate Overall average treatment effect.
 *  @param truth Optional per-unit CATE for simulations, or an empty view.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, DATAMUNGE_INVALID_ARGUMENT for invalid
 *          inputs, or a failure from an underlying plot operation.
 *  @see datamunge_causal_best_linear_projection(), datamunge_causal_subgroup_effects()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_heterogeneous_effects(
    datamunge_plot_PlotBuilder* effects_panel, datamunge_plot_PlotBuilder* subgroups_panel,
    datamunge_cvec_f64 estimate, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper,
    const datamunge_causal_SubgroupEffect* subgroups, size_t n_subgroups, double ate, datamunge_cvec_f64 truth);

DATAMUNGE_C_END
#endif
