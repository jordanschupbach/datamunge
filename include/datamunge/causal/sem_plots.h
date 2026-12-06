/** @file sem_plots.h
 *  @brief Native path diagrams of linear structural equation models.
 *
 *  C++: datamunge/causal/sem_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_SEM_PLOTS_H
#define DATAMUNGE_CAUSAL_SEM_PLOTS_H

#include <datamunge/causal/sem.h>

DATAMUNGE_C_BEGIN

/** @brief Annotates a structural graph with path coefficients and disturbance variances.
 *
 *  Path colors reflect the sign of the standardized coefficient, with width
 *  determined by its magnitude. Endogenous nodes also have disturbance arrows.
 *  @param model Fitted model.
 *  @param positions One diagram coordinate per node.
 *  @param n_positions Number of positions.
 *  @param names One label per node.
 *  @param n_names Number of labels.
 *  @param standardized Display standardized slopes and unexplained variance shares
 *                      when true, or raw slopes and residual variances otherwise.
 *  @param out Receives the diagram on success. Free it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched inputs or invalid
 *          diagram geometry, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_causal_fit_linear_sem(), datamunge_causal_LinearSEM_moments()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_sem_path(const datamunge_causal_LinearSEM* model,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* names, size_t n_names,
    bool standardized, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
