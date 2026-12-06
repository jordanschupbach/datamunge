/** @file hmm_plots.h
 *  @brief Native hidden Markov model transition, decoding, and trellis plots.
 *
 *  C++: datamunge/algorithms/hmm_plots.hpp. */
#ifndef DATAMUNGE_ALGORITHMS_HMM_PLOTS_H
#define DATAMUNGE_ALGORITHMS_HMM_PLOTS_H

#include <datamunge/plot/diagram.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Optional borrowed names or descriptions; an empty list selects defaults. */
typedef struct datamunge_algorithms_HMMPlotNames {
  const datamunge_text* names; /**< Array of texts. */
  size_t                count; /**< Number of texts. */
} datamunge_algorithms_HMMPlotNames;

/** @brief Draw a state circle and probability-weighted arrows for a row-stochastic model.
 *  @param transition Borrowed square matrix as strided rows.
 *  @param states Number of states and transition rows.
 *  @param names One name per state, or empty to use state indices.
 *  @param emission One description per state, or empty to omit descriptors.
 *  @param initial Initial distribution of length states, or empty to omit start arrows.
 *  @param min_probability Threshold for displaying transitions.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_state_diagram(
    const datamunge_cvec_f64*         transition,
    size_t                            states,
    datamunge_algorithms_HMMPlotNames names,
    datamunge_algorithms_HMMPlotNames emission,
    datamunge_cvec_f64                initial,
    double                            min_probability,
    datamunge_plot_Diagram**          out);

/** @brief Draw observations, decoded states, and posterior probabilities into two plot builders.
 *  @param observations Borrowed strided observations, one per step.
 *  @param posterior Borrowed posterior rows, one per step and one probability per state.
 *  @param steps Number of posterior rows.
 *  @param path Decoded state per step.
 *  @param names One name per state, or empty to use state indices.
 *  @param truth Optional true state per step.
 *  @param top Builder receiving observations and decoded states.
 *  @param bottom Builder receiving posterior lines and, if present, markers for decoding errors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error. If a builder fails, the panels may be partly written. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_hmm_decoding(
    datamunge_cvec_f64                observations,
    const datamunge_cvec_f64*         posterior,
    size_t                            steps,
    datamunge_cvec_sz                 path,
    datamunge_algorithms_HMMPlotNames names,
    datamunge_cvec_sz                 truth,
    datamunge_plot_PlotBuilder*       top,
    datamunge_plot_PlotBuilder*       bottom);

/** @brief Draw a lattice of scores, optional predecessor arrows, and an optional highlighted path.
 *  @param scores Borrowed rows of state scores.
 *  @param steps Number of rows.
 *  @param predecessor Borrowed predecessor indices. When present, row zero is ignored.
 *  @param predecessor_steps Number of predecessor rows, zero to omit those edges.
 *  @param path Borrowed highlighted state per step, or empty.
 *  @param names One name per state, or empty to use state indices.
 *  @param observations One label per step, or empty to use step indices.
 *  @param digits Nonnegative number of decimal places for displayed scores.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, DATAMUNGE_DOMAIN_ERROR
 *          for negative score precision, DATAMUNGE_NO_MEMORY, or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_trellis_diagram(
    const datamunge_cvec_f64*         scores,
    size_t                            steps,
    const datamunge_cvec_sz*          predecessor,
    size_t                            predecessor_steps,
    datamunge_cvec_sz                 path,
    datamunge_algorithms_HMMPlotNames names,
    datamunge_algorithms_HMMPlotNames observations,
    int                               digits,
    datamunge_plot_Diagram**          out);

DATAMUNGE_C_END
#endif
