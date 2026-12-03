/** @file synthetic_control_plots.h
 *  @brief Synthetic-control figures in C: treated and synthetic paths, the gap, donor weights and
 *         placebo gaps, written into four plot builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) and DATAMUNGE_OUT_OF_RANGE
 *  (std::out_of_range) with the C++ messages, DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/causal/synthetic_control_plots.hpp (`plot_synthetic_control()`, which arranges
 *  the four panels in a 2 x 2 `RLayout`).
 */
#ifndef DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_PLOTS_H
#define DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/causal/synthetic_control.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The four synthetic-control panels.
 *
 *  Donor weights are listed largest first (ties in donor order); weights below 0.001 are left
 *  out. Of the placebo fits only `gap`, `period_count` and `rmspe_ratio` are read; of the treated
 *  fit `weights`, `donor_count`, `synthetic`, `gap`, `period_count`, `pre_rmspe`, `post_rmspe` and
 *  `rmspe_ratio`.
 *  @param paths Receives the treated and synthetic paths.
 *  @param gap Receives the treated-minus-synthetic gap.
 *  @param weights Receives the donor weights.
 *  @param placebos Receives the placebo gaps.
 *  @param treated_outcome Outcome path of the treated unit (T values).
 *  @param periods_count T.
 *  @param treatment_period First post-treatment row.
 *  @param result Output of synthetic_control_placebos() for the same data.
 *  @param donor_names Name of each donor (NULL / 0: "donor 1", "donor 2", ...).
 *  @param nnames Their number (0 or J).
 *  @param periods Period label of each row (NULL / 0: 1, 2, ..., T).
 *  @param nperiods Their number (0 or T).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_synthetic_control: result does not
 *          match the data", "plot_synthetic_control: one name per donor",
 *          "plot_synthetic_control: one period per row", "plot_synthetic_control: placebo does not
 *          match the data"), DATAMUNGE_OUT_OF_RANGE for an included index without a placebo,
 *          DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_synthetic_control(
    datamunge_plot_PlotBuilder* paths, datamunge_plot_PlotBuilder* gap, datamunge_plot_PlotBuilder* weights,
    datamunge_plot_PlotBuilder* placebos, const double* treated_outcome, size_t periods_count, size_t treatment_period,
    const datamunge_causal_SyntheticControlPlacebos* result, const datamunge_text* donor_names, size_t nnames,
    const double* periods, size_t nperiods);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_SYNTHETIC_CONTROL_PLOTS_H */
