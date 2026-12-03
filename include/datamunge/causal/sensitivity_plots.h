/** @file sensitivity_plots.h
 *  @brief Sensitivity-analysis figures in C (Rosenbaum bounds against Gamma, E-value contours),
 *         written into a plot builder.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages and those of
 *  datamunge_causal_e_value(), DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/causal/sensitivity_plots.hpp (`plot_rosenbaum()`, `plot_evalue()`).
 */
#ifndef DATAMUNGE_CAUSAL_SENSITIVITY_PLOTS_H
#define DATAMUNGE_CAUSAL_SENSITIVITY_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/causal/rosenbaum.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rosenbaum sensitivity plot: the band between the lower and upper one-sided p-value
 *         bounds against Gamma, the level alpha in red, and the (linearly interpolated) Gamma at
 *         which the upper bound first reaches alpha.
 *  @param p The plot to write into (normally an empty RPlot).
 *  @param bounds Bounds at increasing Gamma (only gamma, p_upper and p_lower are read).
 *  @param n Their number.
 *  @param alpha Significance level, in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_rosenbaum: need at least two bounds",
 *          "plot_rosenbaum: alpha must lie in (0, 1)", "plot_rosenbaum: gamma must increase"),
 *          DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_rosenbaum(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_causal_RosenbaumBound* bounds,
                                                                 size_t n, double alpha);

/** @brief E-value contour plot: the curves of confounder strengths (RR_EU, RR_UD) that just
 *         explain away the estimate (and the confidence limit closer to 1), with the E-values on
 *         the diagonal and optional benchmark covariates.
 *  @param p The plot to write into.
 *  @param risk_ratio Observed risk ratio (not 1).
 *  @param lower Lower confidence limit (NaN: none).
 *  @param upper Upper confidence limit (NaN: none).
 *  @param benchmark_exposure Exposure risk ratio of each benchmark (at least 1).
 *  @param nexposure Their number.
 *  @param benchmark_outcome Outcome risk ratio of each benchmark (at least 1).
 *  @param noutcome Their number.
 *  @param benchmark_names Name of each benchmark.
 *  @param nnames Their number.
 *  @return DATAMUNGE_OK, an error of datamunge_causal_e_value(), DATAMUNGE_INVALID_ARGUMENT
 *          ("plot_evalue: a risk ratio of 1 needs no confounding", "plot_evalue: one exposure
 *          ratio, outcome ratio and name per benchmark", "plot_evalue: benchmark ratios must be at
 *          least 1"), DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_evalue(datamunge_plot_PlotBuilder* p, double risk_ratio,
                                                              double lower, double upper,
                                                              const double* benchmark_exposure, size_t nexposure,
                                                              const double* benchmark_outcome, size_t noutcome,
                                                              const datamunge_text* benchmark_names, size_t nnames);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_SENSITIVITY_PLOTS_H */
