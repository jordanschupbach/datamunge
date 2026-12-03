/** @file weak_iv_plots.h
 *  @brief Weak-instrument figures in C: the first stage after partialling out the controls, and
 *         the Anderson-Rubin p-value function with its confidence set, written into two plot
 *         builders.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages and those of
 *  datamunge_causal_weak_iv_inference(), DATAMUNGE_NO_MEMORY; plot verb errors pass through.
 *
 *  C++: datamunge/causal/weak_iv_plots.hpp (`plot_weak_iv()`, which puts the two panels side by
 *  side in an `RLayout`).
 */
#ifndef DATAMUNGE_CAUSAL_WEAK_IV_PLOTS_H
#define DATAMUNGE_CAUSAL_WEAK_IV_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/causal/weak_iv.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief First-stage scatter (the endogenous regressor against its fit from the instruments,
 *         both after partialling out the controls and intercept) and the Anderson-Rubin p-value
 *         over a grid of hypothesised coefficients, with the AR set and the 2SLS interval as bars.
 *  @param first Receives the first-stage panel.
 *  @param ar Receives the Anderson-Rubin panel.
 *  @param outcome Outcome (n values).
 *  @param noutcome Its length.
 *  @param endogenous Endogenous regressor.
 *  @param n Its length.
 *  @param instruments Row-major instrument matrix.
 *  @param instrument_rows Its rows.
 *  @param instrument_cols Its columns.
 *  @param controls Row-major exogenous controls (may be NULL when it has no elements).
 *  @param control_rows Its rows.
 *  @param control_cols Its columns.
 *  @param options Test options (NULL for the defaults; null_value is replaced on the grid).
 *  @param beta_grid Hypothesised coefficients (sorted here); NULL / 0 for 201 points over the 2SLS
 *         estimate plus or minus max(8 standard errors, 1).
 *  @param ngrid Their number.
 *  @return DATAMUNGE_OK, an error of datamunge_causal_weak_iv_inference(),
 *          DATAMUNGE_INVALID_ARGUMENT ("plot_weak_iv: collinear regressors", "plot_weak_iv: need
 *          at least two grid points"), DATAMUNGE_NO_MEMORY, or a verb's error. */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_weak_iv(
    datamunge_plot_PlotBuilder* first, datamunge_plot_PlotBuilder* ar, const double* outcome, size_t noutcome,
    const double* endogenous, size_t n, const double* instruments, size_t instrument_rows, size_t instrument_cols,
    const double* controls, size_t control_rows, size_t control_cols, const datamunge_causal_WeakIvOptions* options,
    const double* beta_grid, size_t ngrid);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CAUSAL_WEAK_IV_PLOTS_H */
