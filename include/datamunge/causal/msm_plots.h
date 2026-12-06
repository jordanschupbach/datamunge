/** @file msm_plots.h
 *  @brief Native weight distributions and dose-response panels for marginal structural models.
 *  C++: datamunge/causal/msm_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_MSM_PLOTS_H
#define DATAMUNGE_CAUSAL_MSM_PLOTS_H

#include <datamunge/causal/msm.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Draws log weight summaries by time and a pointwise dose-response band.
 *
 *  The weight panel shows quartiles, 1% and 99% whiskers, and the median and mean at each time.
 *  Type-7 interpolated percentiles and means are computed before applying the log10 scale.
 *  The dose panel transforms the linear predictor and confidence limits through the chosen link.
 *  Builders remain caller-owned, and plot layers copy their coordinates and label text.
 *  @param weights_panel Builder for the weight plots.
 *  @param dose_panel Builder for the dose-response plot.
 *  @param weights Positive finite row weights.
 *  @param time One non-NaN interval value per weight.
 *  @param coefficients Intercept and the dose slope.
 *  @param covariance Four row-major entries of the 2 by 2 coefficient covariance.
 *  @param family Linear or logistic outcome model.
 *  @param dose_grid At least two non-NaN dose values, in any order.
 *  @param dose_label Horizontal axis label for the dose panel.
 *  @param confidence Pointwise confidence level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a plot builder or distribution status.
 *  @par Example
 *  @code
 *  const double w[] = {1, .8, 1.3, .9}, time[] = {0, 0, 1, 1};
 *  const double beta[] = {2, -1}, covariance[] = {.04, -.01, -.01, .01}, dose[] = {0, 2};
 *  datamunge_plot_RPlot *left = NULL, *right = NULL;
 *  datamunge_plot_RPlot_create(&left);
 *  datamunge_plot_RPlot_create(&right);
 *  datamunge_plot_PlotBuilder lp = datamunge_plot_RPlot_builder(left), rp = datamunge_plot_RPlot_builder(right);
 *  datamunge_causal_plot_msm(&lp, &rp, datamunge_cvec_f64_of(w, 4), datamunge_cvec_f64_of(time, 4),
 *      datamunge_cvec_f64_of(beta, 2), datamunge_cvec_f64_of(covariance, 4),
 *      DATAMUNGE_CAUSAL_MSM_LINEAR, datamunge_cvec_f64_of(dose, 2), datamunge_text_of("Dose"), .95);
 *  datamunge_plot_RPlot_free(right);
 *  datamunge_plot_RPlot_free(left);
 *  @endcode
 *  @par References
 *  - J. M. Robins, M. A. Hernán and B. Brumback (2000). Marginal structural models and causal
 *    inference in epidemiology. Epidemiology 11(5), 550-560. doi:10.1097/00001648-200009000-00011
 *  @see datamunge_causal_fit_marginal_structural_model, datamunge_causal_longitudinal_weights */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_msm(datamunge_plot_PlotBuilder* weights_panel,
    datamunge_plot_PlotBuilder* dose_panel, datamunge_cvec_f64 weights, datamunge_cvec_f64 time,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 covariance, datamunge_causal_MsmFamily family,
    datamunge_cvec_f64 dose_grid, datamunge_text dose_label, double confidence);

DATAMUNGE_C_END
#endif
