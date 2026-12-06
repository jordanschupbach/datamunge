/** @file balance_plots.h
 *  @brief Native diagnostic panels for causal balance, overlap and weights.
 *
 *  C++: datamunge/causal/balance_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_BALANCE_PLOTS_H
#define DATAMUNGE_CAUSAL_BALANCE_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed summaries for one sample in a covariate balance plot.
 *  @par Example
 *  See datamunge_causal_plot_balance(). */
typedef struct datamunge_causal_BalanceView {
  datamunge_cvec_f64 standardized_difference; /**< One signed standardized difference per covariate. */
  datamunge_cvec_f64 variance_ratio; /**< Optional treated-to-control ratios. Nonpositive and nonfinite ratios are omitted. */
} datamunge_causal_BalanceView;

/** @brief Draws absolute standardized differences and log10 variance ratios for one or more samples.
 *  @param differences Builder for the standardized-difference panel.
 *  @param ratios Builder for the variance-ratio panel.
 *  @param samples One balance summary per displayed sample.
 *  @param n_samples Number of summaries, which must be positive.
 *  @param sample_names One label per summary.
 *  @param n_names Number of sample names.
 *  @param covariates One label per covariate, ordered from top to bottom on both panels.
 *  @param n_covariates Number of covariates.
 *  @param threshold Vertical reference line on the standardized-difference scale.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid sizes or plotting inputs,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double smd[] = {0.4, -0.3}, vr[] = {1.5, 2.0};
 *  const datamunge_causal_BalanceView summary = {
 *      datamunge_cvec_f64_of(smd, 2), datamunge_cvec_f64_of(vr, 2)};
 *  const datamunge_text stage[] = {{"before", 6}}, names[] = {{"age", 3}, {"weight", 6}};
 *  datamunge_plot_RPlot *left = NULL, *right = NULL;
 *  if (datamunge_plot_RPlot_create(&left) == DATAMUNGE_OK &&
 *      datamunge_plot_RPlot_create(&right) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(left);
 *    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(right);
 *    datamunge_causal_plot_balance(&a, &b, &summary, 1, stage, 1, names, 2, 0.1);
 *  }
 *  datamunge_plot_RPlot_free(left);
 *  datamunge_plot_RPlot_free(right);
 *  @endcode
 *  @par References
 *  - P. C. Austin (2009). Balance diagnostics for comparing the distribution of baseline
 *    covariates between treatment groups in propensity-score matched samples. doi:10.1002/sim.3697
 *  @see datamunge_causal_plot_propensity_overlap(), datamunge_causal_plot_weights()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_balance(datamunge_plot_PlotBuilder* differences,
    datamunge_plot_PlotBuilder* ratios, const datamunge_causal_BalanceView* samples, size_t n_samples,
    const datamunge_text* sample_names, size_t n_names, const datamunge_text* covariates, size_t n_covariates,
    double threshold);

/** @brief Draws mirrored propensity score densities and an optional weighted-control trace.
 *  @param plot Output plot builder.
 *  @param propensity Scores in [0, 1].
 *  @param treatment One indicator per unit, with both 0 and 1 represented.
 *  @param n_treatment Number of indicators.
 *  @param weights Optional control weights in unit order, or an empty view.
 *  @param bins Common number of bins on [0, 1], which must be positive.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double scores[] = {0.2, 0.3, 0.6, 0.7};
 *  const int treated[] = {0, 0, 1, 1};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_causal_plot_propensity_overlap(&builder, datamunge_cvec_f64_of(scores, 4),
 *        treated, 4, datamunge_cvec_f64_of(NULL, 0), 10);
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @par References
 *  - R. K. Crump, V. J. Hotz, G. W. Imbens and O. A. Mitnik (2009).
 *    Dealing with limited overlap in estimation of average treatment effects. doi:10.1093/biomet/asn055
 *  @see datamunge_causal_plot_balance()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_propensity_overlap(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 propensity, const int* treatment, size_t n_treatment, datamunge_cvec_f64 weights, size_t bins);

/** @brief Draws log10 weights by treatment group, with effective sample sizes and truncation counts.
 *  @param plot Output plot builder.
 *  @param weights Finite nonnegative weights. Each group must contain a positive weight.
 *  @param treatment One indicator per unit, either 0 or 1.
 *  @param n_treatment Number of indicators.
 *  @param truncation Optional positive thresholds on the original weight scale.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double weights[] = {1, 1, 1, 3, 1}, limits[] = {2};
 *  const int treated[] = {1, 1, 0, 0, 0};
 *  datamunge_plot_RPlot* plot = NULL;
 *  if (datamunge_plot_RPlot_create(&plot) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *    datamunge_causal_plot_weights(&builder, datamunge_cvec_f64_of(weights, 5), treated, 5,
 *                                  datamunge_cvec_f64_of(limits, 1));
 *    datamunge_plot_RPlot_free(plot);
 *  }
 *  @endcode
 *  @par References
 *  - L. Kish (1965). Survey Sampling. Wiley.
 *  - S. R. Cole and M. A. Hernán (2008). Constructing inverse probability weights for marginal
 *    structural models. doi:10.1093/aje/kwn164
 *  @see datamunge_causal_plot_propensity_overlap()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_plot_weights(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 weights, const int* treatment, size_t n_treatment, datamunge_cvec_f64 truncation);

DATAMUNGE_C_END
#endif
