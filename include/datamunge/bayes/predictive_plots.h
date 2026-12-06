/** @file predictive_plots.h
 *  @brief Posterior predictive and simulation-based calibration figures.
 *
 *  C++: datamunge/bayes/predictive_plots.hpp. The native functions write to
 *  borrowed plot builders. A builder can retain partial output after an error.
 */
#ifndef DATAMUNGE_BAYES_PREDICTIVE_PLOTS_H
#define DATAMUNGE_BAYES_PREDICTIVE_PLOTS_H

#include <datamunge/base/view.h>
#include <datamunge/bayes/psis_loo.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Observed data and a row view for each posterior predictive replicate. */
typedef struct datamunge_bayes_PredictiveData {
  datamunge_cvec_f64 observations;         /**< Observed values, at least two. */
  const datamunge_cvec_f64* replicates;    /**< One view per replicated dataset, all matching observations. */
  size_t replicate_count;                 /**< Positive count of replicate views. */
} datamunge_bayes_PredictiveData;

/** @brief Evaluates the same statistic on the observed data and on each replicate, in that order.
 *  @param user Caller-supplied context.
 *  @param data Observed and replicated data, borrowed for this call.
 *  @param observed Receives the finite statistic on the observed data.
 *  @param replicates Receives one finite statistic per replicate, in input order.
 *  @return DATAMUNGE_OK or an error to propagate to the caller. */
typedef datamunge_status (*datamunge_bayes_PredictiveStatistic)(void* user, const datamunge_bayes_PredictiveData* data,
    double* observed, double* replicates);

/** @brief Borrowed PSIS-LOO rows and headline statistics needed by the diagnostic figures. */
typedef struct datamunge_bayes_LooPlotView {
  const datamunge_bayes_PsisLooPoint* points; /**< Pointwise contributions in observation order. */
  size_t count;                             /**< Number of contributions. */
  double threshold;                         /**< Pareto-k reliability threshold. */
  double elpd;                              /**< Total expected log predictive density. */
  double se;                                /**< Standard error of @p elpd. */
} datamunge_bayes_LooPlotView;

/** @brief Draws observed and replicated predictive distributions.
 *  @param plot Destination builder.
 *  @param data Observed and replicated values.
 *  @param max_draws Limit on replicated curves in continuous mode.
 *  @param discrete Draw integer frequencies after rounding to nearest, with ties away from zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input or unrepresentable discrete
 *          values, DATAMUNGE_LENGTH_ERROR for excessive storage, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  For observations {0, 1, 1} and replicate {0, 0, 1}, enable discrete mode to plot observed
 *  shares and intervals of replicated shares at 0 and 1.
 *  @par References
 *  - J. Gabry et al. (2019). Visualization in Bayesian workflow. doi:10.1111/rssa.12378.
 *  @see datamunge_bayes_plot_ppc_statistic()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_ppc_density(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, size_t max_draws, bool discrete);

/** @brief Draws a predictive histogram of the statistic, its observed value, and its upper tail probability.
 *  @param plot Destination builder.
 *  @param data Observed data and replicates, visited in that order.
 *  @param statistic Callback computing the statistic on the observations and each replicate.
 *  @param user Context passed to @p statistic.
 *  @param name Statistic label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing inputs or a nonfinite statistic,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a callback or builder error.
 *  @par Example
 *  Use the sample maximum on observations {0, 1, 5} and replicates {0, 1, 2} and {1, 6, 0}.
 *  The subtitle reports a tail probability of 0.500.
 *  @par References
 *  - A. Gelman, X.-L. Meng and H. Stern (1996). Posterior predictive assessment of model fitness
 *    via realized discrepancies. Statistica Sinica 6(4), 733–760.
 *  @see datamunge_bayes_plot_ppc_density()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_ppc_statistic(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, datamunge_bayes_PredictiveStatistic statistic,
    void* user, datamunge_text name);

/** @brief Draws 50% and 90% equal-tailed intervals with the observed values.
 *  @param plot Destination builder.
 *  @param data Observed and replicated values.
 *  @param x Predictor coordinates, or an empty view to use the indices 1 through n.
 *  @param x_label Predictor axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched inputs, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  Use observations {1, 2, 9} and replicates {1, 2, 3}, {2, 1, 2}, and {0, 3, 4}, with an empty x view.
 *  The subtitle reports one observation outside its 90% interval.
 *  @see datamunge_bayes_plot_ppc_density()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_predictive_intervals(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, datamunge_cvec_f64 x, datamunge_text x_label);

/** @brief Draws the LOO-PIT histogram and centered ECDF with a simultaneous calibration band.
 *  @param histogram Destination for the histogram.
 *  @param ecdf Destination for the centered ECDF.
 *  @param pit At least two LOO-PIT values in [0, 1].
 *  @param alpha Band significance level in (0, 1).
 *  @param bins Positive count of histogram bins.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a distribution or builder error.
 *  @par Example
 *  Use PIT values {0.2, 0.4, 0.6, 0.8}, alpha 0.05, and 4 bins.
 *  @see datamunge_bayes_uniform_ecdf_band()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_loo_pit(datamunge_plot_PlotBuilder* histogram,
    datamunge_plot_PlotBuilder* ecdf, datamunge_cvec_f64 pit, double alpha, size_t bins);

/** @brief Draws pointwise Pareto-k values and highlights those above the reliability threshold.
 *  @param plot Destination builder.
 *  @param loo Borrowed diagnostics with at least one pointwise result.
 *  @param x Predictor coordinates, or an empty view for observation indices beginning at 1.
 *  @param x_label Predictor axis label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid input or builder validation failures,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or another builder error.
 *  @par Example
 *  Use pointwise k values {0.1, 0.8}, threshold 0.7, and an empty x view to highlight observation 2.
 *  @see datamunge_bayes_plot_model_comparison()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_pareto_k(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_LooPlotView* loo, datamunge_cvec_f64 x, datamunge_text x_label);

/** @brief Draws ELPD and paired ELPD differences with standard-error bars.
 *  @param plot Destination builder.
 *  @param models At least two models evaluated on matching observations.
 *  @param names One name per model.
 *  @param model_count Number of models and names.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing or unmatched models,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  When comparing two models with ELPD values 1 and 2 named A and B, the subtitle identifies B
 *  as the best model and the red layer displays the paired difference from B.
 *  @see datamunge_bayes_loo_compare()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_model_comparison(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_LooPlotView* models, const datamunge_text* names, size_t model_count);

/** @brief Draws scaled posterior ranks as a histogram and centered ECDF for one SBC parameter.
 *  @param histogram Destination of the rank histogram.
 *  @param ecdf Destination of the centered rank ECDF.
 *  @param ranks A nonempty vector of ranks in [0, posterior_draws].
 *  @param posterior_draws Number of draws per replicate fit.
 *  @param bins Number of histogram bins (zero is treated as one).
 *  @param p_value Chi-squared test p-value to annotate.
 *  @param mean_rank_fraction Mean scaled rank to annotate.
 *  @param name Parameter name.
 *  @param alpha Band significance level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid ranks or band level,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a distribution or builder error.
 *  @par Example
 *  Ranks {0, 1, 2}, two posterior draws, and three bins place one rank in each bin.
 *  @par References
 *  - S. Talts et al. (2018). Validating Bayesian inference algorithms with simulation-based calibration.
 *    arXiv:1804.06788.
 *  @see datamunge_bayes_plot_loo_pit()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_sbc_parameter(datamunge_plot_PlotBuilder* histogram,
    datamunge_plot_PlotBuilder* ecdf, datamunge_cvec_sz ranks, size_t posterior_draws, size_t bins,
    double p_value, double mean_rank_fraction, datamunge_text name, double alpha);

DATAMUNGE_C_END
#endif
