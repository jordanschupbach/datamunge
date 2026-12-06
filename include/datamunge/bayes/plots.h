/** @file plots.h
 *  @brief Native builders for Bayesian posterior figures and MCMC diagnostics.
 *
 *  C++: datamunge/bayes/plots.hpp.
 */
#ifndef DATAMUNGE_BAYES_PLOTS_H
#define DATAMUNGE_BAYES_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Interval, point and reference options for a marginal posterior figure.
 *  @see datamunge_bayes_plot_posterior(), C++ PosteriorPlotOptions.
 */
typedef struct datamunge_bayes_PosteriorPlotOptions {
  double mass;       /**< Credible mass in (0, 1), normally 0.95. */
  bool hdi;          /**< True for the shortest interval, false for equal tails. */
  bool median;       /**< True for the median, false for the mean. */
  bool has_rope;     /**< Whether to shade and report a region of practical equivalence. */
  double rope_lower; /**< Inclusive lower ROPE endpoint, ignored when disabled. */
  double rope_upper; /**< Inclusive upper ROPE endpoint, above the lower endpoint. */
  double reference;  /**< Vertical reference value, or NaN to omit. */
  size_t bins;      /**< Positive number of histogram bins, normally 40. */
} datamunge_bayes_PosteriorPlotOptions;

/** @brief Adds a marginal posterior density, point estimate and credible interval.
 *  @param plot Destination builder.
 *  @param draws At least two finite pooled draws.
 *  @param name Parameter label.
 *  @param options Figure options by value.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in plot.
 *  @par Example
 *  @code
 *  const double draws[] = {0, 1, 2, 3};
 *  datamunge_plot_RPlot* figure = NULL;
 *  if (datamunge_plot_RPlot_create(&figure) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(figure);
 *    const datamunge_bayes_PosteriorPlotOptions options = {.mass = .95, .hdi = true, .median = true,
 *        .reference = 1, .bins = 20};
 *    datamunge_bayes_plot_posterior(&plot, datamunge_cvec_f64_of(draws, 4), datamunge_text_of("theta"), options);
 *    datamunge_plot_RPlot_free(figure);
 *  }
 *  @endcode
 *  @see C++ plot_posterior() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_posterior(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 draws, datamunge_text name, datamunge_bayes_PosteriorPlotOptions options);

/** @brief Draws medians with 50% and 95% equal-tailed intervals, or stacked posterior densities.
 *  @param plot Destination builder.
 *  @param draws One pooled draw view per parameter, each with at least two draws.
 *  @param count Positive number of parameter views.
 *  @param names One name per parameter, displayed from the top.
 *  @param name_count Number of names, equal to count.
 *  @param ridgeline True to draw densities.
 *  @param reference Vertical reference value, or NaN to omit.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in plot.
 *  @par Example
 *  @code
 *  const double draws[] = {0, 1, 2, 3};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(draws, 4);
 *  const datamunge_text name = datamunge_text_of("theta");
 *  datamunge_plot_RPlot* figure = NULL;
 *  if (datamunge_plot_RPlot_create(&figure) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(figure);
 *    datamunge_bayes_plot_posterior_intervals(&plot, &row, 1, &name, 1, false, 0);
 *    datamunge_plot_RPlot_free(figure);
 *  }
 *  @endcode
 *  @see C++ plot_posterior_intervals() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_posterior_intervals(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* draws, size_t count, const datamunge_text* names, size_t name_count,
    bool ridgeline, double reference);

/** @brief Draws pairwise posterior scatter plots and marginal histograms in a square grid.
 *  @param panels Destination builders in row-major order.
 *  @param panel_count Number of builders, equal to count squared.
 *  @param draws Parameter views, at least two, with the same positive length.
 *  @param count Number of parameters.
 *  @param names One name per parameter.
 *  @param name_count Number of names.
 *  @param divergent Optional per-draw flags (nonzero means divergent).
 *  @param flag_count Zero to omit flags, or the number of draws.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in panels.
 *  @par Example
 *  @code
 *  const double a[] = {0, 1, 2}, b[] = {2, 1, 0};
 *  const datamunge_cvec_f64 draws[] = {datamunge_cvec_f64_of(a, 3), datamunge_cvec_f64_of(b, 3)};
 *  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  datamunge_plot_RPlot* figures[4] = {0};
 *  datamunge_plot_PlotBuilder panels[4];
 *  size_t created = 0;
 *  while (created < 4 && datamunge_plot_RPlot_create(&figures[created]) == DATAMUNGE_OK) {
 *    panels[created] = datamunge_plot_RPlot_builder(figures[created]);
 *    ++created;
 *  }
 *  if (created == 4) datamunge_bayes_plot_pairs(panels, 4, draws, 2, names, 2, NULL, 0);
 *  while (created) datamunge_plot_RPlot_free(figures[--created]);
 *  @endcode
 *  @see C++ plot_pairs() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_pairs(datamunge_plot_PlotBuilder* panels, size_t panel_count,
    const datamunge_cvec_f64* draws, size_t count, const datamunge_text* names, size_t name_count,
    const int* divergent, size_t flag_count);

/** @brief Plots a line across parameters for each retained draw, with divergent draws on top.
 *  @param plot Destination builder.
 *  @param draws Parameter views, at least two, with the same positive length.
 *  @param count Number of parameters.
 *  @param names One name per parameter.
 *  @param name_count Number of names.
 *  @param divergent Optional per-draw flags (nonzero means divergent).
 *  @param flag_count Zero to omit flags, or the number of draws.
 *  @param standardize Center by sample means and divide by sample standard deviations.
 *  @param max_lines Limit on ordinary lines, or zero for all. Divergent lines are always shown.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in plot.
 *  @par Example
 *  @code
 *  const double a[] = {0, 1, 2}, b[] = {2, 1, 0};
 *  const datamunge_cvec_f64 draws[] = {datamunge_cvec_f64_of(a, 3), datamunge_cvec_f64_of(b, 3)};
 *  const datamunge_text names[] = {datamunge_text_of("a"), datamunge_text_of("b")};
 *  datamunge_plot_RPlot* figure = NULL;
 *  if (datamunge_plot_RPlot_create(&figure) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(figure);
 *    datamunge_bayes_plot_parallel(&plot, draws, 2, names, 2, NULL, 0, true, 1000);
 *    datamunge_plot_RPlot_free(figure);
 *  }
 *  @endcode
 *  @see C++ plot_parallel() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_parallel(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* draws, size_t count, const datamunge_text* names, size_t name_count,
    const int* divergent, size_t flag_count, bool standardize, size_t max_lines);

/** @brief Draws one prior and posterior density panel with a comparison of their IQRs.
 *  @param plot Destination builder.
 *  @param prior Prior draws, at least two.
 *  @param posterior Posterior draws, at least two.
 *  @param name Parameter label.
 *  @param first_panel Show the legend and density axis label, and leave room for the legend.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in plot.
 *  @par Example
 *  @code
 *  const double prior[] = {-1, 0, 1, 2}, posterior[] = {0, .2, .4, .6};
 *  datamunge_plot_RPlot* figure = NULL;
 *  if (datamunge_plot_RPlot_create(&figure) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(figure);
 *    datamunge_bayes_plot_prior_posterior_panel(&plot, datamunge_cvec_f64_of(prior, 4),
 *        datamunge_cvec_f64_of(posterior, 4), datamunge_text_of("theta"), true);
 *    datamunge_plot_RPlot_free(figure);
 *  }
 *  @endcode
 *  @see C++ plot_prior_posterior() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_prior_posterior_panel(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 prior, datamunge_cvec_f64 posterior, datamunge_text name, bool first_panel);

/** @brief Compares the centered marginal and transition energy densities and reports BFMI.
 *  @param plot Destination builder.
 *  @param chains One energy view per chain, each with at least four energies and positive variance.
 *  @param count Positive number of chains.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error. A drawing error can leave layers in plot.
 *  @par Example
 *  @code
 *  const double energy[] = {3, 4.5, 2.9, 5.1};
 *  const datamunge_cvec_f64 chain = datamunge_cvec_f64_of(energy, 4);
 *  datamunge_plot_RPlot* figure = NULL;
 *  if (datamunge_plot_RPlot_create(&figure) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(figure);
 *    datamunge_bayes_plot_energy(&plot, &chain, 1);
 *    datamunge_plot_RPlot_free(figure);
 *  }
 *  @endcode
 *  @see C++ plot_energy() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_energy(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* chains, size_t count);

/** @brief Borrowed chain rows for one parameter, in sampling order. */
typedef struct datamunge_bayes_PlotChains {
  const datamunge_cvec_f64* rows; /**< Chain draw views, borrowed by plot functions. */
  size_t count;                 /**< Number of chain views. */
} datamunge_bayes_PlotChains;

/** @brief Borrowed contiguous integer values used by sampler diagnostics. */
typedef struct datamunge_bayes_PlotIntRow {
  const int* data; /**< Borrowed values, NULL if empty. */
  size_t size;    /**< Number of integer values. */
} datamunge_bayes_PlotIntRow;

/** @brief Borrowed warmup and retained diagnostics for one sampler run. */
typedef struct datamunge_bayes_SamplerPlotChain {
  datamunge_cvec_f64 warmup_step_size;       /**< Adapted step sizes, one per plotted warmup iteration. */
  datamunge_bayes_PlotIntRow warmup_depth;   /**< Optional warmup tree depths, missing entries are omitted. */
  datamunge_cvec_f64 warmup_accept;          /**< Optional warmup acceptance statistics. */
  datamunge_bayes_PlotIntRow depth;          /**< Tree depth for every retained draw. */
  datamunge_cvec_f64 accept;                 /**< Acceptance statistic for every retained draw. */
  datamunge_bayes_PlotIntRow divergent;      /**< Nonzero flags for divergent retained draws. */
  size_t draws;                            /**< Number of retained draws. */
  double final_step_size;                   /**< Step size used for retained draws. */
} datamunge_bayes_SamplerPlotChain;

/** @brief Concatenates draw rows in chain order into caller storage.
 *  @param chains Draw views, which may differ in length or be empty.
 *  @param out Receives all draws without gaps. It must not overlap any input.
 *  @param size Exact number of output values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing data or mismatched size.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(x, 2);
 *  double out[2];
 *  datamunge_bayes_pool_plot_chains((datamunge_bayes_PlotChains){&row, 1}, out, 2);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_pool_plot_chains(datamunge_bayes_PlotChains chains, double* out, size_t size);

/** @brief Concatenates per-chain divergence flags without changing their values.
 *  @param chains Array of borrowed integer rows.
 *  @param count Number of rows.
 *  @param out Receives flags in chain order, without overlapping the inputs.
 *  @param size Exact number of output flags.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing data or mismatched size.
 *  @par Example
 *  @code
 *  const int flags[] = {0, 1};
 *  const datamunge_bayes_PlotIntRow chain = {flags, 2};
 *  int out[2];
 *  datamunge_bayes_pool_divergent(&chain, 1, out, 2);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_pool_divergent(const datamunge_bayes_PlotIntRow* chains,
    size_t count, int* out, size_t size);

/** @brief Extracts a parameter from row-per-draw samples with warmup first.
 *  @param warmup Borrowed warmup rows, NULL when empty.
 *  @param warmup_count Number of warmup rows.
 *  @param draws Borrowed retained draw rows, NULL when empty.
 *  @param count Number of retained rows.
 *  @param index Zero-based parameter index.
 *  @param out Receives warmup and retained draws in order without overlapping either input.
 *  @param size Exact total number of rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for mismatched shapes or an absent parameter.
 *  @par Example
 *  @code
 *  const double draw[] = {1, 2};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(draw, 2);
 *  double parameter[1];
 *  datamunge_bayes_extract_trace(NULL, 0, &row, 1, 1, parameter, 1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_extract_trace(const datamunge_cvec_f64* warmup, size_t warmup_count,
    const datamunge_cvec_f64* draws, size_t count, size_t index, double* out, size_t size);

/** @brief Draws the chain traces and shades the leading warmup iterations.
 *  @param panels Array of one builder per parameter.
 *  @param parameters Each parameter has one or more equal-length nonempty chain rows.
 *  @param count Number of parameters.
 *  @param names One label per parameter.
 *  @param name_count Number of labels, equal to count.
 *  @param warmup Leading draws to shade and omit from summary diagnostics. At least four draws must remain.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 1, 3, 2, 4, 3, 3};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(x, 4);
 *  const datamunge_bayes_PlotChains chains = {&row, 1};
 *  const datamunge_text name = datamunge_text_of("theta");
 *  datamunge_plot_RPlot* owned[1] = {0};
 *  datamunge_plot_PlotBuilder plots[1];
 *  size_t i = 0;
 *  while (i < 1 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 1) datamunge_bayes_plot_trace(plots, &chains, 1, &name, 1, 0);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_trace() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_trace(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count, size_t warmup);

/** @brief Draws pooled average-rank histograms and the uniform rank reference.
 *  @param panels Array of one builder per parameter.
 *  @param parameters Each parameter has one or more equal-length nonempty chain rows.
 *  @param count Number of parameters.
 *  @param names One label per parameter.
 *  @param name_count Number of labels, equal to count.
 *  @param bins Number of histogram bins, at least two.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 1, 3, 2, 4, 3, 3};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(x, 4);
 *  const datamunge_bayes_PlotChains chains = {&row, 1};
 *  const datamunge_text name = datamunge_text_of("theta");
 *  datamunge_plot_RPlot* owned[1] = {0};
 *  datamunge_plot_PlotBuilder plots[1];
 *  size_t i = 0;
 *  while (i < 1 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 1) datamunge_bayes_plot_rank(plots, &chains, 1, &name, 1, 4);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_rank() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_rank(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count, size_t bins);

/** @brief Draws each chain’s autocorrelation against lag.
 *  @param panels Array of one builder per parameter.
 *  @param parameters Each parameter has one or more equal-length nonempty chain rows.
 *  @param count Number of parameters.
 *  @param names One label per parameter.
 *  @param name_count Number of labels, equal to count.
 *  @param max_lag Maximum lag, strictly below the length of every chain.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 1, 3, 2, 4, 3, 3};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(x, 4);
 *  const datamunge_bayes_PlotChains chains = {&row, 1};
 *  const datamunge_text name = datamunge_text_of("theta");
 *  datamunge_plot_RPlot* owned[1] = {0};
 *  datamunge_plot_PlotBuilder plots[1];
 *  size_t i = 0;
 *  while (i < 1 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 1) datamunge_bayes_plot_chain_autocorrelation(plots, &chains, 1, &name, 1, 2);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_chain_autocorrelation() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_chain_autocorrelation(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count, size_t max_lag);

/** @brief Summarizes maximum rank-normalized R-hat, bulk ESS and tail ESS.
 *  @param panels Two builders for R-hat and ESS, in that order.
 *  @param parameters Each parameter has one or more equal-length nonempty chain rows.
 *  @param count Number of parameters.
 *  @param names One label per parameter.
 *  @param name_count Number of labels, equal to count.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 1, 3, 2, 4, 3, 3};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(x, 8);
 *  const datamunge_bayes_PlotChains chains = {&row, 1};
 *  const datamunge_text name = datamunge_text_of("theta");
 *  datamunge_plot_RPlot* owned[2] = {0};
 *  datamunge_plot_PlotBuilder plots[2];
 *  size_t i = 0;
 *  while (i < 2 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 2) datamunge_bayes_plot_convergence(plots, &chains, 1, &name, 1);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_convergence() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_convergence(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count);

/** @brief Draws local, quantile and prefix-growth effective sample size diagnostics.
 *  @param panels Three builders in local, quantile, growth order.
 *  @param chains Equal-length chains with at least eight draws per chain.
 *  @param name Parameter label.
 *  @param intervals Number of local probability intervals, at least two.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const double x[] = {1, 2, 1, 3, 2, 4, 3, 3};
 *  const datamunge_cvec_f64 rows[] = {{x, 8, 1}, {x, 8, 1}};
 *  datamunge_plot_RPlot* owned[3] = {0};
 *  datamunge_plot_PlotBuilder plots[3];
 *  size_t i = 0;
 *  while (i < 3 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 3) datamunge_bayes_plot_ess(plots, (datamunge_bayes_PlotChains){rows, 2}, datamunge_text_of("theta"), 4);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_ess() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_ess(datamunge_plot_PlotBuilder* panels,
    datamunge_bayes_PlotChains chains, datamunge_text name, size_t intervals);

/** @brief Draws sampler step size, tree depth and acceptance over iterations.
 *  @param panels Three builders in step size, depth, acceptance order.
 *  @param chains Per-chain sampler diagnostics, with aligned retained arrays.
 *  @param count Positive number of chains.
 *  @param target_accept Horizontal reference for acceptance, or NaN to omit it.
 *  @return DATAMUNGE_OK, an input, allocation or drawing error.
 *  @par Example
 *  @code
 *  const int depths[] = {2, 3}, flags[] = {0, 1};
 *  const double accept[] = {.8, .7};
 *  const datamunge_bayes_SamplerPlotChain runner = {
 *      .depth = {depths, 2}, .accept = {accept, 2, 1}, .divergent = {flags, 2}, .draws = 2, .final_step_size = .1};
 *  datamunge_plot_RPlot* owned[3] = {0};
 *  datamunge_plot_PlotBuilder plots[3];
 *  size_t i = 0;
 *  while (i < 3 && datamunge_plot_RPlot_create(owned + i) == DATAMUNGE_OK) {
 *    plots[i] = datamunge_plot_RPlot_builder(owned[i]);
 *    ++i;
 *  }
 *  if (i == 3) datamunge_bayes_plot_sampler_parameters(plots, &runner, 1, .8);
 *  while (i) datamunge_plot_RPlot_free(owned[--i]);
 *  @endcode
 *  @see C++ plot_sampler_parameters() for references.
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_sampler_parameters(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_SamplerPlotChain* chains, size_t count, double target_accept);

DATAMUNGE_C_END
#endif
