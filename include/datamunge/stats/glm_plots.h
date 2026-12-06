/** @file glm_plots.h
 *  @brief Residual, prediction, and likelihood diagnostics for generalized linear models.
 *  C++: datamunge/stats/glm_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_GLM_PLOTS_H
#define DATAMUNGE_STATS_GLM_PLOTS_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/gee.h>
#include <datamunge/stats/glm.h>
#include <datamunge/stats/glm_family.h>
#include <datamunge/stats/linear_model_plots.h>
#include <datamunge/stats/profile_likelihood.h>
#include <datamunge/stats/regularized_discriminant.h>
#include <datamunge/stats/tweedie_regression.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed response-scale values from a fitted generalized linear model.
 *  @par Example
 *  @code
 *  const double fitted[] = {.25, .75}, observed[] = {0, 1}, weight[] = {1, 1};
 *  const datamunge_stats_GLMResidualData model = {datamunge_cvec_f64_of(fitted, 2),
 *      datamunge_cvec_f64_of(observed, 2), datamunge_cvec_f64_of(weight, 2), DATAMUNGE_STATS_GLM_BINOMIAL, 1};
 *  (void)model;
 *  @endcode
 */
typedef struct datamunge_stats_GLMResidualData {
  datamunge_cvec_f64 fitted;       /**< Fitted means of retained observations. */
  datamunge_cvec_f64 observed;     /**< Observed responses on the fitted scale. */
  datamunge_cvec_f64 prior_weight; /**< One prior weight per retained observation. */
  datamunge_stats_GLMFamily family; /**< Response distribution. */
  double dispersion;              /**< Estimated dispersion. */
} datamunge_stats_GLMResidualData;

/** @brief Residual summaries for equal-size bins sorted by fitted value.
 *  @par Example
 *  @code
 *  datamunge_stats_BinnedResiduals bins = {0};
 *  datamunge_stats_BinnedResiduals_clear(&bins);
 *  @endcode
 */
typedef struct datamunge_stats_BinnedResiduals {
  double* fitted;   /**< Mean fitted values. */
  double* residual; /**< Mean observed minus fitted values. Borrows the fitted allocation. */
  double* bound;    /**< Twice the standard error of each mean. Borrows the fitted allocation. */
  size_t* size;     /**< Observations in each bin. */
  size_t count;     /**< Number of bins. */
} datamunge_stats_BinnedResiduals;

/** @brief Releases the arrays and zeroes the result. Accepts NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_BinnedResiduals bins = {0};
 *  datamunge_stats_BinnedResiduals_clear(&bins);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_BinnedResiduals_clear(datamunge_stats_BinnedResiduals* bins);

/** @brief Averages residuals and computes two-standard-error bounds by fitted-value bin.
 *  @param fitted Finite fitted means.
 *  @param observed Matching finite response values.
 *  @param bins Number of bins, or zero to use the integer part of the square root of the sample size.
 *  @param variance Per-observation variance, or an empty view for clipped binomial variance.
 *  @param out Zero-initialized or owned result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid values or dimensions, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double f[] = {.1, .4}, y[] = {0, 1};
 *  datamunge_stats_BinnedResiduals bins = {0};
 *  datamunge_stats_binned_residuals(datamunge_cvec_f64_of(f, 2), datamunge_cvec_f64_of(y, 2),
 *      2, datamunge_cvec_f64_of(NULL, 0), &bins);
 *  datamunge_stats_BinnedResiduals_clear(&bins);
 *  @endcode
 *  @par References
 *  - Gelman and Hill (2007), Data Analysis Using Regression and Multilevel/Hierarchical Models, §5.6.
 *  @see datamunge_stats_glm_binned_residuals
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_binned_residuals(datamunge_cvec_f64 fitted,
    datamunge_cvec_f64 observed, size_t bins, datamunge_cvec_f64 variance, datamunge_stats_BinnedResiduals* out);

/** @brief Bins a fitted GLM's residuals using dispersion times family variance divided by prior weight.
 *  @param model Borrowed model data.
 *  @param bins Number of bins, or zero for the default.
 *  @param out Zero-initialized or owned result, replaced on success.
 *  @return The status of datamunge_stats_binned_residuals or an invalid model shape.
 *  @par Example
 *  @code
 *  const double fitted[] = {.25, .75}, observed[] = {0, 1}, weight[] = {1, 1};
 *  const datamunge_stats_GLMResidualData model = {datamunge_cvec_f64_of(fitted, 2),
 *      datamunge_cvec_f64_of(observed, 2), datamunge_cvec_f64_of(weight, 2), DATAMUNGE_STATS_GLM_BINOMIAL, 1};
 *  datamunge_stats_BinnedResiduals bins = {0};
 *  datamunge_stats_glm_binned_residuals(&model, 2, &bins);
 *  datamunge_stats_BinnedResiduals_clear(&bins);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_binned_residuals(const datamunge_stats_GLMResidualData* model,
    size_t bins, datamunge_stats_BinnedResiduals* out);

/** @brief Draws binned residual means, reference bounds, and the fraction within them.
 *  @param plot Destination builder.
 *  @param fitted Mean fitted value in each bin.
 *  @param residual Mean residual in each bin.
 *  @param bound Two-standard-error bound in each bin.
 *  @param count Number of bins, at least one.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty or invalid summary, or a plot-builder error.
 *  @par Example
 *  @code
 *  const double fitted[] = {.1, .4}, residual[] = {-.1, .6}, bound[] = {.3, .4};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_binned_residuals(&plot, fitted, residual, bound, 2);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_binned_residuals(datamunge_plot_PlotBuilder* plot,
    const double* fitted, const double* residual, const double* bound, size_t count);

/** @brief Computes Dunn–Smyth residuals by drawing between the supplied CDF bounds.
 *  A draw is consumed only when the bounds differ. The output is clipped to [-8, 8].
 *  @param below CDF immediately below each observation.
 *  @param at CDF at each observation.
 *  @param seed MT19937-64 seed.
 *  @param out Caller buffer for at.size residuals. May be NULL for empty inputs.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched or invalid bounds.
 *  @par Example
 *  @code
 *  const double a[] = {.25, .5}, b[] = {.55, .5};
 *  double residual[2];
 *  datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64_of(a, 2), datamunge_cvec_f64_of(b, 2), 1, residual);
 *  @endcode
 *  @par References
 *  - Dunn and Smyth (1996), Randomized Quantile Residuals, doi:10.1080/10618600.1996.10474708.
 *  @see datamunge_stats_glm_quantile_residuals
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_randomized_quantile_residuals(datamunge_cvec_f64 below,
    datamunge_cvec_f64 at, uint64_t seed, double* out);

/** @brief Computes randomized quantile residuals from fitted GLM data.
 *  @param model Borrowed model data. Binomial prior weights must be whole numbers of trials.
 *  @param seed MT19937-64 seed.
 *  @param out Caller buffer for model->fitted.size residuals.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid model data, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double fitted[] = {.25, .75}, observed[] = {0, 1}, weight[] = {1, 1};
 *  const datamunge_stats_GLMResidualData model = {datamunge_cvec_f64_of(fitted, 2),
 *      datamunge_cvec_f64_of(observed, 2), datamunge_cvec_f64_of(weight, 2), DATAMUNGE_STATS_GLM_BINOMIAL, 1};
 *  double residual[2];
 *  datamunge_stats_glm_quantile_residuals(&model, 1, residual);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_quantile_residuals(const datamunge_stats_GLMResidualData* model,
    uint64_t seed, double* out);

/** @brief Draws a normal QQ plot with a unit-slope reference line.
 *  @param plot Destination builder.
 *  @param values Sample values.
 *  @param count Number of sample values.
 *  @param title Panel title.
 *  @return DATAMUNGE_OK or an allocation, distribution, or plot-builder error.
 *  @par Example
 *  @code
 *  const double residual[] = {-1, .25, 1};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_normal_qq(&plot, residual, 3, datamunge_text_of("Normal QQ"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_normal_qq(datamunge_plot_PlotBuilder* plot, const double* values,
    size_t count, datamunge_text title);

/** @brief Draws quantile residuals against fitted values, including a LOWESS line for four or more cases.
 *  @param plot Destination builder.
 *  @param fitted Fitted means.
 *  @param residuals Quantile residuals in observation order.
 *  @param count Number of observations, at least three.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for too few observations, or a plot-builder error.
 *  @par Example
 *  @code
 *  const double f[] = {1, 2, 3}, r[] = {-.6, .1, .3};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_quantile_residuals(&plot, f, r, 3);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_quantile_residuals(datamunge_plot_PlotBuilder* plot,
    const double* fitted, const double* residuals, size_t count);

/** @brief Ordered absolute residuals and a pointwise simulation envelope.
 *  @par Example
 *  @code
 *  datamunge_stats_HalfNormalEnvelope envelope = {0};
 *  datamunge_stats_HalfNormalEnvelope_clear(&envelope);
 *  @endcode
 */
typedef struct datamunge_stats_HalfNormalEnvelope {
  double* quantile;    /**< Theoretical half-normal quantiles. */
  double* observed;    /**< Absolute residuals in ascending order. Borrows the quantile allocation. */
  double* lower;       /**< Lower pointwise limits. Borrows the quantile allocation. */
  double* median;      /**< Pointwise simulation medians. Borrows the quantile allocation. */
  double* upper;       /**< Upper pointwise limits. Borrows the quantile allocation. */
  size_t* order;       /**< Original observation index at each rank. */
  size_t count;        /**< Number of residuals. */
  double level;        /**< Coverage of the pointwise envelope. */
} datamunge_stats_HalfNormalEnvelope;

/** @brief Writes one simulated residual sample to a caller-provided buffer.
 *  @param context User state.
 *  @param index Zero-based simulation index.
 *  @param residuals Output buffer.
 *  @param count Number of residual values to write.
 *  @return DATAMUNGE_OK on success or an error to abort envelope construction.
 *  @par Example
 *  @code
 *  static datamunge_status example_simulation(void* context, size_t index, double* out, size_t count) {
 *    (void)context;
 *    for (size_t i = 0; i < count; ++i) out[i] = (double)(i + index) / 20;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    datamunge_stats_ResidualSimulationFn simulate = example_simulation;
 *    (void)simulate;
 *  }
 *  @endcode
 */
typedef datamunge_status (*datamunge_stats_ResidualSimulationFn)(void* context, size_t index,
    double* residuals, size_t count);

/** @brief Releases the half-normal envelope arrays and zeros the record. Accepts NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_HalfNormalEnvelope envelope = {0};
 *  datamunge_stats_HalfNormalEnvelope_clear(&envelope);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_HalfNormalEnvelope_clear(datamunge_stats_HalfNormalEnvelope* envelope);

/** @brief Builds a half-normal envelope using type-7 quantiles of sorted simulated magnitudes.
 *  @param residuals Observed residuals.
 *  @param count Number of residuals.
 *  @param simulate Writes one sample of matching size.
 *  @param context Passed to the callback.
 *  @param simulations Number of simulated fits, at least 19.
 *  @param level Pointwise coverage in (0, 1).
 *  @param out Zero-initialized or owned result, replaced on success.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  static datamunge_status example_simulation(void* context, size_t index, double* out, size_t count) {
 *    (void)context;
 *    for (size_t i = 0; i < count; ++i) out[i] = (double)(i + index) / 20;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    const double observed[] = {-.2, .3};
 *    datamunge_stats_HalfNormalEnvelope envelope = {0};
 *    datamunge_stats_half_normal_envelope(observed, 2, example_simulation, NULL, 19, .9, &envelope);
 *    datamunge_stats_HalfNormalEnvelope_clear(&envelope);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_half_normal_envelope(const double* residuals, size_t count,
    datamunge_stats_ResidualSimulationFn simulate, void* context, size_t simulations, double level,
    datamunge_stats_HalfNormalEnvelope* out);

/** @brief Borrows the coordinates and bounds of a half-normal envelope for plotting.
 *  @par Example
 *  @code
 *  const double q[] = {.4, 1.1}, r[] = {.2, 1}, lo[] = {.1, .5}, hi[] = {.6, 1.5};
 *  const datamunge_stats_HalfNormalEnvelopeView data = {q, r, lo, r, hi, NULL, 2, .95};
 *  (void)data;
 *  @endcode
 */
typedef struct datamunge_stats_HalfNormalEnvelopeView {
  const double* quantile; /**< Theoretical quantiles. */
  const double* observed; /**< Ordered absolute residuals. */
  const double* lower;    /**< Lower envelope. */
  const double* median;   /**< Pointwise simulation medians. */
  const double* upper;    /**< Upper envelope. */
  const size_t* order;    /**< Original observation indices. May be NULL when labels are omitted. */
  size_t count;           /**< Number of entries in each populated array. */
  double level;           /**< Pointwise envelope coverage. */
} datamunge_stats_HalfNormalEnvelopeView;

/** @brief Draws a half-normal envelope and optionally labels the five largest outside residuals.
 *  @param plot Destination builder.
 *  @param envelope Nonempty envelope with matching-length arrays.
 *  @param labels Optional labels in original observation order.
 *  @param label_count Number of labels. A rank outside this range has no label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid envelope, or a plot-builder error.
 *  @par Example
 *  @code
 *  const double q[] = {.4, 1.1}, r[] = {.2, 1}, lo[] = {.1, .5}, hi[] = {.6, 1.5};
 *  const datamunge_stats_HalfNormalEnvelopeView data = {q, r, lo, r, hi, NULL, 2, .95};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_half_normal(&plot, &data, NULL, 0);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_half_normal(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_HalfNormalEnvelopeView* envelope, const datamunge_text* labels, size_t label_count);

/** @brief Prepared NB2 shape and log gamma for evaluating repeated count probabilities.
 *  The zero-initialized record selects the Poisson law.
 *  @par Example
 *  @code
 *  const datamunge_stats_NB2Probability parameters = datamunge_stats_glm_nb2_parameters(.4);
 *  (void)parameters;
 *  @endcode
 */
typedef struct datamunge_stats_NB2Probability {
  double shape;           /**< Reciprocal of positive dispersion, or zero for Poisson. */
  double log_gamma_shape; /**< Cached log gamma of a nonzero shape. */
  double alpha;           /**< Dispersion used to refresh the cache if rounding changes. */
  int rounding;           /**< Floating-point rounding mode of the cached constants. */
} datamunge_stats_NB2Probability;

/** @brief Prepares the constants shared by NB2 probabilities at one dispersion.
 *  @param alpha Nonnegative NB2 dispersion. Zero selects Poisson.
 *  @return The shape and log gamma of the shape for repeated evaluation.
 *  @par Example
 *  @code
 *  const datamunge_stats_NB2Probability parameters = datamunge_stats_glm_nb2_parameters(.4);
 *  (void)parameters;
 *  @endcode
 *  @see datamunge_stats_glm_nb2_probability
 */
DATAMUNGE_C_API datamunge_stats_NB2Probability datamunge_stats_glm_nb2_parameters(double alpha);

/** @brief Evaluates an NB2 count probability, or a Poisson probability at zero dispersion.
 *  @param count Response count.
 *  @param mean Mean of the count component.
 *  @param parameters Prepared NB2 shape and log gamma.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK or a Poisson distribution error.
 *  @par Example
 *  @code
 *  double probability;
 *  datamunge_stats_glm_nb2_probability(2, 3, datamunge_stats_glm_nb2_parameters(.4), &probability);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_nb2_probability(size_t count, double mean,
    datamunge_stats_NB2Probability parameters, double* out);

/** @brief Evaluates a zero-inflated or hurdle count probability.
 *  @param count Response count.
 *  @param mean Mean of the count component.
 *  @param parameters Prepared NB2 shape and log gamma.
 *  @param zero_probability Probability of the separate zero component.
 *  @param hurdle Whether the count component is zero-truncated.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK or the underlying count distribution error.
 *  @par Example
 *  @code
 *  double probability;
 *  datamunge_stats_glm_zero_augmented_probability(0, 3, datamunge_stats_glm_nb2_parameters(.4), .2, true, &probability);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_zero_augmented_probability(size_t count, double mean,
    datamunge_stats_NB2Probability parameters, double zero_probability, bool hurdle, double* out);

/** @brief Evaluates the probability of a count at one observation.
 *  @param context User state.
 *  @param observation Zero-based observation index.
 *  @param count Count to evaluate.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK or a status aborting the rootogram.
 *  @par Example
 *  @code
 *  static datamunge_status example_probability(void* context, size_t observation, size_t count, double* out) {
 *    (void)context;
 *    (void)observation;
 *    *out = count <= 1 ? .5 : 0;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    datamunge_stats_CountProbabilityFn probability = example_probability;
 *    (void)probability;
 *  }
 *  @endcode
 */
typedef datamunge_status (*datamunge_stats_CountProbabilityFn)(void* context, size_t observation, size_t count,
    double* out);

/** @brief Allocated observed and expected frequencies for counts 0 through size minus one.
 *  @par Example
 *  @code
 *  datamunge_stats_Rootogram root = {0};
 *  datamunge_stats_Rootogram_clear(&root);
 *  @endcode
 */
typedef struct datamunge_stats_Rootogram {
  double* count;    /**< Count coordinates. */
  double* observed; /**< Observed frequencies. Borrows the count allocation. */
  double* expected; /**< Expected frequencies. Borrows the count allocation. */
  size_t size;      /**< Number of count coordinates. */
} datamunge_stats_Rootogram;

/** @brief Releases the rootogram arrays and zeroes the record. Accepts NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_Rootogram root = {0};
 *  datamunge_stats_Rootogram_clear(&root);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_Rootogram_clear(datamunge_stats_Rootogram* rootogram);

/** @brief Accumulates observed frequencies and predicted mass by count.
 *  @param counts Observed counts.
 *  @param size Number of observations, at least one.
 *  @param probability Called once per observation and displayed count.
 *  @param context Callback state.
 *  @param max_count Largest displayed count, or zero to use the observed maximum.
 *  @param out Zero-initialized or owned result, replaced on success.
 *  @return DATAMUNGE_OK, a callback error, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  static datamunge_status example_probability(void* context, size_t observation, size_t count, double* out) {
 *    (void)context;
 *    (void)observation;
 *    *out = count <= 1 ? .5 : 0;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    const size_t counts[] = {0, 1};
 *    datamunge_stats_Rootogram root = {0};
 *    datamunge_stats_rootogram(counts, 2, example_probability, NULL, 1, &root);
 *    datamunge_stats_Rootogram_clear(&root);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_rootogram(const size_t* counts, size_t size,
    datamunge_stats_CountProbabilityFn probability, void* context, size_t max_count, datamunge_stats_Rootogram* out);

/** @brief Borrowed count coordinates, frequencies, and model name for a rootogram panel.
 *  @par Example
 *  @code
 *  const double count[] = {0, 1}, observed[] = {3, 2}, expected[] = {2.5, 2.5};
 *  const datamunge_stats_RootogramView root = {count, observed, expected, 2, {"Fit", 3}};
 *  (void)root;
 *  @endcode
 */
typedef struct datamunge_stats_RootogramView {
  const double* count;    /**< Count coordinates. */
  const double* observed; /**< Observed frequencies. */
  const double* expected; /**< Expected frequencies. */
  size_t size;            /**< Number of entries in each array. */
  datamunge_text model;   /**< Panel title. */
} datamunge_stats_RootogramView;

/** @brief Draws bars hanging from square-root expected frequencies.
 *  @param plot Destination builder.
 *  @param rootogram Nonempty panel data.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for empty data, or a plot-builder error.
 *  @par Example
 *  @code
 *  const double count[] = {0, 1}, observed[] = {3, 2}, expected[] = {2.5, 2.5};
 *  const datamunge_stats_RootogramView root = {count, observed, expected, 2, {"Fit", 3}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_rootogram(&plot, &root);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_rootogram(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_RootogramView* rootogram);

/** @brief Calculates shared y limits for a set of hanging rootograms, including 5% padding.
 *  @param rootograms One record per model.
 *  @param count Number of models.
 *  @param lower Receives the lower limit.
 *  @param upper Receives the upper limit.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT if no models or an output is missing.
 *  @par Example
 *  @code
 *  const double count[] = {0, 1}, observed[] = {3, 2}, expected[] = {2.5, 2.5};
 *  const datamunge_stats_RootogramView root = {count, observed, expected, 2, {"Fit", 3}};
 *  double lower, upper;
 *  datamunge_stats_rootogram_limits(&root, 1, &lower, &upper);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_rootogram_limits(const datamunge_stats_RootogramView* rootograms,
    size_t count, double* lower, double* upper);

/** @brief Borrowed predictions and their zero-based reference-grid setting indices.
 *  @par Example
 *  @code
 *  const size_t setting[] = {0, 1};
 *  const double mean[] = {.3, .8};
 *  const datamunge_stats_GLMPredictionRows pred = {setting, mean, NULL, NULL, 2};
 *  (void)pred;
 *  @endcode
 */
typedef struct datamunge_stats_GLMPredictionRows {
  const size_t* setting; /**< Grid setting of each prediction, in input row order. */
  const double* mean;    /**< Fitted probability of each row. */
  const double* lower;   /**< Lower confidence limits, or NULL for a surface. */
  const double* upper;   /**< Upper confidence limits, or NULL for a surface. */
  size_t count;        /**< Number of prediction rows. */
} datamunge_stats_GLMPredictionRows;

/** @brief Borrowed samples to overlay on a probability curve or surface.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, response[] = {0, 1};
 *  const datamunge_stats_GLMObservedPoints sample = {x, NULL, response, 2};
 *  (void)sample;
 *  @endcode
 */
typedef struct datamunge_stats_GLMObservedPoints {
  const double* x;        /**< First predictor values. */
  const double* y;        /**< Second predictor values for a surface, or NULL for a curve. */
  const double* response; /**< Responses in sample order. */
  size_t count;           /**< Number of samples in each populated column. */
} datamunge_stats_GLMObservedPoints;

/** @brief Builds a regularly spaced axis across the observed predictor range.
 *  @param observed Predictor values.
 *  @param padded Adds 5% of the range at each end, with a minimum reference range of 1e-9.
 *  @param count Number of grid points.
 *  @param out Caller-provided array of count values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT if a grid or sample is empty.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1};
 *  double grid[3];
 *  datamunge_stats_glm_probability_axis(datamunge_cvec_f64_of(x, 2), false, 3, grid);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_probability_axis(datamunge_cvec_f64 observed, bool padded,
    size_t count, double* out);

/** @brief Plots average fitted probabilities, confidence limits and binned observed proportions.
 *  @param plot Destination builder.
 *  @param axis Predictor coordinates in setting order.
 *  @param n_axis Number of coordinates.
 *  @param predicted Predictions with confidence limits. Repeated settings are averaged.
 *  @param observed Sample predictors and responses.
 *  @param level Confidence level used for the supplied limits.
 *  @param x_label Predictor label.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid data, or an allocation or plot error.
 *  @par Example
 *  @code
 *  const size_t setting[] = {0, 1};
 *  const double x[] = {0, 1}, response[] = {0, 1};
 *  const double mean[] = {.3, .8}, low[] = {.2, .6}, high[] = {.4, .9};
 *  const datamunge_stats_GLMPredictionRows pred = {setting, mean, low, high, 2};
 *  const datamunge_stats_GLMObservedPoints sample = {x, NULL, response, 2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_logistic_curve(&plot, x, 2, &pred, &sample, .95, datamunge_text_of("Dose"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_logistic_curve(datamunge_plot_PlotBuilder* plot,
    const double* axis, size_t n_axis, const datamunge_stats_GLMPredictionRows* predicted,
    const datamunge_stats_GLMObservedPoints* observed, double level, datamunge_text x_label);

/** @brief Plots average fitted probabilities on a grid and highlights the 0.5 contour.
 *  @param plot Destination builder.
 *  @param x Increasing x coordinates.
 *  @param nx Number of x coordinates.
 *  @param y Increasing y coordinates, varying fastest in the setting index.
 *  @param ny Number of y coordinates.
 *  @param predicted Predictions whose settings cover the entire grid.
 *  @param observed Sample coordinates and binary responses.
 *  @param x_label Label of the x predictor.
 *  @param y_label Label of the y predictor.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid data, or an allocation or plot error.
 *  @par Example
 *  @code
 *  const size_t setting[] = {0, 1, 2, 3};
 *  const double x[] = {0, 1}, y[] = {0, 2}, response[] = {0, 1}, mean[] = {.2, .4, .6, .8};
 *  const datamunge_stats_GLMPredictionRows pred = {setting, mean, NULL, NULL, 4};
 *  const datamunge_stats_GLMObservedPoints sample = {x, y, response, 2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_logistic_surface(&plot, x, 2, y, 2, &pred, &sample,
 *        datamunge_text_of("Dose"), datamunge_text_of("Age"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_logistic_surface(datamunge_plot_PlotBuilder* plot,
    const double* x, size_t nx, const double* y, size_t ny, const datamunge_stats_GLMPredictionRows* predicted,
    const datamunge_stats_GLMObservedPoints* observed, datamunge_text x_label, datamunge_text y_label);

/** @brief Draws log-odds coefficients on a labeled odds-ratio axis.
 *  @param plot Destination builder.
 *  @param models Borrowed coefficient sets.
 *  @param count Number of models.
 *  @param x_label Axis label.
 *  @return DATAMUNGE_OK, a coefficient plot or axis error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_stats_CoefficientEstimateView term = {{"Dose", 4}, .5, .1, .9};
 *  const datamunge_stats_CoefficientSetView model = {{"Model", 5}, &term, 1};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_odds_ratios(&plot, &model, 1, datamunge_text_of("Odds ratio"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_odds_ratios(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoefficientSetView* models, size_t count, datamunge_text x_label);

/** @brief Computes Wald intervals from model coefficients and diagonal covariance entries.
 *  @param names One name per coefficient.
 *  @param beta Coefficient estimates.
 *  @param covariance Square covariance matrix, read on the diagonal.
 *  @param level Confidence level in (0, 1).
 *  @param out Caller array with one term per coefficient. Names are borrowed.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid dimensions or confidence level.
 *  @par Example
 *  @code
 *  const double beta[] = {.3}, covariance[] = {.04};
 *  const datamunge_text name = {"Dose", 4};
 *  datamunge_stats_CoefficientEstimateView term;
 *  datamunge_stats_glm_wald_terms(&name, datamunge_cvec_f64_of(beta, 1),
 *      datamunge_cmat_f64_of(covariance, 1, 1), .95, &term);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_wald_terms(const datamunge_text* names, datamunge_cvec_f64 beta,
    datamunge_cmat_f64 covariance, double level, datamunge_stats_CoefficientEstimateView* out);

/** @brief Selects GLM plot terms and computes the fitted family's confidence intervals.
 *  @param names One label per coefficient, in order.
 *  @param beta Fitted coefficients.
 *  @param se Standard errors.
 *  @param family Fitted response family.
 *  @param df Residual degrees of freedom.
 *  @param level Confidence level in (0, 1).
 *  @param intercept Whether to include the term named "(Intercept)".
 *  @param out Caller storage for up to beta.size terms. Names are borrowed.
 *  @param count Receives the number written.
 *  @return DATAMUNGE_OK or a status from the input or interval checks.
 *  @par Example
 *  @code
 *  const double beta = .3, se = .2;
 *  const datamunge_text name = {"Dose", 4};
 *  datamunge_stats_CoefficientEstimateView term;
 *  size_t count;
 *  datamunge_stats_glm_interval_terms(&name, datamunge_cvec_f64_of(&beta, 1), datamunge_cvec_f64_of(&se, 1),
 *      DATAMUNGE_STATS_GLM_GAUSSIAN, 20, .95, false, &term, &count);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_interval_terms(const datamunge_text* names,
    datamunge_cvec_f64 beta, datamunge_cvec_f64 se, datamunge_stats_GLMFamily family, size_t df, double level,
    bool intercept, datamunge_stats_CoefficientEstimateView* out, size_t* count);

/** @brief Selects Firth logistic plot terms with their fitted profile intervals.
 *  @param names One label per coefficient, in order.
 *  @param beta Fitted coefficients.
 *  @param intervals Fitted profile intervals, one per coefficient.
 *  @param n_intervals Number of profile intervals.
 *  @param intercept Whether to include the term named "(Intercept)".
 *  @param out Caller storage for up to beta.size terms. Names are borrowed.
 *  @param count Receives the number written.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing inputs or profile intervals.
 *  @par Example
 *  @code
 *  const double beta = .3;
 *  const datamunge_text name = {"Dose", 4};
 *  const datamunge_stats_ProfileLikelihoodInterval interval = {.lower = {.value = .1}, .upper = {.value = .5}};
 *  datamunge_stats_CoefficientEstimateView term;
 *  size_t count;
 *  datamunge_stats_firth_interval_terms(&name, datamunge_cvec_f64_of(&beta, 1), &interval, 1, false, &term, &count);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_firth_interval_terms(const datamunge_text* names,
    datamunge_cvec_f64 beta, const datamunge_stats_ProfileLikelihoodInterval* intervals, size_t n_intervals,
    bool intercept, datamunge_stats_CoefficientEstimateView* out, size_t* count);

/** @brief Groups fitted means and averages squared residuals within each group.
 *  @param observed Observed responses.
 *  @param fitted Matching fitted means, used to sort the cases.
 *  @param groups Number of groups, between one and the number of cases.
 *  @param mean Caller array for mean fitted values in the groups.
 *  @param variance Caller array for means of squared residuals in the groups.
 *  @param size Caller array for group sizes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid dimensions, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double observed[] = {1, 3, 10, 30}, fitted[] = {2, 2, 20, 20};
 *  double mean[2], variance[2];
 *  size_t size[2];
 *  datamunge_stats_mean_variance(datamunge_cvec_f64_of(observed, 4), datamunge_cvec_f64_of(fitted, 4),
 *      2, mean, variance, size);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_mean_variance(datamunge_cvec_f64 observed, datamunge_cvec_f64 fitted,
    size_t groups, double* mean, double* variance, size_t* size);

/** @brief Evaluates a variance function at one mean.
 *  @param context User state.
 *  @param mean Mean on the response scale.
 *  @param out Receives the variance on the response scale.
 *  @return DATAMUNGE_OK on success, or a status aborting the figure.
 *  @par Example
 *  @code
 *  static datamunge_status example_variance(void* context, double mean, double* out) {
 *    (void)context;
 *    *out = mean;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    datamunge_stats_VarianceFn evaluate = example_variance;
 *    (void)evaluate;
 *  }
 *  @endcode
 */
typedef datamunge_status (*datamunge_stats_VarianceFn)(void* context, double mean, double* out);

/** @brief A labeled variance curve for the mean–variance figure.
 *  @par Example
 *  @code
 *  static datamunge_status example_variance(void* context, double mean, double* out) {
 *    (void)context;
 *    *out = mean;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    const datamunge_stats_VarianceCurveView curve = {{"Poisson", 7}, example_variance, NULL};
 *    (void)curve;
 *  }
 *  @endcode
 */
typedef struct datamunge_stats_VarianceCurveView {
  datamunge_text label;                   /**< Legend label. */
  datamunge_stats_VarianceFn evaluate; /**< Callback for one point. */
  void* context;                         /**< Callback state. */
} datamunge_stats_VarianceCurveView;

/** @brief Plots positive grouped means and variances on logarithmic axes.
 *  @param plot Destination builder.
 *  @param means Grouped fitted means.
 *  @param variances Matching group variances.
 *  @param curves Optional variance functions to overlay.
 *  @param curve_count Number of overlay curves.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, a callback or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double mean[] = {2, 20}, variance[] = {1, 100};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_mean_variance(&plot, datamunge_cvec_f64_of(mean, 2),
 *        datamunge_cvec_f64_of(variance, 2), NULL, 0);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mean_variance(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 means, datamunge_cvec_f64 variances, const datamunge_stats_VarianceCurveView* curves,
    size_t curve_count);

/** @brief Draws the fitted coefficient path and optional reference values.
 *  @param plot Destination builder.
 *  @param iterations IRLS iteration coordinates.
 *  @param coefficients One row of coefficient values per coefficient name.
 *  @param names Coefficient labels.
 *  @param count Number of coefficients.
 *  @param reference Empty view, or one horizontal reference per coefficient.
 *  @param reference_label Text for the reference entries in the legend.
 *  @param fit_iterations Number of iterations reported by the fit.
 *  @param converged Whether the fit converged.
 *  @param boundary Whether the fit is on the boundary.
 *  @return DATAMUNGE_OK, a validation or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double iteration[] = {0, 1}, beta[] = {0, .3};
 *  const datamunge_cvec_f64 path = {beta, 2, 1};
 *  const datamunge_text name = {"Dose", 4};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_glm_iterations(&plot, datamunge_cvec_f64_of(iteration, 2), &path, &name, 1,
 *        datamunge_cvec_f64_of(NULL, 0), datamunge_text_of("Target"), 1, true, false);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_glm_iterations(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 iterations, const datamunge_cvec_f64* coefficients, const datamunge_text* names, size_t count,
    datamunge_cvec_f64 reference, datamunge_text reference_label, size_t fit_iterations, bool converged, bool boundary);

/** @brief Averages each design column. Empty designs have zero column means.
 *  @param design Input design.
 *  @param out Caller array for design.cols means.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing storage.
 *  @par Example
 *  @code
 *  const double values[] = {0, 1, 2, 3};
 *  double means[2];
 *  datamunge_stats_glm_column_means(datamunge_cmat_f64_of(values, 2, 2), means);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_column_means(datamunge_cmat_f64 design, double* out);

/** @brief Sweeps a predictor over its range while holding other predictors at their column means.
 *  @param design Original design.
 *  @param column Predictor to vary.
 *  @param sweep Output design shaped sweep.rows by design.cols, with at least two rows.
 *  @param values Caller array of sweep.rows predictor coordinates.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible shapes.
 *  @par Example
 *  @code
 *  const double values[] = {0, 1, 2, 3};
 *  double sweep[6], axis[3];
 *  datamunge_stats_glm_sweep_design(datamunge_cmat_f64_of(values, 2, 2), 0,
 *      datamunge_mat_f64_of(sweep, 3, 2), axis);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_sweep_design(datamunge_cmat_f64 design, size_t column,
    datamunge_mat_f64 sweep, double* values);

/** @brief Draws class probabilities as curves or stacked ribbons.
 *  @param plot Destination panel.
 *  @param x Predictor coordinates, one per probability row.
 *  @param probabilities Probability columns in class order.
 *  @param classes Class display names.
 *  @param count Number of classes and probability columns.
 *  @param stacked Whether to draw cumulative bands.
 *  @param x_label Predictor label.
 *  @return DATAMUNGE_OK, an invalid shape or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1}, probabilities[] = {.7, .3, .2, .8};
 *  const datamunge_text names[] = {{"A", 1}, {"B", 1}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_class_probabilities(&plot, datamunge_cvec_f64_of(x, 2),
 *        datamunge_cmat_f64_of(probabilities, 2, 2), names, 2, true, datamunge_text_of("Dose"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_class_probabilities(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cmat_f64 probabilities, const datamunge_text* classes, size_t count,
    bool stacked, datamunge_text x_label);

/** @brief Borrowed predictors and display settings for a two-dimensional classification slice.
 *  @par Example
 *  @code
 *  const double values[] = {0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3};
 *  const datamunge_stats_GLMRegionView view = {datamunge_cmat_f64_of(values, 6, 2), 0, 1,
 *      {"x", 1}, {"y", 1}, 20};
 *  (void)view;
 *  @endcode
 */
typedef struct datamunge_stats_GLMRegionView {
  datamunge_cmat_f64 design; /**< Observed predictor matrix. */
  size_t x_column;          /**< Column varied across the horizontal axis. */
  size_t y_column;          /**< Column varied across the vertical axis. */
  datamunge_text x_label;   /**< Horizontal axis label. */
  datamunge_text y_label;   /**< Vertical axis label. */
  size_t resolution;       /**< Number of grid cells per axis, at least two. */
} datamunge_stats_GLMRegionView;

/** @brief Borrows class labels and coefficients for a multinomial-logistic prediction.
 *  @par Example
 *  @code
 *  const int64_t classes[] = {1, 2};
 *  const double beta[] = {.7, -.9};
 *  const datamunge_stats_MultinomialPlotFit fit = {classes, 2, 1, datamunge_cmat_f64_of(beta, 1, 2)};
 *  (void)fit;
 *  @endcode
 */
typedef struct datamunge_stats_MultinomialPlotFit {
  const int64_t* classes;           /**< Sorted fitted class labels. */
  size_t class_count;               /**< Number of fitted classes. */
  int64_t baseline;                  /**< Fitted baseline class label. */
  datamunge_cmat_f64 coefficients; /**< One row of coefficients per non-baseline class. */
} datamunge_stats_MultinomialPlotFit;

/** @brief Draws multinomial-logistic decision regions and labeled observations.
 *  @param plot Destination panel.
 *  @param region Predictors, slice columns and display settings.
 *  @param fit Borrowed class labels and model coefficients.
 *  @param labels Observed class indices in displayed class order.
 *  @param n_labels Number of observations.
 *  @param classes Displayed class names.
 *  @param count Number of displayed classes.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot error.
 *  @par Example
 *  @code
 *  const double values[] = {0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3};
 *  const datamunge_stats_GLMRegionView view = {datamunge_cmat_f64_of(values, 6, 2), 0, 1,
 *      {"x", 1}, {"y", 1}, 20};
 *  const int64_t classes[] = {1, 2};
 *  const double beta[] = {.7, -.9};
 *  const datamunge_stats_MultinomialPlotFit fit = {classes, 2, 1, datamunge_cmat_f64_of(beta, 1, 2)};
 *  const size_t labels[] = {0, 0, 0, 1, 1, 1};
 *  const datamunge_text names[] = {{"A", 1}, {"B", 1}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_multinomial_regions(&plot, &view, &fit, labels, 6, names, 2);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_multinomial_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMRegionView* region, const datamunge_stats_MultinomialPlotFit* fit,
    const size_t* labels, size_t n_labels, const datamunge_text* classes, size_t count);

/** @brief Draws discriminant decision regions with class means and 95% covariance ellipses.
 *  @param plot Destination panel.
 *  @param region Predictors, slice columns and display settings.
 *  @param fit Borrowed fitted discriminant model.
 *  @param labels Observed class labels, each present in the fit.
 *  @param n_labels Number of observations.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot error.
 *  @par Example
 *  @code
 *  const double values[] = {0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3};
 *  const datamunge_stats_GLMRegionView view = {datamunge_cmat_f64_of(values, 6, 2), 0, 1,
 *      {"x", 1}, {"y", 1}, 20};
 *  const datamunge_text labels[] = {{"A", 1}, {"A", 1}, {"A", 1}, {"B", 1}, {"B", 1}, {"B", 1}};
 *  datamunge_stats_RegularizedDiscriminantFit fit = {0};
 *  if (datamunge_stats_fit_regularized_discriminant(view.design, labels, 6, NULL, &fit) == DATAMUNGE_OK) {
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_discriminant_regions(&plot, &view, &fit, labels, 6);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *    datamunge_stats_RegularizedDiscriminantFit_clear(&fit);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_discriminant_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMRegionView* region, const datamunge_stats_RegularizedDiscriminantFit* fit,
    const datamunge_text* labels, size_t n_labels);

/** @brief Borrows a proportional-odds fit for plotting and slope comparisons.
 *  @par Example
 *  @code
 *  const double cutpoints[] = {.5}, beta[] = {1.2}, covariance[] = {.2, 0, 0, .1};
 *  const datamunge_stats_OrdinalPlotFit fit = {datamunge_cvec_f64_of(cutpoints, 1),
 *      datamunge_cvec_f64_of(beta, 1), 2, datamunge_cmat_f64_of(covariance, 2, 2)};
 *  (void)fit;
 *  @endcode
 */
typedef struct datamunge_stats_OrdinalPlotFit {
  datamunge_cvec_f64 cutpoints;    /**< Contiguous fitted cut-points. */
  datamunge_cvec_f64 coefficients; /**< Contiguous pooled slopes. */
  size_t level_count;              /**< Number of fitted categories. */
  datamunge_cmat_f64 covariance;  /**< Covariance of cut-points followed by slopes, for slope comparisons. */
} datamunge_stats_OrdinalPlotFit;

/** @brief Draws cumulative and individual category probabilities of a proportional-odds fit.
 *  @param cumulative Destination panel for cumulative probabilities.
 *  @param categories Destination panel for individual probabilities.
 *  @param design Original predictors.
 *  @param column Predictor swept across the horizontal axis.
 *  @param fit Borrowed proportional-odds fit.
 *  @param labels Category display names in order.
 *  @param count Number of category labels.
 *  @param x_label Predictor label.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot error.
 *  @par Example
 *  @code
 *  const double cutpoints[] = {.5}, beta[] = {1.2}, covariance[] = {.2, 0, 0, .1};
 *  const datamunge_stats_OrdinalPlotFit fit = {datamunge_cvec_f64_of(cutpoints, 1),
 *      datamunge_cvec_f64_of(beta, 1), 2, datamunge_cmat_f64_of(covariance, 2, 2)};
 *  const double x[] = {0, 1};
 *  const datamunge_text names[] = {{"low", 3}, {"high", 4}};
 *  datamunge_plot_RPlot* first = NULL;
 *  datamunge_plot_RPlot* second = NULL;
 *  if (datamunge_plot_RPlot_create(&first) == DATAMUNGE_OK &&
 *      datamunge_plot_RPlot_create(&second) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(first);
 *    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(second);
 *    datamunge_stats_plot_ordinal_probabilities(&a, &b, datamunge_cmat_f64_of(x, 2, 1), 0, &fit,
 *        names, 2, datamunge_text_of("Dose"));
 *  }
 *  datamunge_plot_RPlot_free(first);
 *  datamunge_plot_RPlot_free(second);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_ordinal_probabilities(datamunge_plot_PlotBuilder* cumulative,
    datamunge_plot_PlotBuilder* categories, datamunge_cmat_f64 design, size_t column,
    const datamunge_stats_OrdinalPlotFit* fit, const datamunge_text* labels, size_t count, datamunge_text x_label);

/** @brief Owned coefficient tables from each binary split, with their pooled reference intervals.
 *  @par Example
 *  @code
 *  datamunge_stats_ThresholdSlopes slopes = {0};
 *  datamunge_stats_ThresholdSlopes_clear(&slopes);
 *  @endcode
 */
typedef struct datamunge_stats_ThresholdSlopes {
  double* estimate;     /**< Split-by-coefficient point estimates in row-major order. */
  double* lower;        /**< Split-by-coefficient lower confidence limits. */
  double* upper;        /**< Split-by-coefficient upper confidence limits. */
  double* pooled;       /**< Pooled proportional-odds slopes. */
  double* pooled_lower; /**< Lower limits of the pooled slopes. */
  double* pooled_upper; /**< Upper limits of the pooled slopes. */
  size_t splits;        /**< Number of ordinal cut-points. */
  size_t coefficients;  /**< Number of slope columns. */
} datamunge_stats_ThresholdSlopes;

/** @brief Releases the slope tables and zeroes the record. Accepts NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_ThresholdSlopes slopes = {0};
 *  datamunge_stats_ThresholdSlopes_clear(&slopes);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_ThresholdSlopes_clear(datamunge_stats_ThresholdSlopes* slopes);

/** @brief Fits separate binary logits at each ordered cut-point and computes Wald intervals.
 *  @param design Original predictors, without an intercept.
 *  @param labels Ordered response labels.
 *  @param n_labels Number of responses.
 *  @param pooled Borrowed proportional-odds fit with a covariance matrix.
 *  @param weights Positive case weights, or an empty view for unit weights.
 *  @param level Confidence level in (0, 1).
 *  @param out Zero-initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible data or nonconvergence, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double cutpoints[] = {.5}, beta[] = {1.2}, covariance[] = {.2, 0, 0, .1};
 *  const datamunge_stats_OrdinalPlotFit fit = {datamunge_cvec_f64_of(cutpoints, 1),
 *      datamunge_cvec_f64_of(beta, 1), 2, datamunge_cmat_f64_of(covariance, 2, 2)};
 *  const double x[] = {0, 1, 2, 3, 4, 5};
 *  const int64_t labels[] = {0, 1, 0, 1, 0, 1};
 *  datamunge_stats_ThresholdSlopes slopes = {0};
 *  datamunge_stats_threshold_slopes(datamunge_cmat_f64_of(x, 6, 1), labels, 6, &fit,
 *      datamunge_cvec_f64_of(NULL, 0), .95, &slopes);
 *  datamunge_stats_ThresholdSlopes_clear(&slopes);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_threshold_slopes(datamunge_cmat_f64 design, const int64_t* labels,
    size_t n_labels, const datamunge_stats_OrdinalPlotFit* pooled, datamunge_cvec_f64 weights, double level,
    datamunge_stats_ThresholdSlopes* out);

/** @brief Borrowed slope estimates and reference intervals for one coefficient.
 *  @par Example
 *  @code
 *  const datamunge_text split = {"> low", 5};
 *  const double slope[] = {.2}, lower[] = {.1}, upper[] = {.4};
 *  const datamunge_stats_ThresholdSlopePanel panel = {{"Dose", 4}, &split,
 *      datamunge_cvec_f64_of(slope, 1), datamunge_cvec_f64_of(lower, 1), datamunge_cvec_f64_of(upper, 1),
 *      .25, .15, .35};
 *  (void)panel;
 *  @endcode
 */
typedef struct datamunge_stats_ThresholdSlopePanel {
  datamunge_text name;         /**< Coefficient title. */
  const datamunge_text* splits; /**< Ordered binary split labels. */
  datamunge_cvec_f64 estimate;  /**< Slope for each split. */
  datamunge_cvec_f64 lower;     /**< Lower confidence limit for each split. */
  datamunge_cvec_f64 upper;     /**< Upper confidence limit for each split. */
  double pooled;               /**< Pooled slope. */
  double pooled_lower;         /**< Pooled lower confidence limit. */
  double pooled_upper;         /**< Pooled upper confidence limit. */
} datamunge_stats_ThresholdSlopePanel;

/** @brief Draws individual split intervals with the pooled reference band.
 *  @param plot Destination panel.
 *  @param panel Names, estimates and intervals for one coefficient.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const datamunge_text split = {"> low", 5};
 *  const double slope[] = {.2}, lower[] = {.1}, upper[] = {.4};
 *  const datamunge_stats_ThresholdSlopePanel panel = {{"Dose", 4}, &split,
 *      datamunge_cvec_f64_of(slope, 1), datamunge_cvec_f64_of(lower, 1), datamunge_cvec_f64_of(upper, 1),
 *      .25, .15, .35};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_threshold_slope(&plot, &panel);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_threshold_slope(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_ThresholdSlopePanel* panel);

/** @brief Maximizer, scale and interval endpoints of a traced likelihood.
 *  @par Example
 *  @code
 *  const datamunge_stats_LikelihoodPlotSummary profile = {2, 1, 0, .04, 3.96, .04, 3.96, .95};
 *  (void)profile;
 *  @endcode
 */
typedef struct datamunge_stats_LikelihoodPlotSummary {
  double estimate;           /**< Maximum likelihood estimate. */
  double standard_error;     /**< Wald standard error. */
  double max_log_likelihood; /**< Log likelihood at the estimate. */
  double lower;              /**< Likelihood-ratio interval lower limit. */
  double upper;              /**< Likelihood-ratio interval upper limit. */
  double wald_lower;         /**< Wald interval lower limit. */
  double wald_upper;         /**< Wald interval upper limit. */
  double level;              /**< Interval coverage. */
} datamunge_stats_LikelihoodPlotSummary;

/** @brief Traces the log likelihood and determines its likelihood-ratio and Wald intervals.
 *  @param estimate Maximizer.
 *  @param standard_error Positive finite Wald standard error.
 *  @param profile Log likelihood with the parameter fixed.
 *  @param user Callback context.
 *  @param level Confidence level in (0, 1).
 *  @param points Number of grid points, at least five.
 *  @param width Grid half-width in standard errors, widened to cover the likelihood-ratio interval.
 *  @param lower_bound Inclusive lower parameter bound.
 *  @param upper_bound Inclusive upper parameter bound.
 *  @param out Summary, written on success.
 *  @param trace Receives a library-allocated array on success. Its first @p points entries are
 *         parameter values and the next @p points are log likelihoods. Release with datamunge_free().
 *  @return DATAMUNGE_OK, an invalid argument or interval error, or the callback's status.
 *  @par Example
 *  @code
 *  static datamunge_status example_profile(void* user, double x, double* out) {
 *    (void)user;
 *    *out = -x * x / 2;
 *    return DATAMUNGE_OK;
 *  }
 *  static void example(void) {
 *    datamunge_stats_LikelihoodPlotSummary profile;
 *    double* trace = NULL;
 *    if (datamunge_stats_likelihood_profile(0, 1, example_profile, NULL, .95, 21, 3, -4, 4,
 *                                          &profile, &trace) == DATAMUNGE_OK)
 *      datamunge_free(trace);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_likelihood_profile(double estimate, double standard_error,
    datamunge_stats_ProfileFn profile, void* user, double level, size_t points, double width, double lower_bound,
    double upper_bound, datamunge_stats_LikelihoodPlotSummary* out, double** trace);

/** @brief Plots the likelihood ratio and its Wald approximation with the interval limits.
 *  @param plot Destination panel.
 *  @param parameter Horizontal-axis label.
 *  @param summary Interval endpoints and maximizer.
 *  @param value Nonempty parameter grid.
 *  @param log_likelihood Log likelihood at each grid point.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const datamunge_stats_LikelihoodPlotSummary profile = {0, 1, 0, -1.96, 1.96, -1.96, 1.96, .95};
 *  const double value[] = {-2, -1, 0, 1, 2}, log_likelihood[] = {-2, -.5, 0, -.5, -2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_likelihood_profile(&plot, datamunge_text_of("coefficient"), &profile,
 *        datamunge_cvec_f64_of(value, 5), datamunge_cvec_f64_of(log_likelihood, 5));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_likelihood_profile(datamunge_plot_PlotBuilder* plot,
    datamunge_text parameter, const datamunge_stats_LikelihoodPlotSummary* summary, datamunge_cvec_f64 value,
    datamunge_cvec_f64 log_likelihood);

/** @brief Plots the likelihood profile of the Tweedie variance power and its interpolated interval.
 *  @param plot Destination panel.
 *  @param power Fitted variance power.
 *  @param points Profile points ordered by ascending power, as returned by Tweedie regression.
 *  @param count Number of profile points. At least three must have finite log likelihood.
 *  @param level Confidence level of the likelihood-ratio interval.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const datamunge_stats_TweedieProfilePoint points[] = {{1.2, 1, -3}, {1.5, 1, 0}, {1.8, 1, -3}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_tweedie_profile(&plot, 1.5, points, 3, .95);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tweedie_profile(datamunge_plot_PlotBuilder* plot, double power,
    const datamunge_stats_TweedieProfilePoint* points, size_t count, double level);

/** @brief Draws the working correlation heatmap and compares model-based and sandwich standard errors.
 *  @param working Destination heatmap panel.
 *  @param standard_errors Destination scatter panel.
 *  @param correlation Working correlation pattern.
 *  @param parameter Estimated working correlation.
 *  @param cluster_size Number of visits, at least one.
 *  @param model_covariance Covariance from the working model.
 *  @param sandwich_covariance Cluster-robust covariance.
 *  @param names One label per coefficient, in covariance order.
 *  @param count Number of coefficients, at least one.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double model[] = {4}, sandwich[] = {9};
 *  const datamunge_text name = {"intercept", 9};
 *  datamunge_plot_RPlot* a = NULL;
 *  datamunge_plot_RPlot* b = NULL;
 *  if (datamunge_plot_RPlot_create(&a) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&b) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder working = datamunge_plot_RPlot_builder(a);
 *    datamunge_plot_PlotBuilder errors = datamunge_plot_RPlot_builder(b);
 *    datamunge_stats_plot_gee_correlation(&working, &errors, DATAMUNGE_STATS_GEE_AR1, .4, 4,
 *        datamunge_cmat_f64_of(model, 1, 1), datamunge_cmat_f64_of(sandwich, 1, 1), &name, 1);
 *  }
 *  datamunge_plot_RPlot_free(a);
 *  datamunge_plot_RPlot_free(b);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_gee_correlation(datamunge_plot_PlotBuilder* working,
    datamunge_plot_PlotBuilder* standard_errors, datamunge_stats_GEECorrelation correlation, double parameter,
    size_t cluster_size, datamunge_cmat_f64 model_covariance, datamunge_cmat_f64 sandwich_covariance,
    const datamunge_text* names, size_t count);

/** @brief Borrowed coefficients and fitted values for beta regression plots.
 *  @par Example
 *  @code
 *  const double intercept = 0, log_precision = 2.3, mean[] = {.5, .5}, precision[] = {10, 10};
 *  const datamunge_stats_BetaPlotFit fit = {
 *    datamunge_cvec_f64_of(&intercept, 1), datamunge_cvec_f64_of(&log_precision, 1),
 *    datamunge_cvec_f64_of(mean, 2), datamunge_cvec_f64_of(precision, 2)
 *  };
 *  (void)fit;
 *  @endcode
 */
typedef struct datamunge_stats_BetaPlotFit {
  datamunge_cvec_f64 mean_coefficients;      /**< Contiguous logit-mean predictor coefficients. */
  datamunge_cvec_f64 precision_coefficients; /**< Contiguous log-precision predictor coefficients. */
  datamunge_cvec_f64 fitted_mean;            /**< One mean per observation. */
  datamunge_cvec_f64 fitted_precision;       /**< One precision per observation. */
} datamunge_stats_BetaPlotFit;

/** @brief Computes standardized beta residuals on the logit response scale.
 *  @param mean Fitted proportions.
 *  @param precision Fitted precisions.
 *  @param response Observed proportions strictly between 0 and 1.
 *  @param out Receives one value per response.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched sizes or invalid responses.
 *  @par Example
 *  @code
 *  const double mean = .3, precision = 10, response = .4;
 *  double residual;
 *  datamunge_stats_beta_weighted_residuals(datamunge_cvec_f64_of(&mean, 1),
 *      datamunge_cvec_f64_of(&precision, 1), datamunge_cvec_f64_of(&response, 1), &residual);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_beta_weighted_residuals(datamunge_cvec_f64 mean,
    datamunge_cvec_f64 precision, datamunge_cvec_f64 response, double* out);

/** @brief Draws beta predictive bands, a residual scatter and a normal Q-Q panel.
 *  @param fitted Destination for the response and its fitted beta distribution.
 *  @param residuals Destination for residuals plotted against the linear predictor.
 *  @param qq Destination for the normal Q-Q plot of the same residuals.
 *  @param fit Coefficients and fitted values.
 *  @param mean_design Design of the logit mean.
 *  @param precision_design Design of the log precision.
 *  @param response Observed proportions.
 *  @param column Mean-design column to vary. Other columns are held at their means.
 *  @param x_label Swept predictor's axis label.
 *  @param precision_row Fixed precision design. An empty view uses the column means.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot error.
 *  @par Example
 *  @code
 *  const double intercept = 0, log_precision = 2.3, response[] = {.4, .6}, one[] = {1, 1};
 *  const double mean[] = {.5, .5}, precision[] = {10, 10};
 *  const datamunge_stats_BetaPlotFit fit = {
 *    datamunge_cvec_f64_of(&intercept, 1), datamunge_cvec_f64_of(&log_precision, 1),
 *    datamunge_cvec_f64_of(mean, 2), datamunge_cvec_f64_of(precision, 2)
 *  };
 *  datamunge_plot_RPlot *a = NULL, *b = NULL, *c = NULL;
 *  if (datamunge_plot_RPlot_create(&a) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&b) == DATAMUNGE_OK &&
 *      datamunge_plot_RPlot_create(&c) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder fitted = datamunge_plot_RPlot_builder(a);
 *    datamunge_plot_PlotBuilder residuals = datamunge_plot_RPlot_builder(b);
 *    datamunge_plot_PlotBuilder qq = datamunge_plot_RPlot_builder(c);
 *    const datamunge_cmat_f64 design = datamunge_cmat_f64_of(one, 2, 1);
 *    datamunge_stats_plot_beta_regression(&fitted, &residuals, &qq, &fit, design, design,
 *        datamunge_cvec_f64_of(response, 2), 0, datamunge_text_of("intercept"), datamunge_cvec_f64_of(NULL, 0));
 *  }
 *  datamunge_plot_RPlot_free(a);
 *  datamunge_plot_RPlot_free(b);
 *  datamunge_plot_RPlot_free(c);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_beta_regression(datamunge_plot_PlotBuilder* fitted,
    datamunge_plot_PlotBuilder* residuals, datamunge_plot_PlotBuilder* qq, const datamunge_stats_BetaPlotFit* fit,
    datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design, datamunge_cvec_f64 response,
    size_t column, datamunge_text x_label, datamunge_cvec_f64 precision_row);

/** @brief Closes three nonnegative parts and projects them onto an equilateral triangle.
 *  @param a Left part.
 *  @param b Right part.
 *  @param c Top part.
 *  @param xy Receives two coordinates.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for negative parts, zero total or missing output.
 *  @par Example
 *  @code
 *  double coordinates[2];
 *  datamunge_stats_ternary_xy(1, 1, 1, coordinates);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_ternary_xy(double a, double b, double c, double xy[2]);

/** @brief Draws the ternary triangle, its interior grid and three named vertices.
 *  @param plot Destination plot.
 *  @param parts Labels of the left, right and top vertices, in that order.
 *  @return DATAMUNGE_OK or a plot error.
 *  @par Example
 *  @code
 *  const datamunge_text parts[] = {{"A", 1}, {"B", 1}, {"C", 1}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_ternary_frame(&plot, parts);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_ternary_frame(datamunge_plot_PlotBuilder* plot,
    const datamunge_text parts[3]);

/** @brief Borrowed coefficients of the mean and precision submodels for a Dirichlet plot.
 *  @par Example
 *  @code
 *  const double mean[] = {0, .2, -.2}, precision = 2;
 *  const datamunge_stats_DirichletPlotFit fit = {
 *    datamunge_cmat_f64_of(mean, 1, 3), datamunge_cvec_f64_of(&precision, 1), 0
 *  };
 *  (void)fit;
 *  @endcode
 */
typedef struct datamunge_stats_DirichletPlotFit {
  datamunge_cmat_f64 mean_coefficients;      /**< One column per part. */
  datamunge_cvec_f64 precision_coefficients; /**< Contiguous log-precision coefficients. */
  size_t base;                              /**< Reference part of the mean submodel. */
} datamunge_stats_DirichletPlotFit;

/** @brief Plots observed compositions and the fitted mean along a supplied design path.
 *  @param plot Destination plot.
 *  @param fit Coefficients of the fitted model, with at least three parts.
 *  @param response Observed compositions, with three columns.
 *  @param path_mean_design Mean design sampled along the path.
 *  @param path_precision_design Precision design sampled along the path.
 *  @param values Predictor values to label along the path. Both designs have at least two matching rows.
 *  @param parts Three component labels.
 *  @param x_label Predictor label.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double coefficients[] = {0, .2, -.2, 0, 1, -.5};
 *  const double predictor[] = {0, 1}, design[] = {1, 0, 1, 1}, z[] = {1, 1}, log_precision = 2;
 *  const double response[] = {.5, .3, .2};
 *  const datamunge_text parts[] = {{"A", 1}, {"B", 1}, {"C", 1}};
 *  const datamunge_stats_DirichletPlotFit fit = {
 *    datamunge_cmat_f64_of(coefficients, 2, 3), datamunge_cvec_f64_of(&log_precision, 1), 0
 *  };
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_dirichlet_path(&plot, &fit, datamunge_cmat_f64_of(response, 1, 3),
 *        datamunge_cmat_f64_of(design, 2, 2), datamunge_cmat_f64_of(z, 2, 1),
 *        datamunge_cvec_f64_of(predictor, 2), parts, datamunge_text_of("dose"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dirichlet_path(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DirichletPlotFit* fit, datamunge_cmat_f64 response, datamunge_cmat_f64 path_mean_design,
    datamunge_cmat_f64 path_precision_design, datamunge_cvec_f64 values, const datamunge_text parts[3],
    datamunge_text x_label);

/** @brief Plots observed compositions and a mean-design sweep with other predictors held at their means.
 *  @param plot Destination plot.
 *  @param fit Coefficients of the fitted model.
 *  @param mean_design Mean design of the observations.
 *  @param precision_design Precision design of the observations.
 *  @param response Observed compositions, with three columns.
 *  @param column Mean-design column to vary.
 *  @param parts Three component labels.
 *  @param x_label Predictor label.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double coefficients[] = {0, .2, -.2, 0, 1, -.5};
 *  const double design[] = {1, 0, 1, 1}, z[] = {1, 1}, log_precision = 2;
 *  const double response[] = {.5, .3, .2, .3, .6, .1};
 *  const datamunge_text parts[] = {{"A", 1}, {"B", 1}, {"C", 1}};
 *  const datamunge_stats_DirichletPlotFit fit = {
 *    datamunge_cmat_f64_of(coefficients, 2, 3), datamunge_cvec_f64_of(&log_precision, 1), 0
 *  };
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_dirichlet_paths(&plot, &fit, datamunge_cmat_f64_of(design, 2, 2),
 *        datamunge_cmat_f64_of(z, 2, 1), datamunge_cmat_f64_of(response, 2, 3), 1, parts,
 *        datamunge_text_of("dose"));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_dirichlet_paths(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_DirichletPlotFit* fit, datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design,
    datamunge_cmat_f64 response, size_t column, const datamunge_text parts[3], datamunge_text x_label);

/** @brief Formula settings and retained rows of the model used to simulate and refit a GLM.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMEnvelopeRefit refit = {0};
 *  (void)refit;
 *  @endcode
 */
typedef struct datamunge_stats_GLMEnvelopeRefit {
  const datamunge_stats_Formula* formula;       /**< Parsed model formula. */
  const datamunge_stats_FormulaFrame* frame;    /**< Borrowed original frame, indexed from zero. */
  const datamunge_stats_GLMOptions* options;    /**< Fitting controls, or NULL for defaults for the fitted family. */
  const datamunge_text* trials;                 /**< Optional binomial trial column. */
  const datamunge_text* weights;                /**< Optional prior weight column. */
  const size_t* fitted_rows;                    /**< One original row index per fitted mean, in fitted order. */
} datamunge_stats_GLMEnvelopeRefit;

/** @brief Optional simulation sampler; writes one response and returns a status.
 *  @param user Caller-owned sampling state.
 *  @param family Response family.
 *  @param grouped Nonzero for grouped binomial observations.
 *  @param mean Fitted mean.
 *  @param weight Effective prior weight, including trial count where applicable.
 *  @param dispersion Fitted dispersion.
 *  @param out Receives the simulated response.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMEnvelopeDraw use_native_sampler = NULL;
 *  (void)use_native_sampler;
 *  @endcode
 */
typedef datamunge_status (*datamunge_stats_GLMEnvelopeDraw)(void* user, datamunge_stats_GLMFamily family, int grouped,
    double mean, double weight, double dispersion, double* out);

/** @brief Simulates responses, refits the original formula, and builds a pointwise half-normal envelope.
 *  @param model Fitted response data in retained-row order. Empty prior weights are interpreted as unit weights.
 *  @param residuals Observed standardized residuals, one per retained row.
 *  @param refit Original formula, frame and row mapping.
 *  @param simulations Number of simulated refits.
 *  @param level Pointwise coverage.
 *  @param seed Seed for the native sampler.
 *  @param draw Optional custom sampler. With NULL, C samples from the fitted family using MT19937-64.
 *  @param user Context for @p draw.
 *  @param out Receives the owned envelope.
 *  @return DATAMUNGE_OK, or the first frame, allocation, sampling or refitting error.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 3, 4}, mean[] = {2.5, 2.5, 2.5, 2.5};
 *  const double residuals[] = {-1.5, -.5, .5, 1.5};
 *  const size_t rows[] = {0, 1, 2, 3};
 *  const datamunge_text name = {"y", 1};
 *  const datamunge_dstruct_ColumnView column = {0, 4, y, NULL, NULL};
 *  const datamunge_stats_FormulaFrame frame = {4, 1, &name, &column, 0};
 *  datamunge_stats_Formula formula = {0};
 *  const datamunge_stats_GLMResidualData fit = {datamunge_cvec_f64_of(mean, 4), datamunge_cvec_f64_of(y, 4),
 *      {0}, DATAMUNGE_STATS_GLM_GAUSSIAN, 1};
 *  if (datamunge_stats_formula_parse(datamunge_text_of("y ~ 1"), &formula) == DATAMUNGE_OK) {
 *    const datamunge_stats_GLMEnvelopeRefit refit = {&formula, &frame, NULL, NULL, NULL, rows};
 *    datamunge_stats_HalfNormalEnvelope envelope = {0};
 *    datamunge_stats_glm_refit_half_normal(&fit, residuals, &refit, 19, .95, 42, NULL, NULL, &envelope);
 *    datamunge_stats_HalfNormalEnvelope_clear(&envelope);
 *  }
 *  datamunge_stats_Formula_free(&formula);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_glm_refit_half_normal(const datamunge_stats_GLMResidualData* model,
    const double* residuals, const datamunge_stats_GLMEnvelopeRefit* refit, size_t simulations, double level,
    uint64_t seed, datamunge_stats_GLMEnvelopeDraw draw, void* user, datamunge_stats_HalfNormalEnvelope* out);

/** @brief Formula fit data borrowed by the marginal probability figures.
 *  @par Example
 *  @code
 *  datamunge_stats_GLMFormulaPlotFit plot_fit = {0};
 *  plot_fit.family = DATAMUNGE_STATS_GLM_BINOMIAL;
 *  (void)plot_fit;
 *  @endcode
 */
typedef struct datamunge_stats_GLMFormulaPlotFit {
  const datamunge_stats_DesignInfo* design; /**< Resolved fitted design. */
  datamunge_cvec_f64 coefficients;          /**< Coefficients in design order. */
  datamunge_cmat_f64 information_inverse;  /**< Unscaled inverse information for confidence bands. */
  datamunge_cvec_f64 response;              /**< Retained observations, as proportions for grouped binomial fits. */
  const size_t* fitted_rows;                 /**< One original row index per response. */
  double dispersion;                        /**< Dispersion of the fitted model. */
  size_t df;                                /**< Residual degrees of freedom. */
  datamunge_stats_GLMFamily family;          /**< Fitted family. */
  datamunge_stats_GLMBinomialLink link;      /**< Fitted binomial link. */
} datamunge_stats_GLMFormulaPlotFit;

/** @brief Draws a marginal binomial probability curve with a pointwise confidence band.
 *  @param plot Destination panel.
 *  @param fit Binomial fit and retained responses.
 *  @param frame Original source columns, starting at row zero.
 *  @param x Numeric source predictor to vary.
 *  @param level Confidence level in (0, 1).
 *  @return DATAMUNGE_OK or a formula, argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 1, 1}, beta[] = {0, 1}, information[] = {1, 0, 0, 1};
 *  const size_t rows[] = {0, 1, 2};
 *  const datamunge_text name = {"x", 1};
 *  const datamunge_dstruct_ColumnView column = {0, 3, x, NULL, NULL};
 *  const datamunge_stats_FormulaFrame frame = {3, 1, &name, &column, 0};
 *  const datamunge_stats_ResolvedColumn predictor = {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC,
 *                                                      .source_column = {"x", 1}};
 *  const datamunge_stats_DesignInfo design = {.has_intercept = 1, .columns = &predictor, .column_count = 1,
 *                                              .coefficient_count = 2};
 *  const datamunge_stats_GLMFormulaPlotFit fit = {&design, datamunge_cvec_f64_of(beta, 2),
 *      datamunge_cmat_f64_of(information, 2, 2), datamunge_cvec_f64_of(y, 3), rows, 1, 1,
 *      DATAMUNGE_STATS_GLM_BINOMIAL, DATAMUNGE_STATS_GLM_LOGIT};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_logistic_formula_curve(&plot, &fit, &frame, name, .95);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_logistic_formula_curve(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMFormulaPlotFit* fit, const datamunge_stats_FormulaFrame* frame, datamunge_text x,
    double level);

/** @brief Draws marginal binomial probabilities across two fitted numeric predictors.
 *  @param plot Destination panel.
 *  @param fit Binomial fit and retained responses.
 *  @param frame Original source columns, starting at row zero.
 *  @param x Horizontal source predictor.
 *  @param y Vertical source predictor, distinct from @p x.
 *  @param resolution Requested samples per axis. Values below eight use eight samples.
 *  @return DATAMUNGE_OK or a formula, argument, allocation or plot error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2}, y[] = {0, 1, 0}, response[] = {0, 1, 1}, beta[] = {0, 1, -.5};
 *  const size_t rows[] = {0, 1, 2};
 *  const datamunge_text names[] = {{"x", 1}, {"y", 1}};
 *  const datamunge_dstruct_ColumnView columns[] = {{0, 3, x, NULL, NULL}, {0, 3, y, NULL, NULL}};
 *  const datamunge_stats_FormulaFrame frame = {3, 2, names, columns, 0};
 *  const datamunge_stats_ResolvedColumn predictors[] = {
 *    {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC, .source_column = {"x", 1}},
 *    {.kind = DATAMUNGE_STATS_COLUMN_NUMERIC, .source_column = {"y", 1}}
 *  };
 *  const datamunge_stats_DesignInfo design = {.has_intercept = 1, .columns = predictors, .column_count = 2,
 *                                              .coefficient_count = 3};
 *  const datamunge_stats_GLMFormulaPlotFit fit = {&design, datamunge_cvec_f64_of(beta, 3), {0},
 *      datamunge_cvec_f64_of(response, 3), rows, 1, 0, DATAMUNGE_STATS_GLM_BINOMIAL, DATAMUNGE_STATS_GLM_LOGIT};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_logistic_formula_surface(&plot, &fit, &frame, names[0], names[1], 11);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_logistic_formula_surface(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GLMFormulaPlotFit* fit, const datamunge_stats_FormulaFrame* frame, datamunge_text x,
    datamunge_text y, size_t resolution);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GLM_PLOTS_H */
