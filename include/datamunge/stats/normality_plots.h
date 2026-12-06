/** @file normality_plots.h
 *  @brief Simultaneous normal Q-Q envelopes and normality plots (C++: normality_plots.hpp).
 */
#ifndef DATAMUNGE_STATS_NORMALITY_PLOTS_H
#define DATAMUNGE_STATS_NORMALITY_PLOTS_H
#include <datamunge/plot/plot.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Supplies one simulated normal sample.
 *  @param values Output buffer for n finite standard normal values.
 *  @param n Sample size.
 *  @param context Borrowed generator state, reused across both simulation sets.
 *  @return DATAMUNGE_OK or a callback status propagated to the caller.
 *  @see datamunge_stats_normal_qq_envelope */
typedef datamunge_status (*datamunge_stats_NormalQqSample)(double* values, size_t n, void* context);

/** @brief Owned normal Q-Q coordinates, limits, and attained simultaneous coverage.
 *  @par Example
 *  @code
 *  datamunge_stats_NormalQqEnvelope fit = {0};
 *  datamunge_stats_NormalQqEnvelope_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_normal_qq_envelope */
typedef struct datamunge_stats_NormalQqEnvelope {
  size_t size;             /**< Number of observations and coordinates. */
  double* theoretical;     /**< Normal quantiles at the Blom positions. */
  double* sample;          /**< Standardized observations in ascending order. */
  double* lower;           /**< Lower envelope coordinate for each order statistic. */
  double* upper;           /**< Upper envelope coordinate for each order statistic. */
  double pointwise_level; /**< Pointwise level used by the simultaneous envelope. */
  size_t outside;          /**< Number of sample points outside the envelope. */
  double coverage;         /**< Attained simultaneous coverage on a second simulated set. */
} datamunge_stats_NormalQqEnvelope;

/** @brief Releases and resets an owned or zero-initialized envelope.
 *  @param envelope Envelope to clear, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_NormalQqEnvelope fit = {0};
 *  datamunge_stats_NormalQqEnvelope_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_normal_qq_envelope */
DATAMUNGE_C_API void datamunge_stats_NormalQqEnvelope_clear(datamunge_stats_NormalQqEnvelope* envelope);

/** @brief Uses two independent simulated sets to construct and calibrate a simultaneous band.
 *  The envelope uses sorted sample-specific standardized values. Increase simulations
 *  when the attained simultaneous coverage falls below the requested level.
 *  @param sample At least three finite observations, with some variation.
 *  @param confidence Requested simultaneous level in (0, 1).
 *  @param simulations At least 99 simulations in each set.
 *  @param seed Seed for the default MT19937-64 normal generator.
 *  @param simulate Optional alternate normal sampler. NULL selects the native generator.
 *  @param context Borrowed state for simulate.
 *  @param out Receives the owned envelope and is cleared on error.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid samples or controls,
 *  DATAMUNGE_NO_MEMORY, or a callback status.
 *  @par Example
 *  @code
 *  const double x[] = {-1.2, -.4, .1, .3, 1.5};
 *  datamunge_stats_NormalQqEnvelope fit = {0};
 *  datamunge_stats_normal_qq_envelope(datamunge_cvec_f64_of(x, 5), .95, 999, 1, NULL, NULL, &fit);
 *  datamunge_stats_NormalQqEnvelope_clear(&fit);
 *  @endcode
 *  @par References
 *  - S. Aldor-Noiman et al. (2013), The power to see: a new graphical test of normality.
 *    The American Statistician 67(4), 249-260. doi:10.1080/00031305.2013.847865
 *  @see datamunge_stats_plot_normality */
DATAMUNGE_C_API datamunge_status datamunge_stats_normal_qq_envelope(datamunge_cvec_f64 sample, double confidence,
    size_t simulations, uint64_t seed, datamunge_stats_NormalQqSample simulate, void* context,
    datamunge_stats_NormalQqEnvelope* out);

/** @brief Draws the normal Q-Q envelope with the outside-point count and normality tests.
 *  Shapiro–Wilk is shown for n up to 5,000. Anderson–Darling always uses its own seeded
 *  Monte Carlo samples.
 *  @param plot Destination plot builder.
 *  @param sample At least three finite observations, with some variation.
 *  @param confidence Requested simultaneous level in (0, 1).
 *  @param simulations At least 99 simulations in each envelope set and for Anderson–Darling.
 *  @param seed Seed for the native generators.
 *  @param simulate Optional alternate sampler for the envelope.
 *  @param context Borrowed state for simulate.
 *  @return Envelope, test, or plot status.
 *  @par Example
 *  @code
 *  const double x[] = {-1.2, -.4, .1, .3, 1.5};
 *  datamunge_plot_RPlot* plot = NULL;
 *  datamunge_plot_RPlot_create(&plot);
 *  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *  datamunge_stats_plot_normality(&builder, datamunge_cvec_f64_of(x, 5), .95, 999, 1, NULL, NULL);
 *  datamunge_plot_RPlot_free(plot);
 *  @endcode
 *  @see datamunge_stats_normal_qq_envelope */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_normality(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 sample, double confidence, size_t simulations, uint64_t seed,
    datamunge_stats_NormalQqSample simulate, void* context);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_NORMALITY_PLOTS_H */
