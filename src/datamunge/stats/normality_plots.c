/** @file normality_plots.c
 *  @brief Normal envelopes calibrated on independent simulations and native Q-Q plots.
 */
#include <datamunge/stats/normality_plots.h>
#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/additional_tests.h>
#include <datamunge/stats/edf_tests.h>

#include <fenv.h>
#include <math.h>
#include "normality_plots_impl.h"

/** @brief Preserves the original arithmetic order for mean, variance and standardization.
 *  @param values Mutable sample in its original row order.
 *  @param size Number of values, at least three. */
static void standardize(double* values, size_t size) {
  const double n = (double)size;
  double mean = 0, variance = 0;
  for (size_t i = 0; i < size; ++i)
    mean += values[i] / n;
  for (size_t i = 0; i < size; ++i)
    variance += (values[i] - mean) * (values[i] - mean) / (n - 1);
  const double sd = sqrt(variance);
  int unordered = 0;
  for (size_t i = 0; i < size; ++i) {
    values[i] = (values[i] - mean) / sd;
    unordered |= !!isnan(values[i]);
  }
  if (unordered)
    qsort(values, size, sizeof *values, diagnostic_compare_double);
  else
    diagnostic_sort_finite(values, size, 2 * sizeof(size_t) * CHAR_BIT);
}

/** @brief Fills one simulation from the native source, keeping its spare normal.
 *  @param out Receives the normal sample.
 *  @param n Number of draws.
 *  @param context Borrowed native random source.
 *  @return DATAMUNGE_OK or the source status. */
static datamunge_status generate_normals(double* out, size_t n, void* context) {
  datamunge_random_Source* source = context;
  for (size_t i = 0; i < n; ++i)
    DATAMUNGE_TRY(datamunge_random_normal(source, &out[i]));
  return DATAMUNGE_OK;
}

/** @brief Fills, checks and standardizes one simulation from the requested stream.
 *  @param draws Receives the sorted standardized values.
 *  @param n Number of draws.
 *  @param generate Normal sampler.
 *  @param context Borrowed sampler state.
 *  @return DATAMUNGE_OK, a validation error or the sampler status. */
static datamunge_status generate_sample(double* draws, size_t n, datamunge_stats_NormalQqSample generate,
    void* context) {
  for (size_t i = 0; i < n; ++i)
    draws[i] = NAN;
  DATAMUNGE_TRY(generate(draws, n, context));
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(draws[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: simulated observations must be finite");
  standardize(draws, n);
  if (!isfinite(draws[0]) || !isfinite(draws[n - 1]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: simulated sample cannot be standardized");
  return DATAMUNGE_OK;
}

/** @brief Finds the lower or upper insertion position in a sorted column.
 *  @param column Sorted non-NaN values.
 *  @param count Column length.
 *  @param value Value to locate.
 *  @param upper Nonzero to advance past equal values.
 *  @return Insertion index in [0, count]. */
static size_t bound(const double* column, size_t count, double value, int upper) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (column[mid] < value || (upper && column[mid] == value))
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

/** @brief Fills calibration columns then selects the band by an independent depth sample.
 *  @param fit Receives limits and coverage for the standardized sample.
 *  @param confidence Requested simultaneous level.
 *  @param b Number of simulations per set.
 *  @param generate,context Normal sampler and borrowed state.
 *  @param column Scratch matrix with b values per order statistic.
 *  @param draw Scratch space for one sample.
 *  @param counts Zero-initialized histogram of depths in [0, b].
 *  @return DATAMUNGE_OK, a validation error or the sampler status. */
static datamunge_status compute_envelope(datamunge_stats_NormalQqEnvelope* fit, double confidence, size_t b,
    datamunge_stats_NormalQqSample generate, void* context, double* column, double* draw, size_t* counts) {
  const size_t n = fit->size;
  for (size_t j = 0; j < b; ++j) {
    DATAMUNGE_TRY(generate_sample(draw, n, generate, context));
    for (size_t i = 0; i < n; ++i)
      column[i * b + j] = draw[i];
  }
  for (size_t i = 0; i < n; ++i)
    diagnostic_sort_finite(column + i * b, b, 2 * sizeof(size_t) * CHAR_BIT);
  for (size_t j = 0; j < b; ++j) {
    DATAMUNGE_TRY(generate_sample(draw, n, generate, context));
    size_t d = b;
    for (size_t i = 0; i < n && d; ++i) {
      const double* values = column + i * b;
      /* Only coordinates outside the current depth band can reduce the depth. */
      if (draw[i] < values[d - 1])
        d = bound(values, d - 1, draw[i], 1);
      if (d && draw[i] > values[b - d]) {
        const size_t suffix = d - 1;
        d = suffix - bound(values + b - suffix, suffix, draw[i], 0);
      }
    }
    ++counts[d];
  }
  const size_t miss = (size_t)floor((1 - confidence) * (double)b);
  size_t rank = miss < b ? miss : b - 1, k = 0;
  /* Locate the requested order statistic directly in the depth histogram. */
  while (rank >= counts[k])
    rank -= counts[k++];
  if (!k) k = 1;
  size_t outside = 0;
  for (size_t j = 0; j < k; ++j)
    outside += counts[j];
  fit->pointwise_level = 1 - 2.0 * (double)(k - 1) / (double)b;
  fit->coverage = (double)(b - outside) / (double)b;
  for (size_t i = 0; i < n; ++i) {
    fit->lower[i] = column[i * b + k - 1];
    fit->upper[i] = column[i * b + b - k];
    fit->outside += fit->sample[i] < fit->lower[i] || fit->sample[i] > fit->upper[i];
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_NormalQqEnvelope_clear(datamunge_stats_NormalQqEnvelope* fit) {
  if (fit) {
    datamunge_free(fit->theoretical);
    *fit = (datamunge_stats_NormalQqEnvelope){0};
  }
}

/** @brief Validates observations, level and simulation count before allocating.
 *  @param sample Real observations.
 *  @param confidence Requested simultaneous level.
 *  @param simulations Number of simulations per set.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status check_sample(datamunge_cvec_f64 sample, double confidence, size_t simulations) {
  if (sample.size < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: need at least 3 observations");
  if (!sample.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: missing observations");
  int varied = 0;
  for (size_t i = 0; i < sample.size; ++i) {
    const double value = datamunge_cvec_f64_get(sample, i);
    if (!isfinite(value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: observations must be finite");
    varied |= value != sample.data[0];
  }
  if (!varied)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: observations must not all be equal");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: confidence must lie in (0, 1)");
  if (simulations < 99)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: need at least 99 simulations");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_normal_qq_envelope(datamunge_cvec_f64 sample, double confidence,
    size_t simulations, uint64_t seed, datamunge_stats_NormalQqSample generate, void* context,
    datamunge_stats_NormalQqEnvelope* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_qq_envelope: missing output");
  *out = (datamunge_stats_NormalQqEnvelope){0};
  DATAMUNGE_TRY(check_sample(sample, confidence, simulations));
  const size_t n = sample.size;
  if (n > SIZE_MAX / simulations || n > SIZE_MAX / 4)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "normal_qq_envelope: workspace allocation");
  double* storage = datamunge_calloc(4 * n, sizeof(double));
  double* column = datamunge_calloc(n * simulations, sizeof(double));
  double* draw = datamunge_calloc(n, sizeof(double));
  size_t* counts = datamunge_calloc(simulations + 1, sizeof(size_t));
  datamunge_stats_NormalQqEnvelope fit = {.size = n, .theoretical = storage};
  datamunge_status status;
  if (!storage || !column || !draw || !counts) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "normal_qq_envelope: workspace allocation");
    goto done;
  }
  fit.sample = storage + n;
  fit.lower = storage + 2 * n;
  fit.upper = storage + 3 * n;
  for (size_t i = 0; i < n; ++i) {
    fit.sample[i] = datamunge_cvec_f64_get(sample, i);
    const double p = ((double)i + 0.625) / ((double)n + 0.25);
    status = datamunge_random_normal_quantile(p, 0, 1, &fit.theoretical[i]);
    if (status != DATAMUNGE_OK)
      goto done;
  }
  standardize(fit.sample, n);
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  if (!generate) {
    datamunge_random_MersenneTwister64_seed(&engine, seed);
    source = datamunge_random_MersenneTwister64_source(&engine);
    generate = generate_normals;
    context = &source;
  }
  status = compute_envelope(&fit, confidence, simulations, generate, context, column, draw, counts);

done:
  datamunge_free(counts);
  datamunge_free(draw);
  datamunge_free(column);
  if (status == DATAMUNGE_OK)
    *out = fit;
  else
    datamunge_stats_NormalQqEnvelope_clear(&fit);
  return status;
}

/** @brief Writes the original normality-test subtitle using locale-independent formatting.
 *  @param values,n Contiguous original observations and count.
 *  @param simulations Anderson–Darling Monte Carlo sample count.
 *  @param seed Anderson–Darling seed.
 *  @param text,size Writable subtitle buffer and its capacity.
 *  @return The first test or formatting status. */
static datamunge_status test_summary(const double* values, size_t n, size_t simulations, uint64_t seed,
    char* text, size_t size) {
  double shapiro_statistic = 0, shapiro_p = 0;
  datamunge_stats_HypothesisTestResult test = datamunge_stats_HypothesisTestResult_init();
  if (n <= 5000) {
    const datamunge_status status = datamunge_stats_shapiro_wilk_test(values, n, &test);
    shapiro_statistic = test.statistic;
    shapiro_p = test.p_value;
    datamunge_stats_HypothesisTestResult_clear(&test);
    if (status != DATAMUNGE_OK)
      return status;
  }
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  const datamunge_status status = datamunge_stats_anderson_darling_normal_test(values, n, simulations, &source, &test);
  const double ad_statistic = test.statistic, ad_p = test.p_value;
  datamunge_stats_HypothesisTestResult_clear(&test);
  if (status != DATAMUNGE_OK)
    return status;
  const int rounding = fegetround();
  const int changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int length = n <= 5000
      ? datamunge_text_snprintf(text, size, "Shapiro-Wilk W = %.3f (p = %.3g); A-D A² = %.3f (p = %.3g)",
          shapiro_statistic, shapiro_p, ad_statistic, ad_p)
      : datamunge_text_snprintf(text, size, "A-D A² = %.3f (p = %.3g)", ad_statistic, ad_p);
  if (changed)
    fesetround(rounding);
  return length < 0 || (size_t)length >= size
      ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "normal_qq_envelope: test label formatting") : DATAMUNGE_OK;
}

/** @brief Draws the envelope and the two groups of sample points in order.
 *  @param plot Destination builder.
 *  @param fit Computed envelope.
 *  @param x,y Sample-sized scratch arrays for coordinates.
 *  @return The first plot status. */
static datamunge_status draw_points(datamunge_plot_PlotBuilder* plot, const datamunge_stats_NormalQqEnvelope* fit,
    double* x, double* y) {
  const size_t n = fit->size, inside = n - fit->outside;
  DATAMUNGE_TRY(datamunge_plot_ribbon(plot, fit->theoretical, n, fit->lower, n, fit->upper, n,
      (datamunge_plot_RGB){37, 99, 235, 0.16}));
  const double endpoints[] = {fit->theoretical[0], fit->theoretical[n - 1]};
  DATAMUNGE_TRY(datamunge_plot_line(plot, endpoints, 2, endpoints, 2, datamunge_text_of(NULL),
      (datamunge_plot_RGB){107, 114, 128, 1}, 1.2));
  size_t kept = 0, crossed = inside;
  for (size_t i = 0; i < n; ++i) {
    const int outside = fit->sample[i] < fit->lower[i] || fit->sample[i] > fit->upper[i];
    const size_t index = outside ? crossed++ : kept++;
    x[index] = fit->theoretical[i];
    y[index] = fit->sample[i];
  }
  if (inside)
    DATAMUNGE_TRY(datamunge_plot_points(plot, x, inside, y, inside, datamunge_text_of("inside envelope"),
        (datamunge_plot_RGB){37, 99, 235, .8}, 3.5));
  if (fit->outside)
    DATAMUNGE_TRY(datamunge_plot_points(plot, x + inside, fit->outside, y + inside, fit->outside,
        datamunge_text_of("outside envelope"), (datamunge_plot_RGB){220, 38, 38, 1}, 4.5));
  return DATAMUNGE_OK;
}

/** @brief Adds the outside count, test labels and y limits to the plot.
 *  @param plot Destination builder.
 *  @param fit Computed envelope.
 *  @param confidence Requested simultaneous level.
 *  @param subtitle Formatted test summary.
 *  @return The first plot status. */
static datamunge_status label_plot(datamunge_plot_PlotBuilder* plot, const datamunge_stats_NormalQqEnvelope* fit,
    double confidence, const char* subtitle) {
  const size_t n = fit->size;
  const double a = fit->theoretical[0], b = fit->theoretical[n - 1];
  double lo = fit->sample[0] < a ? fit->sample[0] : a;
  double hi = fit->sample[n - 1] > b ? fit->sample[n - 1] : b;
  for (size_t i = 0; i < n; ++i) {
    if (fit->lower[i] < lo) lo = fit->lower[i];
    if (fit->upper[i] > hi) hi = fit->upper[i];
  }
  char label[160];
  const double level = 100 * confidence, coverage = 100 * fit->coverage;
  const int rounding = fegetround();
  const int changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int length = fit->coverage < confidence - 0.005
      ? datamunge_text_snprintf(label, sizeof label, "%zu of %zu outside the %g%% simultaneous envelope (attained %.1f%%)",
          fit->outside, n, level, coverage)
      : datamunge_text_snprintf(label, sizeof label, "%zu of %zu outside the %g%% simultaneous envelope", fit->outside, n, level);
  if (changed)
    fesetround(rounding);
  if (length < 0 || (size_t)length >= sizeof label)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "normal_qq_envelope: envelope label formatting");
  const datamunge_plot_RGB ink = fit->outside ? (datamunge_plot_RGB){220, 38, 38, 1} : (datamunge_plot_RGB){17, 24, 39, 1};
  DATAMUNGE_TRY(datamunge_plot_text(plot, a + 0.68 * (b - a), lo + 0.04 * (hi - lo),
      datamunge_text_n(label, (size_t)length), ink, 12, .5));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Normal Q-Q plot")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Standard normal quantile")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Standardized sample")));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot),
      lo - 0.06 * (hi - lo), hi + 0.2 * (hi - lo));
}

datamunge_status datamunge_stats_plot_normality(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 sample,
    double confidence, size_t simulations, uint64_t seed, datamunge_stats_NormalQqSample generate, void* context) {
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normality plot builder");
  datamunge_stats_NormalQqEnvelope fit = {0};
  DATAMUNGE_TRY(datamunge_stats_normal_qq_envelope(sample, confidence, simulations, seed, generate, context, &fit));
  const size_t n = sample.size;
  double* scratch = datamunge_calloc(2 * n, sizeof(double));
  datamunge_status status;
  if (!scratch) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "normal_qq_envelope: plot workspace allocation");
  } else {
    status = draw_points(plot, &fit, scratch, scratch + n);
    if (status == DATAMUNGE_OK) {
      const double* values = sample.data;
      if (sample.stride != 1) {
        for (size_t i = 0; i < n; ++i)
          scratch[i] = datamunge_cvec_f64_get(sample, i);
        values = scratch;
      }
      char subtitle[160];
      status = test_summary(values, n, simulations, seed, subtitle, sizeof subtitle);
      if (status == DATAMUNGE_OK)
        status = label_plot(plot, &fit, confidence, subtitle);
    }
  }
  datamunge_free(scratch);
  datamunge_stats_NormalQqEnvelope_clear(&fit);
  return status;
}
