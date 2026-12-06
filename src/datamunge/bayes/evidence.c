/** @file evidence.c
 *  @brief Optimal bridge iteration and variance-corrected power-posterior quadrature. */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/evidence.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief Log weight of a draw outside the shared support. */
#define LOG_ZERO (-(long double)INFINITY)

/** @brief Midpoint without overflow, correctly rounded where possible (P0811 algorithm). */
static long double midpointl(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a;
  const long double abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Narrows a reported value to finite double range. */
static datamunge_status evidence_value(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "marginal likelihood: result exceeds double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Log of the sum of two weights when the first log weight is finite. */
static long double log_sum(long double finite_log_weight, long double other_log_weight) {
  const long double larger = finite_log_weight < other_log_weight ? other_log_weight : finite_log_weight;
  return larger + log1pl(expl(-fabsl(finite_log_weight - other_log_weight)));
}

/** @brief First and second weight moments under a running log scale. */
typedef struct bridge_weights {
  long double maximum; /**< Largest nonzero log weight seen so far. */
  long double sum;     /**< Sum of shifted weights. */
  long double squares; /**< Sum of squared shifted weights. */
} bridge_weights;

static void weights_add(bridge_weights* w, long double log_weight) {
  if (log_weight == LOG_ZERO) return;
  if (log_weight > w->maximum) {
    const long double scale = expl(w->maximum - log_weight);
    w->sum *= scale;
    w->squares *= scale * scale;
    w->maximum = log_weight;
  }
  const long double weight = expl(log_weight - w->maximum);
  w->sum += weight;
  w->squares += weight * weight;
}

static long double weights_log_mean(const bridge_weights* w, size_t count) {
  return w->maximum + logl(w->sum / (long double)count);
}

static long double weights_effective_count(const bridge_weights* w) { return w->sum * w->sum / w->squares; }

/** @brief Validates one sample and writes its log joint-to-proposal ratios. */
static datamunge_status log_ratios(const datamunge_bayes_BridgeLogDensities* sample, size_t size, int from_posterior,
                                   long double* ratios) {
  int overlaps = 0;
  for (size_t i = 0; i < size; ++i) {
    const double own = from_posterior ? sample[i].log_joint : sample[i].log_proposal;
    const double cross = from_posterior ? sample[i].log_proposal : sample[i].log_joint;
    if (!isfinite(own) || isnan(cross) || cross == INFINITY)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bridge_sampling: invalid log density on a draw");
    const long double ratio = (long double)sample[i].log_joint - sample[i].log_proposal;
    if (isfinite(cross) && !isfinite(ratio))
      return datamunge_error(DATAMUNGE_OVERFLOW, "bridge_sampling: log ratio exceeds working range");
    overlaps |= isfinite(cross) ? 1 : 0;
    ratios[i] = ratio;
  }
  if (!overlaps) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "bridge_sampling: each sample needs observed support overlap");
  return DATAMUNGE_OK;
}

static int compare_long_double(const void* a, const void* b) {
  const long double x = *(const long double*)a, y = *(const long double*)b;
  return (y < x) - (x < y);
}

/** @brief The bridge sums of both samples at estimate @p at. */
typedef struct bridge_state {
  const long double* target_ratios;
  size_t target_size;
  const long double* proposal_ratios;
  size_t proposal_size;
  long double log_target_fraction;
  long double log_proposal_fraction;
} bridge_state;

static void bridge_weights_at(const bridge_state* s, long double at, bridge_weights* numerator,
                              bridge_weights* denominator) {
  numerator->maximum = denominator->maximum = LOG_ZERO;
  numerator->sum = numerator->squares = denominator->sum = denominator->squares = 0;
  for (size_t i = 0; i < s->proposal_size; ++i)
    weights_add(numerator, -log_sum(s->log_target_fraction, s->log_proposal_fraction + (at - s->proposal_ratios[i])));
  for (size_t i = 0; i < s->target_size; ++i)
    weights_add(denominator, -log_sum(s->log_proposal_fraction, s->log_target_fraction + (s->target_ratios[i] - at)));
}

datamunge_status datamunge_bayes_bridge_sampling(const datamunge_bayes_BridgeLogDensities* posterior,
                                                 size_t posterior_size,
                                                 const datamunge_bayes_BridgeLogDensities* proposal,
                                                 size_t proposal_size, double tolerance, size_t max_iterations,
                                                 datamunge_bayes_BridgeSamplingResult* out) {
  if (posterior_size == 0 || proposal_size == 0 || !isfinite(tolerance) || tolerance <= 0 || max_iterations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bridge_sampling: samples and iteration controls must be valid");
  const size_t limit = SIZE_MAX / 2 / sizeof(long double);
  if (proposal_size > limit || posterior_size > limit - proposal_size)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "bridge_sampling: out of memory");
  const size_t total_size = posterior_size + proposal_size;
  long double* buffer = (long double*)datamunge_alloc(2 * total_size * sizeof(long double));
  if (!buffer) return datamunge_error(DATAMUNGE_NO_MEMORY, "bridge_sampling: out of memory");
  long double* target_ratios = buffer;
  long double* proposal_ratios = buffer + posterior_size;
  long double* finite_ratios = buffer + total_size;
  datamunge_status status = log_ratios(posterior, posterior_size, 1, target_ratios);
  if (status == DATAMUNGE_OK) status = log_ratios(proposal, proposal_size, 0, proposal_ratios);
  if (status != DATAMUNGE_OK) {
    datamunge_free(buffer);
    return status;
  }
  const long double total = (long double)posterior_size + (long double)proposal_size;
  bridge_state s = {target_ratios, posterior_size, proposal_ratios, proposal_size,
                    logl((long double)posterior_size / total), logl((long double)proposal_size / total)};

  /* Start from the median finite log ratio of the pooled samples. */
  size_t finite_count = 0;
  for (size_t i = 0; i < total_size; ++i)
    if (isfinite(buffer[i])) finite_ratios[finite_count++] = buffer[i];
  qsort(finite_ratios, finite_count, sizeof(long double), compare_long_double);
  long double estimate = finite_ratios[finite_count / 2];

  bridge_weights numerator, denominator;
  long double change = 0;
  size_t iterations = 0;
  do {
    bridge_weights_at(&s, estimate, &numerator, &denominator);
    change = weights_log_mean(&numerator, proposal_size) - weights_log_mean(&denominator, posterior_size);
    estimate += change;
    if (!isfinite(estimate)) {
      datamunge_free(buffer);
      return datamunge_error(DATAMUNGE_OVERFLOW, "bridge_sampling: iterative estimate exceeds working range");
    }
    ++iterations;
  } while (iterations < max_iterations && fabsl(change) > tolerance);

  bridge_weights_at(&s, estimate, &numerator, &denominator);
  datamunge_free(buffer);
  const long double overlap = midpointl(expl(weights_log_mean(&numerator, proposal_size)),
                                        expl(weights_log_mean(&denominator, posterior_size)));
  datamunge_bayes_BridgeSamplingResult r;
  DATAMUNGE_TRY(evidence_value(estimate, &r.log_evidence));
  DATAMUNGE_TRY(evidence_value(overlap, &r.overlap));
  DATAMUNGE_TRY(evidence_value(weights_effective_count(&denominator), &r.posterior_weight_ess));
  DATAMUNGE_TRY(evidence_value(weights_effective_count(&numerator), &r.proposal_weight_ess));
  DATAMUNGE_TRY(evidence_value(fabsl(change), &r.final_log_change));
  r.iterations = iterations;
  r.converged = fabsl(change) <= tolerance;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_thermodynamic_integration(const datamunge_bayes_PowerPosteriorRung* ladder,
                                                           size_t size,
                                                           datamunge_bayes_ThermodynamicIntegrationResult* out) {
  if (size < 2 || ladder[0].inverse_temperature != 0 || ladder[size - 1].inverse_temperature != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "thermodynamic_integration: ladder must span zero to one");
  long double trapezoidal = 0;
  long double correction = 0;
  for (size_t i = 0; i < size; ++i) {
    const datamunge_bayes_PowerPosteriorRung* rung = &ladder[i];
    if (!isfinite(rung->mean_log_likelihood) || !isfinite(rung->variance_log_likelihood) ||
        rung->variance_log_likelihood < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "thermodynamic_integration: invalid log-likelihood moments");
    if (i == 0) continue;
    const datamunge_bayes_PowerPosteriorRung* previous = &ladder[i - 1];
    const long double previous_temperature = previous->inverse_temperature;
    const long double temperature = rung->inverse_temperature;
    const long double step = temperature - previous_temperature;
    if (!(step > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "thermodynamic_integration: temperatures must strictly increase");
    /* Materialize the promoted arguments before the call for TinyCC. */
    const long double previous_mean = previous->mean_log_likelihood;
    const long double mean = rung->mean_log_likelihood;
    const long double average = midpointl(previous_mean, mean);
    const long double area = step * average;
    trapezoidal += area;
    correction += (step * step / 12.0L) * ((long double)rung->variance_log_likelihood - previous->variance_log_likelihood);
  }
  datamunge_bayes_ThermodynamicIntegrationResult r;
  DATAMUNGE_TRY(evidence_value(trapezoidal - correction, &r.log_evidence));
  DATAMUNGE_TRY(evidence_value(trapezoidal, &r.trapezoidal));
  DATAMUNGE_TRY(evidence_value(fabsl(correction), &r.discretization_error));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_thermodynamic_integration_draws(const double* inverse_temperatures,
                                                                 size_t temperature_count, const double* const* draws,
                                                                 const size_t* draw_sizes, size_t draw_rows,
                                                                 datamunge_bayes_ThermodynamicIntegrationResult* out) {
  if (temperature_count != draw_rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "thermodynamic_integration: provide draws for every temperature");
  if (temperature_count > SIZE_MAX / sizeof(datamunge_bayes_PowerPosteriorRung))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "thermodynamic_integration: out of memory");
  datamunge_bayes_PowerPosteriorRung* ladder = (datamunge_bayes_PowerPosteriorRung*)datamunge_alloc(
      (temperature_count ? temperature_count : 1) * sizeof(datamunge_bayes_PowerPosteriorRung));
  if (!ladder) return datamunge_error(DATAMUNGE_NO_MEMORY, "thermodynamic_integration: out of memory");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < temperature_count; ++i) {
    const double* row = draws[i];
    const size_t n = draw_sizes[i];
    int finite = 1;
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(row[j])) {
        finite = 0;
        break;
      }
    if (n < 2 || !finite) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "thermodynamic_integration: each rung needs at least two finite draws");
      goto done;
    }
    const long double anchor = row[0];
    long double mean = 0;
    long double sum_squared_deviations = 0;
    long double count = 0;
    for (size_t j = 0; j < n; ++j) {
      const long double shifted = (long double)row[j] - anchor;
      const long double delta = shifted - mean;
      mean += delta / ++count;
      sum_squared_deviations += delta * (shifted - mean);
    }
    ladder[i].inverse_temperature = inverse_temperatures[i];
    if ((status = evidence_value(anchor + mean, &ladder[i].mean_log_likelihood)) != DATAMUNGE_OK) goto done;
    if ((status = evidence_value(sum_squared_deviations / (count - 1), &ladder[i].variance_log_likelihood)) !=
        DATAMUNGE_OK)
      goto done;
  }
  status = datamunge_bayes_thermodynamic_integration(ladder, temperature_count, out);
done:
  datamunge_free(ladder);
  return status;
}
