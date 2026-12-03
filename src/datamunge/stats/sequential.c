/** @file sequential.c
 *  @brief Wald's SPRT and the bounded-mean normal-mixture confidence sequence. */
#include <datamunge/stats/sequential.h>

#include <math.h>
#include <stdint.h>

/* Monotone, exact-at-endpoints a + t (b - a) (C++20 std::lerp semantics). */
static double lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

datamunge_status datamunge_stats_SequentialProbabilityRatioTest_init(datamunge_stats_SequentialProbabilityRatioTest* self,
                                                                     double alpha, double beta) {
  if (!(alpha > 0 && beta > 0 && alpha < 1 && beta < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "sequential test: alpha and beta must be positive and sum to less than one");
  const double hi = alpha < beta ? beta : alpha, lo = beta < alpha ? beta : alpha;
  const long double gap = (1 - (long double)hi) - lo;
  if (!(gap > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sequential test: alpha and beta must sum to less than one");
  self->lower_boundary = gap < beta ? (double)(-log1pl(gap / beta)) : log(beta) - log1p(-alpha);
  self->upper_boundary = gap < alpha ? (double)(log1pl(gap / alpha)) : log1p(-beta) - log(alpha);
  self->log_likelihood_ratio = 0;
  self->decision = DATAMUNGE_STATS_SEQUENTIAL_CONTINUE;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SequentialProbabilityRatioTest_observe(datamunge_stats_SequentialProbabilityRatioTest* self,
                                                                        double log_likelihood_ratio,
                                                                        datamunge_stats_SequentialDecision* out) {
  if (isnan(log_likelihood_ratio))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sequential test: log likelihood increment cannot be NaN");
  if (self->decision == DATAMUNGE_STATS_SEQUENTIAL_CONTINUE) {
    self->log_likelihood_ratio += log_likelihood_ratio;
    if (self->log_likelihood_ratio <= self->lower_boundary)
      self->decision = DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_NULL;
    else if (self->log_likelihood_ratio >= self->upper_boundary)
      self->decision = DATAMUNGE_STATS_SEQUENTIAL_ACCEPT_ALTERNATIVE;
  }
  if (out) *out = self->decision;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_BoundedMeanConfidenceSequence_init(datamunge_stats_BoundedMeanConfidenceSequence* self,
                                                                    double lower, double upper,
                                                                    double confidence_level, double mixture_precision) {
  if (!(isfinite(lower) && isfinite(upper) && lower < upper) || !(confidence_level > 0 && confidence_level < 1) ||
      !(mixture_precision > 0 && isfinite(mixture_precision)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "bounded mean confidence sequence: invalid bounds, confidence or precision");
  self->lower = lower;
  self->upper = upper;
  self->precision = mixture_precision;
  self->log_error_penalty = -2 * log1pl(-(long double)confidence_level);
  self->size = 0;
  self->mean = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_BoundedMeanConfidenceSequence_observe(datamunge_stats_BoundedMeanConfidenceSequence* self,
                                                                       double value,
                                                                       datamunge_stats_BoundedMeanInterval* out) {
  if (!(value >= self->lower && value <= self->upper))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bounded mean confidence sequence: observation outside bounds");
  if (self->size == SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "bounded mean confidence sequence: observation count overflow");
  const long double width = (long double)self->upper - self->lower;
  const long double scaled = isfinite(width) ? ((long double)value - self->lower) / width
                                             : (.5L * value - .5L * self->lower) / (.5L * self->upper - .5L * self->lower);
  ++self->size;
  self->mean += (scaled - self->mean) / self->size;
  if (out) *out = datamunge_stats_BoundedMeanConfidenceSequence_current(self);
  return DATAMUNGE_OK;
}

datamunge_stats_BoundedMeanInterval datamunge_stats_BoundedMeanConfidenceSequence_current(
    const datamunge_stats_BoundedMeanConfidenceSequence* self) {
  datamunge_stats_BoundedMeanInterval r;
  if (self->size == 0) {
    r.size = 0;
    r.has_estimate = 0;
    r.estimate = 0;
    r.lower = self->lower;
    r.upper = self->upper;
    return r;
  }
  const long double variance = (long double)self->size / 4;
  const long double precision = self->precision + variance;
  const long double log_ratio =
      variance < self->precision ? log1pl(variance / self->precision) : logl(precision) - logl(self->precision);
  const long double radius = (sqrtl(precision) / self->size) * sqrtl(self->log_error_penalty + log_ratio);
  const long double lo = self->mean - radius, hi = self->mean + radius;
  r.size = self->size;
  r.has_estimate = 1;
  r.estimate = lerp(self->lower, self->upper, (double)self->mean);
  r.lower = lerp(self->lower, self->upper, (double)(0.0L < lo ? lo : 0.0L));
  r.upper = lerp(self->lower, self->upper, (double)(hi < 1.0L ? hi : 1.0L));
  return r;
}
