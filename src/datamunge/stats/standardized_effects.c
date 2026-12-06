/** @file standardized_effects.c
 *  @brief Scale-safe standardized mean differences and noncentral-t intervals. */
#include <datamunge/stats/standardized_effects.h>

#include <datamunge/random/noncentral_distributions.h>
#include <datamunge/stats/detail/test_common.h>

#include "../random/kernels.h"

#include <float.h>
#include <math.h>

typedef long double ld;

static int sample_exponent(const double* first, size_t n, const double* second, size_t m) {
  double largest = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = fabs(first[i]);
    largest = largest < a ? a : largest;
  }
  for (size_t i = 0; i < m; ++i) {
    const double a = fabs(second[i]);
    largest = largest < a ? a : largest;
  }
  return largest == 0 ? 0 : ilogb(largest);
}

typedef struct {
  ld origin, mean_offset, squares;
} Moments;

/* Welford moments about the first observation of scalbn(a[i], -e) - scalbn(b[i], -e) (b may be NULL). */
static Moments shifted_moments(size_t n, const double* a, const double* b, int exponent) {
  Moments fit;
  fit.origin = b ? scalbnl((ld)a[0], -exponent) - scalbnl((ld)b[0], -exponent) : scalbnl((ld)a[0], -exponent);
  fit.mean_offset = 0;
  fit.squares = 0;
  for (size_t i = 1; i < n; ++i) {
    const ld observed = b ? scalbnl((ld)a[i], -exponent) - scalbnl((ld)b[i], -exponent) : scalbnl((ld)a[i], -exponent);
    const ld value = observed - fit.origin;
    const ld delta = value - fit.mean_offset;
    fit.mean_offset += delta / (i + 1);
    fit.squares += delta * (value - fit.mean_offset);
  }
  return fit;
}

static datamunge_status effect_result(ld contrast, ld sd, int exponent, size_t df, ld information,
                                      datamunge_stats_MeanDifferenceStandardization standardization, double level,
                                      datamunge_stats_StandardizedMeanDifference* out) {
  if (!(sd > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "standardized mean difference: standard deviation must be positive");
  const ld root_information = sqrtl(information);
  const ld cohen = contrast / sd;
  const ld t = cohen * root_information;
  if (fabsl(t) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW,
                           "standardized mean difference: observed t exceeds the finite double range");
  out->has_hedges_g = 0;
  out->hedges_g = 0;
  if (df > 1) {
    const ld half_df = df / 2.L;
    const ld log_j = datamunge_random_gamma_increment(half_df - .5L, .5L) - logl(half_df) / 2;
    out->has_hedges_g = 1;
    out->hedges_g = (double)(cohen * expl(log_j));
  }
  const double tail = (1 - level) / 2;
  double lower_ncp = 0, upper_ncp = 0;
  DATAMUNGE_TRY(datamunge_random_noncentral_t_noncentrality(tail, (double)t, (double)df, 0, &lower_ncp));
  if (tail == .5)
    upper_ncp = lower_ncp;
  else
    DATAMUNGE_TRY(datamunge_random_noncentral_t_noncentrality(tail, (double)t, (double)df, 1, &upper_ncp));
  const ld raw_sd = scalbnl(sd, exponent);
  out->cohen_d = (double)cohen;
  out->lower = (double)(lower_ncp / root_information);
  out->upper = (double)(upper_ncp / root_information);
  out->standardization = standardization;
  out->standardizer = raw_sd > DBL_MAX ? INFINITY : (double)raw_sd;
  out->degrees_of_freedom = df;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_one_sample_standardized_mean_difference(
    const double* sample, size_t n, double reference_mean, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(sample, n, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (!isfinite(reference_mean))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "standardized mean difference: the reference mean must be finite");
  const int exponent = sample_exponent(sample, n, NULL, 0);
  const Moments m = shifted_moments(n, sample, NULL, exponent);
  const ld contrast = m.mean_offset + (m.origin - scalbnl((ld)reference_mean, -exponent));
  return effect_result(contrast, sqrtl(m.squares / (n - 1)), exponent, n - 1, (ld)n,
                       DATAMUNGE_STATS_STANDARDIZATION_SAMPLE_SD, confidence_level, out);
}

datamunge_status datamunge_stats_paired_standardized_mean_difference(
    const double* first, size_t first_size, const double* second, size_t second_size, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(first, first_size, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(second, second_size, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (first_size != second_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "standardized mean difference: paired samples must have equal lengths");
  const int exponent = sample_exponent(first, first_size, second, second_size);
  const size_t n = first_size;
  const Moments m = shifted_moments(n, first, second, exponent);
  return effect_result(m.origin + m.mean_offset, sqrtl(m.squares / (n - 1)), exponent, n - 1, (ld)n,
                       DATAMUNGE_STATS_STANDARDIZATION_PAIRED_DIFFERENCE_SD, confidence_level, out);
}

datamunge_status datamunge_stats_pooled_standardized_mean_difference(
    const double* first, size_t first_size, const double* second, size_t second_size, double confidence_level,
    datamunge_stats_StandardizedMeanDifference* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(first, first_size, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(second, second_size, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  const int exponent = sample_exponent(first, first_size, second, second_size);
  const Moments a = shifted_moments(first_size, first, NULL, exponent);
  const Moments b = shifted_moments(second_size, second, NULL, exponent);
  const ld difference = (a.origin - b.origin) + (a.mean_offset - b.mean_offset);
  const size_t df = first_size - 1 + (second_size - 1);
  const ld n = (ld)first_size, m = (ld)second_size;
  return effect_result(difference, sqrtl((a.squares + b.squares) / df), exponent, df, (n / (n + m)) * m,
                       DATAMUNGE_STATS_STANDARDIZATION_POOLED_SD, confidence_level, out);
}
