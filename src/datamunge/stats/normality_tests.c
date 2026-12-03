/** @file normality_tests.c
 *  @brief Normal-reference transformations for standardized sample moments.
 */
#include <datamunge/stats/normality_tests.h>
#include <datamunge/stats/sample_moments.h>

#include <math.h>

/* Transforms sample skewness toward a standard normal reference. */
static long double skewness_z(long double skewness, long double n) {
  const long double y = skewness * sqrtl((n + 1) * (n + 3) / (6 * (n - 2)));
  /* Compute beta_2 - 3 directly to retain precision as it tends to zero. */
  const long double excess = 36 * (n * (n * (n - 5) - 19) + 35) / ((n - 2) * (n + 5) * (n + 7) * (n + 9));
  const long double w_squared_minus_one = (2 * excess) / (sqrtl(4 + 2 * excess) + 2);
  return asinhl(y * sqrtl(w_squared_minus_one / 2)) * sqrtl(2 / log1pl(w_squared_minus_one));
}

/* Transforms sample kurtosis using the Anscombe-Glynn reference. */
static long double kurtosis_z(long double excess, long double n) {
  const long double variance = 24 * n * (n - 2) * (n - 3) / ((n + 1) * (n + 1) * (n + 3) * (n + 5));
  const long double standardized = (excess + 6 / (n + 1)) / sqrtl(variance);
  const long double root_beta =
      6 * (n * (n - 5) + 2) / ((n + 7) * (n + 9)) * sqrtl(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)));
  const long double reciprocal = 2 / root_beta;
  const long double a = 6 + 4 * reciprocal * (reciprocal + hypotl(1.0L, reciprocal));
  const long double denominator = 1 + standardized * sqrtl(2 / (a - 4));
  const long double center = 1 - 2 / (9 * a);
  const long double root = cbrtl((1 - 2 / a) / denominator);
  return (center - root) * sqrtl(9 * a / 2);
}

/* Calibrates the sum of the two components with chi-square on two degrees of freedom. */
static void combine_moments(long double skewness, long double kurtosis, datamunge_stats_MomentNormalityResult* out) {
  const long double statistic = skewness + kurtosis;
  out->statistic = (double)statistic;
  out->p_value = (double)expl(-statistic / 2);
  out->skewness_contribution = (double)skewness;
  out->kurtosis_contribution = (double)kurtosis;
}

datamunge_status datamunge_stats_dagostino_pearson_test(const double* values, size_t n,
                                                        datamunge_stats_MomentNormalityResult* out) {
  datamunge_stats_SampleShape shape;
  long double skewness, kurtosis;
  if (n < 8)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dagostino_pearson_test: need at least eight observations");
  DATAMUNGE_TRY(datamunge_stats_sample_shape(values, n, 0, &shape));
  skewness = skewness_z(shape.skewness, (long double)n);
  kurtosis = kurtosis_z(shape.excess_kurtosis, (long double)n);
  combine_moments(skewness * skewness, kurtosis * kurtosis, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_jarque_bera_test(const double* values, size_t n,
                                                  datamunge_stats_MomentNormalityResult* out) {
  datamunge_stats_SampleShape shape;
  long double skewness, kurtosis;
  DATAMUNGE_TRY(datamunge_stats_sample_shape(values, n, 0, &shape));
  skewness = shape.skewness;
  kurtosis = shape.excess_kurtosis;
  combine_moments((long double)n * skewness * skewness / 6, (long double)n * kurtosis * kurtosis / 24, out);
  return DATAMUNGE_OK;
}
