/** @file power.c
 *  @brief Power and integer sample-size inversion for Gaussian and binomial designs. */
#include "../base/platform/floating_point.h"

#include <datamunge/stats/power.h>

#include <datamunge/random/distributions.h>
#include <datamunge/random/noncentral_distributions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

static const long double SQRT2L = 1.414213562373095048801688724209698079L;
static const long double PIL = 3.141592653589793238462643383279502884L;

static datamunge_status check_power_probability(double p) {
  if (!(p > 0 && p < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "power calculation: significance and target power must be in (0,1)");
  return DATAMUNGE_OK;
}

static double one_tail_level(double alpha, int two_sided) {
  if (!two_sided) return alpha;
  const double half = alpha / 2;
  return half < datamunge_double_true_min() ? datamunge_double_true_min() : half;
}

/* Standard normal quantile refined by two Newton steps on its smaller tail. */
static datamunge_status power_normal_quantile(double p, long double* out) {
  const long double small = (1 - p) < p ? (1 - p) : p;
  double q = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(p, 0.0, 1.0, &q));
  long double z = fabsl((long double)q);
  for (int i = 0; i < 2; ++i) {
    const long double tail = erfcl(z / SQRT2L) / 2;
    const long double density = expl(-z * z / 2) / sqrtl(2 * PIL);
    if (density > 0) z += (tail - small) / density;
  }
  *out = copysignl(z, (long double)(p - .5));
  return DATAMUNGE_OK;
}

static datamunge_status check_effect_options(double effect, double alpha, datamunge_stats_Alternative alternative) {
  DATAMUNGE_TRY(check_power_probability(alpha));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(effect))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power calculation: standardized effect must be finite");
  return DATAMUNGE_OK;
}

static long double oriented_effect(long double effect, datamunge_stats_Alternative alternative) {
  return alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED ? fabsl(effect)
         : alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS    ? -effect
                                                              : effect;
}

static datamunge_status t_power(double df, long double information, double effect, double alpha,
                                datamunge_stats_Alternative alternative, double* out) {
  if (effect == 0) {
    *out = alpha;
    return DATAMUNGE_OK;
  }
  const int two_sided = alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  const long double ncp = oriented_effect(effect, alternative) * sqrtl(information);
  const double tail = one_tail_level(alpha, two_sided);
  double cutoff = 0;
  DATAMUNGE_TRY(datamunge_random_noncentral_t_quantile(tail, df, 0, 0, &cutoff));
  if (isinf(cutoff)) {
    *out = cutoff > 0 ? 0 : 1;
    return DATAMUNGE_OK;
  }
  if (fabsl(ncp) > DBL_MAX) {
    *out = ncp > 0 ? 1 : 0;
    return DATAMUNGE_OK;
  }
  const double displacement = (double)ncp;
  double upper = 0;
  DATAMUNGE_TRY(datamunge_random_noncentral_t_cdf(cutoff, df, displacement, 0, &upper));
  if (!two_sided) {
    *out = upper;
    return DATAMUNGE_OK;
  }
  double lower = 0;
  DATAMUNGE_TRY(datamunge_random_noncentral_t_cdf(-cutoff, df, displacement, 1, &lower));
  const double sum = upper + lower;
  *out = sum < 1. ? sum : 1.;
  return DATAMUNGE_OK;
}

static datamunge_status pooled_power(size_t first, size_t second, double effect, double alpha,
                                     datamunge_stats_Alternative alternative, double* out) {
  const long double n = (long double)first, m = (long double)second;
  return t_power((double)(n + m - 2), (n / (n + m)) * m, effect, alpha, alternative, out);
}

static int favorable_effect(double effect, datamunge_stats_Alternative alternative) {
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) return effect < 0;
  return alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED ? effect != 0 : effect > 0;
}

static size_t gcd_size(size_t a, size_t b) {
  while (b != 0) {
    const size_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static datamunge_status fixed_allocation(size_t first, size_t second, size_t* a, size_t* b) {
  if (first == 0 || second == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample size: allocation units must be positive");
  const size_t divisor = gcd_size(first, second);
  *a = first / divisor;
  *b = second / divisor;
  return DATAMUNGE_OK;
}

typedef datamunge_status (*PowerFn)(const void* context, size_t n, double* out);

static datamunge_status reaches(PowerFn power, const void* context, size_t n, double target, int* out) {
  double p = 0;
  DATAMUNGE_TRY(power(context, n, &p));
  *out = p >= target;
  return DATAMUNGE_OK;
}

/* First admissible count in [minimum, maximum] whose power reaches target (doubling then bisection). */
static datamunge_status required_size(size_t minimum, size_t maximum, double target, int favorable, PowerFn power,
                                      const void* context, size_t* out) {
  if (minimum > maximum)
    return datamunge_error(DATAMUNGE_OVERFLOW, "sample size: no valid size at the requested allocation");
  int hit = 0;
  DATAMUNGE_TRY(reaches(power, context, minimum, target, &hit));
  if (hit) {
    *out = minimum;
    return DATAMUNGE_OK;
  }
  if (!favorable)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "sample size: the effect cannot attain target power in the specified direction");
  size_t lower = minimum, upper = minimum;
  for (;;) {
    if (upper == maximum)
      return datamunge_error(DATAMUNGE_OVERFLOW, "sample size: required size is beyond the representable range");
    upper = upper > maximum / 2 ? maximum : upper * 2;
    DATAMUNGE_TRY(reaches(power, context, upper, target, &hit));
    if (hit) break;
    lower = upper;
  }
  while (upper - lower > 1) {
    /* Integer midpoint rounded toward lower (P0811R3; lower < upper here). */
    const size_t mid = lower + (upper - lower) / 2;
    DATAMUNGE_TRY(reaches(power, context, mid, target, &hit));
    if (hit)
      upper = mid;
    else
      lower = mid;
  }
  *out = upper;
  return DATAMUNGE_OK;
}

static double normal_rejection_power(long double shift, long double boundary, long double variance, int two_sided) {
  if (variance == 0) return shift > boundary ? 1 : 0;
  const long double scale = SQRT2L * sqrtl(variance);
  const long double upper = erfcl((boundary - shift) / scale) / 2;
  const long double lower = two_sided ? erfcl((boundary + shift) / scale) / 2 : 0.L;
  const long double sum = upper + lower;
  return (double)(sum < 1.L ? sum : 1.L);
}

typedef struct {
  long double null_first, null_second;
  long double alt_first, alt_second;
  long double shift;
  long double critical;
  double alpha;
  int two_sided;
} TwoProportionReference;

static double reference_power(const TwoProportionReference* r, long double first, long double second) {
  const long double null_variance = r->null_first / first + r->null_second / second;
  const long double alternative_variance = r->alt_first / first + r->alt_second / second;
  if (r->shift == 0 && alternative_variance == null_variance) return r->alpha;
  return normal_rejection_power(r->shift, r->critical * sqrtl(null_variance), alternative_variance, r->two_sided);
}

static datamunge_status bernoulli_variance(double p, long double* out) {
  if (!(p >= 0 && p <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "two-proportion power: risks must be in [0,1]");
  *out = p * (1.L - p);
  return DATAMUNGE_OK;
}

static datamunge_status two_proportion_reference(double null_first, double null_second, double alt_first,
                                                 double alt_second, double alpha,
                                                 datamunge_stats_Alternative alternative, TwoProportionReference* r) {
  DATAMUNGE_TRY(check_power_probability(alpha));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(bernoulli_variance(null_first, &r->null_first));
  DATAMUNGE_TRY(bernoulli_variance(null_second, &r->null_second));
  if (r->null_first == 0 && r->null_second == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "two-proportion power: null risk difference must have positive variance");
  const long double shift = ((long double)alt_first - null_first) - ((long double)alt_second - null_second);
  const int two_sided = alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  const double tail = one_tail_level(alpha, two_sided);
  DATAMUNGE_TRY(bernoulli_variance(alt_first, &r->alt_first));
  DATAMUNGE_TRY(bernoulli_variance(alt_second, &r->alt_second));
  r->shift = oriented_effect(shift, alternative);
  long double q = 0;
  DATAMUNGE_TRY(power_normal_quantile(tail, &q));
  r->critical = -q;
  r->alpha = alpha;
  r->two_sided = two_sided;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_one_sample_t_test_power(size_t n, double standardized_effect, double alpha,
                                                         datamunge_stats_Alternative alternative, double* out) {
  DATAMUNGE_TRY(check_effect_options(standardized_effect, alpha, alternative));
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "one-sample t-test power: need at least two observations");
  return t_power((double)(n - 1), (long double)n, standardized_effect, alpha, alternative, out);
}

datamunge_status datamunge_stats_pooled_t_test_power(size_t first, size_t second, double standardized_effect,
                                                     double alpha, datamunge_stats_Alternative alternative,
                                                     double* out) {
  DATAMUNGE_TRY(check_effect_options(standardized_effect, alpha, alternative));
  if (first < 2 || second < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "pooled t-test power: need at least two observations per group");
  return pooled_power(first, second, standardized_effect, alpha, alternative, out);
}

typedef struct {
  double effect, alpha;
  datamunge_stats_Alternative alternative;
  size_t first, second;
} TContext;

static datamunge_status one_sample_at(const void* context, size_t n, double* out) {
  const TContext* c = (const TContext*)context;
  return t_power((double)(n - 1), (long double)n, c->effect, c->alpha, c->alternative, out);
}

static datamunge_status pooled_at(const void* context, size_t scale, double* out) {
  const TContext* c = (const TContext*)context;
  return pooled_power(c->first * scale, c->second * scale, c->effect, c->alpha, c->alternative, out);
}

datamunge_status datamunge_stats_one_sample_t_test_sample_size(double standardized_effect, double target_power,
                                                               double alpha, datamunge_stats_Alternative alternative,
                                                               size_t* out) {
  DATAMUNGE_TRY(check_effect_options(standardized_effect, alpha, alternative));
  DATAMUNGE_TRY(check_power_probability(target_power));
  const TContext c = {standardized_effect, alpha, alternative, 0, 0};
  return required_size(2, SIZE_MAX, target_power, favorable_effect(standardized_effect, alternative), one_sample_at,
                       &c, out);
}

datamunge_status datamunge_stats_pooled_t_test_sample_size(double standardized_effect, double target_power,
                                                           size_t allocation_first, size_t allocation_second,
                                                           double alpha, datamunge_stats_Alternative alternative,
                                                           size_t* first, size_t* second) {
  DATAMUNGE_TRY(check_effect_options(standardized_effect, alpha, alternative));
  DATAMUNGE_TRY(check_power_probability(target_power));
  size_t a = 0, b = 0;
  DATAMUNGE_TRY(fixed_allocation(allocation_first, allocation_second, &a, &b));
  const size_t minimum = (b < a ? b : a) == 1 ? 2 : 1;
  const size_t maximum = SIZE_MAX / (a < b ? b : a);
  const TContext c = {standardized_effect, alpha, alternative, a, b};
  size_t multiplier = 0;
  DATAMUNGE_TRY(required_size(minimum, maximum, target_power, favorable_effect(standardized_effect, alternative),
                              pooled_at, &c, &multiplier));
  *first = a * multiplier;
  *second = b * multiplier;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_one_way_anova_power(const double* means, size_t k, const size_t* group_sizes,
                                                     size_t group_sizes_size, double common_variance, double alpha,
                                                     double* out) {
  DATAMUNGE_TRY(check_power_probability(alpha));
  if (k < 2 || k != group_sizes_size || !(common_variance > 0) || !isfinite(common_variance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ANOVA power: need matched groups and a positive finite variance");
  long double scale = 0, residual_df = 0;
  for (size_t i = 0; i < k; ++i) {
    if (!isfinite(means[i]) || group_sizes[i] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "ANOVA power: means must be finite and every group size positive");
    const long double a = fabsl((long double)means[i]);
    scale = scale < a ? a : scale;
    residual_df += group_sizes[i] - 1;
  }
  if (!(residual_df > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ANOVA power: residual degrees of freedom must be positive");
  if (scale == 0) {
    *out = alpha;
    return DATAMUNGE_OK;
  }
  const long double anchor = means[0];
  long double center = 0, weight = 0, between = 0;
  for (size_t i = 0; i < k; ++i) {
    const long double difference = (long double)means[i] - anchor;
    const long double value = isfinite(difference) ? difference / scale : means[i] / scale - anchor / scale;
    const long double added = (long double)group_sizes[i];
    const long double total = weight + added;
    const long double delta = value - center;
    between += delta * delta * (weight / total) * added;
    center += delta * (added / total);
    weight = total;
  }
  if (between == 0) {
    *out = alpha;
    return DATAMUNGE_OK;
  }
  const long double scaled_sd = scale / sqrtl((long double)common_variance);
  const long double ncp = (between * scaled_sd) * scaled_sd;
  const double df1 = (double)(k - 1);
  const double df2 = (double)residual_df;
  double cutoff = 0;
  DATAMUNGE_TRY(datamunge_random_noncentral_f_quantile(alpha, df1, df2, 0, 0, &cutoff));
  if (isinf(cutoff)) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (ncp > DBL_MAX) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  return datamunge_random_noncentral_f_cdf(cutoff, df1, df2, (double)ncp, 0, out);
}

datamunge_status datamunge_stats_two_proportion_power(size_t first, size_t second, double null_first,
                                                      double null_second, double alternative_first,
                                                      double alternative_second, double alpha,
                                                      datamunge_stats_Alternative alternative, double* out) {
  if (first == 0 || second == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "two-proportion power: group sizes must be positive");
  TwoProportionReference r;
  DATAMUNGE_TRY(two_proportion_reference(null_first, null_second, alternative_first, alternative_second, alpha,
                                         alternative, &r));
  *out = reference_power(&r, (long double)first, (long double)second);
  return DATAMUNGE_OK;
}

typedef struct {
  const TwoProportionReference* reference;
  size_t first, second;
} PContext;

static datamunge_status proportion_at(const void* context, size_t n, double* out) {
  const PContext* c = (const PContext*)context;
  *out = reference_power(c->reference, (long double)(c->first * n), (long double)(c->second * n));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_two_proportion_sample_size(double null_first, double null_second,
                                                            double alternative_first, double alternative_second,
                                                            double target_power, size_t allocation_first,
                                                            size_t allocation_second, double alpha,
                                                            datamunge_stats_Alternative alternative, size_t* first,
                                                            size_t* second) {
  DATAMUNGE_TRY(check_power_probability(target_power));
  TwoProportionReference r;
  DATAMUNGE_TRY(two_proportion_reference(null_first, null_second, alternative_first, alternative_second, alpha,
                                         alternative, &r));
  size_t a = 0, b = 0;
  DATAMUNGE_TRY(fixed_allocation(allocation_first, allocation_second, &a, &b));
  const size_t maximum = SIZE_MAX / (a < b ? b : a);
  const PContext c = {&r, a, b};
  size_t multiplier = 0;
  DATAMUNGE_TRY(required_size(1, maximum, target_power, r.shift > 0, proportion_at, &c, &multiplier));
  *first = a * multiplier;
  *second = b * multiplier;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_schoenfeld_event_count(double hazard_ratio, double allocation_fraction,
                                                        double target_power, double alpha,
                                                        datamunge_stats_Alternative alternative, size_t* out) {
  DATAMUNGE_TRY(check_power_probability(alpha));
  DATAMUNGE_TRY(check_power_probability(target_power));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!(hazard_ratio > 0) || !isfinite(hazard_ratio) || !(allocation_fraction > 0 && allocation_fraction < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Schoenfeld event count: require a positive finite ratio and allocation strictly in (0,1)");
  if (target_power <= alpha) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const long double log_ratio = logl((long double)hazard_ratio);
  if (!favorable_effect((double)log_ratio, alternative))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "Schoenfeld event count: the ratio cannot attain target power in the specified direction");
  const double tail = one_tail_level(alpha, alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED);
  const long double allocation = allocation_fraction;
  long double qp = 0, qt = 0;
  DATAMUNGE_TRY(power_normal_quantile(target_power, &qp));
  DATAMUNGE_TRY(power_normal_quantile(tail, &qt));
  const long double quantiles = qp - qt;
  const long double scaled = quantiles / (fabsl(log_ratio) * sqrtl(allocation * (1 - allocation)));
  const long double squared = ceill(scaled * scaled);
  const long double events = 1.L < squared ? squared : 1.L;
  if (events >= ldexpl(1.L, (int)(sizeof(size_t) * CHAR_BIT)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Schoenfeld event count: required count exceeds std::size_t");
  *out = (size_t)events;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cluster_design_effect(const size_t* cluster_sizes, size_t count, double rho,
                                                       datamunge_stats_ClusterDesignEffect* out) {
  if (count == 0 || !(rho >= 0 && rho <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "cluster design: require nonempty cluster sizes and correlation in [0,1]");
  long double individuals = 0, same_cluster_pairs = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t size = cluster_sizes[i];
    if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cluster design: cluster sizes must be positive");
    individuals += size;
    same_cluster_pairs += (long double)size * (size - 1);
  }
  const long double effect = 1 + rho * (same_cluster_pairs / individuals);
  out->design_effect = (double)effect;
  out->effective_sample_size = (double)(individuals / effect);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cluster_randomized_mean_power(const size_t* first, size_t first_count,
                                                               const size_t* second, size_t second_count, double rho,
                                                               double standardized_effect, double alpha,
                                                               datamunge_stats_Alternative alternative,
                                                               datamunge_stats_ClusterRandomizedPower* out) {
  DATAMUNGE_TRY(check_effect_options(standardized_effect, alpha, alternative));
  DATAMUNGE_TRY(datamunge_stats_cluster_design_effect(first, first_count, rho, &out->first));
  DATAMUNGE_TRY(datamunge_stats_cluster_design_effect(second, second_count, rho, &out->second));
  if (standardized_effect == 0) {
    out->power = alpha;
    return DATAMUNGE_OK;
  }
  const long double variance = 1.L / out->first.effective_sample_size + 1.L / out->second.effective_sample_size;
  const int two_sided = alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  long double q = 0;
  DATAMUNGE_TRY(power_normal_quantile(one_tail_level(alpha, two_sided), &q));
  const long double boundary = -q * sqrtl(variance);
  out->power = normal_rejection_power(oriented_effect(standardized_effect, alternative), boundary, variance, two_sided);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cluster_randomized_proportion_power(
    const size_t* first, size_t first_count, const size_t* second, size_t second_count, double rho,
    double null_first, double null_second, double alternative_first, double alternative_second, double alpha,
    datamunge_stats_Alternative alternative, datamunge_stats_ClusterRandomizedPower* out) {
  TwoProportionReference r;
  DATAMUNGE_TRY(two_proportion_reference(null_first, null_second, alternative_first, alternative_second, alpha,
                                         alternative, &r));
  DATAMUNGE_TRY(datamunge_stats_cluster_design_effect(first, first_count, rho, &out->first));
  DATAMUNGE_TRY(datamunge_stats_cluster_design_effect(second, second_count, rho, &out->second));
  out->power = reference_power(&r, out->first.effective_sample_size, out->second.effective_sample_size);
  return DATAMUNGE_OK;
}
