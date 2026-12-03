/** @file profile_likelihood.c
 *  @brief Profile likelihood intervals by doubling search and bisection. */
#include <datamunge/stats/profile_likelihood.h>

#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>

typedef datamunge_stats_ProfileLikelihoodEndpoint Endpoint;
typedef datamunge_stats_ProfileLikelihoodOptions Options;

typedef struct {
  datamunge_stats_ProfileFn profile;
  void* user;
  double maximum;
  double cutoff;
} Score;

/* cutoff / 2 - max(0, l(estimate) - l(x)) in long double. */
static datamunge_status score(const Score* s, double x, long double* out) {
  double likelihood = 0;
  DATAMUNGE_TRY(s->profile(s->user, x, &likelihood));
  if (isnan(likelihood) || likelihood == INFINITY)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "profile_likelihood_interval: invalid profile log likelihood");
  const long double drop = (long double)s->maximum - likelihood;
  const double am = fabs(s->maximum);
  const double rounding = 32 * DBL_EPSILON * (1.0 < am ? am : 1.0);
  if (drop < -rounding)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "profile_likelihood_interval: profile exceeds likelihood at estimate");
  *out = s->cutoff / 2.0L - (0.0L < drop ? drop : 0.0L);
  return DATAMUNGE_OK;
}

/* Midpoint of two doubles with std::midpoint semantics (P0811R3): the correctly rounded
 * (a + b) / 2 when the sum cannot overflow; otherwise halve the operands before adding, leaving a
 * tiny operand (below twice DBL_MIN) unhalved so no precision is lost. */
static double midpoint(double a, double b) {
  const double safe = DBL_MAX / 2, tiny = DBL_MIN * 2;
  const double ma = fabs(a), mb = fabs(b);
  if (ma <= safe && mb <= safe) return (a + b) / 2;
  if (ma < tiny) return a + b / 2;
  if (mb < tiny) return a / 2 + b;
  return a / 2 + b / 2;
}

static Endpoint endpoint(double value, datamunge_stats_ProfileEndpointStatus status) {
  Endpoint e = {value, status};
  return e;
}

static datamunge_status find_endpoint(double estimate, double bound, int direction, const Score* sc, const Options* o,
                                      Endpoint* out) {
  if (estimate == bound) {
    *out = endpoint(bound, DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND);
    return DATAMUNGE_OK;
  }
  const double limit = isfinite(bound) ? bound : copysign(DBL_MAX, bound);
  double inside = estimate;
  long double step = o->initial_step;
  for (size_t i = 0; i < o->max_expansions; ++i) {
    const long double proposed = (long double)inside + direction * step, lim = limit;
    double outside = (double)(direction > 0 ? (lim < proposed ? lim : proposed) : (proposed < lim ? lim : proposed));
    if (outside == inside) outside = nextafter(inside, limit);
    if (outside == inside) break;
    long double value = 0;
    DATAMUNGE_TRY(score(sc, outside, &value));
    if (value == 0) {
      *out = endpoint(outside, DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING);
      return DATAMUNGE_OK;
    }
    if (value > 0) {
      inside = outside;
      if (inside == bound) {
        *out = endpoint(inside, DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND);
        return DATAMUNGE_OK;
      }
      step *= 2;
      continue;
    }
    for (size_t j = 0;; ++j) {
      const double middle = midpoint(inside, outside);
      double scale = o->initial_step;
      if (scale < fabs(inside)) scale = fabs(inside);
      if (scale < fabs(outside)) scale = fabs(outside);
      const long double width = fabsl((long double)inside / scale - (long double)outside / scale);
      if (width <= o->tolerance || middle == inside || middle == outside) {
        *out = endpoint(middle, DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING);
        return DATAMUNGE_OK;
      }
      if (j == o->max_bisections) break;
      long double mid_value = 0;
      DATAMUNGE_TRY(score(sc, middle, &mid_value));
      if (mid_value == 0) {
        *out = endpoint(middle, DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING);
        return DATAMUNGE_OK;
      }
      if (mid_value > 0)
        inside = middle;
      else
        outside = middle;
    }
    break;
  }
  *out = endpoint(inside, DATAMUNGE_STATS_PROFILE_ENDPOINT_SEARCH_LIMIT);
  return DATAMUNGE_OK;
}

static int positive(double x) { return x > 0 && isfinite(x); }

datamunge_status datamunge_stats_profile_likelihood_interval(double estimate, datamunge_stats_ProfileFn profile,
                                                             void* user, const Options* o,
                                                             datamunge_stats_ProfileLikelihoodInterval* out) {
  if (!profile || !isfinite(estimate) || !(o->confidence_level > 0 && o->confidence_level < 1) ||
      !(o->lower_bound < o->upper_bound) || estimate < o->lower_bound || estimate > o->upper_bound ||
      !positive(o->initial_step) || !positive(o->tolerance) || o->max_expansions == 0 || o->max_bisections == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profile_likelihood_interval: invalid estimate or search controls");
  Score sc = {profile, user, 0, 0};
  DATAMUNGE_TRY(profile(user, estimate, &sc.maximum));
  if (!isfinite(sc.maximum))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "profile_likelihood_interval: log likelihood at estimate must be finite");
  DATAMUNGE_TRY(datamunge_random_gamma_quantile(o->confidence_level, .5, 2, 1, &sc.cutoff));
  datamunge_stats_ProfileLikelihoodInterval r;
  r.likelihood_ratio_cutoff = sc.cutoff;
  if (sc.cutoff == 0) {
    r.lower = r.upper = endpoint(estimate, DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING);
    *out = r;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(find_endpoint(estimate, o->lower_bound, -1, &sc, o, &r.lower));
  DATAMUNGE_TRY(find_endpoint(estimate, o->upper_bound, 1, &sc, o, &r.upper));
  *out = r;
  return DATAMUNGE_OK;
}
