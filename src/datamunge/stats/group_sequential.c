/** @file group_sequential.c
 *  @brief Spending functions and the Armitage–McPherson–Rowe recursion for one-sided
 *         group-sequential designs. */
#include <datamunge/stats/group_sequential.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define GS_PI 3.141592653589793238462643383279502884
#define GS_E 2.718281828459045235360287471352662498
#define GS_SQRT2 1.414213562373095048801688724209698079

/* Simpson grid intervals per stage (even). */
enum { INTERVALS = 2000, BAND_INTERVALS = 400 };

static double phi(double x) { return exp(-.5 * x * x) / sqrt(2 * GS_PI); }

static double upper(double x) { return .5 * erfc(x / GS_SQRT2); }

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "group sequential: out of memory"); }

static datamunge_status check_fractions(const double* t, size_t n) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group sequential: need at least one look");
  for (size_t k = 0; k < n; ++k)
    if (!(t[k] > 0 && t[k] <= 1) || (k > 0 && !(t[k] > t[k - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group sequential: fractions must increase strictly within (0, 1]");
  return DATAMUNGE_OK;
}

/* Weighted sub-density of the score S_k = Z_k sqrt(t_k) on the continuation region (Simpson grid). */
typedef struct {
  double* s;
  double* weight;
  size_t size;
} Stage;

/* P(continue to here and Z >= bound); fills next (INTERVALS + 1 points) when not NULL. */
static double advance(const Stage* previous, double t_prev, double t, double bound, double drift, Stage* next) {
  const double dt = t - t_prev, sd = sqrt(dt), mean = drift * dt;
  const double c = bound * sqrt(t);
  double cross = 0;
  if (!previous) {
    cross = isinf(c) ? 0.0 : upper((c - mean) / sd);
  } else {
    for (size_t i = 0; i < previous->size; ++i)
      if (!isinf(c)) cross += previous->weight[i] * upper((c - previous->s[i] - mean) / sd);
  }
  if (next) {
    const double centre = drift * t, spread = sqrt(t);
    const double lo = centre - 9 * spread;
    const double lo_hi = lo + 1e-9 * spread;
    const double hi = isinf(c) ? centre + 9 * spread : (c < lo_hi ? lo_hi : c);
    const double h = (hi - lo) / (double)INTERVALS;
    next->size = INTERVALS + 1;
    for (size_t j = 0; j <= INTERVALS; ++j) {
      const double x = lo + h * (double)j;
      double density = 0;
      if (!previous) {
        density = phi((x - mean) / sd) / sd;
      } else {
        for (size_t i = 0; i < previous->size; ++i)
          density += previous->weight[i] * phi((x - previous->s[i] - mean) / sd) / sd;
      }
      const double simpson = (j == 0 || j == INTERVALS) ? 1.0 : (j % 2 ? 4.0 : 2.0);
      next->s[j] = x;
      next->weight[j] = density * simpson * h / 3;
    }
    if (c <= lo)
      for (size_t j = 0; j <= INTERVALS; ++j) next->weight[j] = 0.0;
  }
  return cross;
}

datamunge_status datamunge_stats_alpha_spent(double t, const datamunge_stats_AlphaSpending* spending, double* out) {
  if (!(t >= 0) || !isfinite(t))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_spent: t must be finite and nonnegative");
  const double a = spending->alpha;
  if (!(a > 0 && a < .5)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_spent: alpha must be in (0, 0.5)");
  t = 1.0 < t ? 1.0 : t;
  if (t == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  switch (spending->function) {
    case DATAMUNGE_STATS_SPENDING_OBRIEN_FLEMING: {
      double q = 0;
      DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - a / 2, 0.0, 1.0, &q));
      *out = 2 * upper(q / sqrt(t));
      return DATAMUNGE_OK;
    }
    case DATAMUNGE_STATS_SPENDING_POCOCK: *out = a * log1p((GS_E - 1) * t); return DATAMUNGE_OK;
    case DATAMUNGE_STATS_SPENDING_POWER:
      if (!(spending->parameter > 0) || !isfinite(spending->parameter))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_spent: power family needs rho > 0");
      *out = a * pow(t, spending->parameter);
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_SPENDING_HWANG_SHIH_DECANI: {
      const double g = spending->parameter;
      if (!isfinite(g)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_spent: gamma must be finite");
      *out = fabs(g) < 1e-12 ? a * t : a * expm1(-g * t) / expm1(-g);
      return DATAMUNGE_OK;
    }
  }
  *out = 0;
  return DATAMUNGE_OK;
}

/* Two stage buffers of INTERVALS + 1 points. */
static double* stage_buffers(Stage* a, Stage* b) {
  double* buf = (double*)datamunge_alloc(4 * (INTERVALS + 1) * sizeof(double));
  if (!buf) return NULL;
  a->s = buf, a->weight = buf + (INTERVALS + 1), a->size = 0;
  b->s = buf + 2 * (INTERVALS + 1), b->weight = buf + 3 * (INTERVALS + 1), b->size = 0;
  return buf;
}

static void swap_stages(Stage* a, Stage* b) {
  const Stage t = *a;
  *a = *b;
  *b = t;
}

datamunge_status datamunge_stats_group_sequential_boundaries(const double* fractions, size_t n,
                                                             const datamunge_stats_AlphaSpending* spending, double* z,
                                                             double* nominal_alpha, double* cumulative_alpha) {
  DATAMUNGE_TRY(check_fractions(fractions, n));
  Stage current, next;
  double* buf = stage_buffers(&current, &next);
  if (!buf) return no_memory();
  datamunge_status s = DATAMUNGE_OK;
  double spent = 0;
  for (size_t k = 0; k < n; ++k) {
    double cumulative = 0;
    s = datamunge_stats_alpha_spent(fractions[k], spending, &cumulative);
    if (s != DATAMUNGE_OK) break;
    const double target = cumulative - spent;
    const double t_prev = k ? fractions[k - 1] : 0.0;
    double bound;
    if (k == 0) {
      s = datamunge_random_normal_quantile(1 - target, 0.0, 1.0, &bound);
      if (s != DATAMUNGE_OK) break;
    } else if (!(target > 0)) {
      bound = INFINITY;
    } else {
      /* Crossing probability decreases in the boundary: bracket and use Illinois false position. */
      double lo = -2, hi = 12;
      double flo = advance(&current, t_prev, fractions[k], lo, 0, NULL) - target;
      double fhi = advance(&current, t_prev, fractions[k], hi, 0, NULL) - target;
      int side = 0;
      bound = hi;
      for (int it = 0; it < 200 && hi - lo > 1e-12; ++it) {
        bound = (lo * fhi - hi * flo) / (fhi - flo);
        const double f = advance(&current, t_prev, fractions[k], bound, 0, NULL) - target;
        if (f > 0) {
          lo = bound;
          flo = f;
          if (side == 1) fhi /= 2;
          side = 1;
        } else {
          hi = bound;
          fhi = f;
          if (side == -1) flo /= 2;
          side = -1;
        }
        if (fabs(f) < 1e-15) break;
      }
    }
    (void)advance(k ? &current : NULL, t_prev, fractions[k], bound, 0, &next);
    swap_stages(&current, &next);
    spent = cumulative;
    z[k] = bound;
    nominal_alpha[k] = isinf(bound) ? 0.0 : upper(bound);
    cumulative_alpha[k] = cumulative;
  }
  datamunge_free(buf);
  return s;
}

datamunge_status datamunge_stats_boundary_crossing_probabilities(const double* fractions, size_t n, const double* z,
                                                                 size_t nz, double drift, double* stage,
                                                                 double* cumulative, double* total,
                                                                 double* expected_fraction) {
  DATAMUNGE_TRY(check_fractions(fractions, n));
  if (nz != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "boundary_crossing_probabilities: need one boundary per look");
  int bad = !isfinite(drift);
  for (size_t k = 0; k < nz; ++k) bad = bad || isnan(z[k]);
  if (bad)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "boundary_crossing_probabilities: NaN boundary or nonfinite drift");
  Stage current, next;
  double* buf = stage_buffers(&current, &next);
  if (!buf) return no_memory();
  double running = 0, expected = 0;
  for (size_t k = 0; k < n; ++k) {
    const double t_prev = k ? fractions[k - 1] : 0.0;
    const int last = k + 1 == n;
    const double cross = advance(k ? &current : NULL, t_prev, fractions[k], z[k], drift, last ? NULL : &next);
    if (!last) swap_stages(&current, &next);
    running += cross;
    if (stage) stage[k] = cross;
    if (cumulative) cumulative[k] = running;
    expected += fractions[k] * cross;
  }
  datamunge_free(buf);
  *total = running;
  expected += fractions[n - 1] * (1 - running);
  if (expected_fraction) *expected_fraction = expected;
  return DATAMUNGE_OK;
}

static datamunge_status crossing_total(const double* fractions, size_t n, const double* z, size_t nz, double drift,
                                       double* total) {
  return datamunge_stats_boundary_crossing_probabilities(fractions, n, z, nz, drift, NULL, NULL, total, NULL);
}

datamunge_status datamunge_stats_drift_for_power(const double* fractions, size_t n, const double* z, size_t nz,
                                                 double power, double* out) {
  double size = 0, tot = 0;
  DATAMUNGE_TRY(crossing_total(fractions, n, z, nz, 0, &size));
  if (!(power > size && power < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "drift_for_power: power must lie between the size and 1");
  double lo = 0, hi = 1;
  for (;;) {
    DATAMUNGE_TRY(crossing_total(fractions, n, z, nz, hi, &tot));
    if (!(tot < power)) break;
    lo = hi;
    hi *= 2;
    if (hi > 1e3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "drift_for_power: power not reachable");
  }
  /* Illinois false position on power(drift) - target, which increases in the drift. */
  double flo = 0, fhi = 0;
  DATAMUNGE_TRY(crossing_total(fractions, n, z, nz, lo, &flo));
  flo -= power;
  DATAMUNGE_TRY(crossing_total(fractions, n, z, nz, hi, &fhi));
  fhi -= power;
  int side = 0;
  for (int it = 0; it < 100 && hi - lo > 1e-11; ++it) {
    const double mid = (lo * fhi - hi * flo) / (fhi - flo);
    double f = 0;
    DATAMUNGE_TRY(crossing_total(fractions, n, z, nz, mid, &f));
    f -= power;
    if (fabs(f) < 1e-14) {
      *out = mid;
      return DATAMUNGE_OK;
    }
    if (f < 0) {
      lo = mid;
      flo = f;
      if (side == 1) fhi /= 2;
      side = 1;
    } else {
      hi = mid;
      fhi = f;
      if (side == -1) flo /= 2;
      side = -1;
    }
  }
  *out = .5 * (lo + hi);
  return DATAMUNGE_OK;
}

/* Continuation sub-density of the score on [lo, hi] (BAND_INTERVALS + 1 points, or none). */
typedef Stage Band;

static double below(const Band* previous, double dt, double drift, double c) {
  const double sd = sqrt(dt), mean = drift * dt;
  if (!previous) return 1 - upper((c - mean) / sd);
  double p = 0;
  for (size_t i = 0; i < previous->size; ++i) p += previous->weight[i] * (1 - upper((c - previous->s[i] - mean) / sd));
  return p;
}

static void band(const Band* previous, double dt, double drift, double lo, double hi, Band* b) {
  const double sd = sqrt(dt), mean = drift * dt;
  b->size = 0;
  if (!(hi > lo)) return;
  const double h = (hi - lo) / (double)BAND_INTERVALS;
  for (size_t j = 0; j <= BAND_INTERVALS; ++j) {
    const double x = lo + h * (double)j;
    double density = 0;
    if (!previous)
      density = phi((x - mean) / sd) / sd;
    else
      for (size_t i = 0; i < previous->size; ++i)
        density += previous->weight[i] * phi((x - previous->s[i] - mean) / sd) / sd;
    const double simpson = (j == 0 || j == BAND_INTERVALS) ? 1.0 : (j % 2 ? 4.0 : 2.0);
    b->s[j] = x;
    b->weight[j] = density * simpson * h / 3;
  }
  b->size = BAND_INTERVALS + 1;
}

/* Futility boundaries for a drift; returns (in *out) the probability of ending below b_K at the last
 * look plus the beta spent before it. bands holds two bands of BAND_INTERVALS + 1 points. */
static datamunge_status futility_for_drift(const double* t, size_t n, const double* b,
                                           const datamunge_stats_AlphaSpending* beta, double drift, double* a,
                                           double* cumulative, Band* bands, double* out) {
  for (size_t k = 0; k < n; ++k) a[k] = 0.0, cumulative[k] = 0.0;
  Band* current = &bands[0];
  Band* fresh = &bands[1];
  int have = 0;
  double spent = 0;
  for (size_t k = 0; k < n; ++k) {
    const double dt = t[k] - (k ? t[k - 1] : 0.0), root = sqrt(t[k]);
    const Band* prev = have ? current : NULL;
    const double ub = b[k] * root;
    if (k + 1 == n) {
      spent += below(prev, dt, drift, ub);
      a[k] = b[k];
      cumulative[k] = spent;
      *out = spent;
      return DATAMUNGE_OK;
    }
    double spend = 0;
    DATAMUNGE_TRY(datamunge_stats_alpha_spent(t[k], beta, &spend));
    const double target = spend - spent;
    double lo = -12 * root + drift * t[k], hi = ub;
    if (below(prev, dt, drift, hi) <= target) {
      lo = hi;
    } else {
      for (int it = 0; it < 100 && hi - lo > 1e-10; ++it) {
        const double mid = .5 * (lo + hi);
        if (below(prev, dt, drift, mid) < target)
          lo = mid;
        else
          hi = mid;
      }
    }
    a[k] = lo / root;
    spent += below(prev, dt, drift, lo);
    cumulative[k] = spent;
    band(prev, dt, drift, lo, ub, fresh);
    Band* t2 = current;
    current = fresh;
    fresh = t2;
    have = 1;
  }
  *out = spent;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_group_sequential_futility(const double* fractions, size_t n,
                                                           const datamunge_stats_AlphaSpending* alpha_spending,
                                                           const datamunge_stats_AlphaSpending* beta_spending,
                                                           double* efficacy, double* futility, double* cumulative_alpha,
                                                           double* cumulative_beta, datamunge_stats_FutilityDesign* out) {
  DATAMUNGE_TRY(check_fractions(fractions, n));
  if (fractions[n - 1] != 1.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group_sequential_futility: the last fraction must be 1");
  if (!(beta_spending->alpha > 0 && beta_spending->alpha < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group_sequential_futility: total beta must lie in (0, 0.5)");
  double ignored = 0;
  DATAMUNGE_TRY(datamunge_stats_alpha_spent(.5, beta_spending, &ignored)); /* validates the futility spending */
  double* buf = (double*)datamunge_alloc((3 * n + 4 * (BAND_INTERVALS + 1)) * sizeof(double));
  if (!buf) return no_memory();
  double *nominal = buf, *a = nominal + n, *cum = a + n, *bb = cum + n;
  Band bands[2] = {{bb, bb + (BAND_INTERVALS + 1), 0},
                   {bb + 2 * (BAND_INTERVALS + 1), bb + 3 * (BAND_INTERVALS + 1), 0}};
  datamunge_stats_FutilityDesign d = {0, 0, 0};
  double f = 0, q1 = 0, q2 = 0;
  datamunge_status s =
      datamunge_stats_group_sequential_boundaries(fractions, n, alpha_spending, efficacy, nominal, cumulative_alpha);
  if (s != DATAMUNGE_OK) goto done;
  s = datamunge_random_normal_quantile(1 - alpha_spending->alpha, 0.0, 1.0, &q1);
  if (s != DATAMUNGE_OK) goto done;
  s = datamunge_random_normal_quantile(1 - beta_spending->alpha, 0.0, 1.0, &q2);
  if (s != DATAMUNGE_OK) goto done;
  d.fixed_drift = q1 + q2;
  {
    /* The beta spent by the end decreases in the drift; find where it equals the total beta. */
    double lo = .5 * d.fixed_drift, hi = 2 * d.fixed_drift;
    for (;;) {
      s = futility_for_drift(fractions, n, efficacy, beta_spending, hi, a, cum, bands, &f);
      if (s != DATAMUNGE_OK) goto done;
      if (!(f > beta_spending->alpha)) break;
      hi *= 1.5;
    }
    for (;;) {
      s = futility_for_drift(fractions, n, efficacy, beta_spending, lo, a, cum, bands, &f);
      if (s != DATAMUNGE_OK) goto done;
      if (!(f < beta_spending->alpha && lo > 1e-6)) break;
      lo *= .5;
    }
    for (int it = 0; it < 80 && hi - lo > 1e-9; ++it) {
      const double mid = .5 * (lo + hi);
      s = futility_for_drift(fractions, n, efficacy, beta_spending, mid, a, cum, bands, &f);
      if (s != DATAMUNGE_OK) goto done;
      if (f > beta_spending->alpha)
        lo = mid;
      else
        hi = mid;
    }
    d.drift = hi;
  }
  s = futility_for_drift(fractions, n, efficacy, beta_spending, d.drift, futility, cumulative_beta, bands, &f);
  if (s != DATAMUNGE_OK) goto done;
  d.inflation = (d.drift / d.fixed_drift) * (d.drift / d.fixed_drift);
  *out = d;
done:
  datamunge_free(buf);
  return s;
}
