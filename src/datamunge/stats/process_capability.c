/** @file process_capability.c
 *  @brief Capability indices, Bissell and chi-square intervals, and the constants d2 and c4. */
#include <datamunge/stats/process_capability.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

typedef datamunge_stats_CapabilityIndex Index;
typedef datamunge_stats_CapabilityOptions Options;

static Index nan_index(void) {
  Index i = {NAN, NAN, NAN};
  return i;
}

static Index bissell(double c, double n, double z) {
  if (!isfinite(c)) return nan_index();
  const double h = z * sqrt(1 / (9 * n * c * c) + 1 / (2 * (n - 1)));
  Index i = {c, c * (1 - h), c * (1 + h)};
  return i;
}

static datamunge_status chi_interval(double c, double df, double conf, Index* out) {
  if (!isfinite(c)) {
    *out = nan_index();
    return DATAMUNGE_OK;
  }
  const double a = (1 - conf) / 2;
  double ql = 0, qu = 0;
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(a, df, &ql));
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(1 - a, df, &qu));
  out->value = c;
  out->lower = c * sqrt(ql / df);
  out->upper = c * sqrt(qu / df);
  return DATAMUNGE_OK;
}

static datamunge_status indices(const Options* o, double mean, double sigma, double n, double z, Index* p, Index* l,
                                Index* u, Index* k) {
  const int lo = !isnan(o->lsl), hi = !isnan(o->usl);
  if (lo && hi) DATAMUNGE_TRY(chi_interval((o->usl - o->lsl) / (6 * sigma), n - 1, o->confidence, p));
  if (lo) *l = bissell((mean - o->lsl) / (3 * sigma), n, z);
  if (hi) *u = bissell((o->usl - mean) / (3 * sigma), n, z);
  *k = bissell(lo && hi ? (u->value < l->value ? u->value : l->value) : (lo ? l->value : u->value), n, z);
  return DATAMUNGE_OK;
}

static datamunge_status expected_ppm(const Options* o, double mean, double sigma, double* out) {
  double f = 0, v = 0;
  if (!isnan(o->lsl)) {
    DATAMUNGE_TRY(datamunge_random_normal_cdf((o->lsl - mean) / sigma, 0.0, 1.0, &v));
    f += v;
  }
  if (!isnan(o->usl)) {
    DATAMUNGE_TRY(datamunge_random_normal_cdf((mean - o->usl) / sigma, 0.0, 1.0, &v));
    f += v;
  }
  *out = 1e6 * f;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_range_constant_d2(size_t n, double* out) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "range_constant_d2: n must be at least 2");
  /* Composite Simpson on [-12, 12]; the integrand is smooth and negligible beyond. */
  const int m = 6000;
  const double a = -12, b = 12, h = (b - a) / m, nd = (double)n;
  double s = 0;
  for (int i = 0; i <= m; ++i) {
    const double x = a + i * h;
    double phi = 0, q = 0;
    DATAMUNGE_TRY(datamunge_random_normal_cdf(x, 0.0, 1.0, &phi));
    DATAMUNGE_TRY(datamunge_random_normal_cdf(-x, 0.0, 1.0, &q));
    const double f = 1 - pow(phi, nd) - pow(q, nd);
    s += f * (i == 0 || i == m ? 1 : (i % 2 ? 4 : 2));
  }
  *out = s * h / 3;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_sd_constant_c4(size_t n, double* out) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sd_constant_c4: n must be at least 2");
  const double nd = (double)n;
  *out = sqrt(2 / (nd - 1)) * exp(lgamma(nd / 2) - lgamma((nd - 1) / 2));
  return DATAMUNGE_OK;
}

static datamunge_status fail(const char* what) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "process_capability: %s", what);
}

datamunge_status datamunge_stats_process_capability(const double* all, const size_t* sizes, size_t groups,
                                                    const Options* o, datamunge_stats_ProcessCapability* out) {
  if (isnan(o->lsl) && isnan(o->usl)) return fail("need at least one specification limit");
  if (!isnan(o->lsl) && !isnan(o->usl) && !(o->lsl < o->usl)) return fail("LSL must be below USL");
  if (!(o->confidence > 0 && o->confidence < 1)) return fail("confidence must be in (0, 1)");
  datamunge_stats_ProcessCapability c;
  memset(&c, 0, sizeof c);
  c.cp = c.cpl = c.cpu = c.cpk = c.pp = c.ppl = c.ppu = c.ppk = c.cpm = nan_index();
  size_t total_n = 0;
  for (size_t g = 0; g < groups; ++g) {
    if (sizes[g] == 0) return fail("empty subgroup");
    for (size_t i = 0; i < sizes[g]; ++i)
      if (!isfinite(all[total_n + i])) return fail("values must be finite");
    total_n += sizes[g];
  }
  c.n = total_n;
  c.subgroups = groups;
  if (c.n < 3) return fail("need at least three observations");
  const double nd = (double)c.n;
  for (size_t i = 0; i < c.n; ++i) c.mean += all[i] / nd;
  double ss = 0;
  for (size_t i = 0; i < c.n; ++i) ss += (all[i] - c.mean) * (all[i] - c.mean);
  double c4n = 1.0;
  if (o->unbiased_overall) DATAMUNGE_TRY(datamunge_stats_sd_constant_c4(c.n, &c4n));
  c.sigma_overall = sqrt(ss / (nd - 1)) / c4n;
  if (o->within != DATAMUNGE_STATS_WITHIN_SIGMA_MOVING_RANGE)
    for (size_t g = 0; g < groups; ++g)
      if (sizes[g] < 2) return fail("this within-SD estimator needs subgroups of size >= 2");
  switch (o->within) {
    case DATAMUNGE_STATS_WITHIN_SIGMA_POOLED_SD: {
      double num = 0, d = 0;
      const double* g = all;
      for (size_t k = 0; k < groups; g += sizes[k], ++k) {
        double m = 0;
        for (size_t i = 0; i < sizes[k]; ++i) m += g[i] / (double)sizes[k];
        for (size_t i = 0; i < sizes[k]; ++i) num += (g[i] - m) * (g[i] - m);
        d += (double)(sizes[k] - 1);
      }
      double c4 = 0;
      DATAMUNGE_TRY(datamunge_stats_sd_constant_c4((size_t)d + 1, &c4));
      c.sigma_within = sqrt(num / d) / c4;
      break;
    }
    case DATAMUNGE_STATS_WITHIN_SIGMA_AVERAGE_RANGE: {
      const double* g = all;
      for (size_t k = 0; k < groups; g += sizes[k], ++k) {
        double lo = g[0], hi = g[0];
        for (size_t i = 1; i < sizes[k]; ++i) {
          if (g[i] < lo) lo = g[i];
          if (!(g[i] < hi)) hi = g[i];
        }
        double d2 = 0;
        DATAMUNGE_TRY(datamunge_stats_range_constant_d2(sizes[k], &d2));
        c.sigma_within += (hi - lo) / d2 / (double)c.subgroups;
      }
      break;
    }
    case DATAMUNGE_STATS_WITHIN_SIGMA_AVERAGE_SD: {
      const double* g = all;
      for (size_t k = 0; k < groups; g += sizes[k], ++k) {
        double m = 0, s = 0;
        for (size_t i = 0; i < sizes[k]; ++i) m += g[i] / (double)sizes[k];
        for (size_t i = 0; i < sizes[k]; ++i) s += (g[i] - m) * (g[i] - m);
        s = sqrt(s / (double)(sizes[k] - 1));
        double c4 = 0;
        DATAMUNGE_TRY(datamunge_stats_sd_constant_c4(sizes[k], &c4));
        c.sigma_within += s / c4 / (double)c.subgroups;
      }
      break;
    }
    case DATAMUNGE_STATS_WITHIN_SIGMA_MOVING_RANGE: {
      const size_t k = o->moving_range_span;
      if (k < 2 || k > c.n) return fail("invalid moving-range span");
      double total = 0;
      for (size_t j = k - 1; j < c.n; ++j) {
        const double* first = all + (j + 1 - k);
        double lo = first[0], hi = first[0];
        for (size_t i = 1; i < k; ++i) {
          if (first[i] < lo) lo = first[i];
          if (!(first[i] < hi)) hi = first[i];
        }
        total += hi - lo;
      }
      double d2 = 0;
      DATAMUNGE_TRY(datamunge_stats_range_constant_d2(k, &d2));
      c.sigma_within = total / (double)(c.n - k + 1) / d2;
      break;
    }
  }
  if (!(c.sigma_within > 0) || !(c.sigma_overall > 0)) return fail("the data show no spread");
  double z = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - (1 - o->confidence) / 2, 0.0, 1.0, &z));
  DATAMUNGE_TRY(indices(o, c.mean, c.sigma_within, nd, z, &c.cp, &c.cpl, &c.cpu, &c.cpk));
  DATAMUNGE_TRY(indices(o, c.mean, c.sigma_overall, nd, z, &c.pp, &c.ppl, &c.ppu, &c.ppk));
  if (!isnan(o->lsl) && !isnan(o->usl)) {
    const double target = isnan(o->target) ? (o->lsl + o->usl) / 2 : o->target;
    const double dev = (c.mean - target) / c.sigma_overall;
    const double value =
        (o->usl - o->lsl) / (6 * sqrt(c.sigma_overall * c.sigma_overall + (c.mean - target) * (c.mean - target)));
    const double df = nd * (1 + dev * dev) / (1 + 2 * dev * dev);
    DATAMUNGE_TRY(chi_interval(value, df, o->confidence, &c.cpm));
  }
  DATAMUNGE_TRY(expected_ppm(o, c.mean, c.sigma_within, &c.expected_ppm_within));
  DATAMUNGE_TRY(expected_ppm(o, c.mean, c.sigma_overall, &c.expected_ppm_overall));
  double outside = 0;
  for (size_t i = 0; i < c.n; ++i)
    outside += (!isnan(o->lsl) && all[i] < o->lsl) || (!isnan(o->usl) && all[i] > o->usl);
  c.observed_ppm = 1e6 * outside / nd;
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_process_capability_individuals(const double* values, size_t n, const Options* options,
                                                                datamunge_stats_ProcessCapability* out) {
  Options o = *options;
  o.within = DATAMUNGE_STATS_WITHIN_SIGMA_MOVING_RANGE;
  size_t* sizes = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!sizes) return datamunge_error(DATAMUNGE_NO_MEMORY, "process_capability: out of memory");
  for (size_t i = 0; i < n; ++i) sizes[i] = 1;
  const datamunge_status s = datamunge_stats_process_capability(values, sizes, n, &o, out);
  datamunge_free(sizes);
  return s;
}
