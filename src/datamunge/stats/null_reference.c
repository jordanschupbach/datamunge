/** @file null_reference.c
 *  @brief Null reference distributions, exact rank laws, p-values and critical values. */
#include <datamunge/stats/null_reference.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

typedef datamunge_stats_NullReference Ref;

static datamunge_status positive(double v, const char* who) {
  if (!(v > 0) || !isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: degrees of freedom must be positive", who);
  return DATAMUNGE_OK;
}

static double min1(double s) { return 1.0 < s ? 1.0 : s; }

static datamunge_status check_discrete(const Ref* r) {
  if (r->support_size > r->mass_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullReference: mass must have an entry per support point");
  return DATAMUNGE_OK;
}

static datamunge_status quantile(const Ref* r, double p, double* out) {
  switch (r->family) {
    case DATAMUNGE_STATS_NULL_REFERENCE_NORMAL: return datamunge_random_normal_quantile(p, 0.0, 1.0, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_STUDENT_T: return datamunge_random_student_t_quantile(p, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED: return datamunge_random_chi_squared_quantile(p, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_F: return datamunge_random_f_quantile(p, r->df1, r->df2, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE: break;
  }
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "quantile: discrete reference");
}

void datamunge_stats_NullReference_clear(Ref* r) {
  if (!r) return;
  datamunge_free((void*)r->support);
  datamunge_free((void*)r->mass);
  memset(r, 0, sizeof *r);
}

void datamunge_stats_null_reference_standard_normal(Ref* out) {
  memset(out, 0, sizeof *out);
  out->family = DATAMUNGE_STATS_NULL_REFERENCE_NORMAL;
  out->symmetric = 1;
}

datamunge_status datamunge_stats_null_reference_t(double df, Ref* out) {
  DATAMUNGE_TRY(positive(df, "NullReference::t"));
  datamunge_stats_null_reference_standard_normal(out);
  out->family = DATAMUNGE_STATS_NULL_REFERENCE_STUDENT_T, out->df1 = df;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_null_reference_chi_squared(double df, Ref* out) {
  DATAMUNGE_TRY(positive(df, "NullReference::chi_squared"));
  datamunge_stats_null_reference_standard_normal(out);
  out->family = DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED, out->df1 = df, out->symmetric = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_null_reference_f(double df1, double df2, Ref* out) {
  DATAMUNGE_TRY(positive(df1, "NullReference::f"));
  DATAMUNGE_TRY(positive(df2, "NullReference::f"));
  datamunge_stats_null_reference_standard_normal(out);
  out->family = DATAMUNGE_STATS_NULL_REFERENCE_F, out->df1 = df1, out->df2 = df2, out->symmetric = 0;
  return DATAMUNGE_OK;
}

/* Sets out to a discrete reference over 0..size-1 with the given mass (taken over). */
static datamunge_status discrete(double* mass, size_t size, Ref* out) {
  double* support = (double*)datamunge_alloc(size * sizeof(double));
  if (!support) {
    datamunge_free(mass);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "NullReference: out of memory");
  }
  for (size_t v = 0; v < size; ++v) support[v] = (double)v;
  datamunge_stats_null_reference_standard_normal(out);
  out->family = DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE;
  out->support = support, out->support_size = size;
  out->mass = mass, out->mass_size = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_null_reference_signed_rank(size_t n, Ref* out) {
  if (n == 0 || n > 1000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullReference::signed_rank: n must be 1 to 1000");
  const size_t top = n * (n + 1) / 2;
  double* p = (double*)datamunge_calloc(top + 1, sizeof(double));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "NullReference: out of memory");
  p[0] = 1;
  size_t reach = 0;
  /* Each rank k enters the positive sum with probability 1/2. */
  for (size_t k = 1; k <= n; ++k) {
    reach += k;
    for (size_t v = reach + 1; v-- > 0;) p[v] = 0.5 * (p[v] + (v >= k ? p[v - k] : 0.0));
  }
  return discrete(p, top + 1, out);
}

/* Offset of row j in a buffer whose rows have sizes i k + 1 for k = 0, 1, ... */
static size_t offset(size_t i, size_t j) { return i * (j * (j - 1) / 2) + j; }

datamunge_status datamunge_stats_null_reference_rank_sum(size_t m, size_t n, Ref* out) {
  if (m == 0 || n == 0 || m * n > 250000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NullReference::rank_sum: need 1 <= m, n and m n <= 250000");
  /* P(U = u | i, j) = i/(i+j) P(u - j | i-1, j) + j/(i+j) P(u | i, j-1). Row j of a buffer for i
   * holds i j + 1 values. */
  const size_t cap = offset(m, n + 1);
  double* prev = (double*)datamunge_calloc(cap, sizeof(double));
  double* cur = (double*)datamunge_calloc(cap, sizeof(double));
  double* result = (double*)datamunge_alloc((m * n + 1) * sizeof(double));
  if (!prev || !cur || !result) {
    datamunge_free(prev);
    datamunge_free(cur);
    datamunge_free(result);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "NullReference: out of memory");
  }
  for (size_t j = 0; j <= n; ++j) prev[offset(0, j)] = 1.0; /* i = 0: U = 0 */
  for (size_t i = 1; i <= m; ++i) {
    cur[0] = 1.0; /* j = 0: U = 0 */
    for (size_t j = 1; j <= n; ++j) {
      double* p = cur + offset(i, j);
      const double* up = prev + offset(i - 1, j);
      const double* left = cur + offset(i, j - 1);
      for (size_t u = 0; u < i * j + 1; ++u) p[u] = 0.0;
      const double a = (double)i / (double)(i + j), b = 1 - a;
      for (size_t u = 0; u < (i - 1) * j + 1; ++u) p[u + j] += a * up[u];
      for (size_t u = 0; u < i * (j - 1) + 1; ++u) p[u] += b * left[u];
    }
    double* t = prev;
    prev = cur;
    cur = t;
  }
  memcpy(result, prev + offset(m, n), (m * n + 1) * sizeof(double));
  datamunge_free(prev);
  datamunge_free(cur);
  return discrete(result, m * n + 1, out);
}

datamunge_status datamunge_stats_null_reference_cdf(const Ref* r, double x, double* out) {
  switch (r->family) {
    case DATAMUNGE_STATS_NULL_REFERENCE_NORMAL: return datamunge_random_normal_cdf(x, 0.0, 1.0, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_STUDENT_T: return datamunge_random_student_t_cdf(x, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED:
      if (x <= 0) return *out = 0.0, DATAMUNGE_OK;
      return datamunge_random_chi_squared_cdf(x, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_F:
      if (x <= 0) return *out = 0.0, DATAMUNGE_OK;
      return datamunge_random_f_cdf(x, r->df1, r->df2, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE: {
      DATAMUNGE_TRY(check_discrete(r));
      double s = 0;
      for (size_t k = 0; k < r->support_size && r->support[k] <= x + 1e-9; ++k) s += r->mass[k];
      *out = min1(s);
      return DATAMUNGE_OK;
    }
  }
  *out = INFINITY;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_null_reference_upper_tail(const Ref* r, double x, double* out) {
  switch (r->family) {
    case DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED:
      if (x <= 0) return *out = 1.0, DATAMUNGE_OK;
      return datamunge_random_chi_squared_survival(x, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE: {
      DATAMUNGE_TRY(check_discrete(r));
      double s = 0;
      for (size_t k = r->support_size; k-- > 0 && r->support[k] >= x - 1e-9;) s += r->mass[k];
      *out = min1(s);
      return DATAMUNGE_OK;
    }
    default: {
      double c = 0;
      DATAMUNGE_TRY(datamunge_stats_null_reference_cdf(r, x, &c));
      *out = 1 - c;
      return DATAMUNGE_OK;
    }
  }
}

datamunge_status datamunge_stats_null_reference_density(const Ref* r, double x, double* out) {
  switch (r->family) {
    case DATAMUNGE_STATS_NULL_REFERENCE_NORMAL: return datamunge_random_normal_pdf(x, 0.0, 1.0, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_STUDENT_T: return datamunge_random_student_t_pdf(x, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED:
      if (x < 0) return *out = 0.0, DATAMUNGE_OK;
      return datamunge_random_chi_squared_pdf(x, r->df1, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_F:
      if (x < 0) return *out = 0.0, DATAMUNGE_OK;
      return datamunge_random_f_pdf(x, r->df1, r->df2, out);
    case DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE:
      DATAMUNGE_TRY(check_discrete(r));
      for (size_t k = 0; k < r->support_size; ++k)
        if (fabs(r->support[k] - x) < 1e-9) return *out = r->mass[k], DATAMUNGE_OK;
      *out = 0.0;
      return DATAMUNGE_OK;
  }
  *out = 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_reference_p_value(const Ref* r, double statistic, datamunge_stats_Alternative alternative,
                                                   double* out) {
  if (!isfinite(statistic))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_p_value: statistic must be finite");
  double lower = 0, upper = 0;
  DATAMUNGE_TRY(datamunge_stats_null_reference_cdf(r, statistic, &lower));
  DATAMUNGE_TRY(datamunge_stats_null_reference_upper_tail(r, statistic, &upper));
  switch (alternative) {
    case DATAMUNGE_STATS_ALTERNATIVE_LESS: *out = lower; return DATAMUNGE_OK;
    case DATAMUNGE_STATS_ALTERNATIVE_GREATER: *out = upper; return DATAMUNGE_OK;
    case DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED:
      *out = r->symmetric ? min1(2 * (upper < lower ? upper : lower)) : upper;
      return DATAMUNGE_OK;
  }
  *out = upper;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_reference_critical_values(const Ref* r, double alpha,
                                                           datamunge_stats_Alternative alternative, double* lower,
                                                           double* upper) {
  if (!(alpha > 0 && alpha < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reference_critical_values: alpha must lie in (0, 1)");
  const int two = alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED && r->symmetric;
  const int use_lower = alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS || two;
  const int use_upper = alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER || two ||
                        (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED && !r->symmetric);
  const double a = two ? alpha / 2 : alpha;
  double lo = -INFINITY, hi = INFINITY;
  if (r->family == DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE) {
    DATAMUNGE_TRY(check_discrete(r));
    /* Largest lower point with P(T <= c) <= a; smallest upper point with P(T >= c) <= a. */
    if (use_lower) {
      double s = 0;
      for (size_t k = 0; k < r->support_size; ++k) {
        s += r->mass[k];
        if (s > a + 1e-12) break;
        lo = r->support[k];
      }
    }
    if (use_upper) {
      double s = 0;
      for (size_t k = r->support_size; k-- > 0;) {
        s += r->mass[k];
        if (s > a + 1e-12) break;
        hi = r->support[k];
      }
    }
  } else {
    if (use_lower) DATAMUNGE_TRY(quantile(r, a, &lo));
    if (use_upper) DATAMUNGE_TRY(quantile(r, 1 - a, &hi));
  }
  *lower = lo;
  *upper = hi;
  return DATAMUNGE_OK;
}
