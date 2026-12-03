/** @file hodges_lehmann.c
 *  @brief Walsh-average and pairwise-difference medians with signed-rank and Mann–Whitney intervals. */
#include <datamunge/stats/hodges_lehmann.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Largest sample with a tabulated exact signed-rank distribution, and largest number of differences
 * with a tabulated exact Mann–Whitney distribution. */
#define MAX_EXACT_SIGNED_RANK 1000
#define MAX_EXACT_RANK_SUM 40000

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "hodges_lehmann: out of memory"); }

static datamunge_status check_finite(const double* v, size_t n, const char* name) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann: %s must be finite", name);
  return DATAMUNGE_OK;
}

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/* Whether two of the finite values compare equal (via a sorted copy). */
static datamunge_status has_ties(const double* a, size_t na, const double* b, size_t nb, int* out) {
  double* v = (double*)datamunge_alloc((na + nb) * sizeof(double));
  if (!v) return no_memory();
  if (na) memcpy(v, a, na * sizeof(double));
  if (nb) memcpy(v + na, b, nb * sizeof(double));
  qsort(v, na + nb, sizeof(double), cmp_double);
  int ties = 0;
  for (size_t i = 1; i < na + nb && !ties; ++i) ties = v[i - 1] == v[i];
  datamunge_free(v);
  *out = ties;
  return DATAMUNGE_OK;
}

/* Null probabilities of the signed-rank statistic for n untied values (n(n+1)/2 + 1 entries). */
static double* signed_rank_pmf(size_t n, size_t* size) {
  *size = n * (n + 1) / 2 + 1;
  double* pmf = (double*)datamunge_calloc(*size, sizeof(double));
  if (!pmf) return NULL;
  pmf[0] = 1;
  size_t top = 0;
  for (size_t k = 1; k <= n; ++k) {
    top += k;
    for (size_t v = top; v >= k; --v) pmf[v] = .5 * (pmf[v] + pmf[v - k]);
    for (size_t v = 0; v < k && v <= top; ++v) pmf[v] *= .5;
  }
  return pmf;
}

/* Null probabilities of the Mann–Whitney statistic (m n + 1 entries), by
 * p_{i,j}(u) = i/(i+j) p_{i-1,j}(u-j) + j/(i+j) p_{i,j-1}(u), keeping one row of j. */
static double* rank_sum_pmf(size_t m, size_t n, size_t* size) {
  /* Row i holds p_{i,j} for j = 0..n with i*j + 1 entries each, at offset i*j(j-1)/2 + j. */
  const size_t cap = m * (n * (n + 1) / 2) + n + 1;
  double* row = (double*)datamunge_alloc(cap * sizeof(double));
  double* next = (double*)datamunge_alloc(cap * sizeof(double));
  double* out = NULL;
  if (!row || !next) goto done;
  for (size_t j = 0; j <= n; ++j) row[j] = 1.0; /* i = 0: point masses at zero (offset j) */
  for (size_t i = 1; i <= m; ++i) {
    next[0] = 1.0;
    for (size_t j = 1; j <= n; ++j) {
      double* p = next + i * (j * (j - 1) / 2) + j;
      const size_t len = i * j + 1;
      for (size_t u = 0; u < len; ++u) p[u] = 0.0;
      const double a = (double)i / (double)(i + j);
      const double* r = row + (i - 1) * (j * (j - 1) / 2) + j;
      const size_t rlen = (i - 1) * j + 1;
      for (size_t u = 0; u < rlen; ++u) p[u + j] += a * r[u];
      const double* q = next + i * ((j - 1) * (j - 2) / 2) + (j - 1);
      const size_t qlen = i * (j - 1) + 1;
      for (size_t u = 0; u < qlen; ++u) p[u] += (1 - a) * q[u];
    }
    double* t = row;
    row = next;
    next = t;
  }
  *size = m * n + 1;
  out = (double*)datamunge_alloc(*size * sizeof(double));
  if (out) memcpy(out, row + m * (n * (n - 1) / 2) + n, *size * sizeof(double));
done:
  datamunge_free(row);
  datamunge_free(next);
  return out;
}

/* Smallest q with P(S <= q) >= p under a tabulated null. */
static size_t exact_quantile(const double* pmf, size_t size, double p) {
  double cdf = 0;
  for (size_t q = 0; q < size; ++q) {
    cdf += pmf[q];
    if (cdf >= p * (1 - 64 * DBL_EPSILON)) return q;
  }
  return size - 1;
}

/* P(S <= q), zero for negative q. */
static double exact_cdf(const double* pmf, size_t size, long long q) {
  double cdf = 0;
  for (long long v = 0; v <= q && v < (long long)size; ++v) cdf += pmf[(size_t)v];
  return cdf;
}

static datamunge_status interval(const double* sorted, size_t total, const datamunge_stats_HodgesLehmannOptions* options,
                                 int exact, const double* pmf, size_t pmf_size, double sd,
                                 datamunge_stats_HodgesLehmannResult* out) {
  datamunge_stats_HodgesLehmannResult result;
  memset(&result, 0, sizeof result);
  result.pair_count = total;
  result.exact = exact;
  result.estimate = total % 2 == 1 ? sorted[total / 2] : .5 * (sorted[total / 2 - 1] + sorted[total / 2]);
  const int two_sided = options->alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED;
  const double tail = (1 - options->conf_level) / (two_sided ? 2.0 : 1.0);
  const double centre = (double)total / 2;
  size_t q;
  double tail_below;
  if (exact) {
    q = exact_quantile(pmf, pmf_size, tail);
    q = q < 1 ? 1 : q;
    tail_below = exact_cdf(pmf, pmf_size, (long long)q - 1);
  } else {
    double z = 0;
    DATAMUNGE_TRY(datamunge_random_normal_quantile(tail, 0.0, 1.0, &z));
    const double c = ceil(centre - .5 + z * sd - 1e-9);
    q = (size_t)(1.0 < c ? c : 1.0);
    DATAMUNGE_TRY(datamunge_random_normal_cdf(((double)q - .5 - centre) / sd, 0.0, 1.0, &tail_below));
  }
  const size_t half = (total + 1) / 2;
  q = half < q ? half : q;
  result.lower_rank = options->alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS ? 0 : q;
  result.upper_rank = options->alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? 0 : total - q + 1;
  result.conf_int_lower = result.lower_rank == 0 ? -INFINITY : sorted[result.lower_rank - 1];
  result.conf_int_upper = result.upper_rank == 0 ? INFINITY : sorted[result.upper_rank - 1];
  result.achieved_conf_level = 1 - (two_sided ? 2.0 : 1.0) * tail_below;
  *out = result;
  return DATAMUNGE_OK;
}

static datamunge_status check_options(const datamunge_stats_HodgesLehmannOptions* options) {
  if (!(options->conf_level > 0 && options->conf_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann: conf_level must be in (0, 1)");
  if (options->alternative != DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED &&
      options->alternative != DATAMUNGE_STATS_ALTERNATIVE_LESS &&
      options->alternative != DATAMUNGE_STATS_ALTERNATIVE_GREATER)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann: invalid alternative");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_hodges_lehmann_location(const double* x, size_t n,
                                                         const datamunge_stats_HodgesLehmannOptions* options,
                                                         datamunge_stats_HodgesLehmannResult* out) {
  DATAMUNGE_TRY(check_options(options));
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann_location: need at least two values");
  DATAMUNGE_TRY(check_finite(x, n, "x"));
  int exact = options->method == DATAMUNGE_STATS_HODGES_LEHMANN_EXACT;
  if (!exact && options->method == DATAMUNGE_STATS_HODGES_LEHMANN_AUTOMATIC && n < 50) {
    int ties = 0;
    DATAMUNGE_TRY(has_ties(x, n, NULL, 0, &ties));
    exact = !ties;
  }
  if (exact && n > MAX_EXACT_SIGNED_RANK)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann_location: exact interval supports at most 1000 values");
  const size_t total = n * (n + 1) / 2;
  double* walsh = (double*)datamunge_alloc(total * sizeof(double));
  if (!walsh) return no_memory();
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) walsh[k++] = .5 * (x[i] + x[j]);
  qsort(walsh, total, sizeof(double), cmp_double);
  size_t pmf_size = 0;
  double* pmf = NULL;
  if (exact) {
    pmf = signed_rank_pmf(n, &pmf_size);
    if (!pmf) {
      datamunge_free(walsh);
      return no_memory();
    }
  }
  const double nd = (double)n;
  const datamunge_status s =
      interval(walsh, total, options, exact, pmf, pmf_size, sqrt(nd * (nd + 1) * (2 * nd + 1) / 24), out);
  datamunge_free(pmf);
  datamunge_free(walsh);
  return s;
}

datamunge_status datamunge_stats_hodges_lehmann_shift(const double* x, size_t m, const double* y, size_t n,
                                                      const datamunge_stats_HodgesLehmannOptions* options,
                                                      datamunge_stats_HodgesLehmannResult* out) {
  DATAMUNGE_TRY(check_options(options));
  if (m == 0 || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hodges_lehmann_shift: both samples must be nonempty");
  DATAMUNGE_TRY(check_finite(x, m, "x"));
  DATAMUNGE_TRY(check_finite(y, n, "y"));
  int exact = options->method == DATAMUNGE_STATS_HODGES_LEHMANN_EXACT;
  if (!exact && options->method == DATAMUNGE_STATS_HODGES_LEHMANN_AUTOMATIC && m < 50 && n < 50) {
    int ties = 0;
    DATAMUNGE_TRY(has_ties(x, m, y, n, &ties));
    exact = !ties;
  }
  if (exact && m * n > MAX_EXACT_RANK_SUM)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hodges_lehmann_shift: exact interval supports at most 40000 differences");
  const size_t total = m * n;
  double* differences = (double*)datamunge_alloc(total * sizeof(double));
  if (!differences) return no_memory();
  size_t k = 0;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) differences[k++] = x[i] - y[j];
  qsort(differences, total, sizeof(double), cmp_double);
  size_t pmf_size = 0;
  double* pmf = NULL;
  if (exact) {
    pmf = rank_sum_pmf(m, n, &pmf_size);
    if (!pmf) {
      datamunge_free(differences);
      return no_memory();
    }
  }
  const double md = (double)m, nd = (double)n;
  const datamunge_status s =
      interval(differences, total, options, exact, pmf, pmf_size, sqrt(md * nd * (md + nd + 1) / 12), out);
  datamunge_free(pmf);
  datamunge_free(differences);
  return s;
}
