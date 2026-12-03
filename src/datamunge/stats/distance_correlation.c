/** @file distance_correlation.c
 *  @brief Double-centred (V) and U-centred distance matrices, estimates and tests. */
#include <datamunge/stats/distance_correlation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/* Pairwise Euclidean distances raised to a power, row-major n x n, into d (zeroed here). */
static void distances(datamunge_cmat_f64 x, double index, double* d) {
  const size_t n = x.rows, p = x.cols;
  memset(d, 0, n * n * sizeof(double));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      double s = 0;
      for (size_t k = 0; k < p; ++k) {
        const double t = AT(x, i, k) - AT(x, j, k);
        s += t * t;
      }
      const double v = index == 1.0 ? sqrt(s) : pow(s, index / 2);
      d[i * n + j] = d[j * n + i] = v;
    }
}

/* Double-centres d in place; row is n doubles of scratch. */
static void double_centre(double* d, size_t n, double* row) {
  double all = 0;
  for (size_t i = 0; i < n; ++i) {
    row[i] = 0.0;
    for (size_t j = 0; j < n; ++j) row[i] += d[i * n + j];
    all += row[i];
    row[i] /= (double)n;
  }
  all /= (double)(n * n);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) d[i * n + j] += all - row[i] - row[j];
}

/* U-centres d in place (Székely and Rizzo 2014), with a zero diagonal; n >= 4. */
static void u_centre(double* d, size_t n, double* row) {
  double all = 0;
  for (size_t i = 0; i < n; ++i) {
    row[i] = 0.0;
    for (size_t j = 0; j < n; ++j) row[i] += d[i * n + j];
    all += row[i];
  }
  const double nd = (double)n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      d[i * n + j] = i == j ? 0.0 : d[i * n + j] - row[i] / (nd - 2) - row[j] / (nd - 2) + all / ((nd - 1) * (nd - 2));
}

static double u_inner(const double* a, const double* b, size_t n) {
  double s = 0;
  for (size_t k = 0; k < n * n; ++k) s += a[k] * b[k];
  return s / ((double)n * ((double)n - 3));
}

static datamunge_status check_finite(datamunge_cmat_f64 m, const char* fn) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: values must be finite", fn);
  return DATAMUNGE_OK;
}

static datamunge_status validate(datamunge_cmat_f64 x, datamunge_cmat_f64 y, double index, const char* fn) {
  if (x.rows != y.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: samples need the same number of rows", fn);
  if (x.rows < 4) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least 4 observations", fn);
  if (!(index > 0 && index < 2)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: index must be in (0, 2)", fn);
  DATAMUNGE_TRY(check_finite(x, fn));
  return check_finite(y, fn);
}

static double bias_corrected(const double* a, const double* b, size_t n) {
  const double aa = u_inner(a, a, n), bb = u_inner(b, b, n);
  return aa > 0 && bb > 0 ? u_inner(a, b, n) / sqrt(aa * bb) : 0.0;
}

datamunge_status datamunge_stats_distance_correlation(datamunge_cmat_f64 x, datamunge_cmat_f64 y,
                                                      const datamunge_stats_DistanceCorrelationOptions* options,
                                                      datamunge_stats_DistanceCorrelation* out) {
  DATAMUNGE_TRY(validate(x, y, options->index, "distance_correlation"));
  const size_t n = x.rows, nn2 = n * n;
  const double nn = (double)n * (double)n;
  double* buf = (double*)datamunge_calloc(6 * nn2 + 2 * n, sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "distance_correlation: out of memory");
  double *dx = buf, *dy = dx + nn2, *a = dy + nn2, *b = a + nn2, *ua = b + nn2, *ub = ua + nn2, *row = ub + nn2;
  size_t* perm = NULL;
  distances(x, options->index, dx);
  distances(y, options->index, dy);
  memcpy(a, dx, nn2 * sizeof(double));
  memcpy(b, dy, nn2 * sizeof(double));
  double_centre(a, n, row);
  double_centre(b, n, row);
  double sab = 0, saa = 0, sbb = 0;
  for (size_t k = 0; k < nn2; ++k) sab += a[k] * b[k], saa += a[k] * a[k], sbb += b[k] * b[k];
  datamunge_stats_DistanceCorrelation r;
  memset(&r, 0, sizeof r);
  r.permutation_p_value = NAN;
  r.n = n;
  const double q = sab / nn;
  const double v2 = q < 0.0 ? 0.0 : q;
  r.dcov = sqrt(v2), r.dvar_x = sqrt(saa / nn), r.dvar_y = sqrt(sbb / nn);
  r.dcor = r.dvar_x > 0 && r.dvar_y > 0 ? sqrt(v2 / (r.dvar_x * r.dvar_y)) : 0.0;
  memcpy(ua, dx, nn2 * sizeof(double));
  memcpy(ub, dy, nn2 * sizeof(double));
  u_centre(ua, n, row);
  u_centre(ub, n, row);
  r.dcov_squared_unbiased = u_inner(ua, ub, n);
  r.dcor_bias_corrected = bias_corrected(ua, ub, n);
  const double m = (double)n * ((double)n - 3) / 2;
  r.t_df = m - 1;
  const double rc = r.dcor_bias_corrected;
  r.t_statistic = sqrt(r.t_df) * rc / sqrt(1 - rc * rc);
  double cdf = 0;
  datamunge_status s = datamunge_random_student_t_cdf(r.t_statistic, r.t_df, &cdf);
  if (s != DATAMUNGE_OK) goto done;
  r.t_p_value = 1 - cdf;
  r.permutation_statistic = (double)n * v2;
  if (options->permutations > 0) {
    /* Permuting y's labels permutes rows and columns of its centred matrix together. */
    perm = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!perm) {
      s = datamunge_error(DATAMUNGE_NO_MEMORY, "distance_correlation: out of memory");
      goto done;
    }
    datamunge_random_SplitMix64 rng;
    datamunge_random_SplitMix64_seed(&rng, options->seed);
    for (size_t i = 0; i < n; ++i) perm[i] = i;
    size_t exceed = 0;
    for (size_t rep = 0; rep < options->permutations; ++rep) {
      for (size_t i = n - 1; i > 0; --i) {
        const size_t j = (size_t)(datamunge_random_SplitMix64_next(&rng) % (i + 1));
        const size_t t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
      }
      double sp = 0;
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) sp += a[i * n + j] * b[perm[i] * n + perm[j]];
      exceed += sp >= sab * (1 - 1e-12);
    }
    r.permutations = options->permutations;
    r.permutation_p_value = (1.0 + (double)exceed) / ((double)options->permutations + 1);
  }
  *out = r;
done:
  datamunge_free(perm);
  datamunge_free(buf);
  return s;
}

datamunge_status datamunge_stats_partial_distance_correlation(datamunge_cmat_f64 x, datamunge_cmat_f64 y,
                                                              datamunge_cmat_f64 z, double index, double* out) {
  DATAMUNGE_TRY(validate(x, y, index, "partial_distance_correlation"));
  DATAMUNGE_TRY(validate(x, z, index, "partial_distance_correlation"));
  const size_t n = x.rows, nn2 = n * n;
  double* buf = (double*)datamunge_calloc(3 * nn2 + n, sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "partial_distance_correlation: out of memory");
  double *a = buf, *b = a + nn2, *c = b + nn2, *row = c + nn2;
  distances(x, index, a);
  distances(y, index, b);
  distances(z, index, c);
  u_centre(a, n, row);
  u_centre(b, n, row);
  u_centre(c, n, row);
  const double rxy = bias_corrected(a, b, n), rxz = bias_corrected(a, c, n), ryz = bias_corrected(b, c, n);
  const double den = sqrt((1 - rxz * rxz) * (1 - ryz * ryz));
  *out = den > 1e-14 ? (rxy - rxz * ryz) / den : 0.0;
  datamunge_free(buf);
  return DATAMUNGE_OK;
}
