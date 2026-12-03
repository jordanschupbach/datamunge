/** @file hsic.c
 *  @brief Gram matrices, the dHSIC V-statistic, its gamma approximation and permutation test. */
#include <datamunge/stats/hsic.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static double squared_distance(datamunge_cmat_f64 x, size_t i, size_t j) {
  double s = 0;
  for (size_t k = 0; k < x.cols; ++k) {
    const double t = AT(x, i, k) - AT(x, j, k);
    s += t * t;
  }
  return s;
}

/* Value of the h-th smallest of v[0..n) (Wirth's selection; v is reordered; no NaN). Equal to the
 * value std::nth_element leaves at position h. */
static double select_nth(double* v, size_t n, size_t h) {
  ptrdiff_t l = 0, m = (ptrdiff_t)n - 1;
  const ptrdiff_t k = (ptrdiff_t)h;
  while (l < m) {
    const double x = v[k];
    ptrdiff_t i = l, j = m;
    do {
      while (v[i] < x) ++i;
      while (x < v[j]) --j;
      if (i <= j) {
        const double t = v[i];
        v[i] = v[j];
        v[j] = t;
        ++i;
        --j;
      }
    } while (i <= j);
    if (j < k) l = i;
    if (k < i) m = j;
  }
  return v[k];
}

/* Median-heuristic bandwidth: sqrt(upper median of squared distances / 2), 0.001 if zero. */
static datamunge_status median_bandwidth(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows, m = n * (n - 1) / 2;
  double* d = (double*)datamunge_alloc(m * sizeof(double));
  if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "hsic: out of memory");
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) d[k++] = squared_distance(x, i, j);
  const double bw = sqrt(select_nth(d, m, m / 2) / 2); /* upper median for an even count, as in dHSIC */
  datamunge_free(d);
  *out = bw == 0 ? 0.001 : bw;
  return DATAMUNGE_OK;
}

static void gram(datamunge_cmat_f64 x, datamunge_stats_HsicKernel kernel, double bw, double* k) {
  const size_t n = x.rows;
  for (size_t i = 0; i < n * n; ++i) k[i] = 1.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double d = squared_distance(x, i, j);
      const double v = kernel == DATAMUNGE_STATS_HSIC_DISCRETE ? (d == 0 ? 1.0 : 0.0) : exp(-d / (2 * bw * bw));
      k[i * n + j] = k[j * n + i] = v;
    }
}

/* dHSIC of d Gram matrices (each n x n, at k + v n^2) under row/column permutations perm (d x n). */
static double dhsic(const double* k, size_t d, const size_t* perm, size_t n, double* term3, double* prod) {
  const double nd = (double)n;
  double term1 = 0, term2 = 1;
  for (size_t i = 0; i < n; ++i) term3[i] = 2 / nd;
  for (size_t i = 0; i < n * n; ++i) prod[i] = 1.0;
  for (size_t v = 0; v < d; ++v) {
    const size_t* p = perm + v * n;
    const double* kv = k + v * n * n;
    double total = 0;
    for (size_t i = 0; i < n; ++i) {
      double row = 0;
      for (size_t j = 0; j < n; ++j) {
        const double e = kv[p[i] * n + p[j]];
        prod[i * n + j] *= e;
        row += e;
      }
      total += row;
      term3[i] *= row / nd;
    }
    term2 *= total / (nd * nd);
  }
  for (size_t i = 0; i < n * n; ++i) term1 += prod[i];
  double sum3 = 0.0;
  for (size_t i = 0; i < n; ++i) sum3 = sum3 + term3[i];
  return term1 / (nd * nd) + term2 - sum3;
}

datamunge_status datamunge_stats_hsic(const datamunge_cmat_f64* variables, size_t d,
                                      const datamunge_stats_HsicOptions* options, double* bandwidths,
                                      datamunge_stats_Hsic* out) {
  if (d < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hsic: need at least two variables");
  const size_t n = variables[0].rows;
  for (size_t v = 0; v < d; ++v) {
    const datamunge_cmat_f64 m = variables[v];
    if (m.rows != n || m.cols == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hsic: variables need the same number of rows");
    for (size_t i = 0; i < m.rows; ++i)
      for (size_t j = 0; j < m.cols; ++j)
        if (!isfinite(AT(m, i, j))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hsic: values must be finite");
  }
  if (n < 2 * d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hsic: need n >= 2d observations");
  if (!(options->bandwidth > 0) || !(options->bandwidth_scale > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hsic: bandwidth and bandwidth_scale must be positive");
  datamunge_stats_Hsic r;
  memset(&r, 0, sizeof r);
  r.permutation_p_value = NAN;
  r.n = n;
  double* k = (double*)datamunge_alloc((d * n * n + n * n + n + 3 * d) * sizeof(double));
  size_t* perm = (size_t*)datamunge_alloc(d * n * sizeof(size_t));
  datamunge_status s = DATAMUNGE_OK;
  if (!k || !perm) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "hsic: out of memory");
    goto done;
  }
  double* prod = k + d * n * n;
  double* term3 = prod + n * n;
  double *a = term3 + n, *b = a + d, *c = b + d;
  for (size_t v = 0; v < d; ++v) {
    double bw;
    if (options->kernel == DATAMUNGE_STATS_HSIC_GAUSSIAN) {
      double med = 0;
      s = median_bandwidth(variables[v], &med);
      if (s != DATAMUNGE_OK) goto done;
      bw = options->bandwidth_scale * med;
    } else {
      bw = options->kernel == DATAMUNGE_STATS_HSIC_GAUSSIAN_FIXED ? options->bandwidth : NAN;
    }
    bandwidths[v] = bw;
    gram(variables[v], options->kernel, bw, k + v * n * n);
  }
  for (size_t v = 0; v < d; ++v)
    for (size_t i = 0; i < n; ++i) perm[v * n + i] = i;
  r.statistic = dhsic(k, d, perm, n, term3, prod);
  const double nd = (double)n;
  r.scaled_statistic = nd * r.statistic;

  /* Gamma approximation (Pfister et al. 2018, Proposition 4). */
  for (size_t j = 0; j < d; ++j) {
    const double* kj = k + j * n * n;
    double sum = 0, s2 = 0, rs2 = 0;
    for (size_t i = 0; i < n; ++i) {
      double row = 0;
      for (size_t l = 0; l < n; ++l) {
        const double e = kj[i * n + l];
        row += e, s2 += e * e;
      }
      sum += row, rs2 += row * row;
    }
    a[j] = sum / (nd * nd), b[j] = s2 / (nd * nd), c[j] = rs2 / (nd * nd * nd);
  }
  double pa = 1.0, pb = 1.0, pc = 1.0;
  for (size_t j = 0; j < d; ++j) pa = pa * a[j];
  for (size_t j = 0; j < d; ++j) pb = pb * b[j];
  for (size_t j = 0; j < d; ++j) pc = pc * c[j];
  const double pd = pa * pa;
  const double dd = (double)d;
  double one_out_a = 0;
  for (size_t j = 0; j < d; ++j) one_out_a += pa / a[j];
  const double mean = (1 - one_out_a + (dd - 1) * pa) / nd;
  double t4 = 0, t5 = 0, t6 = 0, t7 = 0;
  for (size_t j = 0; j < d; ++j) {
    const double od = pd / (a[j] * a[j]), oc = pc / c[j];
    t4 += b[j] * od, t5 += b[j] * oc, t6 += c[j] * od;
    for (size_t q = j + 1; q < d; ++q) t7 += 2 * c[j] * c[q] * od / (a[q] * a[q]);
  }
  double f1 = nd - 2 * dd, f2 = nd * (nd - 1) * (nd - 2);
  for (size_t j = 1; j <= 2 * d - 3; ++j) {
    f1 *= nd - 2 * dd - (double)j;
    f2 *= nd - 2 - (double)j;
  }
  const double var =
      2 * f1 / f2 * (pb + (dd - 1) * (dd - 1) * pd + 2 * (dd - 1) * pc + t4 - 2 * t5 - 2 * (dd - 1) * t6 + t7);
  r.gamma_shape = mean * mean / var;
  r.gamma_scale = nd * var / mean;
  s = datamunge_random_gamma_cdf(r.scaled_statistic, r.gamma_shape, r.gamma_scale, 0, &r.gamma_p_value);
  if (s != DATAMUNGE_OK) goto done;

  if (options->permutations > 0) {
    datamunge_random_SplitMix64 rng;
    datamunge_random_SplitMix64_seed(&rng, options->seed);
    size_t exceed = 0;
    for (size_t rep = 0; rep < options->permutations; ++rep) {
      for (size_t v = 1; v < d; ++v) {
        size_t* p = perm + v * n;
        for (size_t i = n - 1; i > 0; --i) {
          const size_t j = (size_t)(datamunge_random_SplitMix64_next(&rng) % (i + 1));
          const size_t t = p[i];
          p[i] = p[j];
          p[j] = t;
        }
      }
      exceed += dhsic(k, d, perm, n, term3, prod) >= r.statistic * (1 - 1e-12);
    }
    r.permutations = options->permutations;
    r.permutation_p_value = (1.0 + (double)exceed) / ((double)options->permutations + 1);
  }
  *out = r;
done:
  datamunge_free(k);
  datamunge_free(perm);
  return s;
}
