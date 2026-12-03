/** @file manifold_diagnostics.c
 *  @brief Validated raw-metric scales and aligned centroid summaries. */
#include <datamunge/stats/manifold_diagnostics.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "manifold diagnostics: out of memory");
}

static datamunge_status validate(datamunge_cmat_f64 x) {
  if (!x.rows || !x.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "manifold diagnostics: empty matrix");
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(AT(x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "manifold diagnostics: nonfinite coordinate");
  return DATAMUNGE_OK;
}

/* A nonnegative long double sum as a finite double. */
static datamunge_status checked(long double x, double* out) {
  if (!isfinite(x) || x > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "manifold diagnostics: squared sum overflow");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/* Value of the h-th smallest of v[0..n) (Wirth's selection; no NaN); v is reordered. */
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

datamunge_status datamunge_stats_manifold_distance_scales(datamunge_cmat_f64 x, size_t neighbor,
                                                          datamunge_stats_ManifoldDistanceScales* out) {
  DATAMUNGE_TRY(validate(x));
  const size_t n = x.rows;
  if (!neighbor || neighbor >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "manifold diagnostics: neighbor must be in [1,n)");
  if (n > ((size_t)PTRDIFF_MAX / sizeof(double)) / (n - 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "manifold diagnostics: pair capacity");
  const size_t pair_count = n * (n - 1) / 2;
  double* pairs = (double*)datamunge_alloc(pair_count * sizeof(double));
  double* kth = (double*)datamunge_alloc(n * sizeof(double));
  double* distances = (double*)datamunge_alloc((n - 1) * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!pairs || !kth || !distances) {
    s = no_memory();
    goto done;
  }
  long double total = 0;
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t m = 0;
    for (size_t j = 0; j < n; ++j) {
      if (i == j) continue;
      long double distance = 0;
      for (size_t c = 0; c < x.cols; ++c) {
        const long double delta = (long double)AT(x, i, c) - AT(x, j, c);
        distance += delta * delta;
      }
      double d = 0;
      s = checked(distance, &d);
      if (s != DATAMUNGE_OK) goto done;
      distances[m++] = d;
      if (i < j) {
        pairs[used++] = d;
        total += d;
      }
    }
    kth[i] = select_nth(distances, m, neighbor - 1);
  }
  datamunge_stats_ManifoldDistanceScales r;
  r.upper_median_squared = select_nth(pairs, used, used / 2);
  r.upper_median_neighbor_squared = select_nth(kth, n, n / 2);
  s = checked(total / used, &r.mean_squared);
  if (s != DATAMUNGE_OK) goto done;
  *out = r;
done:
  datamunge_free(pairs);
  datamunge_free(kth);
  datamunge_free(distances);
  return s;
}

/* std::string ordering: bytes as unsigned char, then length. */
static int label_less(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  return c < 0 || (c == 0 && a.size < b.size);
}

static int label_equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/* Stable merge sort of row indices by label. */
static void sort_rows(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_rows(idx, tmp, h, labels);
  sort_rows(idx + h, tmp, n - h, labels);
  size_t a = 0, b = h, k = 0;
  while (a < h && b < n) tmp[k++] = label_less(labels[idx[b]], labels[idx[a]]) ? idx[b++] : idx[a++];
  while (a < h) tmp[k++] = idx[a++];
  while (b < n) tmp[k++] = idx[b++];
  memcpy(idx, tmp, n * sizeof(size_t));
}

datamunge_status datamunge_stats_embedding_separation(datamunge_cmat_f64 x, const datamunge_text* labels,
                                                      size_t label_count, datamunge_stats_EmbeddingSeparation* out) {
  DATAMUNGE_TRY(validate(x));
  if (label_count != x.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding separation: label alignment");
  const size_t n = x.rows, p = x.cols;
  /* Groups in sorted label order (std::map order). */
  size_t* idx = (size_t*)datamunge_alloc(3 * n * sizeof(size_t));
  if (!idx) return no_memory();
  size_t *tmp = idx + n, *group = tmp + n;
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  sort_rows(idx, tmp, n, labels);
  size_t groups = 0;
  for (size_t r = 0; r < n; ++r) {
    if (r > 0 && !label_equal(labels[idx[r]], labels[idx[r - 1]])) ++groups;
    group[idx[r]] = groups;
  }
  ++groups;
  long double* centers = (long double*)datamunge_calloc(groups * p + p, sizeof(long double));
  size_t* counts = (size_t*)datamunge_calloc(groups, sizeof(size_t));
  if (!centers || !counts) {
    datamunge_free(idx);
    datamunge_free(centers);
    datamunge_free(counts);
    return no_memory();
  }
  long double* grand = centers + groups * p;
  for (size_t i = 0; i < n; ++i) {
    long double* c = centers + group[i] * p;
    ++counts[group[i]];
    for (size_t j = 0; j < p; ++j) {
      c[j] += AT(x, i, j);
      grand[j] += AT(x, i, j);
    }
  }
  for (size_t g = 0; g < groups; ++g)
    for (size_t j = 0; j < p; ++j) centers[g * p + j] /= counts[g];
  for (size_t j = 0; j < p; ++j) grand[j] /= n;
  long double within = 0, between = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const long double delta = AT(x, i, j) - centers[group[i] * p + j];
      within += delta * delta;
    }
  for (size_t g = 0; g < groups; ++g)
    for (size_t j = 0; j < p; ++j) {
      const long double delta = centers[g * p + j] - grand[j];
      between += counts[g] * delta * delta;
    }
  datamunge_free(idx);
  datamunge_free(centers);
  datamunge_free(counts);
  double w = 0, b = 0;
  DATAMUNGE_TRY(checked(within, &w));
  DATAMUNGE_TRY(checked(between, &b));
  out->within = w;
  out->between = b;
  out->ratio = w ? b / w : (b ? INFINITY : NAN);
  return DATAMUNGE_OK;
}
