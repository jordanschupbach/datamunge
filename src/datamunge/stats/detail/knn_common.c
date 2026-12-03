/** @file knn_common.c
 *  @brief k-NN scaling and neighbour ranking (knn_common.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/knn_common.h>
#include <math.h>
#include <string.h>

void datamunge_stats_detail_knn_scaling(datamunge_cmat_f64 X, int standardize, double* mean, double* scale,
                                        double* ss) {
  const size_t n = X.rows, p = X.cols;
  size_t       i, j;
  for (j = 0; j < p; ++j) {
    mean[j]  = 0.0;
    scale[j] = 1.0;
    ss[j]    = 0.0;
  }
  if (!standardize || n == 0) return;
  for (j = 0; j < p; ++j) {
    double sum = 0.0, s2 = 0.0, sd;
    for (i = 0; i < n; ++i) sum += datamunge_cmat_f64_get(X, i, j);
    mean[j] = sum / (double)n;
    for (i = 0; i < n; ++i)
      s2 += (datamunge_cmat_f64_get(X, i, j) - mean[j]) * (datamunge_cmat_f64_get(X, i, j) - mean[j]);
    ss[j]    = s2;
    sd       = sqrt(s2 / (double)n);
    scale[j] = sd < 1e-12 ? 1.0 : sd;
  }
}

void datamunge_stats_detail_knn_multipliers(const double* scale, size_t p, double* out) {
  size_t j;
  for (j = 0; j < p; ++j) out[j] = 1.0 / scale[j];
}

void datamunge_stats_detail_knn_loo_multipliers(const double* mean, const double* scale, const double* ss,
                                                datamunge_cmat_f64 X, size_t i, int standardize, double* out) {
  const size_t n = X.rows, p = X.cols;
  size_t       j;
  for (j = 0; j < p; ++j) out[j] = 1.0;
  if (!standardize) return;
  for (j = 0; j < p; ++j) {
    double dev, down, s2, sd;
    out[j] = 1.0 / scale[j];
    if (n < 3 || ss[j] / (double)n < 1e-24) continue; /* constant column: scale stays 1 */
    dev    = datamunge_cmat_f64_get(X, i, j) - mean[j];
    down   = ss[j] - (double)n / (double)(n - 1) * dev * dev;
    s2     = 0.0 < down ? down : 0.0;
    sd     = sqrt(s2 / (double)(n - 1));
    out[j] = sd < 1e-12 ? 1.0 : 1.0 / sd;
  }
}

/** @brief std::pair<double, size_t> operator< on (distance, row). */
static int knn_less(const double* d, size_t a, size_t b) {
  return d[a] < d[b] || (!(d[b] < d[a]) && a < b);
}

datamunge_status datamunge_stats_detail_knn_nearest(datamunge_cmat_f64 X, const double* query,
                                                    datamunge_stats_DistanceMetric metric, size_t kk,
                                                    const double* mult, size_t exclude, double* distance,
                                                    size_t* index, size_t* count) {
  const size_t n = X.rows, p = X.cols;
  double*      d   = NULL;
  size_t *     idx = NULL, *tmp = NULL, m = 0, r, j, width;
  *count           = 0;
  if (n == 0) return DATAMUNGE_OK;
  d   = (double*)datamunge_alloc(n * sizeof(double));
  idx = (size_t*)datamunge_alloc(n * sizeof(size_t));
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!d || !idx || !tmp) {
    datamunge_free(d);
    datamunge_free(idx);
    datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_nearest: out of memory");
  }
  for (r = 0; r < n; ++r) {
    double s = 0.0;
    if (r == exclude) {
      d[r] = 0.0;
      continue;
    }
    for (j = 0; j < p; ++j) {
      const double diff = fabs(datamunge_cmat_f64_get(X, r, j) - query[j]) * mult[j];
      s += metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN ? diff * diff : diff;
    }
    d[r]     = metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN ? sqrt(s) : s;
    idx[m++] = r;
  }
  for (width = 1; width < m; width *= 2) { /* bottom-up merge sort of the candidate rows */
    size_t lo;
    for (lo = 0; lo < m; lo += 2 * width) {
      const size_t mid = lo + width < m ? lo + width : m, hi = lo + 2 * width < m ? lo + 2 * width : m;
      size_t       a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = knn_less(d, idx[b], idx[a]) ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, m * sizeof(size_t));
  }
  if (kk > m) kk = m;
  for (r = 0; r < kk; ++r) {
    distance[r] = d[idx[r]];
    index[r]    = idx[r];
  }
  *count = kk;
  datamunge_free(d);
  datamunge_free(idx);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

double datamunge_stats_detail_knn_weight(double d, int weighted) { return weighted ? 1.0 / (d + 1e-12) : 1.0; }
