/** @file knn_common.c
 *  @brief k-NN scaling and neighbour ranking (knn_common.h). */
#include <datamunge/base/alloc.h>
#include "knn_search.h"
#include <math.h>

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

void datamunge_stats_knn_search_clear(datamunge_stats_KnnSearch* search) {
  datamunge_free(search->order);
  datamunge_free(search->distance);
  *search = (datamunge_stats_KnnSearch){0};
}

datamunge_status datamunge_stats_knn_search_init(size_t n, datamunge_stats_KnnSearch* search) {
  *search = (datamunge_stats_KnnSearch){0};
  if (!n) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(*search->distance) || n > SIZE_MAX / sizeof(*search->order) / 2)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_nearest: out of memory");
  search->distance = datamunge_alloc(n * sizeof(*search->distance));
  search->order = datamunge_alloc(2 * n * sizeof(*search->order));
  if (!search->distance || !search->order) {
    datamunge_stats_knn_search_clear(search);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_nearest: out of memory");
  }
  search->rows = n;
  return DATAMUNGE_OK;
}

datamunge_stats_KnnRanked datamunge_stats_knn_search(datamunge_stats_KnnSearch* search, datamunge_cmat_f64 X,
    datamunge_cvec_f64 query, datamunge_stats_DistanceMetric metric, size_t k, datamunge_cvec_f64 mult, size_t exclude) {
  if (!X.rows || !k) return (datamunge_stats_KnnRanked){0};
  const size_t n = X.rows, p = X.cols;
  const int euclidean = metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN;
  double* d = search->distance;
  size_t* a = search->order;
  size_t* b = a + search->rows;
  size_t m = 0;
  for (size_t row = 0; row < n; ++row) {
    if (row == exclude) continue;
    double squared = 0;
    if (p) {
      const double* values = X.data + (ptrdiff_t)row * X.row_stride;
      for (size_t j = 0; j < p; ++j) {
        const double diff = fabs(values[(ptrdiff_t)j * X.col_stride] - query.data[(ptrdiff_t)j * query.stride]) * mult.data[(ptrdiff_t)j * mult.stride];
        squared += euclidean ? diff * diff : diff;
      }
    }
    d[row] = euclidean ? sqrt(squared) : squared;
    a[m++] = row;
  }
  for (size_t width = 1; width < m; width *= 2) {
    for (size_t lo = 0; lo < m; lo += 2 * width) {
      const size_t mid = lo + width < m ? lo + width : m, hi = lo + 2 * width < m ? lo + 2 * width : m;
      size_t l = lo, r = mid, j = lo;
      while (l < mid && r < hi) b[j++] = knn_less(d, a[r], a[l]) ? a[r++] : a[l++];
      while (l < mid) b[j++] = a[l++];
      while (r < hi) b[j++] = a[r++];
    }
    size_t* swap = a;
    a = b;
    b = swap;
  }
  return (datamunge_stats_KnnRanked){d, a, k < m ? k : m};
}

datamunge_status datamunge_stats_detail_knn_nearest(datamunge_cmat_f64 X, const double* query,
    datamunge_stats_DistanceMetric metric, size_t kk, const double* mult, size_t exclude, double* distance,
    size_t* index, size_t* count) {
  *count = 0;
  if (!X.rows || !kk) return DATAMUNGE_OK;
  datamunge_stats_KnnSearch search;
  DATAMUNGE_TRY(datamunge_stats_knn_search_init(X.rows, &search));
  const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(&search, X, datamunge_cvec_f64_of(query, X.cols),
      metric, kk, datamunge_cvec_f64_of(mult, X.cols), exclude);
  for (size_t i = 0; i < ranked.count; ++i) {
    index[i] = ranked.rows[i];
    distance[i] = ranked.distance[index[i]];
  }
  *count = ranked.count;
  datamunge_stats_knn_search_clear(&search);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_knn_neighbors(datamunge_cmat_f64 X, datamunge_cmat_f64 query,
    datamunge_stats_DistanceMetric metric, size_t k, datamunge_cvec_f64 multipliers,
    const datamunge_stats_KNNNeighborOutput* out, size_t output_count, const char* who) {
  if (output_count < query.rows || (query.rows && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one output record per query required", who);
  if (!query.rows) return DATAMUNGE_OK;
  if (k > X.rows) k = X.rows;
  for (size_t i = 0; i < query.rows; ++i)
    if (!out[i].index.data || !out[i].distance.data || out[i].index.size < k || out[i].distance.size < k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: insufficient neighbour buffers", who);
  datamunge_stats_KnnSearch search;
  DATAMUNGE_TRY(datamunge_stats_knn_search_init(X.rows, &search));
  for (size_t i = 0; i < query.rows; ++i) {
    const datamunge_stats_KnnRanked ranked = datamunge_stats_knn_search(&search, X,
        datamunge_stats_knn_row_view(query, i), metric, k, multipliers, SIZE_MAX);
    for (size_t j = 0; j < k; ++j) {
      const size_t row = ranked.rows[j];
      *datamunge_vec_sz_at(out[i].index, j) = row;
      *datamunge_vec_f64_at(out[i].distance, j) = ranked.distance[row];
    }
  }
  datamunge_stats_knn_search_clear(&search);
  return DATAMUNGE_OK;
}

double datamunge_stats_detail_knn_weight(double d, int weighted) { return weighted ? 1.0 / (d + 1e-12) : 1.0; }
