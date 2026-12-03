/** @file clustering_kmeans_detail.c
 *  @brief Translation, common-scale normalization and matrix k-means (see
 *         clustering_kmeans_detail.h). */
#include "clustering_kmeans_detail.h"

#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>

void datamunge_stats_detail_scale_clustering_data(const double* data, size_t n, size_t d, long double* values,
                                                  long double* scale_out) {
  long double scale = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j) {
      const long double delta = (long double)data[i * d + j] - data[j];
      values[i * d + j] = delta;
      const long double a = fabsl(delta);
      scale = scale < a ? a : scale; /* std::max(scale, |delta|) */
    }
  if (!isfinite(scale)) {
    /* On platforms with a double-width long double, an opposite-sign coordinate difference can
     * exceed the exponent range: rescale by the largest |coordinate| (first one on ties). */
    size_t best = 0;
    for (size_t t = 1; t < n * d; ++t)
      if (fabs(data[best]) < fabs(data[t])) best = t;
    scale = fabs(data[best]);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < d; ++j) values[i * d + j] = data[i * d + j] / scale - data[j] / scale;
  } else if (scale > 0) {
    for (size_t t = 0; t < n * d; ++t) values[t] /= scale;
  }
  *scale_out = scale;
}

datamunge_status datamunge_stats_detail_matrix_kmeans(const long double* values, size_t n, size_t d, long double scale,
                                                      size_t k, datamunge_stats_KMeansOptions controls, size_t** labels,
                                                      size_t* count) {
  const size_t cells = n * d;
  double* cols = (double*)datamunge_alloc((cells != 0 ? cells : 1) * sizeof(double));
  const double** ptrs = (const double**)datamunge_alloc((d ? d : 1) * sizeof(double*));
  datamunge_stats_KMeansResult r;
  datamunge_status st;
  *labels = NULL;
  *count = 0;
  if (!cols || !ptrs) {
    datamunge_free(cols);
    datamunge_free((void*)ptrs);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "matrix_kmeans: out of memory");
  }
  for (size_t j = 0; j < d; ++j) {
    for (size_t i = 0; i < n; ++i) cols[j * n + i] = (double)values[i * d + j];
    ptrs[j] = cols + j * n;
  }
  controls.n_clusters = k;
  if (scale > 0) {
    const long double t = (long double)controls.tolerance / scale, cap = (long double)DBL_MAX;
    controls.tolerance = (double)(cap < t ? cap : t);
  }
  st = datamunge_stats_kmeans_fit(ptrs, NULL, d, d ? n : 0, &controls, &r);
  datamunge_free(cols);
  datamunge_free((void*)ptrs);
  if (st != DATAMUNGE_OK) return st;
  *labels = r.labels;
  *count = r.label_count;
  r.labels = NULL;
  r.label_count = 0;
  datamunge_stats_KMeansResult_free(&r);
  return DATAMUNGE_OK;
}
