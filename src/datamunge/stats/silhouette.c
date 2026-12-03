/** @file silhouette.c
 *  @brief Cluster separation diagnostics for a supplied partition and dissimilarities.
 */
#include <datamunge/stats/silhouette.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Ascending order of size_t values for qsort. */
static int silhouette_compare(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/** @brief Midpoint of two long doubles without overflow (P0811R3's specification of
 *  std::midpoint for floating point: plain (a+b)/2 unless an operand is huge or tiny). */
static long double silhouette_midpoint(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Checks symmetry to floating-point tolerance and rejects invalid entries. */
static datamunge_status silhouette_validate(datamunge_cmat_f64 d) {
  for (size_t i = 0; i < d.rows; ++i) {
    if (datamunge_cmat_f64_get(d, i, i) != 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "silhouette analysis: dissimilarity diagonal must be zero");
    for (size_t j = 0; j < i; ++j) {
      const double a = datamunge_cmat_f64_get(d, i, j), b = datamunge_cmat_f64_get(d, j, i);
      if (!(a >= 0 && b >= 0) || !isfinite(a) || !isfinite(b) || fabs(a - b) > 64 * DBL_EPSILON * (a < b ? b : a))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "silhouette analysis: dissimilarities must be nonnegative, finite and symmetric");
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_SilhouetteResult_free(datamunge_stats_SilhouetteResult* result) {
  if (!result) return;
  datamunge_free(result->observations);
  datamunge_free(result->clusters);
  memset(result, 0, sizeof *result);
}

/** @brief Index of @p value in the sorted distinct @p groups (present by construction). */
static size_t silhouette_lower_bound(const size_t* groups, size_t k, size_t value) {
  size_t lo = 0, hi = k;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (groups[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

datamunge_status datamunge_stats_silhouette_analysis(datamunge_cmat_f64 dissimilarities, const size_t* labels,
                                                     size_t label_count, datamunge_stats_SilhouetteResult* out) {
  memset(out, 0, sizeof *out);
  const size_t n = dissimilarities.rows;
  if (n < 2 || dissimilarities.cols != n || label_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "silhouette analysis: nonempty dissimilarity matrix and row labels must agree");
  DATAMUNGE_TRY(silhouette_validate(dissimilarities));

  datamunge_status status = DATAMUNGE_OK;
  size_t* groups = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* index = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* count = (size_t*)datamunge_alloc(n * sizeof(size_t));
  long double* means = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* width_sum = (long double*)datamunge_alloc(n * sizeof(long double));
  datamunge_stats_SilhouetteObservation* obs =
      (datamunge_stats_SilhouetteObservation*)datamunge_alloc(n * sizeof *obs);
  datamunge_stats_SilhouetteCluster* clusters = NULL;
  if (!groups || !index || !count || !means || !width_sum || !obs) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "silhouette analysis: out of memory");
    goto done;
  }
  memcpy(groups, labels, n * sizeof(size_t));
  qsort(groups, n, sizeof(size_t), silhouette_compare);
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (k == 0 || groups[k - 1] != groups[i]) groups[k++] = groups[i];
  if (k < 2) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "silhouette analysis: at least two clusters are required");
    goto done;
  }
  clusters = (datamunge_stats_SilhouetteCluster*)datamunge_alloc(k * sizeof *clusters);
  if (!clusters) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "silhouette analysis: out of memory");
    goto done;
  }
  for (size_t j = 0; j < k; ++j) {
    count[j] = 0;
    width_sum[j] = 0;
  }
  for (size_t i = 0; i < n; ++i) {
    index[i] = silhouette_lower_bound(groups, k, labels[i]);
    ++count[index[i]];
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t own = index[i];
    for (size_t j = 0; j < k; ++j) means[j] = 0.0L;
    for (size_t j = 0; j < n; ++j)
      if (i != j) {
        const size_t other = index[j];
        const size_t denominator = count[other] - (other == own);
        const long double value = silhouette_midpoint((long double)datamunge_cmat_f64_get(dissimilarities, i, j),
                                                      (long double)datamunge_cmat_f64_get(dissimilarities, j, i));
        means[other] += value / denominator;
      }
    size_t neighbor = own == 0 ? 1 : 0;
    for (size_t j = 0; j < k; ++j)
      if (j != own && means[j] < means[neighbor]) neighbor = j;
    const long double a = means[own], b = means[neighbor];
    const long double denominator = a < b ? b : a;
    const long double width = count[own] > 1 && denominator > 0 ? (b - a) / denominator : 0;
    width_sum[own] += width;
    obs[i].cluster = groups[own];
    obs[i].neighbor = groups[neighbor];
    obs[i].within_mean = (double)a;
    obs[i].neighbor_mean = (double)b;
    obs[i].width = (double)width;
  }
  long double total = 0;
  for (size_t j = 0; j < k; ++j) {
    total += width_sum[j];
    clusters[j].label = groups[j];
    clusters[j].count = count[j];
    clusters[j].mean_width = (double)(width_sum[j] / count[j]);
  }
  out->mean_width = (double)(total / n);
  out->observations = obs;
  out->observation_count = n;
  out->clusters = clusters;
  out->cluster_count = k;
  obs = NULL;
  clusters = NULL;
done:
  datamunge_free(groups);
  datamunge_free(index);
  datamunge_free(count);
  datamunge_free(means);
  datamunge_free(width_sum);
  datamunge_free(obs);
  datamunge_free(clusters);
  return status;
}
