/** @file gauss_hermite.c
 *  @brief Golub-Welsch construction of normal Gauss-Hermite rules behind
 *         datamunge/stats/gauss_hermite.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/gauss_hermite.h>
#include <math.h>
#include <string.h>

/** @brief Stable merge sort of indices by eigenvalue. */
static void sort_by_value(size_t* a, size_t* tmp, size_t n, const double* v) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_by_value(a, tmp, h, v);
  sort_by_value(a + h, tmp, n - h, v);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = v[a[j]] < v[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_stats_normal_gauss_hermite(size_t points, double* nodes, double* weights) {
  if (points == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_gauss_hermite: need at least one point");
  if (points == 1) {
    nodes[0] = 0.0;
    weights[0] = 1.0;
    return DATAMUNGE_OK;
  }
  if (points > SIZE_MAX / sizeof(double) / points)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "normal_gauss_hermite: out of memory");
  datamunge_status st = DATAMUNGE_OK;
  double* jac = (double*)datamunge_calloc(points * points, sizeof(double));
  double* vecs = (double*)datamunge_alloc(points * points * sizeof(double));
  double* vals = (double*)datamunge_alloc(points * sizeof(double));
  size_t* order = (size_t*)datamunge_alloc(points * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(points * sizeof(size_t));
  if (!jac || !vecs || !vals || !order || !tmp) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "normal_gauss_hermite: out of memory");
    goto done;
  }
  for (size_t j = 1; j < points; ++j) jac[j * points + j - 1] = jac[(j - 1) * points + j] = sqrt((double)j);
  {
    datamunge_cmat_f64 a = {jac, points, points, (ptrdiff_t)points, 1};
    datamunge_mat_f64 v = {vecs, points, points, (ptrdiff_t)points, 1};
    if ((st = datamunge_linalg_symmetric_eigen_f64(a, vals, v)) != DATAMUNGE_OK) goto done;
  }
  for (size_t i = 0; i < points; ++i) order[i] = i;
  sort_by_value(order, tmp, points, vals);
  double total = 0;
  for (size_t i = 0; i < points; ++i) {
    const size_t j = order[i];
    const double v = vecs[j]; /* eigenvectors(0, j) */
    nodes[i] = vals[j];
    weights[i] = v * v;
    total += v * v;
  }
  for (size_t i = 0; i < points; ++i) weights[i] /= total;
  for (size_t j = 0; j < points / 2; ++j) {
    const size_t k = points - 1 - j;
    const double x = 0.5 * (nodes[k] - nodes[j]), w = 0.5 * (weights[j] + weights[k]);
    nodes[j] = -x;
    nodes[k] = x;
    weights[j] = weights[k] = w;
  }
  if (points % 2 == 1) nodes[points / 2] = 0;
done:
  datamunge_free(jac);
  datamunge_free(vecs);
  datamunge_free(vals);
  datamunge_free(order);
  datamunge_free(tmp);
  return st;
}
