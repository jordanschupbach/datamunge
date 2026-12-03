/** @file frechet.c
 *  @brief Discrete Fréchet distance by the bottleneck dynamic program (two rolling rows). */
#include <datamunge/geometry/frechet.h>

#include <datamunge/base/alloc.h>

datamunge_status datamunge_geometry_discrete_frechet_distance(const datamunge_geometry_Point2D* p, size_t n,
                                                             const datamunge_geometry_Point2D* q, size_t m,
                                                             double* out) {
  if (n == 0 || m == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discrete_frechet_distance: both curves must be non-empty");
  double* prev = (double*)datamunge_calloc(m, sizeof(double));
  double* cur = (double*)datamunge_calloc(m, sizeof(double));
  if (!prev || !cur) {
    datamunge_free(prev);
    datamunge_free(cur);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "discrete_frechet_distance: out of memory");
  }
  /* Row 0. */
  prev[0] = datamunge_geometry_distance(p[0], q[0]);
  for (size_t j = 1; j < m; ++j) {
    const double d = datamunge_geometry_distance(p[0], q[j]);
    prev[j] = prev[j - 1] < d ? d : prev[j - 1];
  }
  for (size_t i = 1; i < n; ++i) {
    const double d0 = datamunge_geometry_distance(p[i], q[0]);
    cur[0] = prev[0] < d0 ? d0 : prev[0];
    for (size_t j = 1; j < m; ++j) {
      /* std::min({up, left, diagonal}): first smallest by operator<. */
      double prev_min = prev[j];
      if (cur[j - 1] < prev_min) prev_min = cur[j - 1];
      if (prev[j - 1] < prev_min) prev_min = prev[j - 1];
      const double d = datamunge_geometry_distance(p[i], q[j]);
      cur[j] = prev_min < d ? d : prev_min;
    }
    double* t = prev;
    prev = cur;
    cur = t;
  }
  *out = prev[m - 1];
  datamunge_free(prev);
  datamunge_free(cur);
  return DATAMUNGE_OK;
}
