/** @file simplify_polyline.c
 *  @brief Douglas-Peucker simplification with an explicit range stack. */
#include <datamunge/geometry/simplify_polyline.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

double datamunge_geometry_point_to_line_distance(datamunge_geometry_Point2D p, datamunge_geometry_Point2D a,
                                                 datamunge_geometry_Point2D b) {
  const double len = datamunge_geometry_distance(a, b);
  if (len == 0.0) return datamunge_geometry_distance(p, a);
  return fabs(datamunge_geometry_cross(a, b, p)) / len;
}

/* Each recursive call of the C++ original on points[lo..hi] keeps both endpoints and splits at the
 * farthest interior point; the output is therefore the set of kept indices in increasing order.
 * A negative epsilon keeps every point. */
datamunge_status datamunge_geometry_simplify_polyline(const datamunge_geometry_Point2D* points, size_t n,
                                                      double epsilon, datamunge_geometry_Point2D** out,
                                                      size_t* count) {
  *out = NULL;
  *count = 0;
  if (n == 0) return DATAMUNGE_OK;
  if (n < 3) {
    datamunge_geometry_Point2D* copy = (datamunge_geometry_Point2D*)datamunge_calloc(n, sizeof *copy);
    if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "simplify_polyline: out of memory");
    memcpy(copy, points, n * sizeof *copy);
    *out = copy;
    *count = n;
    return DATAMUNGE_OK;
  }
  unsigned char* keep = (unsigned char*)datamunge_calloc(n, 1);
  size_t* stack = (size_t*)datamunge_calloc(2 * n, sizeof(size_t));
  if (!keep || !stack) {
    datamunge_free(keep);
    datamunge_free(stack);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "simplify_polyline: out of memory");
  }
  size_t top = 0;
  stack[top++] = 0;
  stack[top++] = n - 1;
  while (top) {
    const size_t hi = stack[--top], lo = stack[--top];
    keep[lo] = keep[hi] = 1;
    if (hi - lo + 1 < 3) continue;
    double max_dist = 0.0;
    size_t index = 0;
    for (size_t i = lo + 1; i < hi; ++i) {
      const double d = datamunge_geometry_point_to_line_distance(points[i], points[lo], points[hi]);
      if (d > max_dist) {
        max_dist = d;
        index = i;
      }
    }
    if (max_dist > epsilon) {
      if (index == 0) {
        /* Negative epsilon with no interior distance above zero (all zero or NaN): the C++
         * original recursed without end here. Every point of the range is kept, as Douglas-Peucker
         * does for any negative epsilon. */
        for (size_t i = lo + 1; i < hi; ++i) keep[i] = 1;
        continue;
      }
      stack[top++] = index;
      stack[top++] = hi;
      stack[top++] = lo;
      stack[top++] = index;
    }
  }
  size_t kept = 0;
  for (size_t i = 0; i < n; ++i) kept += keep[i];
  datamunge_geometry_Point2D* result = (datamunge_geometry_Point2D*)datamunge_calloc(kept, sizeof *result);
  if (!result) {
    datamunge_free(keep);
    datamunge_free(stack);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "simplify_polyline: out of memory");
  }
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (keep[i]) result[k++] = points[i];
  datamunge_free(keep);
  datamunge_free(stack);
  *out = result;
  *count = kept;
  return DATAMUNGE_OK;
}
