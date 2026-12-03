/** @file point_in_polygon.c
 *  @brief Exact predicate decisions in the half-open even-odd traversal. */
#include <datamunge/geometry/point_in_polygon.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>

#include <math.h>
#include <string.h>

/** @brief Whether a stored point has finite coordinates. */
static int pip_finite(datamunge_geometry_Point2D p) { return isfinite(p.x) && isfinite(p.y); }

/** @brief Closed coordinate bounds after an exact zero orientation. */
static int pip_bounds(datamunge_geometry_Point2D q, datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  const double minx = b.x < a.x ? b.x : a.x, maxx = a.x < b.x ? b.x : a.x;
  const double miny = b.y < a.y ? b.y : a.y, maxy = a.y < b.y ? b.y : a.y;
  return q.x >= minx && q.x <= maxx && q.y >= miny && q.y <= maxy;
}

void datamunge_geometry_PolygonRayTrace_free(datamunge_geometry_PolygonRayTrace* t) {
  if (!t) return;
  datamunge_free(t->edges);
  t->edges = NULL;
  t->edge_count = 0;
}

datamunge_status datamunge_geometry_point_in_polygon_run(datamunge_geometry_Point2D q,
                                                         const datamunge_geometry_Point2D* v, size_t n, int capture,
                                                         size_t cap, datamunge_geometry_PolygonRayTrace* t) {
  memset(t, 0, sizeof *t);
  if (!pip_finite(q)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point in polygon requires finite coordinates");
  for (size_t i = 0; i < n; ++i)
    if (!pip_finite(v[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "point in polygon requires finite coordinates");
  if (capture && cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon ray history cap");
  if (!n) return DATAMUNGE_OK;
  if (capture) {
    t->edges = (datamunge_geometry_PolygonRayEdge*)datamunge_calloc(n, sizeof *t->edges);
    if (!t->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "point in polygon: out of memory");
  }
  int boundary = 0;
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const datamunge_geometry_Point2D a = v[i], b = v[j];
    const int straddles = (a.y > q.y) != (b.y > q.y);
    int orient = 0;
    const datamunge_status s = datamunge_geometry_orientation_sign(a, b, q, &orient);
    if (s != DATAMUNGE_OK) {
      datamunge_geometry_PolygonRayTrace_free(t);
      memset(t, 0, sizeof *t);
      return s;
    }
    const int on = orient == 0 && pip_bounds(q, a, b);
    boundary |= on;
    const int toggle = straddles && (b.y > a.y ? orient > 0 : orient < 0);
    if (toggle) t->inside = !t->inside;
    if (capture) {
      datamunge_geometry_PolygonRayEdge* e = &t->edges[t->edge_count++];
      e->previous = j;
      e->current = i;
      e->straddles = straddles;
      e->orientation = orient;
      e->boundary = on;
      e->toggled = toggle;
      e->inside_after = t->inside;
    }
  }
  t->location = boundary ? DATAMUNGE_GEOMETRY_POLYGON_BOUNDARY
                         : (t->inside ? DATAMUNGE_GEOMETRY_POLYGON_INSIDE : DATAMUNGE_GEOMETRY_POLYGON_OUTSIDE);
  return DATAMUNGE_OK;
}
