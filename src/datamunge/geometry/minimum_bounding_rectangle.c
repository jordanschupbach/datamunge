/** @file minimum_bounding_rectangle.c
 *  @brief All-hull-edge minimum bounding rectangle (C port of minimum_bounding_rectangle.cpp).
 */
#include <datamunge/geometry/minimum_bounding_rectangle.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/convex_hull.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D pt;
typedef datamunge_geometry_MinimumBoundingRectangleTrace mbr_trace;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

void datamunge_geometry_MinimumBoundingRectangleTrace_free(mbr_trace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_free(t->hull);
  datamunge_free(t->candidates);
  memset(t, 0, sizeof *t);
}

static datamunge_status admit(mbr_trace* t, size_t cap, size_t amount) {
  if (!t) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - t->captured_entries ||
      (cap && (t->captured_entries > cap || amount > cap - t->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bounding rectangle: capture quota exceeded");
  t->captured_entries += amount;
  return DATAMUNGE_OK;
}

static datamunge_status world(pt a, double dx, double dy, double u, double v, pt* out) {
  pt p;
  p.x = a.x + u * dx - v * dy;
  p.y = a.y + u * dy + v * dx;
  if (!isfinite(p.x) || !isfinite(p.y)) return datamunge_error(DATAMUNGE_OVERFLOW, "bounding rectangle: corner overflow");
  *out = p;
  return DATAMUNGE_OK;
}

static datamunge_status scan(const pt* hull, size_t h, mbr_trace* t, size_t cap,
                             datamunge_geometry_MinimumBoundingRectangle* best) {
  best->area = INFINITY;
  for (size_t i = 0; i < h; ++i) {
    const pt a = hull[i], b = hull[(i + 1) % h];
    double dx = b.x - a.x, dy = b.y - a.y;
    const double len = hypot(dx, dy);
    if (!isfinite(len) || len == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "bounding rectangle: edge geometry overflow");
    dx /= len;
    dy /= len;
    double lo_u = INFINITY, hi_u = -lo_u, lo_v = lo_u, hi_v = -lo_u;
    for (size_t k = 0; k < h; ++k) {
      const pt p = hull[k];
      const double u = (p.x - a.x) * dx + (p.y - a.y) * dy, v = (p.x - a.x) * (-dy) + (p.y - a.y) * dx;
      if (!isfinite(u) || !isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, "bounding rectangle: projection overflow");
      lo_u = u < lo_u ? u : lo_u;
      hi_u = hi_u < u ? u : hi_u;
      lo_v = v < lo_v ? v : lo_v;
      hi_v = hi_v < v ? v : hi_v;
      if (t) {
        if (t->projections == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bounding rectangle: work count overflow");
        ++t->projections;
      }
    }
    const double width = hi_u - lo_u, height = hi_v - lo_v, area = width * height;
    if (!isfinite(width) || !isfinite(height) || !isfinite(area))
      return datamunge_error(DATAMUNGE_OVERFLOW, "bounding rectangle: area overflow");
    const bool selected = area < best->area;
    if (t) {
      DATAMUNGE_TRY(admit(t, cap, 1));
      datamunge_geometry_BoundingRectangleCandidate* c = &t->candidates[t->candidate_count++];
      c->edge = i;
      c->direction.x = dx;
      c->direction.y = dy;
      c->min_u = lo_u;
      c->max_u = hi_u;
      c->min_v = lo_v;
      c->max_v = hi_v;
      c->area = area;
      c->selected = selected;
    }
    if (selected) {
      datamunge_geometry_MinimumBoundingRectangle r;
      DATAMUNGE_TRY(world(a, dx, dy, lo_u, lo_v, &r.corners[0]));
      DATAMUNGE_TRY(world(a, dx, dy, hi_u, lo_v, &r.corners[1]));
      DATAMUNGE_TRY(world(a, dx, dy, hi_u, hi_v, &r.corners[2]));
      DATAMUNGE_TRY(world(a, dx, dy, lo_u, hi_v, &r.corners[3]));
      r.width = width;
      r.height = height;
      r.area = area;
      *best = r;
    }
  }
  return admit(t, cap, 4);
}

static datamunge_status run(const pt* points, size_t n, mbr_trace* t, size_t cap,
                            datamunge_geometry_MinimumBoundingRectangle* best) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bounding rectangle: finite points required");
  const datamunge_geometry_ConvexHullOptions o = {0, 0};
  datamunge_geometry_ConvexHullTrace ch;
  DATAMUNGE_TRY(datamunge_geometry_convex_hull_run(points, n, &o, 0, &ch));
  datamunge_status st = DATAMUNGE_OK;
  const size_t h = ch.hull_count;
  if (h < 3) st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bounding rectangle: nondegenerate hull required");
  if (st == DATAMUNGE_OK && t) {
    st = admit(t, cap, n);
    if (st == DATAMUNGE_OK) st = admit(t, cap, h);
    if (st == DATAMUNGE_OK) {
      t->input = (pt*)datamunge_alloc(n * sizeof(pt));
      t->hull = (pt*)datamunge_alloc(h * sizeof(pt));
      t->candidates =
          (datamunge_geometry_BoundingRectangleCandidate*)datamunge_alloc(h * sizeof(*t->candidates));
      if (!t->input || !t->hull || !t->candidates) st = oom();
      else {
        memcpy(t->input, points, n * sizeof(pt));
        t->input_count = n;
        memcpy(t->hull, ch.hull, h * sizeof(pt));
        t->hull_count = h;
      }
    }
  }
  if (st == DATAMUNGE_OK) st = scan(ch.hull, h, t, cap, best);
  datamunge_geometry_ConvexHullTrace_free(&ch);
  return st;
}

datamunge_status datamunge_geometry_minimum_bounding_rectangle(const pt* points, size_t n,
                                                               datamunge_geometry_MinimumBoundingRectangle* out) {
  datamunge_geometry_MinimumBoundingRectangle best;
  memset(&best, 0, sizeof best);
  DATAMUNGE_TRY(run(points, n, NULL, 0, &best));
  *out = best;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_minimum_bounding_rectangle_trace(const pt* points, size_t n, size_t max_entries,
                                                                     mbr_trace* out) {
  mbr_trace t;
  memset(&t, 0, sizeof t);
  memset(out, 0, sizeof *out);
  const datamunge_status st = run(points, n, &t, max_entries, &t.result);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_MinimumBoundingRectangleTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_bounding_rectangle_demo(double w, double h, double theta, pt out[4]) {
  if (!isfinite(w) || !isfinite(h) || !isfinite(theta) || w <= 0 || h <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "bounding_rectangle_demo: positive finite dimensions and angle required");
  pt p[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  p[1].x = w;
  p[2].x = w;
  p[2].y = h;
  p[3].y = h;
  const double c = cos(theta), s = sin(theta);
  for (int k = 0; k < 4; ++k) {
    const double x = p[k].x * c - p[k].y * s, y = p[k].x * s + p[k].y * c;
    if (!isfinite(x) || !isfinite(y))
      return datamunge_error(DATAMUNGE_OVERFLOW, "bounding_rectangle_demo: coordinate overflow");
    p[k].x = x;
    p[k].y = y;
  }
  memcpy(out, p, sizeof p);
  return DATAMUNGE_OK;
}
