/** @file rotating_calipers.c
 *  @brief Rotating-calipers diameter (rotating_calipers.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/convex_hull.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/geometry/rotating_calipers.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <math.h>
#include <string.h>

datamunge_geometry_DiameterOptions datamunge_geometry_DiameterOptions_default(void) {
  datamunge_geometry_DiameterOptions o;
  o.max_points        = 1000000;
  o.max_events        = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_geometry_DiameterRun_free(datamunge_geometry_DiameterRun* run) {
  if (!run) return;
  datamunge_free(run->hull);
  datamunge_free(run->events);
  memset(run, 0, sizeof *run);
}

/** @brief Kernel state shared by the admission and pair helpers. */
typedef struct Calipers {
  datamunge_geometry_DiameterRun*    out;     /**< Result under construction. */
  datamunge_geometry_DiameterOptions o;       /**< Caps. */
  int                                capture; /**< Keep events. */
  int                                found;   /**< A pair was measured. */
  size_t                             cap;     /**< Event storage capacity. */
} Calipers;

/** @brief Admits the next event before its operation. */
static datamunge_status admit(const Calipers* c) {
  const size_t                          max = (size_t)-1;
  const datamunge_geometry_DiameterRun* r   = c->out;
  if (r->area_tests > max - r->pair_tests || r->area_tests + r->pair_tests == max ||
      (c->o.max_events && r->area_tests + r->pair_tests >= c->o.max_events) ||
      (c->capture && c->o.max_trace_entries && r->event_count >= c->o.max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "diameter: event policy");
  return DATAMUNGE_OK;
}

/** @brief Appends @p e to the event list (trace mode). */
static datamunge_status record(Calipers* c, datamunge_geometry_CaliperEvent e) {
  datamunge_geometry_DiameterRun* r = c->out;
  if (r->event_count == c->cap) {
    const size_t                     next = c->cap ? 2 * c->cap : 64;
    datamunge_geometry_CaliperEvent* grown;
    if (next > (size_t)-1 / sizeof *grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "diameter: out of memory");
    grown = (datamunge_geometry_CaliperEvent*)datamunge_realloc(r->events, next * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "diameter: out of memory");
    r->events = grown;
    c->cap    = next;
  }
  r->events[r->event_count++] = e;
  return DATAMUNGE_OK;
}

/** @brief Measures hull pair (i, j). */
static datamunge_status pair(Calipers* c, size_t i, size_t j) {
  datamunge_geometry_DiameterRun*  r = c->out;
  datamunge_geometry_Point2D       a, b;
  long double                      d;
  double                           distance;
  int                              improved;
  DATAMUNGE_TRY(admit(c));
  ++r->pair_tests;
  a = r->hull[i];
  b = r->hull[j];
  const long double dx = (long double)a.x - b.x;
  const long double dy = (long double)a.y - b.y;
  d = hypotl(dx, dy);
  if (!isfinite(d) || d > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "diameter: distance range");
  distance = (double)d;
  improved = !c->found || distance > r->result.distance;
  if (improved) {
    c->found           = 1;
    r->result.a        = a;
    r->result.b        = b;
    r->result.distance = distance;
  }
  if (c->capture) {
    datamunge_geometry_CaliperEvent e;
    e.kind      = DATAMUNGE_GEOMETRY_CALIPER_PAIR_TEST;
    e.first     = i;
    e.second    = j;
    e.next      = 0;
    e.area_sign = 0;
    e.distance  = distance;
    e.improved  = improved;
    DATAMUNGE_TRY(record(c, e));
  }
  return DATAMUNGE_OK;
}

/** @brief The walk itself (out->hull already set). */
static datamunge_status walk(Calipers* c) {
  datamunge_geometry_DiameterRun* r = c->out;
  const size_t                    h = r->hull_count;
  size_t                          i, j = 1;
  if (h == 2) return pair(c, 0, 1);
  for (i = 0; i < h; ++i) {
    const size_t next_i = (i + 1) % h;
    int          sign   = 0;
    for (;;) {
      const size_t next_j = (j + 1) % h;
      DATAMUNGE_TRY(admit(c));
      ++r->area_tests;
      DATAMUNGE_TRY(datamunge_geometry_cross_difference_sign(r->hull[i], r->hull[next_i], r->hull[next_j], r->hull[j],
                                                             &sign));
      if (c->capture) {
        datamunge_geometry_CaliperEvent e;
        e.kind      = sign > 0 ? DATAMUNGE_GEOMETRY_CALIPER_AREA_ADVANCE : DATAMUNGE_GEOMETRY_CALIPER_AREA_STOP;
        e.first     = i;
        e.second    = j;
        e.next      = next_j;
        e.area_sign = sign;
        e.distance  = 0;
        e.improved  = 0;
        DATAMUNGE_TRY(record(c, e));
      }
      if (sign <= 0) break;
      j = next_j;
      ++r->pointer_advances;
      if (r->pointer_advances / h > 2) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "diameter: antipode invariant");
    }
    DATAMUNGE_TRY(pair(c, i, j));
    DATAMUNGE_TRY(pair(c, next_i, j));
    if (sign == 0) {
      const size_t next_j = (j + 1) % h;
      DATAMUNGE_TRY(pair(c, i, next_j));
      DATAMUNGE_TRY(pair(c, next_i, next_j));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_polygon_diameter_run(const datamunge_geometry_Point2D* points, size_t n,
                                                         const datamunge_geometry_DiameterOptions* options,
                                                         int capture, datamunge_geometry_DiameterRun* out) {
  datamunge_geometry_ConvexHullOptions none = {0, 0};
  datamunge_geometry_ConvexHullTrace   hull;
  Calipers                             c;
  datamunge_status                     st;
  size_t                               i;
  memset(out, 0, sizeof *out);
  c.out     = out;
  c.o       = options ? *options : datamunge_geometry_DiameterOptions_default();
  c.capture = capture != 0;
  c.found   = 0;
  c.cap     = 0;
  if (c.o.max_points && n > c.o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "diameter: source policy");
  for (i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diameter: nonfinite point");
  DATAMUNGE_TRY(datamunge_geometry_convex_hull_run(points, n, &none, 0, &hull));
  out->hull       = hull.hull; /* take ownership */
  out->hull_count = hull.hull_count;
  hull.hull       = NULL;
  datamunge_geometry_ConvexHullTrace_free(&hull);
  if (out->hull_count < 2) {
    datamunge_geometry_DiameterRun_free(out);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diameter: need two distinct points");
  }
  st = walk(&c);
  if (st != DATAMUNGE_OK) datamunge_geometry_DiameterRun_free(out);
  return st;
}

datamunge_status datamunge_geometry_diameter_example_cloud(uint32_t seed, datamunge_geometry_Point2D** out) {
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_Source            source;
  datamunge_geometry_Point2D*        p;
  int                                i;
  *out = NULL;
  p    = (datamunge_geometry_Point2D*)datamunge_alloc(50 * sizeof *p);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "diameter_example_cloud: out of memory");
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  source = datamunge_random_MersenneTwister32_source(&engine);
  for (i = 0; i < 50; ++i) {
    double x = 0, y = 0;
    datamunge_status st = datamunge_random_normal(&source, &x);
    if (st == DATAMUNGE_OK) st = datamunge_random_normal(&source, &y);
    if (st != DATAMUNGE_OK) {
      datamunge_free(p);
      return st;
    }
    p[i].x = x * 3;
    p[i].y = y * 2;
  }
  *out = p;
  return DATAMUNGE_OK;
}
