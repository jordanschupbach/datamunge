/** @file shoelace.c
 *  @brief One anchored compensated area producer with optional edge terms. */
#include <datamunge/geometry/shoelace.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <string.h>

datamunge_geometry_ShoelaceOptions datamunge_geometry_ShoelaceOptions_default(void) {
  datamunge_geometry_ShoelaceOptions o;
  o.max_vertices = 1000000;
  o.max_records = 1000000;
  return o;
}

void datamunge_geometry_ShoelaceRun_free(datamunge_geometry_ShoelaceRun* run) {
  if (!run) return;
  datamunge_free(run->edges);
  run->edges = NULL;
  run->edge_count = 0;
}

datamunge_status datamunge_geometry_shoelace_run(const datamunge_geometry_Point2D* v, size_t n,
                                                 const datamunge_geometry_ShoelaceOptions* options, int capture,
                                                 datamunge_geometry_ShoelaceRun* r) {
  memset(r, 0, sizeof *r);
  const datamunge_geometry_ShoelaceOptions o = options ? *options : datamunge_geometry_ShoelaceOptions_default();
  if (o.max_vertices && n > o.max_vertices) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shoelace: vertices");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i].x) || !isfinite(v[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shoelace: finite coordinates");
  if (n < 3) return DATAMUNGE_OK;
  if (capture && o.max_records && n > o.max_records) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shoelace: history");
  if (capture) {
    r->edges = (datamunge_geometry_ShoelaceEdge*)datamunge_calloc(n, sizeof(datamunge_geometry_ShoelaceEdge));
    if (!r->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "shoelace: out of memory");
  }
  long double sum = 0, correction = 0;
  const long double ax = v[0].x, ay = v[0].y;
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const long double xj = (long double)v[j].x - ax, yj = (long double)v[j].y - ay, xi = (long double)v[i].x - ax,
                      yi = (long double)v[i].y - ay;
    const long double term = xj * yi - xi * yj, next = sum + term;
    if (!isfinite(term) || !isfinite(next)) {
      datamunge_geometry_ShoelaceRun_free(r);
      memset(r, 0, sizeof *r);
      return datamunge_error(DATAMUNGE_OVERFLOW, "shoelace: intermediate");
    }
    correction += fabsl(sum) >= fabsl(term) ? (sum - next) + term : (term - next) + sum;
    sum = next;
    ++r->edge_terms;
    if (capture) {
      datamunge_geometry_ShoelaceEdge* e = &r->edges[r->edge_count++];
      e->from = j;
      e->to = i;
      e->determinant = term;
      e->signed_partial_area = (sum + correction) / 2;
    }
  }
  const long double area = (sum + correction) / 2;
  if (!isfinite(area) || fabsl(area) > DBL_MAX) {
    datamunge_geometry_ShoelaceRun_free(r);
    memset(r, 0, sizeof *r);
    return datamunge_error(DATAMUNGE_OVERFLOW, "shoelace: area range");
  }
  r->signed_area = (double)area;
  r->area = fabs(r->signed_area);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_shoelace_regular_polygon(size_t n, datamunge_geometry_Point2D** out) {
  *out = NULL;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shoelace: regular n");
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shoelace: regular vertices");
  datamunge_geometry_Point2D* v = (datamunge_geometry_Point2D*)datamunge_calloc(n, sizeof(datamunge_geometry_Point2D));
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "shoelace: out of memory");
  const double pi = 3.141592653589793238462643383279502884; /* std::numbers::pi */
  for (size_t i = 0; i < n; ++i) {
    const double angle = 2 * pi * (double)i / (double)n;
    v[i].x = cos(angle);
    v[i].y = sin(angle);
  }
  *out = v;
  return DATAMUNGE_OK;
}
