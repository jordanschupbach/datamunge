/** @file gjk.c
 *  @brief Checked ordered planar GJK kernel with optional state capture. */
#include <datamunge/geometry/gjk.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D gjk_pt;

#define GJK_FIN(dst, expr)                                                              \
  do {                                                                                  \
    const double gjk_v_ = (expr);                                                       \
    if (!isfinite(gjk_v_))                                                              \
      return datamunge_error(DATAMUNGE_OVERFLOW, "GJK: nonfinite arithmetic intermediate"); \
    (dst) = gjk_v_;                                                                     \
  } while (0)

static datamunge_status gjk_validate(const gjk_pt* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(p[i].x) || !isfinite(p[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GJK: finite coordinates required");
  return DATAMUNGE_OK;
}

static datamunge_status gjk_increment(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GJK: operation counter overflow");
  ++*count;
  return DATAMUNGE_OK;
}

static datamunge_status gjk_dot(gjk_pt a, gjk_pt b, double* out) {
  double px, py;
  GJK_FIN(px, a.x * b.x);
  GJK_FIN(py, a.y * b.y);
  GJK_FIN(*out, px + py);
  return DATAMUNGE_OK;
}

static datamunge_status gjk_sub(gjk_pt a, gjk_pt b, gjk_pt* out) {
  gjk_pt r;
  GJK_FIN(r.x, a.x - b.x);
  GJK_FIN(r.y, a.y - b.y);
  *out = r;
  return DATAMUNGE_OK;
}

static datamunge_status gjk_add_scaled(gjk_pt a, gjk_pt d, double t, gjk_pt* out) {
  gjk_pt r;
  double s;
  GJK_FIN(s, t * d.x);
  GJK_FIN(r.x, a.x + s);
  GJK_FIN(s, t * d.y);
  GJK_FIN(r.y, a.y + s);
  *out = r;
  return DATAMUNGE_OK;
}

/* A returned feature of one to three points. */
typedef struct gjk_feature {
  gjk_pt p[3];
  size_t n;
} gjk_feature;

static void gjk_set1(gjk_feature* f, gjk_pt a) {
  f->p[0] = a;
  f->n = 1;
}
static void gjk_set2(gjk_feature* f, gjk_pt a, gjk_pt b) {
  f->p[0] = a;
  f->p[1] = b;
  f->n = 2;
}

/* Ordered triangle Voronoi-region tests (Ericson 2005, section 5.1.5). */
static datamunge_status gjk_closest_triangle(gjk_pt a, gjk_pt b, gjk_pt c, gjk_pt* closest, gjk_feature* feature,
                                             int* inside) {
  const gjk_pt O = {0, 0};
  gjk_pt ab, ac, ap = {0}, bp = {0}, cp, bc;
  double d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5, d6, t1, t2, t3, t4;
  *inside = 0;
  DATAMUNGE_TRY(gjk_sub(b, a, &ab));
  DATAMUNGE_TRY(gjk_sub(c, a, &ac));
  DATAMUNGE_TRY(gjk_sub(O, a, &ap));
  DATAMUNGE_TRY(gjk_dot(ab, ap, &d1));
  DATAMUNGE_TRY(gjk_dot(ac, ap, &d2));
  if (d1 <= 0 && d2 <= 0) {
    *closest = a;
    gjk_set1(feature, a);
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(gjk_sub(O, b, &bp));
  DATAMUNGE_TRY(gjk_dot(ab, bp, &d3));
  DATAMUNGE_TRY(gjk_dot(ac, bp, &d4));
  if (d3 >= 0 && d4 <= d3) {
    *closest = b;
    gjk_set1(feature, b);
    return DATAMUNGE_OK;
  }
  double vc;
  GJK_FIN(t1, d1 * d4);
  GJK_FIN(t2, d3 * d2);
  GJK_FIN(vc, t1 - t2);
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    double v;
    GJK_FIN(t1, d1 - d3);
    GJK_FIN(v, d1 / t1);
    DATAMUNGE_TRY(gjk_add_scaled(a, ab, v, closest));
    gjk_set2(feature, a, b);
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(gjk_sub(O, c, &cp));
  DATAMUNGE_TRY(gjk_dot(ab, cp, &d5));
  DATAMUNGE_TRY(gjk_dot(ac, cp, &d6));
  if (d6 >= 0 && d5 <= d6) {
    *closest = c;
    gjk_set1(feature, c);
    return DATAMUNGE_OK;
  }
  double vb;
  GJK_FIN(t1, d5 * d2);
  GJK_FIN(t2, d1 * d6);
  GJK_FIN(vb, t1 - t2);
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    double w;
    GJK_FIN(t1, d2 - d6);
    GJK_FIN(w, d2 / t1);
    DATAMUNGE_TRY(gjk_add_scaled(a, ac, w, closest));
    gjk_set2(feature, a, c);
    return DATAMUNGE_OK;
  }
  double va;
  GJK_FIN(t1, d3 * d6);
  GJK_FIN(t2, d5 * d4);
  GJK_FIN(va, t1 - t2);
  if (va <= 0) {
    GJK_FIN(t1, d4 - d3);
    if (t1 >= 0) {
      GJK_FIN(t2, d5 - d6);
      if (t2 >= 0) {
        double w;
        GJK_FIN(t1, d4 - d3);
        GJK_FIN(t2, d4 - d3);
        GJK_FIN(t3, d5 - d6);
        GJK_FIN(t4, t2 + t3);
        GJK_FIN(w, t1 / t4);
        DATAMUNGE_TRY(gjk_sub(c, b, &bc));
        DATAMUNGE_TRY(gjk_add_scaled(b, bc, w, closest));
        gjk_set2(feature, b, c);
        return DATAMUNGE_OK;
      }
    }
  }
  closest->x = 0;
  closest->y = 0;
  feature->p[0] = a;
  feature->p[1] = b;
  feature->p[2] = c;
  feature->n = 3;
  *inside = 1;
  return DATAMUNGE_OK;
}

/* Closest point on a segment (Ericson 2005, section 5.1.2). */
static datamunge_status gjk_closest_segment(gjk_pt a, gjk_pt b, gjk_pt* closest, gjk_feature* feature) {
  const gjk_pt O = {0, 0};
  gjk_pt ab, ao = {0};
  double den = 0., t = 0., num = 0.;
  DATAMUNGE_TRY(gjk_sub(b, a, &ab));
  DATAMUNGE_TRY(gjk_dot(ab, ab, &den));
  if (den > 0) {
    DATAMUNGE_TRY(gjk_sub(O, a, &ao));
    DATAMUNGE_TRY(gjk_dot(ao, ab, &num));
    GJK_FIN(t, num / den);
  }
  if (t <= 0) {
    gjk_set1(feature, a);
    *closest = a;
    return DATAMUNGE_OK;
  }
  if (t >= 1) {
    gjk_set1(feature, b);
    *closest = b;
    return DATAMUNGE_OK;
  }
  gjk_set2(feature, a, b);
  return gjk_add_scaled(a, ab, t, closest);
}

typedef struct gjk_kernel {
  const gjk_pt* a;
  size_t na;
  const gjk_pt* b;
  size_t nb;
  datamunge_geometry_GjkTrace* trace; /* NULL for ordinary execution */
  size_t event_cap;
  size_t max_records;
  size_t support_a;
  size_t support_b;
  datamunge_geometry_GjkRun result;
} gjk_kernel;

static datamunge_status gjk_support(gjk_kernel* k, const gjk_pt* points, size_t n, gjk_pt direction,
                                    size_t* selected, gjk_pt* out) {
  DATAMUNGE_TRY(gjk_increment(&k->result.work.support_calls));
  DATAMUNGE_TRY(gjk_increment(&k->result.work.support_dots));
  *selected = 0;
  double best = 0;
  DATAMUNGE_TRY(gjk_dot(points[0], direction, &best));
  for (size_t i = 1; i < n; ++i) {
    DATAMUNGE_TRY(gjk_increment(&k->result.work.support_dots));
    double candidate = 0;
    DATAMUNGE_TRY(gjk_dot(points[i], direction, &candidate));
    DATAMUNGE_TRY(gjk_increment(&k->result.work.support_comparisons));
    if (candidate > best) {
      best = candidate;
      *selected = i;
    }
  }
  *out = points[*selected];
  return DATAMUNGE_OK;
}

static datamunge_status gjk_minkowski(gjk_kernel* k, gjk_pt direction, gjk_pt* out) {
  gjk_pt sa, sb;
  const gjk_pt neg = {-direction.x, -direction.y};
  DATAMUNGE_TRY(gjk_support(k, k->a, k->na, direction, &k->support_a, &sa));
  DATAMUNGE_TRY(gjk_support(k, k->b, k->nb, neg, &k->support_b, &sb));
  return gjk_sub(sa, sb, out);
}

static datamunge_status gjk_emit(gjk_kernel* k, datamunge_geometry_GjkEventKind kind, size_t iteration, gjk_pt point,
                                 gjk_pt direction, double value, const gjk_feature* simplex) {
  datamunge_geometry_GjkTrace* t = k->trace;
  if (!t) return DATAMUNGE_OK;
  if ((k->max_records && t->event_count >= k->max_records) ||
      t->event_count == PTRDIFF_MAX / sizeof(datamunge_geometry_GjkEvent))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GJK: complete record quota/capacity exceeded");
  if (t->event_count == k->event_cap) {
    const size_t cap = k->event_cap ? k->event_cap * 2 : 16;
    datamunge_geometry_GjkEvent* grown =
        (datamunge_geometry_GjkEvent*)datamunge_realloc(t->events, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "GJK: out of memory");
    t->events = grown;
    k->event_cap = cap;
  }
  datamunge_geometry_GjkEvent* e = &t->events[t->event_count++];
  memset(e, 0, sizeof *e);
  e->kind = kind;
  e->iteration = iteration;
  e->support_a = k->support_a;
  e->support_b = k->support_b;
  e->point = point;
  e->direction = direction;
  e->value = value;
  e->simplex_size = simplex ? simplex->n : 0;
  for (size_t i = 0; i < e->simplex_size; ++i) e->simplex[i] = simplex->p[i];
  return DATAMUNGE_OK;
}

static void gjk_finish(gjk_kernel* k, double value, gjk_pt closest, const gjk_feature* simplex,
                       datamunge_geometry_GjkStopReason reason) {
  k->result.distance = value;
  k->result.closest = closest;
  k->result.simplex_size = simplex ? simplex->n : 0;
  k->result.stop = reason;
  for (size_t i = 0; i < k->result.simplex_size; ++i) k->result.simplex[i] = simplex->p[i];
}

static datamunge_status gjk_execute(gjk_kernel* k, size_t max_iterations) {
  const gjk_pt zero = {0, 0};
  DATAMUNGE_TRY(gjk_validate(k->a, k->na));
  DATAMUNGE_TRY(gjk_validate(k->b, k->nb));
  if (k->na == 0 || k->nb == 0) {
    DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_EMPTY, 0, zero, zero, 0, NULL));
    gjk_finish(k, 0, zero, NULL, DATAMUNGE_GEOMETRY_GJK_STOP_EMPTY_INPUT);
    return DATAMUNGE_OK;
  }
  gjk_pt direction;
  DATAMUNGE_TRY(gjk_sub(k->a[0], k->b[0], &direction));
  if (direction.x == 0 && direction.y == 0) {
    direction.x = 1;
    direction.y = 0;
  }
  gjk_feature simplex;
  memset(&simplex, 0, sizeof simplex);
  DATAMUNGE_TRY(gjk_minkowski(k, direction, &simplex.p[0]));
  simplex.n = 1;
  gjk_pt closest = simplex.p[0];
  DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_INITIAL, 0, closest, direction, 0, &simplex));
  for (size_t iteration = 0; iteration < max_iterations; ++iteration) {
    DATAMUNGE_TRY(gjk_increment(&k->result.work.iterations));
    direction.x = -closest.x;
    direction.y = -closest.y;
    double norm2 = 0;
    DATAMUNGE_TRY(gjk_dot(direction, direction, &norm2));
    DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_DIRECTION, iteration, closest, direction, norm2, &simplex));
    if (norm2 < 1e-20) {
      DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_NEAR, iteration, closest, direction, 0, &simplex));
      gjk_finish(k, 0, closest, &simplex, DATAMUNGE_GEOMETRY_GJK_STOP_NEAR_ORIGIN);
      return DATAMUNGE_OK;
    }
    gjk_pt point;
    DATAMUNGE_TRY(gjk_minkowski(k, direction, &point));
    double pd = 0, cd = 0, improvement;
    DATAMUNGE_TRY(gjk_dot(point, direction, &pd));
    DATAMUNGE_TRY(gjk_dot(closest, direction, &cd));
    GJK_FIN(improvement, pd - cd);
    DATAMUNGE_TRY(gjk_increment(&k->result.work.progress_checks));
    DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_SUPPORT, iteration, point, direction, improvement, &simplex));
    if (improvement < 1e-10) {
      double n2 = 0;
      DATAMUNGE_TRY(gjk_dot(closest, closest, &n2));
      const double answer = sqrt(n2);
      DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_PROGRESS, iteration, closest, direction, answer, &simplex));
      gjk_finish(k, answer, closest, &simplex, DATAMUNGE_GEOMETRY_GJK_STOP_PROGRESS_TOLERANCE);
      return DATAMUNGE_OK;
    }
    simplex.p[simplex.n++] = point;
    if (simplex.n == 2) {
      DATAMUNGE_TRY(gjk_increment(&k->result.work.segment_reductions));
      gjk_feature feature;
      memset(&feature, 0, sizeof feature);
      DATAMUNGE_TRY(gjk_closest_segment(simplex.p[0], simplex.p[1], &closest, &feature));
      simplex = feature;
      DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_SEGMENT, iteration, closest, direction, 0, &simplex));
    } else {
      DATAMUNGE_TRY(gjk_increment(&k->result.work.triangle_reductions));
      gjk_feature feature;
      memset(&feature, 0, sizeof feature);
      gjk_pt reduced;
      int inside = 0;
      DATAMUNGE_TRY(gjk_closest_triangle(simplex.p[0], simplex.p[1], simplex.p[2], &reduced, &feature, &inside));
      if (inside) {
        DATAMUNGE_TRY(
            gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_TRIANGLE_INSIDE, iteration, reduced, direction, 0, &feature));
        gjk_finish(k, 0, reduced, &feature, DATAMUNGE_GEOMETRY_GJK_STOP_TRIANGLE_CONTAINS_ORIGIN);
        return DATAMUNGE_OK;
      }
      closest = reduced;
      simplex = feature;
      DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_TRIANGLE, iteration, closest, direction, 0, &simplex));
    }
  }
  double n2 = 0;
  DATAMUNGE_TRY(gjk_dot(closest, closest, &n2));
  const double answer = sqrt(n2);
  DATAMUNGE_TRY(gjk_emit(k, DATAMUNGE_GEOMETRY_GJK_EVENT_LIMIT, max_iterations, closest, direction, answer, &simplex));
  gjk_finish(k, answer, closest, &simplex, DATAMUNGE_GEOMETRY_GJK_STOP_ITERATION_LIMIT);
  return DATAMUNGE_OK;
}

const char* datamunge_geometry_gjk_stop_name(datamunge_geometry_GjkStopReason reason) {
  switch (reason) {
    case DATAMUNGE_GEOMETRY_GJK_STOP_EMPTY_INPUT: return "empty_input";
    case DATAMUNGE_GEOMETRY_GJK_STOP_NEAR_ORIGIN: return "near_origin";
    case DATAMUNGE_GEOMETRY_GJK_STOP_PROGRESS_TOLERANCE: return "progress_tolerance";
    case DATAMUNGE_GEOMETRY_GJK_STOP_TRIANGLE_CONTAINS_ORIGIN: return "triangle_contains_origin";
    case DATAMUNGE_GEOMETRY_GJK_STOP_ITERATION_LIMIT: return "iteration_limit";
  }
  return "unknown";
}

datamunge_status datamunge_geometry_gjk_distance_run(const datamunge_geometry_Point2D* a, size_t na,
                                                     const datamunge_geometry_Point2D* b, size_t nb,
                                                     size_t max_iterations, datamunge_geometry_GjkRun* out) {
  gjk_kernel k;
  memset(&k, 0, sizeof k);
  k.a = a;
  k.na = na;
  k.b = b;
  k.nb = nb;
  DATAMUNGE_TRY(gjk_execute(&k, max_iterations));
  *out = k.result;
  return DATAMUNGE_OK;
}

void datamunge_geometry_GjkTrace_free(datamunge_geometry_GjkTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->events);
  trace->events = NULL;
  trace->event_count = 0;
}

datamunge_status datamunge_geometry_gjk_distance_trace(const datamunge_geometry_Point2D* a, size_t na,
                                                       const datamunge_geometry_Point2D* b, size_t nb,
                                                       size_t max_iterations, size_t max_records,
                                                       datamunge_geometry_GjkTrace* out) {
  memset(out, 0, sizeof *out);
  gjk_kernel k;
  memset(&k, 0, sizeof k);
  k.a = a;
  k.na = na;
  k.b = b;
  k.nb = nb;
  k.trace = out;
  k.max_records = max_records;
  const datamunge_status st = gjk_execute(&k, max_iterations);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_GjkTrace_free(out);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->run = k.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_regular_polygon(datamunge_geometry_Point2D center, double radius, size_t sides,
                                                    double rotation, size_t max_vertices,
                                                    datamunge_geometry_Point2D** out) {
  *out = NULL;
  if (!isfinite(center.x) || !isfinite(center.y) || !isfinite(radius) || !isfinite(rotation) || radius < 0 ||
      sides < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "regular_polygon: finite center/radius/rotation, nonnegative radius and at least three "
                           "sides required");
  if ((max_vertices && sides > max_vertices) || sides > (size_t)PTRDIFF_MAX / sizeof(gjk_pt))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "regular_polygon: whole vertex count exceeds quota/capacity");
  gjk_pt* points = (gjk_pt*)datamunge_calloc(sides, sizeof(gjk_pt));
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "regular_polygon: out of memory");
  const double pi = 3.141592653589793238462643383279502884; /* std::numbers::pi */
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < sides && st == DATAMUNGE_OK; ++i) {
    const double t1 = 2 * pi * (double)i, t2 = t1 / (double)sides, angle = rotation + t2;
    const double rx = radius * cos(angle), x = center.x + rx, ry = radius * sin(angle), y = center.y + ry;
    if (!isfinite(t1) || !isfinite(t2) || !isfinite(angle) || !isfinite(rx) || !isfinite(x) || !isfinite(ry) ||
        !isfinite(y))
      st = datamunge_error(DATAMUNGE_OVERFLOW, "GJK: nonfinite arithmetic intermediate");
    points[i].x = x;
    points[i].y = y;
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(points);
    return st;
  }
  *out = points;
  return DATAMUNGE_OK;
}
