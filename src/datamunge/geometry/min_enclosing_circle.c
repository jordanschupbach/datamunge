/** @file min_enclosing_circle.c
 *  @brief Shared incremental circle producer with translated wide-precision boundary geometry. */
#include <datamunge/geometry/min_enclosing_circle.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D Pt;
typedef datamunge_geometry_Circle Circle;

/** @brief Validates a stored circle. */
static datamunge_status mec_validate(Circle c) {
  if (!isfinite(c.center.x) || !isfinite(c.center.y) || !isfinite(c.radius) || c.radius < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle: finite nonnegative geometry required");
  return DATAMUNGE_OK;
}

/** @brief Distance in translated long double arithmetic.
 *  Keep widened differences separate for TinyCC's x87 argument evaluation. */
static long double mec_dist(Pt a, Pt b) {
  const long double dx = (long double)a.x - b.x;
  const long double dy = (long double)a.y - b.y;
  return hypotl(dx, dy);
}

/** @brief Finite stored circle from wide values. */
static datamunge_status mec_checked(long double x, long double y, long double radius, Circle* out) {
  Circle c;
  c.center.x = (double)x;
  c.center.y = (double)y;
  c.radius = (double)radius;
  if (!isfinite(c.center.x) || !isfinite(c.center.y) || !isfinite(c.radius))
    return datamunge_error(DATAMUNGE_OVERFLOW, "circle: unrepresentable boundary geometry");
  *out = c;
  return DATAMUNGE_OK;
}

/** @brief Two-point diameter circle. */
static datamunge_status mec_two(Pt a, Pt b, Circle* out) {
  const long double x = ((long double)a.x + b.x) / 2;
  const long double y = ((long double)a.y + b.y) / 2;
  const long double radius = mec_dist(a, b) / 2;
  return mec_checked(x, y, radius, out);
}

/** @brief Translated circumcircle or farthest-pair collinear diameter. */
static datamunge_status mec_three(Pt a, Pt b, Pt c, Circle* out) {
  int sign = 0;
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(a, b, c, &sign));
  if (sign == 0) {
    const long double ab = mec_dist(a, b), bc = mec_dist(b, c), ac = mec_dist(a, c);
    if (ab >= bc && ab >= ac) return mec_two(a, b, out);
    if (bc >= ab && bc >= ac) return mec_two(b, c, out);
    return mec_two(a, c, out);
  }
  const long double bx = (long double)b.x - a.x, by = (long double)b.y - a.y, cx = (long double)c.x - a.x,
                    cy = (long double)c.y - a.y;
  const long double determinant = 2 * (bx * cy - by * cx);
  if (determinant == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "circle: unresolved circumcircle determinant");
  const long double b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
  const long double ux = (b2 * cy - c2 * by) / determinant, uy = (bx * c2 - cx * b2) / determinant;
  const long double x = (long double)a.x + ux;
  const long double y = (long double)a.y + uy;
  const long double radius = hypotl(ux, uy);
  return mec_checked(x, y, radius, out);
}

/** @brief Containment tolerance radius + 1e-9 * max(1, radius). */
static int mec_inside(Circle c, Pt p) {
  const double m = 1.0 < c.radius ? c.radius : 1.0;
  const long double distance = mec_dist(c.center, p);
  const long double limit = (long double)c.radius + 1e-9L * m;
  return distance <= limit;
}

/** @brief Capture state (NULL trace when not capturing). */
typedef struct mec_capture {
  datamunge_geometry_EnclosingCircleTrace* t; /**< Trace, or NULL. */
  size_t cap;                                 /**< Quota (0 disables). */
  size_t event_capacity;                      /**< Allocated events. */
} mec_capture;

/** @brief Admits @p amount capture units. */
static datamunge_status mec_admit(mec_capture* c, size_t amount) {
  if (!c->t) return DATAMUNGE_OK;
  size_t* e = &c->t->captured_entries;
  if (amount > SIZE_MAX - *e || (c->cap && (*e > c->cap || amount > c->cap - *e)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "min_enclosing_circle: quota exceeded");
  *e += amount;
  return DATAMUNGE_OK;
}

/** @brief Producer working arrays. */
typedef struct mec_run {
  Pt* points;    /**< Shuffled points. */
  size_t* order; /**< Original index per position. */
  Circle circle; /**< Current circle. */
} mec_run;

/** @brief Tests point @p index and rebuilds the circle when it is outside. */
static datamunge_status mec_test(mec_run* r, mec_capture* cap, size_t index, unsigned depth, size_t i, size_t j,
                                 int* contained) {
  const Circle before = r->circle;
  *contained = mec_inside(r->circle, r->points[index]);
  DATAMUNGE_TRY(mec_admit(cap, 1));
  if (!*contained) {
    if (depth == 0) {
      r->circle.center = r->points[index];
      r->circle.radius = 0;
    } else if (depth == 1) {
      DATAMUNGE_TRY(mec_two(r->points[i], r->points[index], &r->circle));
    } else {
      DATAMUNGE_TRY(mec_three(r->points[i], r->points[j], r->points[index], &r->circle));
    }
  }
  if (cap->t) {
    datamunge_geometry_EnclosingCircleTrace* t = cap->t;
    if (t->event_count == cap->event_capacity) {
      const size_t ncap = cap->event_capacity ? cap->event_capacity * 2 : 16;
      datamunge_geometry_EnclosingCircleEvent* e =
          (datamunge_geometry_EnclosingCircleEvent*)datamunge_realloc(t->events, ncap * sizeof *e);
      if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "min_enclosing_circle: out of memory");
      t->events = e;
      cap->event_capacity = ncap;
    }
    datamunge_geometry_EnclosingCircleEvent* e = &t->events[t->event_count++];
    e->depth = depth;
    e->input_index = r->order[index];
    e->contained = *contained;
    e->before = before;
    e->after = r->circle;
  }
  return DATAMUNGE_OK;
}

/** @brief The three-loop producer; working arrays in @p r are freed by the caller. */
static datamunge_status mec_solve(const Pt* in, size_t n, mec_capture* cap, mec_run* r) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "min_enclosing_circle: nonempty input required");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(in[i].x) || !isfinite(in[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "min_enclosing_circle: finite points required");
  if (cap->t) {
    DATAMUNGE_TRY(mec_admit(cap, n));
    DATAMUNGE_TRY(mec_admit(cap, n));
    DATAMUNGE_TRY(mec_admit(cap, n));
  }
  r->order = (size_t*)datamunge_calloc(n, sizeof(size_t));
  r->points = (Pt*)datamunge_calloc(n, sizeof(Pt));
  if (!r->order || !r->points) return datamunge_error(DATAMUNGE_NO_MEMORY, "min_enclosing_circle: out of memory");
  for (size_t i = 0; i < n; ++i) r->order[i] = i;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 42);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t i = n; i > 1; --i) { /* Fisher-Yates (replaces std::shuffle) */
    uint64_t pick = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick));
    const size_t t = r->order[i - 1];
    r->order[i - 1] = r->order[(size_t)pick];
    r->order[(size_t)pick] = t;
  }
  for (size_t i = 0; i < n; ++i) r->points[i] = in[r->order[i]];
  r->circle.center = r->points[0];
  r->circle.radius = 0;
  if (cap->t) {
    datamunge_geometry_EnclosingCircleTrace* t = cap->t;
    t->input = (Pt*)datamunge_alloc(n * sizeof(Pt));
    if (!t->input) return datamunge_error(DATAMUNGE_NO_MEMORY, "min_enclosing_circle: out of memory");
    memcpy(t->input, in, n * sizeof(Pt));
    t->count = n;
    t->initial = r->circle;
  }
  int contained = 0;
  for (size_t i = 1; i < n; ++i) {
    DATAMUNGE_TRY(mec_test(r, cap, i, 0, i, 0, &contained));
    if (contained) continue;
    for (size_t j = 0; j < i; ++j) {
      DATAMUNGE_TRY(mec_test(r, cap, j, 1, i, j, &contained));
      if (contained) continue;
      for (size_t k = 0; k < j; ++k) DATAMUNGE_TRY(mec_test(r, cap, k, 2, i, j, &contained));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_min_enclosing_circle(const Pt* points, size_t n, Circle* out) {
  mec_capture cap = {NULL, 0, 0};
  mec_run r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = mec_solve(points, n, &cap, &r);
  if (s == DATAMUNGE_OK) *out = r.circle;
  datamunge_free(r.points);
  datamunge_free(r.order);
  return s;
}

void datamunge_geometry_EnclosingCircleTrace_free(datamunge_geometry_EnclosingCircleTrace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_free(t->shuffled);
  datamunge_free(t->permutation);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_geometry_min_enclosing_circle_trace(const Pt* points, size_t n, size_t max_entries,
                                                               datamunge_geometry_EnclosingCircleTrace* out) {
  memset(out, 0, sizeof *out);
  mec_capture cap = {out, max_entries, 0};
  mec_run r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = mec_solve(points, n, &cap, &r);
  if (s == DATAMUNGE_OK) {
    out->result = r.circle;
    out->shuffled = r.points;
    out->permutation = r.order;
  } else {
    datamunge_free(r.points);
    datamunge_free(r.order);
    datamunge_geometry_EnclosingCircleTrace_free(out);
  }
  return s;
}

void datamunge_geometry_EnclosingCircleCheck_free(datamunge_geometry_EnclosingCircleCheck* c) {
  if (!c) return;
  datamunge_free(c->residuals);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_geometry_enclosing_circle_check(Circle c, const Pt* points, size_t n,
                                                           datamunge_geometry_EnclosingCircleCheck* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(mec_validate(c));
  if (n) {
    out->residuals = (double*)datamunge_calloc(n, sizeof(double));
    if (!out->residuals) return datamunge_error(DATAMUNGE_NO_MEMORY, "enclosing_circle_check: out of memory");
  }
  for (size_t i = 0; i < n; ++i) {
    const Pt p = points[i];
    datamunge_status s = DATAMUNGE_OK;
    if (!isfinite(p.x) || !isfinite(p.y))
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "enclosing_circle_check: finite points required");
    const long double residual = s == DATAMUNGE_OK ? mec_dist(c.center, p) - c.radius : 0;
    const double value = (double)residual;
    if (s == DATAMUNGE_OK && !isfinite(value))
      s = datamunge_error(DATAMUNGE_OVERFLOW, "enclosing_circle_check: residual overflow");
    if (s != DATAMUNGE_OK) {
      datamunge_geometry_EnclosingCircleCheck_free(out);
      return s;
    }
    out->residuals[out->count++] = value;
    const long double eps = 1e-9L * (1.0 < c.radius ? c.radius : 1.0);
    out->outside += residual > eps;
    out->near_boundary += fabsl(residual) <= eps;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_enclosing_circle_demo(Pt** out) {
  *out = NULL;
  Pt* p = (Pt*)datamunge_calloc(80, sizeof(Pt));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "enclosing_circle_demo: out of memory");
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, 2718281);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&engine);
  for (int i = 0; i < 80; ++i) {
    double x = 0, y = 0;
    datamunge_status s = datamunge_random_normal_scaled(&source, 0, 2, &x);
    if (s == DATAMUNGE_OK) s = datamunge_random_normal_scaled(&source, 0, 2, &y);
    if (s != DATAMUNGE_OK) {
      datamunge_free(p);
      return s;
    }
    p[i].x = x;
    p[i].y = y;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_circle_boundary(Circle c, size_t segments, Pt** out) {
  *out = NULL;
  DATAMUNGE_TRY(mec_validate(c));
  if (!segments) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle_boundary: positive segments required");
  if (segments > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "circle_boundary: too many segments");
  Pt* p = (Pt*)datamunge_calloc(segments + 1, sizeof(Pt));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "circle_boundary: out of memory");
  const long double pi = 3.141592653589793238462643383279502884L; /* std::numbers::pi_v<long double> */
  for (size_t i = 0; i < segments; ++i) {
    const long double a = 2 * pi * (long double)i / (long double)segments;
    Circle q;
    const long double x = c.center.x + (long double)c.radius * cosl(a);
    const long double y = c.center.y + (long double)c.radius * sinl(a);
    const datamunge_status s = mec_checked(x, y, 0, &q);
    if (s != DATAMUNGE_OK) {
      datamunge_free(p);
      return s;
    }
    p[i] = q.center;
  }
  p[segments] = p[0];
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_circle_from_one_point(Pt p, Circle* out) {
  if (!isfinite(p.x) || !isfinite(p.y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle_from_one_point: finite point required");
  out->center = p;
  out->radius = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_circle_from_two_points(Pt a, Pt b, Circle* out) {
  Circle t;
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(a, &t));
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(b, &t));
  return mec_two(a, b, out);
}

datamunge_status datamunge_geometry_circle_from_three_points(Pt a, Pt b, Pt c, Circle* out) {
  Circle t;
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(a, &t));
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(b, &t));
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(c, &t));
  return mec_three(a, b, c, out);
}

datamunge_status datamunge_geometry_circle_contains(Circle circle, Pt p, int* out) {
  Circle t;
  DATAMUNGE_TRY(mec_validate(circle));
  DATAMUNGE_TRY(datamunge_geometry_circle_from_one_point(p, &t));
  *out = mec_inside(circle, p);
  return DATAMUNGE_OK;
}
