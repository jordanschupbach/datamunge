// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file curve.c
 *  @brief Numerical curve algorithms shared by C and C++ evaluators.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/cad/curve.h>
#include <stdlib.h>
#include <string.h>

#include "curve_impl.h"

datamunge_status datamunge_cad_curve_tangent(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    datamunge_cad_Vec3d*    tangent) {
  if (!evaluate || !tangent)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve evaluator or tangent");
  datamunge_cad_Vec3d derivatives[2];
  DATAMUNGE_TRY(evaluate(u, 1, context, derivatives));
  *tangent = datamunge_cad_Vec3d_normalized(derivatives[1]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_curve_curvature(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    double*                 curvature) {
  if (!evaluate || !curvature)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve evaluator or curvature");
  datamunge_cad_Vec3d derivatives[3];
  DATAMUNGE_TRY(evaluate(u, 2, context, derivatives));
  const double speed = datamunge_cad_Vec3d_length(derivatives[1]);
  *curvature =
      speed <= 0.0
          ? 0.0
          : datamunge_cad_Vec3d_length(datamunge_cad_Vec3d_cross(derivatives[1], derivatives[2])) /
                (speed * speed * speed);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_curve_normal(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    datamunge_cad_Vec3d*    normal) {
  if (!evaluate || !normal)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve evaluator or normal");
  datamunge_cad_Vec3d derivatives[3];
  DATAMUNGE_TRY(evaluate(u, 2, context, derivatives));
  const datamunge_cad_Vec3d tangent = datamunge_cad_Vec3d_normalized(derivatives[1]);
  *normal                           = datamunge_cad_Vec3d_normalized(datamunge_cad_Vec3d_subtract(
      derivatives[2],
      datamunge_cad_Vec3d_scale(tangent, datamunge_cad_Vec3d_dot(derivatives[2], tangent))));
  return DATAMUNGE_OK;
}

/** @brief Carries a curve evaluator into the scalar quadrature callback. */
typedef struct CurveSpeed {
  datamunge_cad_CurveEval evaluate; /**< Curve evaluator. */
  void*                   context;  /**< Evaluator state. */
} CurveSpeed;

/** @brief Provides the integrand for arc length. */
static datamunge_status speed_at(double u, void* context, double* speed) {
  const CurveSpeed*   curve = context;
  datamunge_cad_Vec3d derivatives[2];
  DATAMUNGE_TRY(curve->evaluate(u, 1, curve->context, derivatives));
  *speed = datamunge_cad_Vec3d_length(derivatives[1]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_curve_length(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  from,
    double                  to,
    double                  tolerance,
    double*                 length) {
  if (!evaluate || !length)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve evaluator or length");
  CurveSpeed curve = {evaluate, context};
  return curve_integrate_speed(speed_at, &curve, from, to, tolerance, length);
}

/** @brief Measures squared distance from the query to the evaluated point. */
static datamunge_status distance_at(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    datamunge_cad_Vec3d     query,
    double*                 distance) {
  datamunge_cad_Vec3d value;
  DATAMUNGE_TRY(evaluate(u, -1, context, &value));
  *distance = datamunge_cad_Vec3d_length_squared(datamunge_cad_Vec3d_subtract(value, query));
  return DATAMUNGE_OK;
}

/** @brief Returns the exact sample parameter for the original search grid. */
static double sample_parameter(datamunge_cad_Interval domain, size_t i, int samples) {
  return domain.lo + (domain.hi - domain.lo) * (double)i / (double)samples;
}

/** @brief Tests whether a sampled distance is a non-strict local minimum. */
static int local_minimum(const double* distances, size_t i, size_t count) {
  return (i == 0 || distances[i] <= distances[i - 1]) &&
         (i + 1 == count || distances[i] <= distances[i + 1]);
}

/** @brief Refines one sample without stepping outside an open curve. */
static datamunge_status refine_candidate(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    datamunge_cad_Interval  domain,
    datamunge_cad_Vec3d     query,
    double                  tolerance,
    int                     closed,
    double*                 u) {
  const double span = domain.hi - domain.lo;
  for (int iteration = 0; iteration < 64; ++iteration) {
    datamunge_cad_Vec3d derivatives[3];
    DATAMUNGE_TRY(evaluate(*u, 2, context, derivatives));
    const datamunge_cad_Vec3d residual = datamunge_cad_Vec3d_subtract(derivatives[0], query);
    const double              f        = datamunge_cad_Vec3d_dot(derivatives[1], residual);
    const double              df       = datamunge_cad_Vec3d_dot(derivatives[2], residual) +
                      datamunge_cad_Vec3d_dot(derivatives[1], derivatives[1]);
    const double change = f / df;
    if (!isfinite(change) || fabs(change) > span)
      break;
    double next = *u - change;
    if (closed) {
      next -= span * floor((next - domain.lo) / span);
      if (!isfinite(next))
        break;
    } else {
      next = datamunge_cad_clamp(next, domain.lo, domain.hi);
    }
    const double step = fabs(next - *u);
    *u                = next;
    if (step <= tolerance * 1e-3 || fabs(f) <= tolerance * 1e-6)
      break;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_curve_closest(
    datamunge_cad_CurveEval   evaluate,
    datamunge_cad_CurveClosed is_closed,
    void*                     context,
    datamunge_cad_Interval    domain,
    datamunge_cad_Vec3d       query,
    datamunge_cad_Tolerance   tolerance,
    int                       samples,
    int*                      found,
    double*                   parameter,
    datamunge_cad_Vec3d*      point) {
  if (!evaluate || !found || !parameter)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve evaluator or closest output");
  *found = 0;
  if (!(domain.hi > domain.lo) || samples < 2)
    return DATAMUNGE_OK;
  const size_t count = (size_t)samples + 1;
  if (count > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD curve search grid is too large");
  double  local[65];
  double* distances = count <= 65 ? local : datamunge_alloc(count * sizeof(*distances));
  if (!distances)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD curve search grid");

  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    status =
        distance_at(evaluate, context, sample_parameter(domain, i, samples), query, &distances[i]);
    if (status != DATAMUNGE_OK)
      goto done;
  }
  size_t first = 0;
  while (first < count && !local_minimum(distances, first, count))
    ++first;

  int closed = 0;
  if (is_closed) {
    status = is_closed(context, tolerance, &closed);
    if (status != DATAMUNGE_OK)
      goto done;
  }
  double best = sample_parameter(domain, first == count ? 0 : first, samples), best_distance;
  status      = distance_at(evaluate, context, best, query, &best_distance);
  if (status != DATAMUNGE_OK)
    goto done;

  // If every comparison was unordered, the legacy search uses just the first sample.
  const size_t limit = first == count ? 1 : count;
  for (size_t i = first == count ? 0 : first; i < limit; ++i) {
    if (first != count && !local_minimum(distances, i, count))
      continue;
    double u = sample_parameter(domain, i, samples), distance;
    status   = refine_candidate(evaluate, context, domain, query, tolerance.linear, closed, &u);
    if (status != DATAMUNGE_OK)
      goto done;
    status = distance_at(evaluate, context, u, query, &distance);
    if (status != DATAMUNGE_OK)
      goto done;
    if (distance < best_distance) {
      best_distance = distance;
      best          = u;
    }
  }
  if (!closed) {
    const double endpoints[2] = {domain.lo, domain.hi};
    for (size_t i = 0; i < 2; ++i) {
      double distance;
      status = distance_at(evaluate, context, endpoints[i], query, &distance);
      if (status != DATAMUNGE_OK)
        goto done;
      if (distance < best_distance) {
        best_distance = distance;
        best          = endpoints[i];
      }
    }
  }
  *parameter = best;
  if (point)
    status = evaluate(best, -1, context, point);
  if (status == DATAMUNGE_OK)
    *found = 1;

done:
  if (distances != local)
    datamunge_free(distances);
  return status;
}

datamunge_status datamunge_cad_curve_contains(
    datamunge_cad_CurveEval   evaluate,
    datamunge_cad_CurveClosed is_closed,
    void*                     context,
    datamunge_cad_Interval    domain,
    datamunge_cad_Vec3d       query,
    datamunge_cad_Tolerance   tolerance,
    int*                      contains,
    double*                   parameter) {
  if (!contains)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve membership output");
  double              u;
  int                 found;
  datamunge_cad_Vec3d point;
  DATAMUNGE_TRY(datamunge_cad_curve_closest(
      evaluate, is_closed, context, domain, query, tolerance, 64, &found, &u, &point));
  *contains = found && datamunge_cad_Tolerance_same_point3d(tolerance, point, query);
  if (*contains && parameter)
    *parameter = u;
  return DATAMUNGE_OK;
}

/** @brief Orders the finite or infinite parameters admitted by the domain check. */
static int compare_parameters(const void* a, const void* b) {
  const double first = *(const double*)a, second = *(const double*)b;
  return (first > second) - (first < second);
}

/** @brief Deferred interval for depth-first tessellation. */
typedef struct CurveSegment {
  double lo;    /**< Lower interval endpoint. */
  double hi;    /**< Upper interval endpoint. */
  int    depth; /**< Subdivision depth. */
} CurveSegment;

datamunge_status datamunge_cad_curve_tessellate(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    datamunge_cad_Interval  domain,
    datamunge_cvec_f64      breaks,
    double                  chord_tolerance,
    double                  angle_tolerance,
    int                     max_samples,
    datamunge_cad_CurveEmit emit,
    void*                   output_context) {
  if (!evaluate || !emit || (breaks.size && !breaks.data))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing CAD curve tessellation callback or breaks");
  if (!(domain.hi > domain.lo))
    return DATAMUNGE_OK;
  if (breaks.size > SIZE_MAX / sizeof(double) - 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD curve break list is too large");
  double  local[64];
  double* seeds = breaks.size <= 62 ? local : datamunge_alloc((breaks.size + 2) * sizeof(*seeds));
  if (!seeds)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD curve break list");
  size_t count = 1;
  seeds[0]     = domain.lo;
  for (size_t i = 0; i < breaks.size; ++i) {
    const double value = datamunge_cvec_f64_get(breaks, i);
    if (value > domain.lo && value < domain.hi)
      seeds[count++] = value;
  }
  qsort(seeds + 1, count - 1, sizeof(*seeds), compare_parameters);
  size_t unique = 1;
  for (size_t i = 1; i < count; ++i)
    if (seeds[i] != seeds[unique - 1])
      seeds[unique++] = seeds[i];
  seeds[unique++] = domain.hi;

  datamunge_cad_Vec3d first;
  datamunge_status    status = evaluate(seeds[0], -1, context, &first);
  if (status != DATAMUNGE_OK)
    goto done;
  status = emit(seeds[0], first, output_context);
  if (status != DATAMUNGE_OK)
    goto done;

  size_t emitted = 1;
  enum { depth_limit = 24 };
  for (size_t s = 0; s + 1 < unique; ++s) {
    CurveSegment stack[depth_limit + 1];
    stack[0]     = (CurveSegment){seeds[s], seeds[s + 1], 0};
    size_t depth = 1;
    while (depth) {
      const CurveSegment  segment = stack[--depth];
      const double        middle  = 0.5 * (segment.lo + segment.hi);
      datamunge_cad_Vec3d p0, p1, pm, t0, t1;
      status = evaluate(segment.lo, -1, context, &p0);
      if (status != DATAMUNGE_OK)
        goto done;
      status = evaluate(segment.hi, -1, context, &p1);
      if (status != DATAMUNGE_OK)
        goto done;
      status = evaluate(middle, -1, context, &pm);
      if (status != DATAMUNGE_OK)
        goto done;
      const datamunge_cad_Vec3d chord  = datamunge_cad_Vec3d_subtract(p1, p0);
      const datamunge_cad_Vec3d delta  = datamunge_cad_Vec3d_subtract(pm, p0);
      const double              length = datamunge_cad_Vec3d_length(chord);
      const double              deviation =
          length > 0.0
                           ? datamunge_cad_Vec3d_length(datamunge_cad_Vec3d_cross(chord, delta)) / length
                           : datamunge_cad_Vec3d_length(delta);
      status = datamunge_cad_curve_tangent(evaluate, context, segment.lo, &t0);
      if (status != DATAMUNGE_OK)
        goto done;
      status = datamunge_cad_curve_tangent(evaluate, context, segment.hi, &t1);
      if (status != DATAMUNGE_OK)
        goto done;
      double angle = 0.0;
      if (datamunge_cad_Vec3d_length_squared(t0) > 0.0 &&
          datamunge_cad_Vec3d_length_squared(t1) > 0.0)
        angle = atan2(
            datamunge_cad_Vec3d_length(datamunge_cad_Vec3d_cross(t0, t1)),
            datamunge_cad_Vec3d_dot(t0, t1));
      if ((deviation <= chord_tolerance && angle <= angle_tolerance) ||
          segment.depth >= depth_limit || max_samples <= 0 || emitted >= (size_t)max_samples) {
        status = emit(segment.hi, p1, output_context);
        if (status != DATAMUNGE_OK)
          goto done;
        ++emitted;
      } else {
        stack[depth++] = (CurveSegment){middle, segment.hi, segment.depth + 1};
        stack[depth++] = (CurveSegment){segment.lo, middle, segment.depth + 1};
      }
    }
  }
done:
  if (seeds != local)
    datamunge_free(seeds);
  return status;
}

datamunge_status
datamunge_cad_line_evaluate(double u, int order, void* context, datamunge_cad_Vec3d* values) {
  if (!context || !values || order < -1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD line evaluation");
  const datamunge_cad_Line3 line = *(const datamunge_cad_Line3*)context;
  values[0]                      = datamunge_cad_line_point(line, u);
  if (order >= 1)
    values[1] = line.direction;
  for (size_t i = 2; order >= 2 && i <= (size_t)order; ++i)
    values[i] = (datamunge_cad_Vec3d){0.0, 0.0, 0.0};
  return DATAMUNGE_OK;
}

datamunge_cad_Box3d datamunge_cad_line_bounds(datamunge_cad_Line3 line) {
  datamunge_cad_Box3d box = datamunge_cad_Box3d_empty();
  datamunge_cad_Box3d_expand_point(&box, datamunge_cad_line_point(line, line.domain.lo));
  datamunge_cad_Box3d_expand_point(&box, datamunge_cad_line_point(line, line.domain.hi));
  return box;
}

int datamunge_cad_line_closed(datamunge_cad_Line3 line, datamunge_cad_Tolerance tolerance) {
  return datamunge_cad_Tolerance_same_point3d(
      tolerance,
      datamunge_cad_line_point(line, line.domain.lo),
      datamunge_cad_line_point(line, line.domain.hi));
}

datamunge_cad_Line3 datamunge_cad_line_transform(
    datamunge_cad_Line3 line,
    datamunge_cad_Mat4d transform) {
  line.origin    = datamunge_cad_Mat4d_transform_point(transform, line.origin);
  line.direction = datamunge_cad_Mat4d_transform_vector(transform, line.direction);
  return line;
}

datamunge_cad_Line3 datamunge_cad_line_reverse_endpoints(
    datamunge_cad_Interval domain,
    datamunge_cad_Vec3d    start,
    datamunge_cad_Vec3d    end) {
  const double              span      = domain.hi - domain.lo;
  const datamunge_cad_Vec3d direction = datamunge_cad_Vec3d_divide(
      datamunge_cad_Vec3d_subtract(start, end), span != 0.0 ? span : 1.0);
  const datamunge_cad_Line3 line = {
      datamunge_cad_Vec3d_subtract(end, datamunge_cad_Vec3d_scale(direction, domain.lo)),
      direction,
      domain};
  return line;
}

datamunge_cad_Line3 datamunge_cad_line_reverse(datamunge_cad_Line3 line) {
  return datamunge_cad_line_reverse_endpoints(
      line.domain,
      datamunge_cad_line_point(line, line.domain.lo),
      datamunge_cad_line_point(line, line.domain.hi));
}

void datamunge_cad_line_to_nurbs(
    datamunge_cad_Line3 line,
    double              knots[4],
    datamunge_cad_Vec4d controls[2]) {
  knots[0] = knots[1] = line.domain.lo;
  knots[2] = knots[3] = line.domain.hi;
  controls[0] =
      datamunge_cad_Vec4d_from_weighted(datamunge_cad_line_point(line, line.domain.lo), 1.0);
  controls[1] =
      datamunge_cad_Vec4d_from_weighted(datamunge_cad_line_point(line, line.domain.hi), 1.0);
}

/** @brief Removes shear from a conic plane frame. */
static void conic_frame(datamunge_cad_Conic3* conic, datamunge_cad_Vec3d x, datamunge_cad_Vec3d y) {
  conic->x_axis                       = datamunge_cad_Vec3d_normalized(x);
  const datamunge_cad_Vec3d projected = datamunge_cad_Vec3d_subtract(
      y, datamunge_cad_Vec3d_scale(conic->x_axis, datamunge_cad_Vec3d_dot(conic->x_axis, y)));
  conic->y_axis = datamunge_cad_Vec3d_length_squared(projected) > 0.0
                      ? datamunge_cad_Vec3d_normalized(projected)
                      : datamunge_cad_Vec3d_any_perpendicular(conic->x_axis);
}

datamunge_cad_Conic3 datamunge_cad_conic_make(
    datamunge_cad_Vec3d    center,
    datamunge_cad_Vec3d    x_axis,
    datamunge_cad_Vec3d    y_axis,
    double                 radius_x,
    double                 radius_y,
    datamunge_cad_Interval domain) {
  datamunge_cad_Conic3 conic = {center, x_axis, y_axis, radius_x, radius_y, domain};
  conic_frame(&conic, x_axis, y_axis);
  if (conic.domain.hi < conic.domain.lo)
    conic.domain.hi += 2.0 * DATAMUNGE_CAD_MATH_PI;
  return conic;
}

datamunge_cad_Conic3 datamunge_cad_circle_from_normal(
    datamunge_cad_Vec3d center,
    datamunge_cad_Vec3d normal,
    double              radius) {
  const datamunge_cad_Vec3d n = datamunge_cad_Vec3d_normalized(normal);
  const datamunge_cad_Vec3d x = datamunge_cad_Vec3d_any_perpendicular(n);
  return datamunge_cad_conic_make(
      center,
      x,
      datamunge_cad_Vec3d_cross(n, x),
      radius,
      radius,
      (datamunge_cad_Interval){0.0, 2.0 * DATAMUNGE_CAD_MATH_PI});
}

int datamunge_cad_circle_from_three_points(
    datamunge_cad_Vec3d     a,
    datamunge_cad_Vec3d     b,
    datamunge_cad_Vec3d     c,
    datamunge_cad_Tolerance tolerance,
    datamunge_cad_Conic3*   out) {
  const datamunge_cad_Vec3d ab             = datamunge_cad_Vec3d_subtract(b, a);
  const datamunge_cad_Vec3d ac             = datamunge_cad_Vec3d_subtract(c, a);
  const datamunge_cad_Vec3d normal         = datamunge_cad_Vec3d_cross(ab, ac);
  const double              normal_squared = datamunge_cad_Vec3d_length_squared(normal);
  if (!out || normal_squared <= tolerance.linear * tolerance.linear)
    return 0;
  const double              ab2       = datamunge_cad_Vec3d_length_squared(ab);
  const double              ac2       = datamunge_cad_Vec3d_length_squared(ac);
  const datamunge_cad_Vec3d to_center = datamunge_cad_Vec3d_divide(
      datamunge_cad_Vec3d_add(
          datamunge_cad_Vec3d_scale(datamunge_cad_Vec3d_cross(normal, ab), ac2),
          datamunge_cad_Vec3d_scale(datamunge_cad_Vec3d_cross(ac, normal), ab2)),
      2.0 * normal_squared);
  const datamunge_cad_Vec3d center = datamunge_cad_Vec3d_add(a, to_center);
  const double              radius = datamunge_cad_Vec3d_length(to_center);
  const datamunge_cad_Vec3d x =
      datamunge_cad_Vec3d_normalized(datamunge_cad_Vec3d_subtract(a, center));
  const datamunge_cad_Vec3d n = datamunge_cad_Vec3d_normalized(normal);
  *out                        = datamunge_cad_conic_make(
      center,
      x,
      datamunge_cad_Vec3d_cross(n, x),
      radius,
      radius,
      (datamunge_cad_Interval){0.0, 2.0 * DATAMUNGE_CAD_MATH_PI});
  return 1;
}

/** @brief Evaluates a conic point from precomputed trigonometric values. */
static datamunge_cad_Vec3d conic_point_at(const datamunge_cad_Conic3* conic, double c, double s) {
  return datamunge_cad_Vec3d_add(
      datamunge_cad_Vec3d_add(
          conic->center, datamunge_cad_Vec3d_scale(conic->x_axis, conic->radius_x * c)),
      datamunge_cad_Vec3d_scale(conic->y_axis, conic->radius_y * s));
}

datamunge_cad_Vec3d datamunge_cad_conic_point(const datamunge_cad_Conic3* conic, double u) {
  return conic_point_at(conic, cos(u), sin(u));
}

/** @brief Evaluates derivative order k by a quarter-turn of the sine and cosine. */
static datamunge_cad_Vec3d
conic_derivative(const datamunge_cad_Conic3* conic, size_t order, double c, double s) {
  double dc, ds;
  switch (order % 4) {
    case 0:
      dc = c;
      ds = s;
      break;
    case 1:
      dc = -s;
      ds = c;
      break;
    case 2:
      dc = -c;
      ds = -s;
      break;
    default:
      dc = s;
      ds = -c;
      break;
  }
  return datamunge_cad_Vec3d_add(
      datamunge_cad_Vec3d_scale(conic->x_axis, conic->radius_x * dc),
      datamunge_cad_Vec3d_scale(conic->y_axis, conic->radius_y * ds));
}

/** @brief Writes analytic derivatives and selects the zeroth-order contribution. */
static void write_conic_derivatives(
    const datamunge_cad_Conic3* conic,
    double                      u,
    void*                       values,
    size_t                      count,
    int                         include_center) {
  if (!count)
    return;
  const double              c = cos(u), s = sin(u);
  const datamunge_cad_Vec3d point =
      include_center ? conic_point_at(conic, c, s) : conic_derivative(conic, 0, c, s);
  unsigned char* output = values;
  memcpy(output, &point, sizeof(point));
  for (size_t i = 1; i < count; ++i) {
    const datamunge_cad_Vec3d derivative = conic_derivative(conic, i, c, s);
    memcpy(output + i * sizeof(derivative), &derivative, sizeof(derivative));
  }
}

void datamunge_cad_conic_derivatives(
    const datamunge_cad_Conic3* conic,
    double                      u,
    void*                       values,
    size_t                      count) {
  write_conic_derivatives(conic, u, values, count, 1);
}

void datamunge_cad_conic_derivatives_before_point_override(
    const datamunge_cad_Conic3* conic,
    double                      u,
    void*                       values,
    size_t                      count) {
  write_conic_derivatives(conic, u, values, count, 0);
}

datamunge_status
datamunge_cad_conic_evaluate(double u, int order, void* context, datamunge_cad_Vec3d* values) {
  if (!context || !values || order < -1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD conic evaluation");
  const datamunge_cad_Conic3* conic = context;
  const double                c = cos(u), s = sin(u);
  values[0] = conic_point_at(conic, c, s);
  if (order >= 1)
    values[1] = conic_derivative(conic, 1, c, s);
  if (order >= 2)
    values[2] = conic_derivative(conic, 2, c, s);
  if (order > 2)
    for (size_t i = 3; i <= (size_t)order; ++i)
      values[i] = conic_derivative(conic, i, c, s);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_cad_conic_closed(void* context, datamunge_cad_Tolerance tolerance, int* closed) {
  if (!context || !closed)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD conic closure query");
  const datamunge_cad_Conic3* conic = context;
  *closed = datamunge_cad_conic_full_turn(conic->domain, tolerance.angular) ||
            datamunge_cad_Tolerance_same_point3d(
                tolerance,
                datamunge_cad_conic_point(conic, conic->domain.lo),
                datamunge_cad_conic_point(conic, conic->domain.hi));
  return DATAMUNGE_OK;
}

/** @brief Shifts an extremal angle into the arc's period without unbounded iteration. */
static double shift_angle(double angle, double start, double end) {
  const double period = 2.0 * DATAMUNGE_CAD_MATH_PI;
  if (!(end >= start) || !isfinite(start) || !isfinite(end))
    return NAN;
  if (fabs(start - angle) > 1024.0 * period) {
    double offset = fmod(angle - start, period);
    if (offset < 0.0)
      offset += period;
    return start + offset;
  }
  while (angle < start)
    angle += period;
  while (angle > end)
    angle -= period;
  return angle;
}

datamunge_cad_Box3d datamunge_cad_conic_bounds(const datamunge_cad_Conic3* conic) {
  datamunge_cad_Box3d box   = datamunge_cad_Box3d_empty();
  const double        start = conic->domain.lo, end = conic->domain.hi;
  datamunge_cad_Box3d_expand_point(&box, datamunge_cad_conic_point(conic, start));
  datamunge_cad_Box3d_expand_point(&box, datamunge_cad_conic_point(conic, end));
  const double x[3] = {conic->x_axis.x, conic->x_axis.y, conic->x_axis.z};
  const double y[3] = {conic->y_axis.x, conic->y_axis.y, conic->y_axis.z};
  for (size_t k = 0; k < 3; ++k) {
    const double ax = conic->radius_x * x[k], ay = conic->radius_y * y[k];
    if (ax == 0.0 && ay == 0.0)
      continue;
    const double base = atan2(ay, ax);
    for (int half = 0; half < 2; ++half) {
      const double u = shift_angle(base + (double)half * DATAMUNGE_CAD_MATH_PI, start, end);
      if (u >= start && u <= end)
        datamunge_cad_Box3d_expand_point(&box, datamunge_cad_conic_point(conic, u));
    }
  }
  return box;
}

datamunge_cad_Conic3 datamunge_cad_conic_transform(
    datamunge_cad_Conic3 conic,
    datamunge_cad_Mat4d  transform,
    int                  as_circle) {
  conic.center                = datamunge_cad_Mat4d_transform_point(transform, conic.center);
  const datamunge_cad_Vec3d x = datamunge_cad_Mat4d_transform_vector(transform, conic.x_axis);
  const datamunge_cad_Vec3d y = datamunge_cad_Mat4d_transform_vector(transform, conic.y_axis);
  const double x_scale = datamunge_cad_Vec3d_length(x), y_scale = datamunge_cad_Vec3d_length(y);
  if (as_circle) {
    conic.radius_x *= 0.5 * (x_scale + y_scale);
    conic.radius_y = conic.radius_x;
  } else {
    conic.radius_x *= x_scale;
    conic.radius_y *= y_scale;
  }
  conic_frame(&conic, x, y);
  return conic;
}

datamunge_cad_Conic3 datamunge_cad_circle_reverse(datamunge_cad_Conic3 conic) {
  const double              phi = conic.domain.lo + conic.domain.hi;
  const double              c = cos(phi), s = sin(phi);
  const datamunge_cad_Vec3d x = conic.x_axis, y = conic.y_axis;
  conic.x_axis =
      datamunge_cad_Vec3d_add(datamunge_cad_Vec3d_scale(x, c), datamunge_cad_Vec3d_scale(y, s));
  conic.y_axis = datamunge_cad_Vec3d_subtract(
      datamunge_cad_Vec3d_scale(x, s), datamunge_cad_Vec3d_scale(y, c));
  return conic;
}

datamunge_cad_Conic3 datamunge_cad_ellipse_reverse(datamunge_cad_Conic3 conic) {
  const double start = conic.domain.lo;
  conic.y_axis.x     = -conic.y_axis.x;
  conic.y_axis.y     = -conic.y_axis.y;
  conic.y_axis.z     = -conic.y_axis.z;
  conic.domain.lo    = -conic.domain.hi;
  conic.domain.hi    = -start;
  return conic;
}

/** @brief Intersects tangent lines in their least-squares plane. */
static int intersect_conic_tangents(
    datamunge_cad_Vec3d  p0,
    datamunge_cad_Vec3d  t0,
    datamunge_cad_Vec3d  p2,
    datamunge_cad_Vec3d  t2,
    datamunge_cad_Vec3d* p1) {
  const datamunge_cad_Vec3d w           = datamunge_cad_Vec3d_subtract(p2, p0);
  const double              a           = datamunge_cad_Vec3d_dot(t0, t0);
  const double              b           = datamunge_cad_Vec3d_dot(t0, t2);
  const double              c           = datamunge_cad_Vec3d_dot(t2, t2);
  const double              d           = datamunge_cad_Vec3d_dot(t0, w);
  const double              e           = datamunge_cad_Vec3d_dot(t2, w);
  const double              denominator = a * c - b * b;
  if (fabs(denominator) <= 1e-300)
    return 0;
  const double s = (d * c - e * b) / denominator;
  *p1            = datamunge_cad_Vec3d_add(p0, datamunge_cad_Vec3d_scale(t0, s));
  return 1;
}

/** @brief Uses an optional caller's point override for the arc endpoints. */
static datamunge_status sample_circle(
    const datamunge_cad_Conic3* conic,
    datamunge_cad_CurveEval     evaluate,
    void*                       context,
    double                      u,
    datamunge_cad_Vec3d*        point) {
  if (evaluate)
    return evaluate(u, -1, context, point);
  *point = datamunge_cad_conic_point(conic, u);
  return DATAMUNGE_OK;
}

/** @brief Computes the angular direction without scaling by the radius. */
static datamunge_cad_Vec3d circle_tangent_at(const datamunge_cad_Conic3* conic, double u) {
  return datamunge_cad_Vec3d_add(
      datamunge_cad_Vec3d_scale(conic->x_axis, -sin(u)),
      datamunge_cad_Vec3d_scale(conic->y_axis, cos(u)));
}

datamunge_status datamunge_cad_circle_to_nurbs(
    const datamunge_cad_Conic3* conic,
    datamunge_cad_CurveEval     evaluate,
    void*                       context,
    datamunge_cad_ConicNurbs*   out) {
  if (!conic || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD arc or NURBS output");
  out->control_count = 0;
  out->knot_count    = 0;
  const double start = conic->domain.lo, end = conic->domain.hi;
  const double sweep = end - start;
  if (!(sweep > 0.0))
    return DATAMUNGE_OK;
  int arc_count = 1;
  if (sweep > 0.5 * DATAMUNGE_CAD_MATH_PI)
    arc_count = 2;
  if (sweep > DATAMUNGE_CAD_MATH_PI)
    arc_count = 3;
  if (sweep > 1.5 * DATAMUNGE_CAD_MATH_PI)
    arc_count = 4;
  const double delta  = sweep / (double)arc_count;
  const double weight = cos(delta * 0.5);
  out->control_count  = (size_t)(2 * arc_count + 1);
  for (size_t i = 0; i < out->control_count; ++i)
    out->controls[i] = (datamunge_cad_Vec4d){0.0, 0.0, 0.0, 1.0};

  datamunge_cad_Vec3d p0;
  DATAMUNGE_TRY(sample_circle(conic, evaluate, context, start, &p0));
  datamunge_cad_Vec3d t0 = circle_tangent_at(conic, start);
  out->controls[0]       = datamunge_cad_Vec4d_from_weighted(p0, 1.0);
  double angle           = start;
  for (int i = 1; i <= arc_count; ++i) {
    angle += delta;
    datamunge_cad_Vec3d p2;
    DATAMUNGE_TRY(sample_circle(conic, evaluate, context, angle, &p2));
    const datamunge_cad_Vec3d t2 = circle_tangent_at(conic, angle);
    datamunge_cad_Vec3d       p1;
    if (!intersect_conic_tangents(p0, t0, p2, t2, &p1))
      return DATAMUNGE_OK;
    out->controls[2 * i - 1] = datamunge_cad_Vec4d_from_weighted(p1, weight);
    out->controls[2 * i]     = datamunge_cad_Vec4d_from_weighted(p2, 1.0);
    p0                       = p2;
    t0                       = t2;
  }
  out->knot_count = out->control_count + 3;
  for (size_t i = 0; i < 3; ++i) {
    out->knots[i]                      = start;
    out->knots[i + out->control_count] = end;
  }
  for (int i = 1; i < arc_count; ++i) {
    const double value    = start + delta * (double)i;
    out->knots[1 + 2 * i] = value;
    out->knots[2 + 2 * i] = value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_ellipse_to_nurbs(
    const datamunge_cad_Conic3* conic,
    datamunge_cad_ConicNurbs*   out) {
  if (!conic || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD ellipse or NURBS output");
  const datamunge_cad_Conic3 unit = datamunge_cad_conic_make(
      conic->center, conic->x_axis, conic->y_axis, 1.0, 1.0, conic->domain);
  DATAMUNGE_TRY(datamunge_cad_circle_to_nurbs(&unit, NULL, NULL, out));
  if (!out->knot_count)
    return DATAMUNGE_OK;
  for (size_t i = 0; i < out->control_count; ++i) {
    const datamunge_cad_Vec4d control = out->controls[i];
    const datamunge_cad_Vec3d p =
        datamunge_cad_Vec3d_subtract(datamunge_cad_Vec4d_project(control), conic->center);
    const double              x      = datamunge_cad_Vec3d_dot(p, conic->x_axis) * conic->radius_x;
    const double              y      = datamunge_cad_Vec3d_dot(p, conic->y_axis) * conic->radius_y;
    const datamunge_cad_Vec3d scaled = datamunge_cad_Vec3d_add(
        datamunge_cad_Vec3d_add(conic->center, datamunge_cad_Vec3d_scale(conic->x_axis, x)),
        datamunge_cad_Vec3d_scale(conic->y_axis, y));
    out->controls[i] = datamunge_cad_Vec4d_from_weighted(scaled, control.w);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_curve_validate(datamunge_cad_NurbsCurve3 curve) {
  if (curve.control.count > INT_MAX ||
      curve.control.count > SIZE_MAX / sizeof(datamunge_cad_Vec4d) ||
      (curve.control.count && !curve.control.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid NURBS curve controls");
  DATAMUNGE_TRY(
      datamunge_cad_nurbs_validate_knots(curve.knots, curve.degree, (int)curve.control.count));
  for (size_t i = 0; i < curve.control.count; ++i)
    if (control_at(curve.control, i).w <= 0.0)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "control point weights must be positive; a zero or negative weight is a point at "
          "infinity "
          "or a sign flip, neither of which this kernel represents");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_curve_projected_point(
    datamunge_cad_NurbsCurve3 curve,
    double                    u,
    datamunge_cad_Vec3d*      point) {
  if (!point)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing projected NURBS curve point");
  datamunge_cad_Vec4d homogeneous;
  if (!curve_point_stack(curve.degree, curve.knots, curve.control, u, &homogeneous))
    DATAMUNGE_TRY(
        datamunge_cad_nurbs_curve_point(curve.degree, curve.knots, curve.control, u, &homogeneous));
  *point = datamunge_cad_Vec4d_project(homogeneous);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_nurbs_curve_projected_derivatives(
    datamunge_cad_NurbsCurve3 curve,
    double                    u,
    void*                     out,
    size_t                    count) {
  if (!count)
    return DATAMUNGE_OK;
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing projected NURBS derivatives");
  if (count > INT_MAX || count > SIZE_MAX / sizeof(datamunge_cad_Vec4d))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NURBS derivative output is too large");
  datamunge_cad_Vec4d  local[8];
  datamunge_cad_Vec4d* homogeneous = local;
  if (count > sizeof(local) / sizeof(*local)) {
    homogeneous = datamunge_alloc(count * sizeof(*homogeneous));
    if (!homogeneous)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "NURBS derivative workspace allocation failed");
  }
  const datamunge_status status = datamunge_cad_nurbs_curve_derivatives(
      curve.degree, curve.knots, curve.control, u, homogeneous, count);
  if (status == DATAMUNGE_OK)
    datamunge_cad_nurbs_rational_derivatives(
        (datamunge_cad_NurbsControl){homogeneous, count}, out, count);
  if (homogeneous != local)
    datamunge_free(homogeneous);
  return status;
}

int datamunge_cad_nurbs_curve_is_rational(
    datamunge_cad_NurbsControl control,
    datamunge_cad_Tolerance    tolerance) {
  const double threshold = tolerance.relative + tolerance.linear;
  for (size_t i = 0; i < control.count; ++i)
    if (fabs(control_at(control, i).w - 1.0) > threshold)
      return 1;
  return 0;
}

datamunge_cad_Box3d datamunge_cad_nurbs_curve_control_bounds(datamunge_cad_NurbsControl control) {
  datamunge_cad_Box3d box = datamunge_cad_Box3d_empty();
  for (size_t i = 0; i < control.count; ++i)
    datamunge_cad_Box3d_expand_point(&box, datamunge_cad_Vec4d_project(control_at(control, i)));
  return box;
}

int datamunge_cad_nurbs_curve_control_closed(
    datamunge_cad_NurbsControl control,
    datamunge_cad_Tolerance    tolerance) {
  return control.count >= 2 &&
         datamunge_cad_Tolerance_same_point3d(
             tolerance,
             datamunge_cad_Vec4d_project(control_at(control, 0)),
             datamunge_cad_Vec4d_project(control_at(control, control.count - 1)));
}

void datamunge_cad_nurbs_curve_transform_controls(
    void*                     points,
    size_t                    count,
    const datamunge_cad_Mat4d transform) {
  transform_nurbs_controls(points, count, transform.m);
}
