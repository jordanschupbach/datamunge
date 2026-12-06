#include <datamunge/cad/curve.h>
#include <datamunge/cad/nurbs.h>

#include "../check.h"

typedef struct {
  double previous;
  size_t count;
  int    seen_zero;
} Samples;

static datamunge_status emit(double u, datamunge_cad_Vec3d point, void* context) {
  Samples* const samples = context;
  if (samples->count)
    CHECK(u > samples->previous);
  CHECK_NEAR(datamunge_cad_Vec3d_length(point), 1.0, 1e-13);
  if (u == 0.0)
    samples->seen_zero = 1;
  samples->previous = u;
  ++samples->count;
  return DATAMUNGE_OK;
}

static datamunge_status circle(double u, int order, void* context, datamunge_cad_Vec3d* values) {
  (void)context;
  const double x = cos(u), y = sin(u);
  values[0] = (datamunge_cad_Vec3d){x, y, 0};
  if (order >= 1)
    values[1] = (datamunge_cad_Vec3d){-y, x, 0};
  if (order >= 2)
    values[2] = (datamunge_cad_Vec3d){-x, -y, 0};
  return DATAMUNGE_OK;
}

static datamunge_status closed(void* context, datamunge_cad_Tolerance tolerance, int* value) {
  (void)context;
  (void)tolerance;
  *value = 1;
  return DATAMUNGE_OK;
}

static datamunge_status reject(double u, int order, void* context, datamunge_cad_Vec3d* values) {
  (void)u;
  (void)order;
  (void)context;
  (void)values;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "test curve rejected evaluation");
}

static void check_line(void) {
  const datamunge_cad_Vec3d a = {2, 3, 5}, b = {6, 7, 9};
  datamunge_cad_Line3       line = datamunge_cad_line_from_points(a, b);
  datamunge_cad_Vec3d       derivatives[4];
  CHECK(datamunge_cad_line_evaluate(0.5, 3, &line, derivatives) == DATAMUNGE_OK);
  CHECK(derivatives[0].x == 4.0 && derivatives[0].z == 7.0);
  CHECK(derivatives[1].x == 4.0 && derivatives[1].z == 4.0);
  CHECK(derivatives[2].x == 0.0 && derivatives[3].y == 0.0);
  CHECK_NEAR(datamunge_cad_line_length(line, 0, 1), sqrt(48.0), 1e-13);
  const datamunge_cad_Box3d bounds = datamunge_cad_line_bounds(line);
  CHECK(bounds.x.lo == 2.0 && bounds.z.hi == 9.0);
  double              knots[4];
  datamunge_cad_Vec4d controls[2];
  datamunge_cad_line_to_nurbs(line, knots, controls);
  CHECK(knots[1] == 0.0 && knots[2] == 1.0 && controls[0].z == 5.0 && controls[1].w == 1.0);
  const datamunge_cad_Line3 reverse = datamunge_cad_line_reverse(line);
  CHECK(datamunge_cad_line_point(reverse, 0).x == b.x);
  CHECK(datamunge_cad_line_point(reverse, 1).z == a.z);

  const datamunge_cad_Tolerance tolerance = {1e-9, 1e-9, 1e-12};
  double                        parameter = -10;
  datamunge_cad_Vec3d           nearest;
  int                           found;
  CHECK(
      datamunge_cad_curve_closest(
          datamunge_cad_line_evaluate,
          NULL,
          &line,
          line.domain,
          (datamunge_cad_Vec3d){7, 8, 10},
          tolerance,
          100,
          &found,
          &parameter,
          &nearest) == DATAMUNGE_OK);
  CHECK(found && parameter == 1.0 && nearest.x == b.x);
  CHECK(
      datamunge_cad_curve_closest(
          datamunge_cad_line_evaluate,
          NULL,
          &line,
          line.domain,
          (datamunge_cad_Vec3d){7, 8, 10},
          tolerance,
          1,
          &found,
          &parameter,
          NULL) == DATAMUNGE_OK);
  CHECK(!found && parameter == 1.0);
  CHECK(
      datamunge_cad_curve_contains(
          datamunge_cad_line_evaluate,
          NULL,
          &line,
          line.domain,
          (datamunge_cad_Vec3d){4, 5, 7},
          tolerance,
          &found,
          &parameter) == DATAMUNGE_OK);
  CHECK(found && parameter == 0.5);
  CHECK(
      datamunge_cad_curve_contains(
          datamunge_cad_line_evaluate,
          NULL,
          &line,
          line.domain,
          (datamunge_cad_Vec3d){4, 5, 8},
          tolerance,
          &found,
          &parameter) == DATAMUNGE_OK);
  CHECK(!found && parameter == 0.5);
}

static void check_curve_algorithms(void) {
  const double                  pi        = acos(-1.0);
  const datamunge_cad_Interval  domain    = {-pi, pi};
  const datamunge_cad_Tolerance tolerance = {1e-9, 1e-9, 1e-12};
  datamunge_cad_Vec3d           tangent, normal, nearest;
  double                        length, curvature, parameter;
  int                           found;
  CHECK(datamunge_cad_curve_tangent(circle, NULL, 0, &tangent) == DATAMUNGE_OK);
  CHECK(tangent.y == 1.0 && tangent.x == 0.0);
  CHECK(datamunge_cad_curve_normal(circle, NULL, 0, &normal) == DATAMUNGE_OK);
  CHECK(normal.x == -1.0);
  CHECK(datamunge_cad_curve_curvature(circle, NULL, 0, &curvature) == DATAMUNGE_OK);
  CHECK(curvature == 1.0);
  CHECK(datamunge_cad_curve_length(circle, NULL, pi, -pi, 1e-10, &length) == DATAMUNGE_OK);
  CHECK_NEAR(length, 2 * pi, 1e-13);
  CHECK(
      datamunge_cad_curve_closest(
          circle,
          closed,
          NULL,
          domain,
          (datamunge_cad_Vec3d){0, 3, 0},
          tolerance,
          32,
          &found,
          &parameter,
          &nearest) == DATAMUNGE_OK);
  CHECK(found && parameter == pi / 2);
  CHECK_NEAR(nearest.y, 1.0, 1e-14);

  const double breaks[] = {1.0, 0.0, -1.0, 0.0, NAN, -20.0};
  Samples      samples  = {0};
  CHECK(
      datamunge_cad_curve_tessellate(
          circle, NULL, domain, datamunge_cvec_f64_of(breaks, 6), 0.03, 0.2, 128, emit, &samples) ==
      DATAMUNGE_OK);
  CHECK(samples.count > 10 && samples.seen_zero && samples.previous == pi);

  CHECK(datamunge_cad_curve_tangent(reject, NULL, 0, &tangent) == DATAMUNGE_DOMAIN_ERROR);
  CHECK(
      datamunge_cad_curve_length(reject, NULL, -pi, pi, 1e-10, &length) == DATAMUNGE_DOMAIN_ERROR);
  CHECK(
      datamunge_cad_curve_closest(
          reject,
          closed,
          NULL,
          domain,
          (datamunge_cad_Vec3d){0, 3, 0},
          tolerance,
          100,
          &found,
          &parameter,
          NULL) == DATAMUNGE_DOMAIN_ERROR);
  CHECK(
      datamunge_cad_curve_tessellate(
          reject, NULL, domain, datamunge_cvec_f64_of(breaks, 6), 0.03, 0.2, 128, emit, &samples) ==
      DATAMUNGE_DOMAIN_ERROR);
}

static void check_conics(void) {
  const double                  pi  = acos(-1.0);
  const datamunge_cad_Tolerance tol = {1e-9, 1e-9, 1e-12};
  const datamunge_cad_Vec3d     x = {1, 0, 0}, y = {0, 1, 0}, z = {0, 0, 1}, origin = {0};
  const datamunge_cad_Conic3    ellipse = datamunge_cad_conic_make(
      origin, x, (datamunge_cad_Vec3d){3, 4, 0}, 4, 2, (datamunge_cad_Interval){0, pi / 2});
  CHECK(ellipse.y_axis.y == 1.0 && ellipse.y_axis.x == 0.0);
  const datamunge_cad_Box3d bounds = datamunge_cad_conic_bounds(&ellipse);
  CHECK_NEAR(bounds.x.lo, 0.0, 1e-14);
  CHECK(bounds.x.hi == 4.0 && bounds.y.lo == 0.0 && bounds.y.hi == 2.0);
  CHECK(bounds.z.lo == 0.0 && bounds.z.hi == 0.0);
  datamunge_cad_Vec3d derivatives[6];
  datamunge_cad_conic_derivatives(&ellipse, 0.0, derivatives, 6);
  CHECK(derivatives[0].x == 4.0 && derivatives[1].y == 2.0 && derivatives[2].x == -4.0);
  CHECK(derivatives[3].y == -2.0 && derivatives[4].x == 4.0 && derivatives[5].y == 2.0);

  datamunge_cad_Conic3 reversed = datamunge_cad_ellipse_reverse(ellipse);
  CHECK(reversed.domain.lo == -pi / 2 && reversed.domain.hi == 0.0);
  CHECK_NEAR(datamunge_cad_conic_point(&reversed, reversed.domain.lo).y, 2.0, 1e-14);
  const datamunge_cad_Conic3 circle = datamunge_cad_circle_from_normal(origin, z, 3.0);
  CHECK(datamunge_cad_circle_length(circle.radius_x, 2.0, -1.0) == 9.0);
  CHECK_NEAR(datamunge_cad_Vec3d_length(datamunge_cad_conic_point(&circle, pi / 3)), 3.0, 1e-14);
  int closed = -1;
  reversed   = datamunge_cad_circle_reverse(circle);
  CHECK_STATUS(datamunge_cad_conic_closed(&reversed, tol, &closed), DATAMUNGE_OK);
  CHECK(closed);
  datamunge_cad_Conic3 through;
  CHECK(
      datamunge_cad_circle_from_three_points(x, y, (datamunge_cad_Vec3d){-1, 0, 0}, tol, &through));
  CHECK(through.radius_x == 1.0 && through.center.x == 0.0 && through.center.y == 0.0);
  CHECK(!datamunge_cad_circle_from_three_points(
      origin, x, (datamunge_cad_Vec3d){2, 0, 0}, tol, &through));

  datamunge_cad_ConicNurbs representation;
  CHECK_STATUS(datamunge_cad_ellipse_to_nurbs(&ellipse, &representation), DATAMUNGE_OK);
  CHECK(representation.control_count == 3 && representation.knot_count == 6);
  datamunge_cad_Vec4d point;
  CHECK_STATUS(
      datamunge_cad_nurbs_curve_point(
          2,
          datamunge_cvec_f64_of(representation.knots, representation.knot_count),
          (datamunge_cad_NurbsControl){representation.controls, representation.control_count},
          pi / 4,
          &point),
      DATAMUNGE_OK);
  CHECK_NEAR(point.x / point.w, 4.0 / sqrt(2.0), 1e-14);
  CHECK_NEAR(point.y / point.w, 2.0 / sqrt(2.0), 1e-14);
  through.domain = (datamunge_cad_Interval){0.0, 1e-200};
  CHECK_STATUS(datamunge_cad_circle_to_nurbs(&through, NULL, NULL, &representation), DATAMUNGE_OK);
  CHECK(representation.control_count == 3 && representation.knot_count == 0);
  through.domain                       = (datamunge_cad_Interval){0.0, -1e300};
  const datamunge_cad_Box3d descending = datamunge_cad_conic_bounds(&through);
  CHECK(descending.x.hi == 1.0);
}

static void check_nurbs_curve(void) {
  const double                    knots[]   = {0, 0, 1, 1};
  datamunge_cad_Vec4d             control[] = {{0, 0, 0, 1}, {6, 0, 0, 2}};
  const datamunge_cad_NurbsCurve3 curve     = {1, datamunge_cvec_f64_of(knots, 4), {control, 2}};
  const datamunge_cad_Tolerance   tol       = {1e-9, 1e-9, 1e-12};
  CHECK_OK(datamunge_cad_nurbs_curve_validate(curve));
  CHECK(datamunge_cad_nurbs_curve_is_rational(curve.control, tol));
  CHECK(!datamunge_cad_nurbs_curve_control_closed(curve.control, tol));
  CHECK(datamunge_cad_nurbs_curve_control_bounds(curve.control).x.hi == 3.0);
  datamunge_cad_Vec3d point, derivatives[10];
  CHECK_OK(datamunge_cad_nurbs_curve_projected_point(curve, .5, &point));
  CHECK_NEAR(point.x, 2.0, 1e-14);
  CHECK_OK(datamunge_cad_nurbs_curve_projected_derivatives(curve, .5, derivatives, 10));
  CHECK_NEAR(derivatives[0].x, point.x, 1e-14);
  CHECK_NEAR(derivatives[1].x, 8.0 / 3.0, 1e-14);
  CHECK_NEAR(derivatives[2].x, -32.0 / 9.0, 1e-14);
  CHECK_OK(datamunge_cad_nurbs_curve_projected_derivatives(curve, .5, NULL, 0));
  datamunge_cad_nurbs_curve_transform_controls(
      control, 2, datamunge_cad_Mat4d_translation((datamunge_cad_Vec3d){0, 2, 4}));
  CHECK(control[1].w == 2.0 && control[1].y == 4.0 && control[1].z == 8.0);
  control[1] = control[0];
  CHECK(datamunge_cad_nurbs_curve_control_closed(curve.control, tol));
  CHECK(!datamunge_cad_nurbs_curve_is_rational(curve.control, tol));
  control[1].w = 0.0;
  CHECK_STATUS(datamunge_cad_nurbs_curve_validate(curve), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  check_line();
  check_curve_algorithms();
  check_conics();
  check_nurbs_curve();
  return check_finish();
}
