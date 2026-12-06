// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file curve.h
 *  @brief Numerical geometry for parametric curves and custom evaluators.
 */
#ifndef DATAMUNGE_CAD_C_CURVE_H
#define DATAMUNGE_CAD_C_CURVE_H

#include <datamunge/cad/nurbs.h>

DATAMUNGE_C_BEGIN

/** @brief Evaluates a curve point and, when requested, its derivatives.
 *  @param u Parameter to evaluate.
 *  @param order -1 invokes point evaluation. Orders 1 and 2 request
 *  derivatives through the given order, including the point at index zero.
 *  @param context Borrowed callback state.
 *  @param values Writable point or derivative array with capacity for the requested order.
 *  @return DATAMUNGE_OK to continue, or the status used to stop the calculation.
 */
typedef datamunge_status (
    *datamunge_cad_CurveEval)(double u, int order, void* context, datamunge_cad_Vec3d* values);

/** @brief Reports whether the curve wraps at its parameter endpoints. */
typedef datamunge_status (
    *datamunge_cad_CurveClosed)(void* context, datamunge_cad_Tolerance tolerance, int* closed);

/** @brief Receives a sampled point and its parameter during tessellation. */
typedef datamunge_status (
    *datamunge_cad_CurveEmit)(double u, datamunge_cad_Vec3d point, void* context);

/** @brief Returns the unit tangent, or the zero vector at a stationary point. */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_tangent(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    datamunge_cad_Vec3d*    tangent);

/** @brief Returns the curvature magnitude, or zero at a stationary point. */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_curvature(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    double*                 curvature);

/** @brief Returns the principal normal, or zero where the direction is undefined. */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_normal(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  u,
    datamunge_cad_Vec3d*    normal);

/** @brief Integrates speed by adaptive Gauss–Kronrod quadrature.
 *  @param evaluate Curve evaluator.
 *  @param context Borrowed evaluator state.
 *  @param from First parameter.
 *  @param to Second parameter. Reversed endpoints are accepted.
 *  @param tolerance Absolute integration tolerance.
 *  @param length Receives the arc length.
 *  @return DATAMUNGE_OK, an argument error, or a callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_length(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    double                  from,
    double                  to,
    double                  tolerance,
    double*                 length);

/** @brief Refines sampled distance minima with Newton iteration and compares the candidates.
 *  @param evaluate Curve evaluator.
 *  @param is_closed Optional closure test. NULL denotes an open curve.
 *  @param context Borrowed state shared by both callbacks.
 *  @param domain Curve parameter interval.
 *  @param query Point to locate on the curve.
 *  @param tolerance Linear and angular tolerances for refinement and the closure test.
 *  @param samples Number of equal subintervals in the initial search.
 *  @param found Receives zero for a degenerate domain or fewer than two subintervals.
 *  @param parameter Receives the nearest parameter found by the search.
 *  @param point Optional evaluated point at the selected parameter.
 *  @return DATAMUNGE_OK, an argument or allocation error, or a callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_closest(
    datamunge_cad_CurveEval   evaluate,
    datamunge_cad_CurveClosed is_closed,
    void*                     context,
    datamunge_cad_Interval    domain,
    datamunge_cad_Vec3d       query,
    datamunge_cad_Tolerance   tolerance,
    int                       samples,
    int*                      found,
    double*                   parameter,
    datamunge_cad_Vec3d*      point);

/** @brief Tests whether the closest point lies within the linear tolerance of the query.
 *  @param evaluate Curve evaluator.
 *  @param is_closed Optional closure test. NULL denotes an open curve.
 *  @param context Borrowed state shared by both callbacks.
 *  @param domain Curve parameter interval.
 *  @param query Point to test.
 *  @param tolerance Distance tolerance and settings for refinement.
 *  @param contains Receives the membership result.
 *  @param parameter Optional parameter, written only when the query is on the curve.
 *  @return DATAMUNGE_OK, an argument or allocation error, or a callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_contains(
    datamunge_cad_CurveEval   evaluate,
    datamunge_cad_CurveClosed is_closed,
    void*                     context,
    datamunge_cad_Interval    domain,
    datamunge_cad_Vec3d       query,
    datamunge_cad_Tolerance   tolerance,
    int*                      contains,
    double*                   parameter);

/** @brief Emits curve points in parameter order using chord and tangent tolerances.
 *  @param evaluate Curve evaluator.
 *  @param context Borrowed evaluator state.
 *  @param domain Curve parameter interval.
 *  @param breaks Candidate split parameters, in any order.
 *  @param chord_tolerance Maximum midpoint chord deviation, in model units.
 *  @param angle_tolerance Maximum angle between endpoint tangents, in radians.
 *  @param max_samples Soft sample limit. Pending segments still emit their endpoints.
 *  @param emit Receives the samples, including both ends of a nondegenerate domain.
 *  @param output_context Borrowed state passed to emit.
 *  @return DATAMUNGE_OK, an argument or allocation error, or a callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_curve_tessellate(
    datamunge_cad_CurveEval evaluate,
    void*                   context,
    datamunge_cad_Interval  domain,
    datamunge_cvec_f64      breaks,
    double                  chord_tolerance,
    double                  angle_tolerance,
    int                     max_samples,
    datamunge_cad_CurveEmit emit,
    void*                   output_context);

/** @brief Parametric straight line with its evaluated interval. */
typedef struct datamunge_cad_Line3 {
  datamunge_cad_Vec3d    origin;    /**< Value at parameter zero. */
  datamunge_cad_Vec3d    direction; /**< Derivative with respect to the parameter. */
  datamunge_cad_Interval domain;    /**< Parameter interval. */
} datamunge_cad_Line3;

/** @brief Constructs the segment from a to b with domain [0,1]. */
DATAMUNGE_C_INLINE datamunge_cad_Line3
datamunge_cad_line_from_points(datamunge_cad_Vec3d a, datamunge_cad_Vec3d b) {
  const datamunge_cad_Line3 line = {a, datamunge_cad_Vec3d_subtract(b, a), {0.0, 1.0}};
  return line;
}

/** @brief Evaluates the line at u, including parameters outside the interval. */
DATAMUNGE_C_INLINE datamunge_cad_Vec3d
datamunge_cad_line_point(datamunge_cad_Line3 line, double u) {
  return datamunge_cad_Vec3d_add(line.origin, datamunge_cad_Vec3d_scale(line.direction, u));
}

/** @brief Returns the geometric distance spanned by the parameters. */
DATAMUNGE_C_INLINE double
datamunge_cad_line_length(datamunge_cad_Line3 line, double from, double to) {
  return datamunge_cad_Vec3d_length(line.direction) * fabs(to - from);
}

/** @brief Evaluates a line as a curve callback with a pointer to its datamunge_cad_Line3. */
DATAMUNGE_C_API datamunge_status
datamunge_cad_line_evaluate(double u, int order, void* context, datamunge_cad_Vec3d* values);

/** @brief Returns the exact bounding box of the finite line segment. */
DATAMUNGE_C_API datamunge_cad_Box3d datamunge_cad_line_bounds(datamunge_cad_Line3 line);

/** @brief Tests whether the two endpoints coincide to the given tolerance. */
DATAMUNGE_C_API int datamunge_cad_line_closed(
    datamunge_cad_Line3     line,
    datamunge_cad_Tolerance tolerance);

/** @brief Transforms the origin as a point and the derivative as a vector. */
DATAMUNGE_C_API datamunge_cad_Line3
datamunge_cad_line_transform(datamunge_cad_Line3 line, datamunge_cad_Mat4d transform);

/** @brief Returns the reversed line over its original interval. */
DATAMUNGE_C_API datamunge_cad_Line3 datamunge_cad_line_reverse(datamunge_cad_Line3 line);

/** @brief Constructs the reversed line from the original endpoint values and interval. */
DATAMUNGE_C_API datamunge_cad_Line3 datamunge_cad_line_reverse_endpoints(
    datamunge_cad_Interval domain,
    datamunge_cad_Vec3d    start,
    datamunge_cad_Vec3d    end);

/** @brief Writes the exact degree-one representation, with four knots and two controls. */
DATAMUNGE_C_API void datamunge_cad_line_to_nurbs(
    datamunge_cad_Line3 line,
    double              knots[4],
    datamunge_cad_Vec4d controls[2]);

/** @brief Circular or elliptical arc in an orthonormal plane frame. */
typedef struct datamunge_cad_Conic3 {
  datamunge_cad_Vec3d    center;   /**< Center of the conic. */
  datamunge_cad_Vec3d    x_axis;   /**< Direction of the cosine component. */
  datamunge_cad_Vec3d    y_axis;   /**< Direction of the sine component. */
  double                 radius_x; /**< Radius along x_axis. */
  double                 radius_y; /**< Radius along y_axis. */
  datamunge_cad_Interval domain;   /**< Evaluated angular range in radians. */
} datamunge_cad_Conic3;

/** @brief Orthonormalizes the axes and wraps a descending end angle once. */
DATAMUNGE_C_API datamunge_cad_Conic3 datamunge_cad_conic_make(
    datamunge_cad_Vec3d    center,
    datamunge_cad_Vec3d    x_axis,
    datamunge_cad_Vec3d    y_axis,
    double                 radius_x,
    double                 radius_y,
    datamunge_cad_Interval domain);

/** @brief Constructs a full circle in the plane perpendicular to the given normal. */
DATAMUNGE_C_API datamunge_cad_Conic3 datamunge_cad_circle_from_normal(
    datamunge_cad_Vec3d center,
    datamunge_cad_Vec3d normal,
    double              radius);

/** @brief Fits a full circle through three points, returning zero for collinear input. */
DATAMUNGE_C_API int datamunge_cad_circle_from_three_points(
    datamunge_cad_Vec3d     a,
    datamunge_cad_Vec3d     b,
    datamunge_cad_Vec3d     c,
    datamunge_cad_Tolerance tolerance,
    datamunge_cad_Conic3*   out);

/** @brief Evaluates the analytic conic at angle u in radians. */
DATAMUNGE_C_API datamunge_cad_Vec3d
datamunge_cad_conic_point(const datamunge_cad_Conic3* conic, double u);

/** @brief Evaluates the point and derivatives into packed datamunge_cad_Vec3d storage.
 *  @param conic Analytic curve.
 *  @param u Parameter angle in radians.
 *  @param values Disjoint storage for count vectors, in derivative order starting with the point.
 *  @param count Number of vectors to write. Zero leaves the output untouched.
 */
DATAMUNGE_C_API void datamunge_cad_conic_derivatives(
    const datamunge_cad_Conic3* conic,
    double                      u,
    void*                       values,
    size_t                      count);

/** @brief Uses a borrowed datamunge_cad_Conic3 as the native curve evaluator context. */
DATAMUNGE_C_API datamunge_status
datamunge_cad_conic_evaluate(double u, int order, void* context, datamunge_cad_Vec3d* values);

/** @brief Tests whether the angular interval is a full turn within tolerance. */
DATAMUNGE_C_INLINE int datamunge_cad_conic_full_turn(
    datamunge_cad_Interval domain,
    double                 tolerance) {
  return fabs((domain.hi - domain.lo) - 2.0 * DATAMUNGE_CAD_MATH_PI) <= tolerance;
}

/** @brief Tests closure from the domain or its endpoint distance. */
DATAMUNGE_C_API datamunge_status
datamunge_cad_conic_closed(void* context, datamunge_cad_Tolerance tolerance, int* closed);

/** @brief Returns the tight axis-aligned bounds of the angular interval. */
DATAMUNGE_C_API datamunge_cad_Box3d datamunge_cad_conic_bounds(const datamunge_cad_Conic3* conic);

/** @brief Transforms a conic while preserving its frame convention.
 *  @param conic Source geometry.
 *  @param transform Affine transform.
 *  @param as_circle Nonzero approximates nonuniform scaling with the mean radius.
 *  @return Transformed geometry with its original angle interval.
 */
DATAMUNGE_C_API datamunge_cad_Conic3 datamunge_cad_conic_transform(
    datamunge_cad_Conic3 conic,
    datamunge_cad_Mat4d  transform,
    int                  as_circle);

/** @brief Reverses a circle while keeping its original angle interval. */
DATAMUNGE_C_API datamunge_cad_Conic3 datamunge_cad_circle_reverse(datamunge_cad_Conic3 conic);

/** @brief Reverses an ellipse by negating its sine axis and reflecting the angle interval. */
DATAMUNGE_C_API datamunge_cad_Conic3 datamunge_cad_ellipse_reverse(datamunge_cad_Conic3 conic);

/** @brief Returns the signed-radius circular arc length between two angles. */
DATAMUNGE_C_INLINE double datamunge_cad_circle_length(double radius, double from, double to) {
  return radius * fabs(to - from);
}

/** @brief Fixed-capacity rational quadratic representation of an analytic arc. */
typedef struct datamunge_cad_ConicNurbs {
  double              knots[12];     /**< Knot entries, valid through knot_count. */
  datamunge_cad_Vec4d controls[9];   /**< Homogeneous controls, valid through control_count. */
  size_t              knot_count;    /**< Zero if the construction failed. */
  size_t              control_count; /**< Zero if the angular sweep was empty. */
} datamunge_cad_ConicNurbs;

/** @brief Converts a circular arc to its rational quadratic representation.
 *  @param conic Circular geometry.
 *  @param evaluate Optional point override for a derived C++ curve.
 *  @param context Borrowed state for the point override.
 *  @param out Receives the representation and any partial controls.
 *  @return DATAMUNGE_OK, an argument error, or the first callback error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_circle_to_nurbs(
    const datamunge_cad_Conic3* conic,
    datamunge_cad_CurveEval     evaluate,
    void*                       context,
    datamunge_cad_ConicNurbs*   out);

/** @brief Converts an elliptical arc by scaling the unit circle representation. */
DATAMUNGE_C_API datamunge_status
datamunge_cad_ellipse_to_nurbs(const datamunge_cad_Conic3* conic, datamunge_cad_ConicNurbs* out);

/** @brief Borrowed NURBS curve description. The arrays stay owned by the caller. */
typedef struct datamunge_cad_NurbsCurve3 {
  int                        degree;  /**< Spline degree. */
  datamunge_cvec_f64         knots;   /**< Nondecreasing knots. */
  datamunge_cad_NurbsControl control; /**< Homogeneous control points. */
} datamunge_cad_NurbsCurve3;

/** @brief Checks knot structure and positive weights for a NURBS curve. */
DATAMUNGE_C_API datamunge_status
datamunge_cad_nurbs_curve_validate(datamunge_cad_NurbsCurve3 curve);

/** @brief Evaluates and projects the NURBS curve point at the given parameter. */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_curve_projected_point(
    datamunge_cad_NurbsCurve3 curve,
    double                    u,
    datamunge_cad_Vec3d*      point);

/** @brief Evaluates count Cartesian vectors starting with the point at u.
 *  @param curve Borrowed curve description.
 *  @param u Evaluation parameter.
 *  @param out Writable datamunge_cad_Vec3d bytes disjoint from the control points.
 *  @param count Number of vectors, including the point. Zero permits a null output.
 *  @return DATAMUNGE_OK or a workspace or argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_curve_projected_derivatives(
    datamunge_cad_NurbsCurve3 curve,
    double                    u,
    void*                     out,
    size_t                    count);

/** @brief Tests whether any weight differs from one by more than the combined tolerance. */
DATAMUNGE_C_API int datamunge_cad_nurbs_curve_is_rational(
    datamunge_cad_NurbsControl control,
    datamunge_cad_Tolerance    tolerance);

/** @brief Bounds the projected control polygon and thus the curve of positive weights. */
DATAMUNGE_C_API datamunge_cad_Box3d
datamunge_cad_nurbs_curve_control_bounds(datamunge_cad_NurbsControl control);

/** @brief Tests whether at least two controls exist and the projected endpoints coincide. */
DATAMUNGE_C_API int datamunge_cad_nurbs_curve_control_closed(
    datamunge_cad_NurbsControl control,
    datamunge_cad_Tolerance    tolerance);

/** @brief Transforms count writable datamunge_cad_Vec4d controls in place, preserving their
 * weights. */
DATAMUNGE_C_API void datamunge_cad_nurbs_curve_transform_controls(
    void*               control,
    size_t              count,
    datamunge_cad_Mat4d transform);

DATAMUNGE_C_END
#endif
