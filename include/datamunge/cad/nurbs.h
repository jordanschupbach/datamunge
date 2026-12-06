// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file nurbs.h
 *  @brief B-spline and NURBS evaluation, shape-preserving edits, and fitting.
 *  @see Piegl and Tiller, The NURBS Book, 2nd edition, sections A2–A4.
 */
#ifndef DATAMUNGE_CAD_C_NURBS_H
#define DATAMUNGE_CAD_C_NURBS_H

#include <datamunge/cad/math.h>

DATAMUNGE_C_BEGIN

/** @brief Distinct interior knot and its repeat count. */
typedef struct datamunge_cad_KnotSpan {
  double value;        /**< Parameter at the knot. */
  int    multiplicity; /**< Number of equal adjacent entries. */
} datamunge_cad_KnotSpan;

/** @brief Validates degree, knot count, order, range, and multiplicities.
 *  @param knots Knot view.
 *  @param degree Positive spline degree.
 *  @param control_count Number of control points.
 *  @return DATAMUNGE_OK on success or DATAMUNGE_INVALID_ARGUMENT with a diagnostic.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_nurbs_validate_knots(datamunge_cvec_f64 knots, int degree, int control_count);

/** @brief Writes the clamped uniform knots on [0,1] if the output matches the required count.
 *  @param degree Positive degree.
 *  @param control_count Number of controls, greater than degree.
 *  @param knots Writable view of control_count + degree + 1 entries.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_nurbs_clamped_uniform_knots(int degree, int control_count, datamunge_vec_f64 knots);

/** @brief Returns whether the first and last knots are each repeated degree + 1 times.
 *  @param knots Input knots.
 *  @param degree Spline degree.
 *  @return One if both ends are clamped, otherwise zero.
 */
DATAMUNGE_C_API int datamunge_cad_nurbs_is_clamped(datamunge_cvec_f64 knots, int degree);

/** @brief Returns the evaluated domain.
 *  @param knots Input knots.
 *  @param degree Index of the lower domain bound.
 *  @param control_count Index of the upper domain bound.
 *  @return Closed interval, or [0,0] for an empty knot vector.
 */
DATAMUNGE_C_API datamunge_cad_Interval
datamunge_cad_nurbs_knot_domain(datamunge_cvec_f64 knots, int degree, int control_count);

/** @brief Finds distinct knots strictly inside the evaluated domain.
 *  @param knots Input knots.
 *  @param degree Spline degree.
 *  @param control_count Number of controls.
 *  @param out Optional storage for capacity knot spans.
 *  @param capacity Maximum number of spans to write.
 *  @return Total span count, including any beyond capacity.
 */
DATAMUNGE_C_API size_t datamunge_cad_nurbs_interior_knots(
    datamunge_cvec_f64      knots,
    int                     degree,
    int                     control_count,
    datamunge_cad_KnotSpan* out,
    size_t                  capacity);

/** @brief Finds the nonzero span containing u, assigning the upper endpoint to the final span.
 *  @param degree Spline degree.
 *  @param knots Input nondecreasing knots.
 *  @param u Evaluation parameter.
 *  @param control_count Number of controls in this direction.
 *  @return Span index, or -1 for invalid extents.
 */
DATAMUNGE_C_API int
datamunge_cad_nurbs_find_span(int degree, datamunge_cvec_f64 knots, double u, int control_count);

/** @brief Evaluates the degree + 1 active basis functions (A2.2).
 *  @param span Span returned by datamunge_cad_nurbs_find_span().
 *  @param u Parameter.
 *  @param degree Spline degree.
 *  @param knots Knot view.
 *  @param out Writable basis array of degree + 1 elements.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_basis_functions(
    int                span,
    double             u,
    int                degree,
    datamunge_cvec_f64 knots,
    double*            out);

/** @brief Evaluates basis derivatives (A2.3), zeroing orders higher than the degree.
 *  @param span Span returned by datamunge_cad_nurbs_find_span().
 *  @param u Parameter.
 *  @param degree Spline degree.
 *  @param knots Knot view.
 *  @param out Writable matrix (derivative order by basis index) with degree + 1 columns.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or
 * DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_basis_derivatives(
    int                span,
    double             u,
    int                degree,
    datamunge_cvec_f64 knots,
    datamunge_mat_f64  out);

/** @brief Evaluates a single basis function by the independent Cox–de Boor recurrence.
 *  @param i Index of the basis function.
 *  @param degree Spline degree.
 *  @param knots Input knots.
 *  @param u Evaluation parameter.
 *  @return Basis weight, or zero when the function has no support at u.
 */
DATAMUNGE_C_API double
datamunge_cad_nurbs_basis_direct(int i, int degree, datamunge_cvec_f64 knots, double u);

/** @brief Borrowed packed homogeneous control points.
 *
 *  Points have the byte layout of datamunge_cad_Vec4d and can be supplied
 *  from C or C++ arrays without changing ownership or copying the control net.
 */
typedef struct datamunge_cad_NurbsControl {
  const void* data;  /**< Read-only byte storage for consecutive points. */
  size_t      count; /**< Number of points. */
} datamunge_cad_NurbsControl;

/** @brief Evaluates a homogeneous curve at u (A3.1).
 *  @param degree Spline degree.
 *  @param knots Knot view.
 *  @param control Homogeneous points.
 *  @param u Parameter.
 *  @param point Receives the point, or zero for an absent span.
 *  @return DATAMUNGE_OK or workspace/argument error.
 *  @par Example
 *  @code
 *  double knots[] = {0., 0., 1., 1.};
 *  datamunge_cad_Vec4d controls[] = {{0., 0., 0., 1.}, {3., 0., 0., 1.}}, point;
 *  datamunge_cad_NurbsControl view = {controls, 2};
 *  datamunge_cad_nurbs_curve_point(1, datamunge_cvec_f64_of(knots, 4), view, .5, &point);
 *  // point.x is 1.5.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_curve_point(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    datamunge_cad_Vec4d*       point);

/** @brief Evaluates homogeneous curve derivatives through order count - 1 (A3.2).
 *  @param degree Spline degree.
 *  @param knots Knot view.
 *  @param control Homogeneous points.
 *  @param u Parameter.
 *  @param out Receives count derivative vectors in datamunge_cad_Vec4d byte layout,
 *  disjoint from the input controls.
 *  @param count Number of derivative vectors, including the point.
 *  @return DATAMUNGE_OK or workspace/argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_curve_derivatives(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    void*                      out,
    size_t                     count);

/** @brief Converts homogeneous curve derivatives to Euclidean derivatives (A4.2).
 *  @param homogeneous Point and derivatives in order. Missing orders contribute zero.
 *  @param out Receives count vectors in datamunge_cad_Vec3d byte layout, disjoint from input.
 *  @param count Number of derivative vectors, including the projected point.
 */
DATAMUNGE_C_API void datamunge_cad_nurbs_rational_derivatives(
    datamunge_cad_NurbsControl homogeneous,
    void*                      out,
    size_t                     count);

/** @brief Evaluates a tensor-product surface in v and then u (A3.5).
 *  @param degree_u Degree in u.
 *  @param degree_v Degree in v.
 *  @param knots_u Knot vector in u.
 *  @param knots_v Knot vector in v.
 *  @param control Homogeneous points arranged as count_u rows of count_v points.
 *  @param count_u Control count in u.
 *  @param count_v Control count in v.
 *  @param u Parameter in the first direction.
 *  @param v Parameter in the second direction.
 *  @param point Receives the point, or zero for an absent span.
 *  @return DATAMUNGE_OK or workspace/argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_surface_point(
    int                        degree_u,
    int                        degree_v,
    datamunge_cvec_f64         knots_u,
    datamunge_cvec_f64         knots_v,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    double                     u,
    double                     v,
    datamunge_cad_Vec4d*       point);

/** @brief Evaluates homogeneous mixed derivatives of a tensor-product surface (A3.6).
 *  Degrees, knots, control counts, and parameters have the same meaning as
 *  in datamunge_cad_nurbs_surface_point(). Output is a square, row-major
 *  buffer of count by count homogeneous vectors, with orders above the
 *  requested total order or beyond a polynomial degree set to zero.
 *  @return DATAMUNGE_OK or workspace/argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_surface_derivatives(
    int                        degree_u,
    int                        degree_v,
    datamunge_cvec_f64         knots_u,
    datamunge_cvec_f64         knots_v,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    double                     u,
    double                     v,
    void*                      out,
    size_t                     count);

/** @brief Converts homogeneous mixed surface derivatives to Euclidean derivatives (A4.4).
 *  @param homogeneous Borrowed array of homogeneous derivative rows.
 *  @param rows Number of source rows. A missing input contributes zero.
 *  @param out Writable square count by count buffer in datamunge_cad_Vec3d layout.
 *  @param count Highest total derivative order plus one.
 */
DATAMUNGE_C_API void datamunge_cad_nurbs_rational_surface_derivatives(
    const datamunge_cad_NurbsControl* homogeneous,
    size_t                            rows,
    void*                             out,
    size_t                            count);

/** @brief Reduces the surface to a curve by fixing one parameter.
 *  @param degree Spline degree of the fixed direction.
 *  @param knots Knots of the fixed direction.
 *  @param control Homogeneous surface points arranged as count_u rows of count_v points.
 *  @param count_u Surface control count along u.
 *  @param count_v Surface control count along v.
 *  @param fix_u Nonzero fixes u, otherwise fixes v.
 *  @param parameter Parameter to hold fixed.
 *  @param out Writable buffer for all controls of the remaining direction.
 *  @param found Receives zero for an absent span or one when output was written.
 *  @return DATAMUNGE_OK or workspace/argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_surface_iso_controls(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    int                        fix_u,
    double                     parameter,
    void*                      out,
    int*                       found);

/** @brief Owned knots and homogeneous controls produced by a spline edit. */
typedef struct datamunge_cad_NurbsEdit {
  double*              knots;         /**< Knot vector. */
  size_t               knot_count;    /**< Knot count. */
  datamunge_cad_Vec4d* control;       /**< Homogeneous control points. */
  size_t               control_count; /**< Control point count, or zero for an unchanged result. */
} datamunge_cad_NurbsEdit;

/** @brief Releases an edit result and clears its members. */
DATAMUNGE_C_API void datamunge_cad_nurbs_edit_free(datamunge_cad_NurbsEdit* edit);

/** @brief Inserts a knot up to the degree's multiplicity limit (A5.1).
 *
 *  Edits borrow a well-formed knot vector and control array. On success
 *  the output receives fresh storage or an empty edit for a no-op. On
 *  failure the output is untouched. Release a previous result with
 *  datamunge_cad_nurbs_edit_free() before reusing its storage.
 *  @param degree Spline degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param u Knot to insert, inside the evaluated domain.
 *  @param multiplicity Maximum number of new copies.
 *  @param out Receives the edited representation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or
 * DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double knots[] = {0., 0., 1., 1.};
 *  datamunge_cad_Vec4d points[] = {{0., 0., 0., 1.}, {2., 0., 0., 1.}};
 *  datamunge_cad_NurbsEdit edit = {0};
 *  datamunge_cad_nurbs_insert_knot(1, datamunge_cvec_f64_of(knots, 4),
 *                                (datamunge_cad_NurbsControl){points, 2}, .5, 1, &edit);
 *  // edit.control_count is 3 and edit.control[1].x is 1.
 *  datamunge_cad_nurbs_edit_free(&edit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_insert_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    int                        multiplicity,
    datamunge_cad_NurbsEdit*   out);

/** @brief Inserts an unordered collection of knots in one pass (A5.4).
 *  @param degree Spline degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param additions New knots in the evaluated domain.
 *  @param out Receives the edited representation.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_refine_knots(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cvec_f64         additions,
    datamunge_cad_NurbsEdit*   out);

/** @brief Removes interior knots only while both reconstructions agree within tolerance (A5.8).
 *  @param degree Spline degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param u Knot to remove.
 *  @param times Maximum number of removals.
 *  @param tolerance Maximum four-dimensional control discrepancy.
 *  @param removed Receives the number of knots removed on success.
 *  @param out Receives the edited representation.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_remove_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    int                        times,
    double                     tolerance,
    int*                       removed,
    datamunge_cad_NurbsEdit*   out);

/** @brief Raises the degree of a spline with a clamped right endpoint (A5.9).
 *  @param degree Original degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param times Degree increase. The new degree must be at most 40.
 *  @param out Receives the edited representation.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_elevate_degree(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        times,
    datamunge_cad_NurbsEdit*   out);

/** @brief Splits a spline strictly inside its domain into two clamped pieces.
 *  @param degree Spline degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param u Interior split parameter.
 *  @param left Receives the first piece.
 *  @param right Receives the second piece in separate storage.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_split_curve(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    double                     u,
    datamunge_cad_NurbsEdit*   left,
    datamunge_cad_NurbsEdit*   right);

/** @brief Reflects the knots about their midpoint and reverses the controls in place.
 *  @param knots Writable knots.
 *  @param control Writable array in datamunge_cad_Vec4d byte layout.
 *  @param count Number of control points.
 */
DATAMUNGE_C_API void
datamunge_cad_nurbs_reverse_curve(datamunge_vec_f64 knots, void* control, size_t count);

/** @brief Owned Bézier decomposition with packed degree + 1 controls per segment. */
typedef struct datamunge_cad_NurbsBezier {
  datamunge_cad_Vec4d* controls;         /**< Packed segments in parameter order. */
  double*              breakpoints;      /**< Boundaries in the curve's parameter space. */
  size_t               segment_count;    /**< Number of segments. */
  size_t               breakpoint_count; /**< Number of boundaries. */
} datamunge_cad_NurbsBezier;

/** @brief Releases a Bézier decomposition and clears its members. */
DATAMUNGE_C_API void datamunge_cad_nurbs_bezier_free(datamunge_cad_NurbsBezier* decomposition);

/** @brief Decomposes a spline with a clamped right endpoint into Bézier spans (A5.6).
 *  @param degree Spline and output Bézier degree.
 *  @param knots Current knots.
 *  @param control Current homogeneous controls.
 *  @param out Receives an owned decomposition on success.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_decompose_curve(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    datamunge_cad_NurbsBezier* out);

/** @brief Inserts a knot along one direction of a rectangular control grid (A5.3).
 *  @param degree Spline degree along the direction of insertion.
 *  @param knots Knots in the insertion direction.
 *  @param control Homogeneous controls in rows of count_v points.
 *  @param count_u Number of rows.
 *  @param count_v Number of columns.
 *  @param in_u Nonzero inserts along u, otherwise inserts along v.
 *  @param u Knot to insert.
 *  @param multiplicity Maximum number of insertions.
 *  @param out Receives the selected knot vector and full updated grid.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot().
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_insert_surface_knot(
    int                        degree,
    datamunge_cvec_f64         knots,
    datamunge_cad_NurbsControl control,
    int                        count_u,
    int                        count_v,
    int                        in_u,
    double                     u,
    int                        multiplicity,
    datamunge_cad_NurbsEdit*   out);

/** @brief Parameter spacing for spline interpolation and approximation. */
typedef enum datamunge_cad_NurbsParameterization {
  DATAMUNGE_CAD_NURBS_UNIFORM,    /**< Equal spacing. */
  DATAMUNGE_CAD_NURBS_CHORD,      /**< Proportional to chord lengths. */
  DATAMUNGE_CAD_NURBS_CENTRIPETAL /**< Proportional to square roots of chord lengths. */
} datamunge_cad_NurbsParameterization;

/** @brief Assigns parameters to samples in [0,1].
 *  @param points Packed datamunge_cad_Vec3d samples matching the output extent.
 *  @param kind Spacing rule. Identical samples fall back to uniform spacing.
 *  @param out Writable parameter vector disjoint from the sample buffer.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for missing storage.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_parameters(
    const void*                         points,
    datamunge_cad_NurbsParameterization kind,
    datamunge_vec_f64                   out);

/** @brief Fits a homogeneous spline through weighted samples by banded elimination (A9.1).
 *  @param points Homogeneous sample points in parameter order.
 *  @param degree Spline degree.
 *  @param parameters Sample parameters, typically increasing from zero to one.
 *  @param out Receives the fitted knots and controls on success.
 *  @return Status codes as in datamunge_cad_nurbs_insert_knot(), including
 *  DATAMUNGE_INVALID_ARGUMENT when the collocation matrix is singular.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_interpolate_homogeneous(
    datamunge_cad_NurbsControl points,
    int                        degree,
    datamunge_cvec_f64         parameters,
    datamunge_cad_NurbsEdit*   out);

/** @brief Interpolates Cartesian points, using a weight of one per sample.
 *  @param points Packed datamunge_cad_Vec3d samples matching the parameter count.
 *  @param degree Spline degree.
 *  @param parameters Sample parameters.
 *  @param out Receives the fitted spline.
 *  @return Status codes as in datamunge_cad_nurbs_interpolate_homogeneous().
 *  @par Example
 *  @code
 *  datamunge_cad_Vec3d samples[] = {{0., 0., 0.}, {1., 1., 0.}, {2., 0., 0.}};
 *  double parameters[] = {0., .5, 1.};
 *  datamunge_cad_NurbsEdit fit = {0};
 *  datamunge_cad_nurbs_interpolate_curve(samples, 2, datamunge_cvec_f64_of(parameters, 3), &fit);
 *  // fit.control_count is 3 and fit.control[1].y is 2.
 *  datamunge_cad_nurbs_edit_free(&fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_interpolate_curve(
    const void*              points,
    int                      degree,
    datamunge_cvec_f64       parameters,
    datamunge_cad_NurbsEdit* out);

/** @brief Approximates Cartesian points with an endpoint-constrained least-squares spline (A9.6).
 *  @param points Packed datamunge_cad_Vec3d samples.
 *  @param count Sample count.
 *  @param degree Spline degree.
 *  @param control_count Requested control point count.
 *  @param kind Parameter spacing.
 *  @param fitted Receives one for a fit or zero for a rank-deficient system.
 *  @param out Receives the fitted spline, or just endpoint-initialized
 *  controls when the system is rank-deficient. Free either result with
 *  datamunge_cad_nurbs_edit_free().
 *  @return DATAMUNGE_OK for a completed calculation, or workspace/argument error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_nurbs_approximate_curve(
    const void*                         points,
    size_t                              count,
    int                                 degree,
    int                                 control_count,
    datamunge_cad_NurbsParameterization kind,
    int*                                fitted,
    datamunge_cad_NurbsEdit*            out);

DATAMUNGE_C_END
#endif
