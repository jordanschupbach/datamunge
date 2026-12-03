/** @file de_boor.h
 *  @brief Validated B-spline span selection, the de Boor recurrence with traces, and curve and
 *         construction plots.
 *
 *  C++: datamunge/geometry/de_boor.hpp wraps this API (DeBoorSpline, DeBoorTrace::plot,
 *  de_boor, de_boor_curve). The C++ class owns its knots and controls and passes them here as a
 *  borrowed datamunge_geometry_DeBoorSpline view.
 *
 *  Reference: C. de Boor (1972), On calculating with B-splines, J. Approximation Theory 6.
 */
#ifndef DATAMUNGE_GEOMETRY_DE_BOOR_H
#define DATAMUNGE_GEOMETRY_DE_BOOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed spline: degree, knots and control points. */
typedef struct datamunge_geometry_DeBoorSpline {
  int degree;                                /**< Polynomial degree p. */
  const double* knots;                       /**< n + p + 1 nondecreasing knots. */
  size_t nknots;                             /**< Knot count. */
  const datamunge_geometry_Point2D* control; /**< n control points. */
  size_t ncontrol;                           /**< Control count n. */
} datamunge_geometry_DeBoorSpline;

/** @brief One recurrence record (layout-identical to C++ DeBoorStep). */
typedef struct datamunge_geometry_DeBoorStep {
  size_t round;                     /**< Round, zero through degree. */
  size_t local_index;               /**< Work index j. */
  size_t control_index;             /**< Original index span - degree + j. */
  double left_knot;                 /**< Lower knot (NaN in round zero). */
  double right_knot;                /**< Upper knot (NaN in round zero). */
  double alpha;                     /**< Right-parent weight (NaN in round zero). */
  datamunge_geometry_Point2D point; /**< Point after the update. */
} datamunge_geometry_DeBoorStep;

/** @brief One evaluation with every step (C++ DeBoorTrace). Release with
 *         datamunge_geometry_DeBoorTrace_free(). */
typedef struct datamunge_geometry_DeBoorTrace {
  int degree;                           /**< Degree. */
  size_t span;                          /**< Active span k. */
  double parameter;                     /**< Evaluated t. */
  datamunge_geometry_Point2D point;     /**< Curve point. */
  datamunge_geometry_DeBoorStep* steps; /**< Initial controls, then the updates (library-allocated). */
  size_t nsteps;                        /**< Number of steps. */
} datamunge_geometry_DeBoorTrace;

/** @brief Validates a spline.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DeBoorSpline: require 0 <= degree < control
 *          count", "DeBoorSpline: knot count must equal control count + degree + 1", "DeBoorSpline:
 *          knots must be finite and nondecreasing", "DeBoorSpline: knot multiplicity exceeds degree
 *          + 1", "DeBoorSpline: require a positive domain and nonempty end spans", "DeBoorSpline:
 *          control coordinates must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_check(const datamunge_geometry_DeBoorSpline* s);

/** @brief Parameter domain [knots[p], knots[n]] of a valid spline. */
DATAMUNGE_C_API void datamunge_geometry_DeBoorSpline_domain(const datamunge_geometry_DeBoorSpline* s, double* lo,
                                                            double* hi);

/** @brief Active span of @p t (the last nonempty span at the right end).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DeBoorSpline: parameter must be finite and
 *          within the domain"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_find_span(const datamunge_geometry_DeBoorSpline* s,
                                                                           double t, size_t* span);

/** @brief Curve point at @p t.
 *  @return As datamunge_geometry_DeBoorSpline_find_span(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_evaluate(const datamunge_geometry_DeBoorSpline* s,
                                                                          double t, datamunge_geometry_Point2D* out);

/** @brief Curve point at @p t with every recurrence step.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_geometry_DeBoorSpline_evaluate(). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_trace(const datamunge_geometry_DeBoorSpline* s,
                                                                       double t, datamunge_geometry_DeBoorTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DeBoorTrace_free(datamunge_geometry_DeBoorTrace* t);

/** @brief @p samples points at equally spaced parameters over the domain.
 *  @param out Receives @p samples points (datamunge_alloc(); release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DeBoorSpline::sample: samples must be at
 *          least two"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_sample(const datamunge_geometry_DeBoorSpline* s,
                                                                        int samples,
                                                                        datamunge_geometry_Point2D** out);

/** @brief Span, first control and point for each parameter.
 *  @param span,first_control,x,y Each receive @p n values.
 *  @return As datamunge_geometry_DeBoorSpline_evaluate(). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_sample_table(
    const datamunge_geometry_DeBoorSpline* s, const double* parameters, size_t n, double* span, double* first_control,
    double* x, double* y);

/** @brief Draws the control polygon and @p samples_per_span points of every nonempty span.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DeBoorSpline::plot_curve: samples per span
 *          must be at least two"); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorSpline_plot_curve(datamunge_plot_PlotBuilder* p,
                                                                            const datamunge_geometry_DeBoorSpline* s,
                                                                            int samples_per_span);

/** @brief Draws a construction: one coloured polyline per round of @p steps.
 *  @param degree,parameter The trace's degree and parameter (title "de Boor construction, t =
 *         <parameter as %f>").
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_DeBoorTrace_plot(datamunge_plot_PlotBuilder* p, int degree,
                                                                     double parameter,
                                                                     const datamunge_geometry_DeBoorStep* steps,
                                                                     size_t nsteps);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_DE_BOOR_H */
