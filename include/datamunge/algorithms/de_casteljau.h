/** @file de_casteljau.h
 *  @brief Planar Bezier evaluation by the de Casteljau recurrence, with complete interpolation
 *         triangles, subdivision into two control nets and bounded sampling.
 *
 *  C++: datamunge/algorithms/de_casteljau.hpp wraps this API (datamunge::algorithms::de_casteljau_shape,
 *  de_casteljau, de_casteljau_trace, de_casteljau_subdivide, de_casteljau_sample).
 *
 *  References: P. de Casteljau (1985), Formes a poles, Hermes; G. Farin (2002), Curves and Surfaces
 *  for CAGD, 5th ed.
 */
#ifndef DATAMUNGE_ALGORITHMS_DE_CASTELJAU_H
#define DATAMUNGE_ALGORITHMS_DE_CASTELJAU_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Planar point. */
typedef struct datamunge_algorithms_PlanarPoint {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} datamunge_algorithms_PlanarPoint;

/** @brief Interpolation-triangle geometry for m control points (all zero when m = 0). */
typedef struct datamunge_algorithms_DeCasteljauShape {
  size_t control_points;    /**< m. */
  size_t stored_points;     /**< m(m+1)/2, all rows. */
  size_t point_blends;      /**< m(m-1)/2. */
  size_t coordinate_blends; /**< 2*point_blends. */
} datamunge_algorithms_DeCasteljauShape;

/** @brief Every interpolation row. Release with datamunge_algorithms_DeCasteljauTrace_free(). */
typedef struct datamunge_algorithms_DeCasteljauTrace {
  double parameter;                            /**< t. */
  datamunge_algorithms_PlanarPoint point;      /**< Final value ((0,0) for no controls). */
  datamunge_algorithms_DeCasteljauShape shape; /**< Geometry. */
  datamunge_algorithms_PlanarPoint* points;    /**< Rows back to back; row k holds m-k points. */
  size_t* level_offsets;                       /**< level_count+1 offsets into points. */
  size_t level_count;                          /**< Number of rows (m). */
  size_t point_blends;                         /**< Blends performed. */
} datamunge_algorithms_DeCasteljauTrace;

/** @brief Left and right control nets of a split. Release with datamunge_algorithms_BezierSubdivision_free(). */
typedef struct datamunge_algorithms_BezierSubdivision {
  double parameter;                        /**< t in [0,1]. */
  datamunge_algorithms_PlanarPoint* left;  /**< First point of every row (m points). */
  datamunge_algorithms_PlanarPoint* right; /**< Last point of every row, reversed (m points). */
  size_t count;                            /**< m. */
  size_t point_blends;                     /**< Blends performed. */
} datamunge_algorithms_BezierSubdivision;

/** @brief Triangle geometry.
 *  @param control_points m.
 *  @param out Receives the shape.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("de Casteljau triangle dimension overflow",
 *          "de Casteljau count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_de_casteljau_shape(size_t control_points,
                                                                         datamunge_algorithms_DeCasteljauShape* out);

/** @brief Bezier value at @p t ((0,0) for no controls).
 *  @param control Controls.
 *  @param count Number of controls.
 *  @param t Finite parameter.
 *  @param out Receives the point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("de Casteljau parameter must be finite",
 *          "de Casteljau controls must be finite"); DATAMUNGE_OVERFLOW ("de Casteljau nonfinite weighted
 *          blend"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_de_casteljau(const datamunge_algorithms_PlanarPoint* control,
                                                                   size_t count, double t,
                                                                   datamunge_algorithms_PlanarPoint* out);

/** @brief Every interpolation row of one evaluation.
 *  @param control Controls.
 *  @param count Number of controls.
 *  @param t Finite parameter.
 *  @param max_points Cap on stored points; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_de_casteljau(), plus DATAMUNGE_LENGTH_ERROR ("de Casteljau complete
 *          resource cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_de_casteljau_trace(const datamunge_algorithms_PlanarPoint* control,
                                                                         size_t count, double t, size_t max_points,
                                                                         datamunge_algorithms_DeCasteljauTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DeCasteljauTrace_free(datamunge_algorithms_DeCasteljauTrace* trace);

/** @brief Splits the curve at @p t into two control nets.
 *  @param control Controls (nonempty).
 *  @param count Number of controls.
 *  @param t Parameter in [0,1].
 *  @param max_points Cap on 2m; zero disables it.
 *  @param out Receives the nets (zeroed on failure).
 *  @return As datamunge_algorithms_de_casteljau_trace(), plus DATAMUNGE_INVALID_ARGUMENT ("Bezier
 *          subdivision requires controls and a unit parameter"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_de_casteljau_subdivide(
    const datamunge_algorithms_PlanarPoint* control, size_t count, double t, size_t max_points,
    datamunge_algorithms_BezierSubdivision* out);

/** @brief Releases a subdivision and zeroes it (NULL is ignored).
 *  @param split The subdivision. */
DATAMUNGE_C_API void datamunge_algorithms_BezierSubdivision_free(datamunge_algorithms_BezierSubdivision* split);

/** @brief Values at segments+1 parameters from @p first to @p last (both exact, interior by lerp).
 *  @param control Controls.
 *  @param count Number of controls.
 *  @param segments Positive interval count.
 *  @param first First parameter.
 *  @param last Last parameter.
 *  @param max_points Cap on segments+1; zero disables it.
 *  @param max_blends Cap on total blends; zero disables it.
 *  @param out Receives the library-allocated points (release with datamunge_free()).
 *  @param out_count Receives segments+1.
 *  @return As datamunge_algorithms_de_casteljau_trace(), plus DATAMUNGE_INVALID_ARGUMENT ("Bezier sampling
 *          requires finite bounds and positive segments") and DATAMUNGE_LENGTH_ERROR ("Bezier sample count
 *          overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_de_casteljau_sample(const datamunge_algorithms_PlanarPoint* control,
                                                                          size_t count, size_t segments, double first,
                                                                          double last, size_t max_points,
                                                                          size_t max_blends,
                                                                          datamunge_algorithms_PlanarPoint** out,
                                                                          size_t* out_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DE_CASTELJAU_H */
