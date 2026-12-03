/** @file kdtree_analysis.h
 *  @brief Seeded uniform KD-tree demo cloud and a nearest-query visit plot written into a plot
 *         builder.
 *
 *  C++: datamunge/geometry/kdtree_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_KDTREE_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_KDTREE_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/kdtree.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Draws @p n points with x then y each uniform on [0, 20) (datamunge_random_uniform over
 *         a MersenneTwister32 seeded with @p seed).
 *  @param n Number of points.  @param seed Engine seed.
 *  @param max_points Policy ceiling on @p n; 0 disables it.
 *  @param out Receives the points (NULL when @p n is 0), released with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("KD complete fixture ceiling") when @p n
 *          exceeds the ceiling or the addressable size; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_kd_demo_points(size_t n, uint32_t seed, size_t max_points,
                                                                   datamunge_geometry_Point2D** out);

/** @brief Draws the stored points, the visited points, the selected nearest point and the
 *         query on equal coordinate scales (850 x 850 px, margins (95, 35, 60, 70), square
 *         limits 0.65 x span around the centre).
 *  @param p Builder (normally an empty plot).
 *  @param trace Borrowed trace (query, points, original_index and probes are read).
 *  @param max_points Display ceiling on the point count; 0 disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("KD complete display ceiling");
 *          DATAMUNGE_INVALID_ARGUMENT ("KD display result", "KD display query", "KD display
 *          finite points", "KD display probe identity", "KD display span", "KD padded display
 *          span"); DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_kd_trace_plot(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_geometry_KDNearestTrace* trace,
                                                                  size_t max_points);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_KDTREE_ANALYSIS_H */
