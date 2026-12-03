/** @file graham_analysis.h
 *  @brief Twenty-point Graham scan fixture and an equal-scale hull plot written into a plot
 *         builder.
 *
 *  C++: datamunge/geometry/graham_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_GRAHAM_ANALYSIS_H
#define DATAMUNGE_GEOMETRY_GRAHAM_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of points of the demo cloud. */
#define DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS 20

/** @brief Copies the fixed twenty-point demo cloud (historical order).
 *  @param out Receives DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS points. */
DATAMUNGE_C_API void datamunge_geometry_graham_demo_points(datamunge_geometry_Point2D* out);

/** @brief Draws the points and a supplied hull on equal coordinate scales: a filled polygon
 *         (3+ hull points) or a "hull segment" line (2), "input points", "hull vertices",
 *         850 x 850 px, margins (95, 35, 60, 70), square limits 0.75 x span around the centre.
 *  @param p Builder (normally an empty plot).
 *  @param points The cloud.  @param n Its size.
 *  @param hull The hull vertices.  @param nhull Their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Graham plot needs points", "Graham plot
 *          needs finite points", "Graham plot needs finite hull", "Graham plot span is not
 *          representable"); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_graham_hull_plot(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_geometry_Point2D* points,
                                                                     size_t n,
                                                                     const datamunge_geometry_Point2D* hull,
                                                                     size_t nhull);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_GRAHAM_ANALYSIS_H */
