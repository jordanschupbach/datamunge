/** @file clipped_voronoi.h
 *  @brief Bounded Voronoi cells by pairwise bisector half-plane clipping, with clip snapshots,
 *         plots and the seeded example sites.
 *
 *  C++: datamunge/geometry/clipped_voronoi.hpp wraps this API (clipped_voronoi,
 *  clipped_voronoi_plot, voronoi_example_sites). Polygons are stored as one vertex pool plus
 *  per-polygon offsets.
 *
 *  Reference: I. E. Sutherland and G. W. Hodgman (1974), Reentrant polygon clipping, CACM 17(1).
 */
#ifndef DATAMUNGE_GEOMETRY_CLIPPED_VORONOI_H
#define DATAMUNGE_GEOMETRY_CLIPPED_VORONOI_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Clipping viewport (C++ VoronoiBox). */
typedef struct datamunge_geometry_VoronoiBox {
  double xmin; /**< Left boundary. */
  double xmax; /**< Right boundary. */
  double ymin; /**< Bottom boundary. */
  double ymax; /**< Top boundary. */
} datamunge_geometry_VoronoiBox;

/** @brief One clip snapshot (C++ VoronoiClipStep; vertices in the step pool). */
typedef struct datamunge_geometry_VoronoiClipStep {
  size_t site;       /**< Owning site. */
  size_t competitor; /**< Competing site. */
  size_t first;      /**< First vertex in step_points. */
  size_t count;      /**< Vertex count (zero allowed). */
} datamunge_geometry_VoronoiClipStep;

/** @brief All cells and the first snapshots (C++ ClippedVoronoi without the site/box copies).
 *  Release with datamunge_geometry_ClippedVoronoi_free(). */
typedef struct datamunge_geometry_ClippedVoronoi {
  datamunge_geometry_Point2D* cell_points;  /**< Vertex pool of the cells. */
  size_t* cell_offsets;                     /**< ncells + 1 offsets into cell_points. */
  size_t ncells;                            /**< One cell per site. */
  datamunge_geometry_VoronoiClipStep* steps; /**< Snapshots. */
  size_t nsteps;                            /**< Number of snapshots. */
  datamunge_geometry_Point2D* step_points;  /**< Vertex pool of the snapshots. */
  size_t halfplanes;                        /**< Competitor half-planes processed. */
  size_t edge_tests;                        /**< Polygon-edge clipping decisions. */
} datamunge_geometry_ClippedVoronoi;

/** @brief Clips the box against every competitor bisector for each site.
 *  @param sites Distinct finite sites (|coordinate| <= 1e100, at most 1000).  @param n Their number.
 *  @param box Finite viewport.  @param max_records Number of snapshots to keep.
 *  @param out Receives the cells (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Voronoi bounds", "Voronoi viewport", "Voronoi
 *          point", "Voronoi duplicate"); DATAMUNGE_LENGTH_ERROR ("Voronoi sites", "Voronoi edge
 *          tests", "Voronoi capture vertices"); DATAMUNGE_OVERFLOW ("Voronoi intersection");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_clipped_voronoi(const datamunge_geometry_Point2D* sites, size_t n,
                                                                    datamunge_geometry_VoronoiBox box,
                                                                    size_t max_records,
                                                                    datamunge_geometry_ClippedVoronoi* out);

/** @brief Releases a result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_ClippedVoronoi_free(datamunge_geometry_ClippedVoronoi* v);

/** @brief Draws the cells (outlines), the sites and an equal-span square viewport.
 *  @param cell_points,cell_offsets,ncells Cells as a vertex pool with ncells + 1 offsets.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or a builder error (no sites: "points: series must
 *          not be empty"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_clipped_voronoi_plot(
    datamunge_plot_PlotBuilder* p, const datamunge_geometry_Point2D* sites, size_t nsites,
    datamunge_geometry_VoronoiBox box, const datamunge_geometry_Point2D* cell_points, const size_t* cell_offsets,
    size_t ncells);

/** @brief The 24 seeded example sites, uniform on [1, 9)^2 from MT19937(1234567).
 *  @param out Receives 24 points. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_voronoi_example_sites(datamunge_geometry_Point2D out[24]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_CLIPPED_VORONOI_H */
