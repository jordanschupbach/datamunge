/** @file shape_layer.h
 *  @brief Shapefile layer helpers: path normalisation, shape/attribute consistency and an
 *         aspect-preserving map plot with ring-classified polygon fills.
 *
 *  C++: datamunge/gis/shape_layer.hpp wraps this API (ShapeLayer::read, ShapeLayer::plot). Shapes
 *  use the datamunge_gis_ShapefileShape layout of datamunge/gis/shapefile.h.
 */
#ifndef DATAMUNGE_GIS_SHAPE_LAYER_H
#define DATAMUNGE_GIS_SHAPE_LAYER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/geometry/bounding_box.h>
#include <datamunge/gis/shapefile.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Own a layer's geometry and its aligned attribute table.
 *  @par Example
 *  @code{.c}
 *  datamunge_gis_ShapeLayer layer = {0};
 *  datamunge_gis_ShapeLayer_free(&layer);
 *  @endcode */
typedef struct datamunge_gis_ShapeLayer {
  datamunge_gis_ShapefileData geometry; /**< Parsed shape geometry and bounds. */
  datamunge_gis_DbfTable attributes; /**< Parsed columns and records in file order. */
} datamunge_gis_ShapeLayer;

/** @brief Load and pair the shapefile geometry and attribute table.
 *  Geometry is read first. Attribute names must be nonempty and unique. A
 *  table with zero columns contributes zero layer rows, as in the C++ API.
 *  @param path Borrowed base path or path with a .shp or .dbf suffix.
 *  @param out Receives the owned layer on success. Release it before reuse.
 *  @return DATAMUNGE_OK or an I/O, format, shape-count, name or allocation error.
 *          On failure out is unchanged.
 *  @par Example
 *  @code{.c}
 *  datamunge_gis_ShapeLayer layer = {0};
 *  if (datamunge_gis_ShapeLayer_read(datamunge_text_of("counties.shp"), &layer) == DATAMUNGE_OK)
 *    datamunge_gis_ShapeLayer_free(&layer);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_gis_ShapeLayer_read(
    datamunge_text path, datamunge_gis_ShapeLayer* out);

/** @brief Release both parts of an owned layer and clear its fields.
 *  @param layer Owned layer, zero-initialized output or NULL. */
DATAMUNGE_C_API void datamunge_gis_ShapeLayer_free(datamunge_gis_ShapeLayer* layer);

/** @brief Length of @p path without a trailing ".shp" or ".dbf" (case-insensitive), so both
 *         files resolve from either name. */
DATAMUNGE_C_API size_t datamunge_gis_shape_layer_base_length(datamunge_text path);

/** @brief Checks that the shape and attribute counts agree.
 *  @param path The path as given (quoted in the message).
 *  @return DATAMUNGE_OK or DATAMUNGE_RUNTIME_ERROR ("ShapeLayer::read: shape count (S) does not
 *          match attribute row count (R) for '<path>'"). */
DATAMUNGE_C_API datamunge_status datamunge_gis_shape_layer_check_counts(size_t shapes, size_t rows,
                                                                        datamunge_text path);

/** @brief Draws a layer: polylines and points in record order, then clockwise (outer) polygon
 *         rings filled, counterclockwise rings (holes) repainted in the background colour, and the
 *         outer rings outlined. Limits pad the bounds to the canvas aspect plus a 5% margin.
 *  @param shapes,n Records (Null records draw nothing).  @param bounds Layer bounds.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; a ring-area error; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_gis_ShapeLayer_plot(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_gis_ShapefileShape* shapes, size_t n,
                                                               datamunge_geometry_BoundingBox bounds,
                                                               datamunge_plot_RGB fill_color,
                                                               datamunge_plot_RGB border_color, size_t width,
                                                               size_t height);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GIS_SHAPE_LAYER_H */
