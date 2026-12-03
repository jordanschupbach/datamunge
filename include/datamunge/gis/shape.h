/** @file shape.h
 *  @brief Shapefile shape-type codes supported by the gis module, and their names.
 *
 *  C++: datamunge/gis/shape.hpp wraps this API (ShapeType and to_string()); the owning
 *  C++ Shape record (vectors of points and parts) has no C counterpart yet.
 */
#ifndef DATAMUNGE_GIS_SHAPE_H
#define DATAMUNGE_GIS_SHAPE_H

#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Supported shape types (values match C++ ShapeType). */
typedef enum datamunge_gis_ShapeType {
  DATAMUNGE_GIS_SHAPE_NULL = 0,       /**< Null shape. */
  DATAMUNGE_GIS_SHAPE_POINT = 1,      /**< One point. */
  DATAMUNGE_GIS_SHAPE_POLYLINE = 2,   /**< One or more lines. */
  DATAMUNGE_GIS_SHAPE_POLYGON = 3,    /**< One or more rings. */
  DATAMUNGE_GIS_SHAPE_MULTIPOINT = 4  /**< Several points. */
} datamunge_gis_ShapeType;

/** @brief Lower-case name of @p type ("point", "polyline", "polygon", "multipoint"; "null" otherwise).
 *  @return A static NUL-terminated string. */
DATAMUNGE_C_INLINE const char* datamunge_gis_ShapeType_to_string(datamunge_gis_ShapeType type) {
  switch (type) {
    case DATAMUNGE_GIS_SHAPE_POINT: return "point";
    case DATAMUNGE_GIS_SHAPE_POLYLINE: return "polyline";
    case DATAMUNGE_GIS_SHAPE_POLYGON: return "polygon";
    case DATAMUNGE_GIS_SHAPE_MULTIPOINT: return "multipoint";
    default: return "null";
  }
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_GIS_SHAPE_H */
