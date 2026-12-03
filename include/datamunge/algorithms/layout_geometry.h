/** @file layout_geometry.h
 *  @brief Planar point and disk records shared by graph layouts and polygon rasterization.
 *
 *  Plain data only (no functions): the C structs have the field order and layout of the C++
 *  records, so C ports of layout units can exchange them without conversion. Units follow the
 *  producer; nothing is validated.
 *
 *  C++: datamunge/algorithms/layout_geometry.hpp (datamunge::algorithms::Point2D, Circle2D).
 */
#ifndef DATAMUNGE_ALGORITHMS_LAYOUT_GEOMETRY_H
#define DATAMUNGE_ALGORITHMS_LAYOUT_GEOMETRY_H

#include <datamunge/base/export.h>

DATAMUNGE_C_BEGIN

/** @brief Planar coordinates (C++ Point2D; operator[] 0 selects x, any other index y). */
typedef struct datamunge_algorithms_Point2D {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} datamunge_algorithms_Point2D;

/** @brief Planar disk (C++ Circle2D; C++ defaults are centre (0,0) and radius 1). */
typedef struct datamunge_algorithms_Circle2D {
  datamunge_algorithms_Point2D center; /**< Centre. */
  double radius;                       /**< Radius in the same units (not validated). */
} datamunge_algorithms_Circle2D;

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LAYOUT_GEOMETRY_H */
