/** @file shape_test.c
 *  @brief C tests for datamunge/gis/shape.h. */
#include "../check.h"

#include <datamunge/gis/shape.h>

int main(void) {
  CHECK_STR(datamunge_gis_ShapeType_to_string(DATAMUNGE_GIS_SHAPE_NULL), "null");
  CHECK_STR(datamunge_gis_ShapeType_to_string(DATAMUNGE_GIS_SHAPE_POINT), "point");
  CHECK_STR(datamunge_gis_ShapeType_to_string(DATAMUNGE_GIS_SHAPE_POLYLINE), "polyline");
  CHECK_STR(datamunge_gis_ShapeType_to_string(DATAMUNGE_GIS_SHAPE_POLYGON), "polygon");
  CHECK_STR(datamunge_gis_ShapeType_to_string(DATAMUNGE_GIS_SHAPE_MULTIPOINT), "multipoint");
  CHECK_STR(datamunge_gis_ShapeType_to_string((datamunge_gis_ShapeType)99), "null");
  return check_finish();
}
