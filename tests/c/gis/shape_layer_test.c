/** @file shape_layer_test.c
 *  @brief C tests for gis/shape_layer.h. */
#include "../check.h"

#include <datamunge/base/status.h>
#include <datamunge/gis/shape_layer.h>

int main(void) {
  CHECK(datamunge_gis_shape_layer_base_length(datamunge_text_of("a/counties.SHP")) == 10);
  CHECK(datamunge_gis_shape_layer_base_length(datamunge_text_of("a/counties.dbf")) == 10);
  CHECK(datamunge_gis_shape_layer_base_length(datamunge_text_of("a/counties")) == 10);
  CHECK(datamunge_gis_shape_layer_base_length(datamunge_text_of(".sh")) == 3);
  CHECK_OK(datamunge_gis_shape_layer_check_counts(3, 3, datamunge_text_of("x")));
  CHECK_STATUS(datamunge_gis_shape_layer_check_counts(2, 3, datamunge_text_of("x.shp")), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(),
            "ShapeLayer::read: shape count (2) does not match attribute row count (3) for 'x.shp'");

  /* Clockwise square with a counterclockwise hole, a polyline and a point. */
  datamunge_geometry_Point2D rings[10] = {{0, 0}, {0, 10}, {10, 10}, {10, 0}, {0, 0},
                                          {3, 3}, {4, 3},  {4, 4},   {3, 4},  {3, 3}};
  size_t ring_sizes[2] = {5, 5};
  datamunge_geometry_Point2D line[2] = {{0, 0}, {10, 10}};
  size_t line_size[1] = {2};
  datamunge_geometry_Point2D point[1] = {{5, 5}};
  const datamunge_geometry_BoundingBox none = {{0, 0}, {0, 0}};
  const datamunge_gis_ShapefileShape shapes[3] = {
      {DATAMUNGE_GIS_SHAPE_POLYGON, NULL, 0, rings, ring_sizes, 2, none},
      {DATAMUNGE_GIS_SHAPE_POLYLINE, NULL, 0, line, line_size, 1, none},
      {DATAMUNGE_GIS_SHAPE_POINT, point, 1, NULL, NULL, 0, none}};
  const datamunge_geometry_BoundingBox bounds = {{0, 0}, {10, 5}};
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  const datamunge_plot_RGB fill = {148, 163, 184, 1.0}, border = {51, 65, 85, 1.0};
  CHECK_OK(datamunge_gis_ShapeLayer_plot(&b, shapes, 3, bounds, fill, border, 800, 400));
  datamunge_plot_RPlot_view(rp, &v);
  /* line, point, outer fill, hole repaint, outer border */
  CHECK(v.n_series == 5);
  CHECK(v.settings->width == 800 && v.settings->height == 400);
  CHECK_NEAR(v.settings->x_min, -0.5, 1e-12); /* 10 x 5 already matches 2:1; 5% margin */
  CHECK_NEAR(v.settings->y_max, 5.25, 1e-12);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
