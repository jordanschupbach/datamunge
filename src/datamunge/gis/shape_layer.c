/** @file shape_layer.c
 *  @brief Shapefile layer path handling, count checks and map plots. */
#include <datamunge/gis/shape_layer.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/shoelace.h>

#include <ctype.h>
#include <string.h>

size_t datamunge_gis_shape_layer_base_length(datamunge_text path) {
  static const char* const extensions[2] = {".shp", ".dbf"};
  for (int e = 0; e < 2; ++e) {
    const size_t length = strlen(extensions[e]);
    if (path.size < length) continue;
    int same = 1;
    for (size_t i = 0; i < length && same; ++i) {
      const unsigned char c = (unsigned char)path.data[path.size - length + i];
      same = tolower(c) == extensions[e][i];
    }
    if (same) return path.size - length;
  }
  return path.size;
}

datamunge_status datamunge_gis_shape_layer_check_counts(size_t shapes, size_t rows, datamunge_text path) {
  if (rows != shapes)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "ShapeLayer::read: shape count (%zu) does not match attribute row count (%zu) for '%.*s'",
                           shapes, rows, (int)path.size, path.data);
  return DATAMUNGE_OK;
}

/** @brief Reject empty or repeated names before checking the number of layer rows. */
static datamunge_status validate_attribute_names(const datamunge_gis_DbfTable* table) {
  for (size_t i = 0; i < table->column_count; ++i) {
    const datamunge_gis_DbfColumn* column = &table->columns[i];
    if (!column->name_size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame column names must be non-empty");
    for (size_t j = 0; j < i; ++j) {
      const datamunge_gis_DbfColumn* prior = &table->columns[j];
      if (column->name_size == prior->name_size &&
          memcmp(column->name, prior->name, column->name_size) == 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DataFrame::add_column duplicate column: %s", column->name);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_gis_ShapeLayer_read(datamunge_text path, datamunge_gis_ShapeLayer* out) {
  if (!out || (path.size && !path.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ShapeLayer::read: missing path or output");
  if (!path.data) path = datamunge_text_of("");
  char* base = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(datamunge_text_n(path.data, datamunge_gis_shape_layer_base_length(path)), &base));
  datamunge_gis_ShapeLayer layer = {0};
  datamunge_status status = datamunge_gis_read_shp(base, &layer.geometry);
  if (status == DATAMUNGE_OK) status = datamunge_gis_read_dbf(base, &layer.attributes);
  datamunge_free(base);
  if (status == DATAMUNGE_OK) status = validate_attribute_names(&layer.attributes);
  if (status == DATAMUNGE_OK) {
    if (!layer.attributes.column_count) layer.attributes.rows = 0;
    status = datamunge_gis_shape_layer_check_counts(layer.geometry.shape_count, layer.attributes.rows, path);
  }
  if (status == DATAMUNGE_OK) *out = layer;
  else datamunge_gis_ShapeLayer_free(&layer);
  return status;
}

void datamunge_gis_ShapeLayer_free(datamunge_gis_ShapeLayer* layer) {
  if (!layer) return;
  datamunge_gis_ShapefileData_free(&layer->geometry);
  datamunge_gis_DbfTable_free(&layer->attributes);
}

/** @brief A ring: first point and length. */
typedef struct Ring {
  const datamunge_geometry_Point2D* points; /**< First point. */
  size_t size;                              /**< Point count. */
} Ring;

/** @brief Splits points into the x/y buffers. */
static void split(const datamunge_geometry_Point2D* pts, size_t n, double* x, double* y) {
  for (size_t i = 0; i < n; ++i) {
    x[i] = pts[i].x;
    y[i] = pts[i].y;
  }
}

datamunge_status datamunge_gis_ShapeLayer_plot(datamunge_plot_PlotBuilder* p, const datamunge_gis_ShapefileShape* shapes,
                                               size_t n, datamunge_geometry_BoundingBox bounds,
                                               datamunge_plot_RGB fill_color, datamunge_plot_RGB border_color,
                                               size_t width, size_t height) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  datamunge_plot_PlotSettings_set_size(settings, width, height);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  if (n) {
    double x_min = bounds.min.x, x_max = bounds.max.x, y_min = bounds.min.y, y_max = bounds.max.y;
    const double dw = x_max - x_min, dh = y_max - y_min;
    const double data_w = dw < 1e-9 ? 1e-9 : dw; /* std::max(dw, 1e-9) */
    const double data_h = dh < 1e-9 ? 1e-9 : dh;
    const double canvas_aspect = (double)width / (double)height;
    if (data_w / data_h > canvas_aspect) {
      const double target_h = data_w / canvas_aspect;
      const double pad = (target_h - data_h) / 2.0;
      y_min -= pad;
      y_max += pad;
    } else {
      const double target_w = data_h * canvas_aspect;
      const double pad = (target_w - data_w) / 2.0;
      x_min -= pad;
      x_max += pad;
    }
    const double margin_x = (x_max - x_min) * 0.05, margin_y = (y_max - y_min) * 0.05;
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x_min - margin_x, x_max + margin_x));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, y_min - margin_y, y_max + margin_y));
  }
  /* Size the buffers: every ring or point list fits in the largest one. */
  size_t most = 1, rings = 1;
  for (size_t s = 0; s < n; ++s) {
    if (shapes[s].point_count > most) most = shapes[s].point_count;
    for (size_t k = 0; k < shapes[s].part_count; ++k)
      if (shapes[s].part_sizes[k] > most) most = shapes[s].part_sizes[k];
    rings += shapes[s].part_count;
  }
  double* x = (double*)datamunge_alloc(2 * most * sizeof(double));
  Ring* outer = (Ring*)datamunge_alloc(rings * sizeof(Ring));
  Ring* holes = (Ring*)datamunge_alloc(rings * sizeof(Ring));
  datamunge_status st = DATAMUNGE_OK;
  size_t nouter = 0, nholes = 0;
  if (!x || !outer || !holes) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  {
    double* y = x + most;
    const datamunge_geometry_ShoelaceOptions area_options = {1000000, 1000000};
    for (size_t s = 0; s < n && st == DATAMUNGE_OK; ++s) {
      const datamunge_gis_ShapefileShape* shape = &shapes[s];
      switch (shape->type) {
        case DATAMUNGE_GIS_SHAPE_POLYGON: {
          size_t offset = 0;
          for (size_t k = 0; k < shape->part_count && st == DATAMUNGE_OK; ++k) {
            const Ring ring = {shape->part_points + offset, shape->part_sizes[k]};
            offset += shape->part_sizes[k];
            if (ring.size < 3) continue;
            datamunge_geometry_ShoelaceRun run;
            memset(&run, 0, sizeof run);
            st = datamunge_geometry_shoelace_run(ring.points, ring.size, &area_options, 0, &run);
            datamunge_free(run.edges);
            if (st != DATAMUNGE_OK) break;
            if (run.signed_area < 0.0)
              outer[nouter++] = ring;
            else
              holes[nholes++] = ring;
          }
          break;
        }
        case DATAMUNGE_GIS_SHAPE_POLYLINE: {
          size_t offset = 0;
          for (size_t k = 0; k < shape->part_count && st == DATAMUNGE_OK; ++k) {
            const size_t m = shape->part_sizes[k];
            split(shape->part_points + offset, m, x, y);
            offset += m;
            st = datamunge_plot_line(p, x, m, y, m, datamunge_text_of(""), border_color, 2.0);
          }
          break;
        }
        case DATAMUNGE_GIS_SHAPE_POINT:
        case DATAMUNGE_GIS_SHAPE_MULTIPOINT:
          split(shape->points, shape->point_count, x, y);
          st = datamunge_plot_points(p, x, shape->point_count, y, shape->point_count, datamunge_text_of(""),
                                     fill_color, 4.0);
          break;
        default:
          break;
      }
    }
    const datamunge_plot_RGB background = settings->background;
    for (size_t k = 0; k < nouter && st == DATAMUNGE_OK; ++k) {
      split(outer[k].points, outer[k].size, x, y);
      st = datamunge_plot_polygon(p, x, outer[k].size, y, outer[k].size, fill_color, 1);
    }
    for (size_t k = 0; k < nholes && st == DATAMUNGE_OK; ++k) {
      split(holes[k].points, holes[k].size, x, y);
      st = datamunge_plot_polygon(p, x, holes[k].size, y, holes[k].size, background, 1);
    }
    for (size_t k = 0; k < nouter && st == DATAMUNGE_OK; ++k) {
      split(outer[k].points, outer[k].size, x, y);
      st = datamunge_plot_polygon(p, x, outer[k].size, y, outer[k].size, border_color, 0);
    }
  }
done:
  datamunge_free(x);
  datamunge_free(outer);
  datamunge_free(holes);
  return st;
}
