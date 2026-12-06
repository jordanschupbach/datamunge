/** @file ggplot_paths.c
 *  @brief Builds ordered lines, areas and ribbons on the native plot builder.
 */
#include <datamunge/plot/ggplot_paths.h>

#include "detail/ggplot_path.h"

#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Orders numbers first and NaNs last, retaining the input order of ties. */
static inline bool before(double a, double b) {
  return a < b || (isnan(b) && !isnan(a));
}

/** @brief Stably orders row ids using the single numeric abscissa as the key. */
static void sort_x(const double* x, size_t* rows, size_t* scratch, size_t n) {
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const size_t item = rows[i];
      const double key = x[item];
      size_t j = i;
      while (j && before(key, x[rows[j - 1]])) {
        rows[j] = rows[j - 1];
        --j;
      }
      rows[j] = item;
    }
    return;
  }
  const size_t middle = n / 2;
  sort_x(x, rows, scratch, middle);
  sort_x(x, rows + middle, scratch, n - middle);
  if (!before(x[rows[middle]], x[rows[middle - 1]])) return;
  size_t a = 0, b = middle, next = 0;
  while (a < middle && b < n) scratch[next++] = before(x[rows[b]], x[rows[a]]) ? rows[b++] : rows[a++];
  while (a < middle) scratch[next++] = rows[a++];
  while (b < n) scratch[next++] = rows[b++];
  memcpy(rows, scratch, n * sizeof(*rows));
}

/** @brief Populates the cached order when this path uses a different column or extent. */
static datamunge_status order_path(Path path, PathOrder* order) {
  if (order->rows && order->x == path.x && order->count == path.count) return DATAMUNGE_OK;
  size_t* rows = datamunge_alloc(2 * path.count * sizeof(*rows));
  if (!rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate ggplot path order");
  datamunge_free(order->rows);
  *order = (PathOrder){path.x,path.count,rows};
  for (size_t i = 0; i < path.count; ++i) rows[i] = i;
  sort_x(path.x, rows, rows + path.count, path.count);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_gg_draw_path(datamunge_plot_PlotBuilder* plot, Path path, Shape shape, PathOrder* cache) {
  const size_t n = path.count;
  if (!plot || (n && (!path.x || !path.y || (shape == RIBBON && !path.upper))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ggplot: missing plot or coordinates");
  if (!n) return datamunge_plot_require_xy(0, 0, shape == LINE ? "RPlot::line" : "RPlot::polygon");
  if (n > SIZE_MAX / sizeof(double) / 4 || n > SIZE_MAX / sizeof(size_t) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ggplot: too many path coordinates");
  const size_t length = shape == LINE ? n : shape == AREA ? n + 2 : 2 * n;
  double* x = datamunge_alloc(2 * length * sizeof(*x));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate ggplot path");
  PathOrder local = {0};
  PathOrder* order = cache ? cache : &local;
  const datamunge_status sorted = order_path(path, order);
  if (sorted != DATAMUNGE_OK) {
    datamunge_free(x);
    return sorted;
  }
  double* y = x + length;
  const size_t first = shape == AREA;
  for (size_t i = 0; i < n; ++i) {
    const size_t row = order->rows[i];
    x[first + i] = path.x[row];
    y[first + i] = shape == RIBBON ? path.upper[row] : path.y[row];
    if (shape == RIBBON) {
      x[length - 1 - i] = x[i];
      y[length - 1 - i] = path.y[row];
    }
  }
  if (shape == AREA) {
    x[0] = x[1];
    x[length - 1] = x[length - 2];
    y[0] = y[length - 1] = 0;
  }
  const datamunge_status status = shape == LINE
      ? datamunge_plot_line(plot, x, length, y, length, path.label, path.color, path.width)
      : datamunge_plot_polygon(plot, x, length, y, length, path.color, true);
  datamunge_free(x);
  datamunge_free(local.rows);
  return status;
}

datamunge_status datamunge_plot_gg_line(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t count,
    datamunge_text label, datamunge_plot_RGB color, double width) {
  return datamunge_plot_gg_draw_path(plot, (Path){x,y,NULL,count,label,color,width}, LINE, NULL);
}

datamunge_status datamunge_plot_gg_area(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t count,
    datamunge_plot_RGB color) {
  return datamunge_plot_gg_draw_path(plot, (Path){x,y,NULL,count,{0},color,0}, AREA, NULL);
}

datamunge_status datamunge_plot_gg_ribbon(datamunge_plot_PlotBuilder* plot, const double* x, const double* lower,
    const double* upper, size_t count, datamunge_plot_RGB color) {
  return datamunge_plot_gg_draw_path(plot, (Path){x,lower,upper,count,{0},color,0}, RIBBON, NULL);
}
