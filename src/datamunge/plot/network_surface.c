/** @file network_surface.c
 *  @brief Native probability surface sampling and clipped hidden-unit boundaries.
 */
#include <datamunge/plot/network_surface.h>

#include "detail/sample_range.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <string.h>

/** @brief Retains the first occurrence of each in-range intersection. */
static void add_hit(const double box[4], double x, double y, double hits[4][2], size_t* count) {
  const double ex = 1e-12 * (box[1] - box[0] + 1), ey = 1e-12 * (box[3] - box[2] + 1);
  if (x < box[0] - ex || x > box[1] + ex || y < box[2] - ey || y > box[3] + ey) return;
  for (size_t i = 0; i < *count; ++i)
    if (fabs(hits[i][0] - x) <= ex && fabs(hits[i][1] - y) <= ey) return;
  hits[*count][0] = x;
  hits[*count][1] = y;
  ++*count;
}

bool datamunge_plot_clip_line_to_box(double a, double b, double c, const double box[4], double segment[4]) {
  if (a == 0.0 && b == 0.0) return false;
  double hits[4][2];
  size_t count = 0;
  if (b != 0.0)
    for (size_t i = 0; i < 2; ++i) add_hit(box, box[i], -(a * box[i] + c) / b, hits, &count);
  if (a != 0.0)
    for (size_t i = 2; i < 4; ++i) add_hit(box, -(b * box[i] + c) / a, box[i], hits, &count);
  if (count < 2) return false;
  memcpy(segment, hits, 4 * sizeof(*segment));
  return true;
}

/** @brief Calls the predictor once and validates its result. */
static datamunge_status sample(datamunge_plot_SurfaceProbability predict, void* user,
    double x, double y, double* out) {
  datamunge_status status = DATAMUNGE_OK;
  const double p = predict(user, x, y, &status);
  if (status != DATAMUNGE_OK) return status;
  if (!(p >= 0.0 && p <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: probabilities must lie in [0, 1]");
  *out = p;
  return DATAMUNGE_OK;
}

/** @brief Native scratch arrays for a surface and two grouped point sets. */
typedef struct SurfaceScratch {
  double* grid;  /**< Grid axes followed by the x-major probabilities. */
  datamunge_cvec_f64* rows; /**< Reused row views for the two contour orientations. */
  double* coordinates; /**< X and Y of class 0, then X and Y of class 1. */
} SurfaceScratch;

/** @brief Emits both contour orientations from the same x-major buffer. */
static datamunge_status draw_bands(datamunge_plot_PlotBuilder* plot, const double* x, const double* y,
    const double* z, size_t n, datamunge_cvec_f64* rows) {
  const datamunge_plot_RGB palette[] = {{37, 99, 235, 1}, {248, 250, 252, 1}, {234, 88, 12, 1}};
  double levels[11];
  for (int k = 0; k <= 10; ++k) levels[k] = k / 10.0;
  datamunge_plot_FilledContourOptions options = datamunge_plot_FilledContourOptions_default();
  options.levels = levels;
  options.n_levels = 11;
  options.has_scale = true;
  options.draw_lines = false;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(0.0, 1.0, 0.5, palette, 3, &options.scale));
  for (size_t i = 0; i < n; ++i) rows[i] = datamunge_cvec_f64_of(z + i * n, n);
  DATAMUNGE_TRY(datamunge_plot_add_filled_contours(plot, x, n, y, n, rows, n, &options));
  for (size_t i = 0; i < n; ++i) rows[i] = (datamunge_cvec_f64){z + i, n, (ptrdiff_t)n};
  return datamunge_plot_contour(plot, x, n, y, n, rows, n, 0.5, (datamunge_plot_RGB){15, 23, 42, 1}, 2.4);
}

/** @brief Converts standardized unit parameters to raw coordinates before clipping. */
static datamunge_status draw_boundaries(datamunge_plot_PlotBuilder* plot, const datamunge_plot_FirstLayerView* layer,
    const double box[4], size_t* crossing) {
  for (size_t i = 0; i < layer->w0.size; ++i) {
    const double a = datamunge_cvec_f64_get(layer->w0, i) / layer->scale[0];
    const double b = datamunge_cvec_f64_get(layer->w1, i) / layer->scale[1];
    const double c = datamunge_cvec_f64_get(layer->bias, i) - a * layer->shift[0] - b * layer->shift[1];
    double segment[4];
    if (datamunge_plot_clip_line_to_box(a, b, c, box, segment)) {
      const double x[] = {segment[0], segment[2]}, y[] = {segment[1], segment[3]};
      const datamunge_text label = *crossing ? (datamunge_text){0} : datamunge_text_of("hidden-unit boundaries");
      DATAMUNGE_TRY(datamunge_plot_line(plot, x, 2, y, 2, label, (datamunge_plot_RGB){71, 85, 105, 0.55}, 0.9));
      ++*crossing;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Sets bounds and the descriptive labels of the populated plot. */
static datamunge_status finish_surface(datamunge_plot_PlotBuilder* plot, const datamunge_plot_NetworkSurfaceOptions* opt,
    const double box[4], size_t units, size_t crossing, size_t correct, size_t observations) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, box[0], box[1]));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, box[2], box[3]));
  char accuracy[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(100.0 * (double)correct / (double)observations, 1, accuracy, sizeof(accuracy));
  char buf[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 128];
  const int length = datamunge_text_snprintf(buf, sizeof(buf),
      "%zu hidden unit%s, %zu cross%s the plot; training accuracy %s%%",
      units, units == 1 ? "" : "s", crossing, crossing == 1 ? "es" : "", accuracy);
  if (length < 0 || (size_t)length >= sizeof(buf))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "could not format network surface subtitle");
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, opt->title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(buf, (size_t)length)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, opt->x_label));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, opt->y_label);
}

/** @brief Samples and validates probabilities before emitting any layer. */
static datamunge_status build_surface(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    const int* labels, datamunge_plot_SurfaceProbability predict, void* user, const datamunge_plot_FirstLayerView* layer,
    const datamunge_plot_NetworkSurfaceOptions* opt, SurfaceScratch scratch) {
  const size_t n = opt->grid, count = x.size;
  double box[4];
  datamunge_plot_sample_range(x, box);
  datamunge_plot_sample_range(y, box + 2);
  const double px = opt->padding * (box[1] - box[0] + 1e-12), py = opt->padding * (box[3] - box[2] + 1e-12);
  box[0] -= px;
  box[1] += px;
  box[2] -= py;
  box[3] += py;
  double* gx = scratch.grid;
  double* gy = gx + n;
  double* z = gy + n;
  for (size_t i = 0; i < n; ++i) {
    gx[i] = box[0] + (box[1] - box[0]) * (double)i / (double)(n - 1);
    gy[i] = box[2] + (box[3] - box[2]) * (double)i / (double)(n - 1);
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      DATAMUNGE_TRY(sample(predict, user, gx[i], gy[j], &z[i * n + j]));

  double* groups[2][2] = {{scratch.coordinates, scratch.coordinates + count},
      {scratch.coordinates + 2 * count, scratch.coordinates + 3 * count}};
  size_t sizes[2] = {0}, correct = 0;
  for (size_t i = 0; i < count; ++i) {
    const int c = labels[i];
    if (c != 0 && c != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: labels must be 0 or 1");
    double probability = 0.0;
    const double vx = datamunge_cvec_f64_get(x, i), vy = datamunge_cvec_f64_get(y, i);
    DATAMUNGE_TRY(sample(predict, user, vx, vy, &probability));
    correct += (probability >= 0.5) == (c == 1);
    groups[c][0][sizes[c]] = vx;
    groups[c][1][sizes[c]++] = vy;
  }
  DATAMUNGE_TRY(draw_bands(plot, gx, gy, z, n, scratch.rows));
  size_t crossing = 0;
  DATAMUNGE_TRY(draw_boundaries(plot, layer, box, &crossing));
  const datamunge_plot_RGB colors[] = {{29, 78, 216, 1}, {194, 65, 12, 1}};
  for (size_t c = 0; c < 2; ++c)
    DATAMUNGE_TRY(datamunge_plot_points(plot, groups[c][0], sizes[c], groups[c][1], sizes[c],
        opt->class_names[c], colors[c], 4.5));
  return finish_surface(plot, opt, box, layer->w0.size, crossing, correct, count);
}

datamunge_status datamunge_plot_network_surface(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, const int* labels, size_t count,
    datamunge_plot_SurfaceProbability predict, void* user, const datamunge_plot_FirstLayerView* layer,
    const datamunge_plot_NetworkSurfaceOptions* options) {
  if (!x.size || x.size != y.size || x.size != count || !x.data || !y.data || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: need equal nonempty x, y and labels");
  if (!layer || layer->w1.size != layer->w0.size || layer->bias.size != layer->w0.size ||
      (layer->w0.size && (!layer->w0.data || !layer->w1.data || !layer->bias.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: one weight pair and bias per unit");
  if (!options || options->grid < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: grid needs at least 2 points");
  if (!plot || !predict)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_surface: missing plot or predictor");
  const size_t n = options->grid;
  if (n > SIZE_MAX - 2 || n > SIZE_MAX / sizeof(double) / (n + 2) ||
      n > SIZE_MAX / sizeof(datamunge_cvec_f64) || count > SIZE_MAX / sizeof(double) / 4)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_network_surface: grid or point count is too large");
  SurfaceScratch scratch = {datamunge_alloc(n * (n + 2) * sizeof(double)),
      datamunge_alloc(n * sizeof(datamunge_cvec_f64)), datamunge_alloc(4 * count * sizeof(double))};
  const datamunge_status status = scratch.grid && scratch.rows && scratch.coordinates
      ? build_surface(plot, x, y, labels, predict, user, layer, options, scratch)
      : datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate network surface scratch");
  datamunge_free(scratch.grid);
  datamunge_free(scratch.rows);
  datamunge_free(scratch.coordinates);
  return status;
}
