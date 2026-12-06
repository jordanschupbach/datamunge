/** @file generative_monitors.c
 *  @brief Native training curves and fixed-code image sheets.
 */
#include <datamunge/plot/generative_monitors.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>

/** @brief Scratch text limits for epoch annotations. */
enum { EPOCH_NOTE_SIZE = 96 /**< Capacity of one epoch's diversity and change note. */ };

datamunge_status datamunge_plot_moving_average(datamunge_cvec_f64 series, size_t window, double* out) {
  if (!window) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moving_average: window must be positive");
  if (series.size && (!out || !series.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moving_average: missing series or output");
  double sum = 0;
  for (size_t i = 0; i < series.size; ++i) {
    sum += datamunge_cvec_f64_get(series, i);
    if (i >= window) sum -= datamunge_cvec_f64_get(series, i - window);
    out[i] = sum / (double)(i < window ? i + 1 : window);
  }
  return DATAMUNGE_OK;
}

/** @brief Sets a training panel's title, subtitle and two axis labels. */
static datamunge_status training_text(datamunge_plot_PlotBuilder* p, datamunge_text title, const char* subtitle,
    datamunge_text y_label) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("step")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_label);
}

/** @brief Draws the generator and discriminator series before plotting an optional metric. */
static datamunge_status training_curves(datamunge_plot_PlotBuilder* p, const double* d, const double* g, size_t count,
    size_t window, double hi, double* scratch) {
  double* x = scratch;
  double* md = scratch + count;
  double* mg = scratch + 2 * count;
  for (size_t i = 0; i < count; ++i) x[i] = (double)(i + 1);
  DATAMUNGE_TRY(datamunge_plot_moving_average(datamunge_cvec_f64_of(d, count), window, md));
  DATAMUNGE_TRY(datamunge_plot_moving_average(datamunge_cvec_f64_of(g, count), window, mg));
  DATAMUNGE_TRY(datamunge_plot_line(p, x, count, d, count, (datamunge_text){0}, (datamunge_plot_RGB){37, 99, 235, .25}, 1));
  DATAMUNGE_TRY(datamunge_plot_line(p, x, count, g, count, (datamunge_text){0}, (datamunge_plot_RGB){220, 38, 38, .25}, 1));
  char d_title[64], g_title[64];
  datamunge_text_snprintf(d_title, sizeof(d_title), "D (%zu-step mean)", window);
  datamunge_text_snprintf(g_title, sizeof(g_title), "G (%zu-step mean)", window);
  DATAMUNGE_TRY(datamunge_plot_line(p, x, count, md, count, datamunge_text_of(d_title), (datamunge_plot_RGB){37, 99, 235, 1}, 2.4));
  DATAMUNGE_TRY(datamunge_plot_line(p, x, count, mg, count, datamunge_text_of(g_title), (datamunge_plot_RGB){220, 38, 38, 1}, 2.4));
  const double rx[] = {x[0], x[count - 1]};
  const double dref[] = {2 * 0x1.62e42fefa39efp-1, 2 * 0x1.62e42fefa39efp-1};
  const double gref[] = {0x1.62e42fefa39efp-1, 0x1.62e42fefa39efp-1};
  DATAMUNGE_TRY(datamunge_plot_line(p, rx, 2, dref, 2, datamunge_text_of("balanced D"), (datamunge_plot_RGB){100, 116, 139, 1}, 1));
  DATAMUNGE_TRY(datamunge_plot_line(p, rx, 2, gref, 2, datamunge_text_of("balanced G"), (datamunge_plot_RGB){148, 163, 184, 1}, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.35 * (hi < dref[0] ? dref[0] : hi)));
  double last_d = 0, last_g = 0;
  for (size_t i = count - window; i < count; ++i) {
    last_d += d[i];
    last_g += g[i];
  }
  char d_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], g_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(d_text) + sizeof(g_text) + 96];
  datamunge_plot_format_value(last_d / (double)window, 3, d_text, sizeof(d_text));
  datamunge_plot_format_value(last_g / (double)window, 3, g_text, sizeof(g_text));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "last %zu steps: D %s, G %s; balanced game D 1.386, G 0.693", window, d_text, g_text);
  return training_text(p, datamunge_text_of("Adversarial losses"), subtitle, datamunge_text_of("loss"));
}

/** @brief Draws the metric and annotates its first observed minimum. */
static datamunge_status metric_curve(datamunge_plot_PlotBuilder* p, const datamunge_plot_GanMetric* metric, double last_step) {
  const size_t n = metric->n_values;
  if (!p || !metric->values || !metric->steps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: missing metric panel or data");
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(metric->values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: metric values must be finite");
    if (metric->values[i] < metric->values[best]) best = i;
  }
  const datamunge_plot_RGB green = {22, 163, 74, 1};
  DATAMUNGE_TRY(datamunge_plot_line(p, metric->steps, n, metric->values, n, metric->name, green, 2.2));
  DATAMUNGE_TRY(datamunge_plot_points(p, metric->steps, n, metric->values, n, (datamunge_text){0}, green, 6));
  char a[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], b[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], step[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(a) + sizeof(b) + sizeof(step) + 36];
  datamunge_plot_format_value(metric->values[0], 4, a, sizeof(a));
  datamunge_plot_format_value(metric->values[n - 1], 4, b, sizeof(b));
  datamunge_plot_format_value(metric->steps[best], 6, step, sizeof(step));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%s → %s; lowest at step %s", a, b, step);
  DATAMUNGE_TRY(training_text(p, metric->name, subtitle, metric->name));
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, last_step);
}

datamunge_status datamunge_plot_gan_losses(datamunge_plot_PlotBuilder* loss,
    datamunge_plot_PlotBuilder* metric_plot, const double* d, size_t n_d, const double* g, size_t n_g,
    size_t window, const datamunge_plot_GanMetric* metric) {
  if (!loss || !d || !g || !n_d || n_d != n_g)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: need equal nonempty loss series");
  double hi = d[0];
  for (size_t i = 0; i < n_d; ++i) {
    if (!isfinite(d[i]) || !isfinite(g[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: losses must be finite");
    if (hi < d[i]) hi = d[i];
    if (hi < g[i]) hi = g[i];
  }
  if (metric && metric->n_steps != metric->n_values)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: one metric value per step");
  if (!window) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gan_losses: window must be positive");
  if (window > n_d) window = n_d;
  if (n_d > SIZE_MAX / sizeof(double) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_gan_losses: too many steps");
  double* scratch = datamunge_alloc(3 * n_d * sizeof(*scratch));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss series");
  const datamunge_status status = training_curves(loss, d, g, n_d, window, hi, scratch);
  datamunge_free(scratch);
  if (status != DATAMUNGE_OK || !metric || !metric->n_values) return status;
  return metric_curve(metric_plot, metric, (double)n_d);
}

/** @brief Formats the epoch annotation with the rounding used by the C++ API. */
static void epoch_note(char* note, double sd, double change, bool compare) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  if (compare) datamunge_text_snprintf(note, EPOCH_NOTE_SIZE, "SD %.3g; change %.3g", sd, change);
  else datamunge_text_snprintf(note, EPOCH_NOTE_SIZE, "SD %.3g", sd);
  if (restore) (void)fesetround(rounding);
}

/** @brief Calculates pixel-wise across-sample SD and optional mean absolute change. */
static datamunge_status row_note(const datamunge_plot_SheetImage* images, const datamunge_plot_SheetImage* previous,
    size_t count, size_t height, size_t width, char* note) {
  const size_t pixels = height * width;
  double sd = 0, change = 0;
  for (size_t k = 0; k < pixels; ++k) {
    double mean = 0, ss = 0;
    for (size_t s = 0; s < count; ++s) {
      const datamunge_plot_SheetImage* im = &images[s];
      if (!k && (!im->values || im->n_values != pixels || im->height != height || im->width != width || im->channels != 1))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_samples_by_epoch: images must be height × width");
      const double v = im->values[k];
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_samples_by_epoch: values must be finite");
      mean += v / (double)count;
    }
    for (size_t s = 0; s < count; ++s) {
      const double delta = images[s].values[k] - mean;
      ss += delta * delta;
    }
    sd += sqrt(ss / (double)count) / (double)pixels;
    if (previous)
      for (size_t s = 0; s < count; ++s)
        change += fabs(images[s].values[k] - previous[s].values[k]) / (double)(count * pixels);
  }
  epoch_note(note, sd, change, previous != NULL);
  return DATAMUNGE_OK;
}

/** @brief Prepares labelled sheet rows using the caller's read-only image data. */
static datamunge_status epoch_sheet(const datamunge_plot_EpochSamples* epochs, size_t count,
    size_t height, size_t width, datamunge_plot_SheetRow* rows, char* notes, datamunge_text title,
    datamunge_plot_Diagram** out) {
  const size_t samples = epochs[0].count;
  for (size_t i = 0; i < count; ++i) {
    if (epochs[i].count != samples || !epochs[i].images)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_samples_by_epoch: every row needs the same number of samples");
    char* note = notes + i * EPOCH_NOTE_SIZE;
    DATAMUNGE_TRY(row_note(epochs[i].images, i ? epochs[i - 1].images : NULL, samples, height, width, note));
    rows[i] = (datamunge_plot_SheetRow){epochs[i].label, datamunge_text_of(note), epochs[i].images,
        samples, 0, 1, DATAMUNGE_PLOT_SHEET_SCALE_GREY};
  }
  datamunge_plot_ImageSheetOptions options = datamunge_plot_ImageSheetOptions_default();
  options.title = title;
  options.columns = samples;
  options.tile = .85;
  options.label_width = 2.4;
  return datamunge_plot_image_sheet(rows, count, &options, out);
}

datamunge_status datamunge_plot_samples_by_epoch(const datamunge_plot_EpochSamples* epochs,
    size_t count, size_t height, size_t width, datamunge_text title, datamunge_plot_Diagram** out) {
  if (!epochs || !count || !epochs[0].count || !height || !width || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_samples_by_epoch: need one label per row and nonempty rows");
  *out = NULL;
  if (height > SIZE_MAX / width / epochs[0].count || count > SIZE_MAX / sizeof(datamunge_plot_SheetRow) ||
      count > SIZE_MAX / EPOCH_NOTE_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_samples_by_epoch: image dimensions are too large");
  datamunge_plot_SheetRow* rows = datamunge_alloc(count * sizeof(*rows));
  char* notes = datamunge_alloc(count * EPOCH_NOTE_SIZE);
  const datamunge_status status = rows && notes ? epoch_sheet(epochs, count, height, width, rows, notes, title, out) :
      datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate epoch sample rows");
  datamunge_free(rows);
  datamunge_free(notes);
  return status;
}
