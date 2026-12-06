/** @file accessibility.c
 *  @brief Color-vision simulation and accessible scene descriptions.
 */
#include <datamunge/plot/accessibility.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdint.h>

/** @brief Full-severity matrices for protanopia, deuteranopia and tritanopia in that order. */
static const double vision_matrices[][3][3] = {
    {{0.152286, 1.052583, -0.204868}, {0.114503, 0.786281, 0.099216}, {-0.003882, -0.048116, 1.051998}},
    {{0.367322, 0.860646, -0.227968}, {0.280085, 0.672501, 0.047413}, {-0.011820, 0.042940, 0.968881}},
    {{1.255528, -0.076749, -0.178779}, {-0.078411, 0.930809, 0.147602}, {0.004733, 0.691367, 0.303900}}};

/** @brief Clamps and linearizes a single 8-bit sRGB channel. */
static double to_linear(int channel) {
  const double value = (channel < 0 ? 0 : channel > 255 ? 255 : channel) / 255.0;
  return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4);
}

/** @brief Compresses a linear RGB component and rounds to the nearest 8-bit channel. */
static int to_srgb(double value) {
  value = value < 0 ? 0 : value > 1 ? 1 : value;
  const double s = value <= 0.0031308 ? 12.92 * value : 1.055 * pow(value, 1 / 2.4) - 0.055;
  return (int)lround(255 * s);
}

datamunge_plot_RGB datamunge_plot_simulate_color_vision(datamunge_plot_RGB color, datamunge_plot_ColorVision vision) {
  const double linear[] = {to_linear(color.r), to_linear(color.g), to_linear(color.b)};
  double out[] = {linear[0], linear[1], linear[2]};
  if (vision >= DATAMUNGE_PLOT_VISION_PROTANOPIA && vision <= DATAMUNGE_PLOT_VISION_TRITANOPIA) {
    const double (*matrix)[3] = vision_matrices[vision - DATAMUNGE_PLOT_VISION_PROTANOPIA];
    for (size_t i = 0; i < 3; ++i) out[i] = matrix[i][0] * linear[0] + matrix[i][1] * linear[1] + matrix[i][2] * linear[2];
  }
  if (vision == DATAMUNGE_PLOT_VISION_GREYSCALE)
    out[0] = out[1] = out[2] = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
  return (datamunge_plot_RGB){to_srgb(out[0]), to_srgb(out[1]), to_srgb(out[2]), color.alpha};
}

/** @brief Three components of a D65 CIELAB color. */
typedef struct Lab {
  double l; /**< Perceptual lightness. */
  double a; /**< Red–green coordinate. */
  double b; /**< Yellow–blue coordinate. */
} Lab;

/** @brief Maps a white-point-normalized XYZ component onto the Lab response. */
static double lab_response(double value) {
  /* Keep the division at evaluation time for compilers that fold literal expressions
     without considering the rounding mode. */
  const double lightness_span = 116.0;
  return value > 0.008856 ? cbrt(value) : 7.787 * value + 16.0 / lightness_span;
}

/** @brief Converts sRGB to CIELAB relative to the D65 white point. */
static Lab to_lab(datamunge_plot_RGB color) {
  const double r = to_linear(color.r), g = to_linear(color.g), b = to_linear(color.b);
  const double x = lab_response((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047);
  const double y = lab_response(0.2126 * r + 0.7152 * g + 0.0722 * b);
  const double z = lab_response((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883);
  return (Lab){116 * y - 16, 500 * (x - y), 200 * (y - z)};
}

/** @brief Scales signed differences before squaring, matching the legacy optimized calculation. */
static double lab_distance(Lab a, Lab b) {
  double x = a.l - b.l, y = a.a - b.a, z = a.b - b.b;
  const double ax = fabs(x), ay = fabs(y), az = fabs(z);
  const double xy = ax < ay ? ay : ax;
  const double scale = xy < az ? az : xy;
  if (scale == 0) return 0;
  x /= scale;
  y /= scale;
  z /= scale;
  return scale * sqrt(x * x + y * y + z * z);
}

double datamunge_plot_color_difference(datamunge_plot_RGB a, datamunge_plot_RGB b) {
  return lab_distance(to_lab(a), to_lab(b));
}

datamunge_status datamunge_plot_palette_check(const datamunge_plot_RGB* palette, size_t count,
    datamunge_plot_PaletteCheck out[DATAMUNGE_PLOT_VISION_COUNT]) {
  if (!palette || count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "palette_check: need at least two colours");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "palette_check: output is required");
  if (count > SIZE_MAX / sizeof(Lab)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "palette is too large");
  Lab* lab = datamunge_alloc(count * sizeof(*lab));
  if (!lab) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate palette coordinates");
  for (int v = 0; v < DATAMUNGE_PLOT_VISION_COUNT; ++v) {
    const datamunge_plot_ColorVision vision = (datamunge_plot_ColorVision)v;
    for (size_t i = 0; i < count; ++i) lab[i] = to_lab(datamunge_plot_simulate_color_vision(palette[i], vision));
    datamunge_plot_PaletteCheck closest = {vision, INFINITY, 0, 1};
    for (size_t i = 0; i < count; ++i) {
      for (size_t j = i + 1; j < count; ++j) {
        const double distance = lab_distance(lab[i], lab[j]);
        if (distance < closest.min_difference) closest = (datamunge_plot_PaletteCheck){vision, distance, i, j};
      }
    }
    out[v] = closest;
  }
  datamunge_free(lab);
  return DATAMUNGE_OK;
}

/** @brief Names one plot layer in a sentence. */
static const char* kind_name(datamunge_plot_DataSeriesKind kind) {
  switch (kind) {
    case DATAMUNGE_PLOT_KIND_SCATTER: return "points";
    case DATAMUNGE_PLOT_KIND_LINE: return "line";
    case DATAMUNGE_PLOT_KIND_BAR: return "bars";
    case DATAMUNGE_PLOT_KIND_BOX: return "box";
    case DATAMUNGE_PLOT_KIND_POLYGON: return "polygon";
    case DATAMUNGE_PLOT_KIND_TEXT: return "text";
    case DATAMUNGE_PLOT_KIND_SEGMENT: return "segments";
  }
  return "layer";
}

/** @brief Appends a literal C string to the description. */
static void append(datamunge_text_buffer* buffer, const char* text) {
  datamunge_text_append(buffer, datamunge_text_of(text));
}

/** @brief Adds a heading followed by a period and a space if present. */
static void heading(datamunge_text_buffer* buffer, datamunge_text text) {
  if (text.size) {
    datamunge_text_append(buffer, text);
    append(buffer, ". ");
  }
}

/** @brief Updates the endpoints from finite coordinates without changing ties. */
static void coordinate_range(const double* values, size_t n, double* low, double* high) {
  for (size_t i = 0; i < n; ++i) {
    const double v = values[i];
    if (!isfinite(v)) continue;
    if (v < *low) *low = v;
    if (*high < v) *high = v;
  }
}

/** @brief Appends a visible axis, any optional label, and any finite endpoints. */
static void describe_axis(datamunge_text_buffer* buffer, const char* name, datamunge_text label, double low, double high) {
  append(buffer, name);
  append(buffer, " axis");
  if (label.size) {
    append(buffer, " \"");
    datamunge_text_append(buffer, label);
    append(buffer, "\"");
  }
  if (isfinite(low) && isfinite(high)) {
    char lo[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], hi[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(low, 3, lo, sizeof(lo));
    datamunge_plot_format_value(high, 3, hi, sizeof(hi));
    datamunge_text_appendf(buffer, " from %s to %s", lo, hi);
  }
}

/** @brief Appends up to eight named layers and counts remaining named and unlabelled ones. */
static void describe_layers(datamunge_text_buffer* buffer, const datamunge_plot_PlotView* plot) {
  if (plot->n_series == 0) return;
  append(buffer, "Layers: ");
  size_t named = 0, unnamed = 0;
  for (size_t i = 0; i < plot->n_series; ++i) {
    const datamunge_plot_DataSeriesView* layer = &plot->series[i];
    if (!layer->label.size || layer->kind == DATAMUNGE_PLOT_KIND_TEXT) {
      ++unnamed;
      continue;
    }
    if (named < 8) {
      datamunge_text_appendf(buffer, "%s%s \"", named ? ", " : "", kind_name(layer->kind));
      datamunge_text_append(buffer, layer->label);
      datamunge_text_appendf(buffer, "\" (%zu)", layer->nx);
    }
    ++named;
  }
  if (named > 8) datamunge_text_appendf(buffer, ", and %zu more named", named - 8);
  if (unnamed) datamunge_text_appendf(buffer, "%s%zu unlabelled layer%s", named ? "; " : "", unnamed, unnamed == 1 ? "" : "s");
  append(buffer, ".");
}

/** @brief Appends one plot, trimming only that description's trailing spaces. */
static void describe_plot(datamunge_text_buffer* buffer, const datamunge_plot_PlotView* plot) {
  const size_t start = buffer->size;
  heading(buffer, plot->title);
  heading(buffer, plot->subtitle);
  const datamunge_plot_PlotSettings* settings = plot->settings;
  if (!settings->hide_axes) {
    double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
    for (size_t i = 0; i < plot->n_series; ++i) {
      const datamunge_plot_DataSeriesView* layer = &plot->series[i];
      if (layer->kind == DATAMUNGE_PLOT_KIND_TEXT) continue;
      coordinate_range(layer->x, layer->nx, &xlo, &xhi);
      coordinate_range(layer->y, layer->ny, &ylo, &yhi);
    }
    if (settings->has_x_limits) xlo = settings->x_min, xhi = settings->x_max;
    if (settings->has_y_limits) ylo = settings->y_min, yhi = settings->y_max;
    describe_axis(buffer, "x", plot->x_label, xlo, xhi);
    append(buffer, "; ");
    describe_axis(buffer, "y", plot->y_label, ylo, yhi);
    append(buffer, ". ");
  }
  describe_layers(buffer, plot);
  while (buffer->size > start && buffer->data[buffer->size - 1] == ' ') buffer->data[--buffer->size] = '\0';
}

/** @brief Publishes the complete description, preserving embedded NUL bytes. */
static datamunge_status take_description(datamunge_text_buffer* buffer, char** text, size_t* size) {
  const size_t written = buffer->size;
  DATAMUNGE_TRY(datamunge_text_take(buffer, text));
  if (size) *size = written;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_describe(const datamunge_plot_PlotView* plot, char** text, size_t* size) {
  if (!plot || !plot->settings || !text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "describe: plot view and output are required");
  datamunge_text_buffer buffer = {0};
  describe_plot(&buffer, plot);
  return take_description(&buffer, text, size);
}

datamunge_status datamunge_plot_describe_layout(datamunge_text title,
    const datamunge_plot_PlotView* const* panels, size_t count, char** text, size_t* size) {
  if ((count && !panels) || !text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "describe: layout views and output are required");
  for (size_t i = 0; i < count; ++i)
    if (!panels[i] || !panels[i]->settings)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "describe: missing panel view");
  datamunge_text_buffer buffer = {0};
  heading(&buffer, title);
  datamunge_text_appendf(&buffer, "%zu panel%s.", count, count == 1 ? "" : "s");
  for (size_t i = 0; i < count; ++i) {
    datamunge_text_appendf(&buffer, " Panel %zu: ", i + 1);
    describe_plot(&buffer, panels[i]);
  }
  return take_description(&buffer, text, size);
}
