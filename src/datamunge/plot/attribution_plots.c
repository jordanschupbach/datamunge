/** @file attribution_plots.c
 *  @brief Attribution scaling, compositing and diagram assembly in C.
 */
#include <datamunge/plot/attribution_plots.h>

#include "../base/order_statistic.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/image_sheet.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>

/** @brief Capacity of one generated column caption. */
enum { INDEX_SIZE = 32 /**< Space for the decimal representation of a size_t. */ };
/** @brief Capacity of one overlay statistics note. */
enum { NOTE_SIZE = 80 /**< Space for the scale and clipped mass percentage. */ };

/** @brief Allocations needed while building the image sheet. */
typedef struct OverlayStorage {
  double* values; /**< Grayscale inputs followed by one RGB grid per attribution map. */
  double* magnitudes; /**< Reusable order-statistic buffer for one method. */
  datamunge_plot_SheetImage* images; /**< Borrowed image descriptors. */
  datamunge_plot_SheetRow* rows; /**< Input and method descriptors. */
  char* indices; /**< Space for implicit column captions. */
  char* notes; /**< Space for formatted method statistics. */
} OverlayStorage;

/** @brief Reports an allocation or text builder failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate attribution overlay storage");
}

/** @brief Clamps a grayscale intensity before averaging any image blocks. */
static double unit(double value) {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

/** @brief Blends a signed overlay into the grayscale base. */
static void blend(double grey, double t, double color[3]) {
  const double red[] = {.80, .11, .15}, blue[] = {.13, .35, .80};
  const double* tint = t >= 0 ? red : blue;
  const double magnitude = fabs(t);
  const double alpha = magnitude < 1.0 ? magnitude : 1.0;
  for (size_t k = 0; k < 3; ++k) color[k] = (1 - alpha) * grey + alpha * tint[k];
}

/** @brief Fills a reusable magnitude buffer and interpolates between two order statistics. */
static datamunge_status scale_into(const datamunge_plot_AttributionMethod* method, double quantile,
    double* magnitudes, size_t count, double* out) {
  size_t used = 0;
  for (size_t i = 0; i < method->count; ++i) {
    const datamunge_cvec_f64 row = method->maps[i];
    for (size_t j = 0; j < row.size; ++j) {
      const double value = datamunge_cvec_f64_get(row, j);
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: values must be finite");
      magnitudes[used++] = fabs(value);
    }
  }
  const double pos = quantile * (double)(count - 1);
  const size_t rank = (size_t)floor(pos), low = rank < count ? rank : count - 1;
  const double a = datamunge_select_kth_f64(magnitudes, count, low);
  double b = a;
  if (low + 1 < count) {
    b = magnitudes[low + 1];
    for (size_t i = low + 2; i < count; ++i)
      if (magnitudes[i] < b) b = magnitudes[i];
  }
  const double value = a + (pos - (double)low) * (b - a);
  *out = value > 0 ? value : 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_attribution_scale(const datamunge_plot_AttributionMethod* method, double quantile, double* out) {
  if (!(quantile > 0 && quantile <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: quantile must be in (0, 1]");
  if (!method || (method->count && !method->maps) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: missing maps or output");
  size_t count = 0;
  for (size_t i = 0; i < method->count; ++i) {
    if (method->maps[i].size > SIZE_MAX / sizeof(double) - count)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "attribution_scale: too many values");
    if (method->maps[i].size && !method->maps[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: missing map values");
    count += method->maps[i].size;
  }
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: no values");
  double* magnitudes = datamunge_alloc(count * sizeof(*magnitudes));
  if (!magnitudes) return no_memory();
  const datamunge_status status = scale_into(method, quantile, magnitudes, count, out);
  datamunge_free(magnitudes);
  return status;
}

/** @brief Validates the image and map shapes before computing any scale. */
static datamunge_status check_shapes(const datamunge_cvec_f64* inputs, size_t count, size_t pixels,
    const datamunge_plot_AttributionMethod* methods, size_t n_methods) {
  for (size_t i = 0; i < count; ++i) {
    if (!inputs[i].data || inputs[i].size != pixels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: inputs must be height × width");
    for (size_t j = 0; j < pixels; ++j)
      if (!isfinite(datamunge_cvec_f64_get(inputs[i], j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: inputs must be finite");
  }
  for (size_t m = 0; m < n_methods; ++m) {
    if (!methods[m].maps || methods[m].count != count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: each method needs one map per input");
    for (size_t i = 0; i < count; ++i)
      if (!methods[m].maps[i].data || methods[m].maps[i].size != pixels)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: maps must be height × width");
  }
  return DATAMUNGE_OK;
}

/** @brief Appends the shared red/blue scale with the configured title. */
static datamunge_status draw_scale(datamunge_plot_Diagram* diagram, size_t rows,
    const datamunge_plot_ImageSheetOptions* sheet, datamunge_text label) {
  const double tile = sheet->tile, gap = .12 * tile, caption = .34;
  double y = sheet->title.size ? -.25 : 0;
  y -= (double)rows * (tile + gap + caption + .15) + .1;
  datamunge_plot_RGB bar[101];
  for (size_t k = 0; k < 101; ++k) {
    double c[3];
    blend(.5, -1.0 + 2.0 * (double)k / 100.0, c);
    bar[k] = (datamunge_plot_RGB){(int)lround(255 * c[0]), (int)lround(255 * c[1]), (int)lround(255 * c[2]), 1};
  }
  const double x = sheet->label_width, available = (double)sheet->columns * (tile + gap);
  const double width = available < 4.0 ? available : 4.0;
  DATAMUNGE_TRY(datamunge_plot_Diagram_raster(diagram, (datamunge_plot_DiagramPoint){x, y}, width / 101.0, .18, 101, bar, 101));
  const datamunge_plot_RGB ink = {71, 85, 105, 1};
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){x, y - .35}, datamunge_text_of("−scale"), 11, ink));
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){x + width / 2, y - .35}, datamunge_text_of("0"), 11, ink));
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){x + width, y - .35}, datamunge_text_of("+scale"), 11, ink));
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, label);
  datamunge_text_append(&text, datamunge_text_of(" / scale"));
  const datamunge_status status = text.failed ? no_memory() :
    datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){x - 1.4, y - .09},
        datamunge_text_n(text.data, text.size), 11, ink);
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Formats the row statistics with the nearest rounding of std::format. */
static void overlay_note(char* text, double scale, double percent) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(text, NOTE_SIZE, "scale %.3g; %.1f%% clipped", scale, percent);
  if (restore) (void)fesetround(rounding);
}

/** @brief Assembles grayscale inputs, RGB overlays, and scale labels for the sheet. */
static datamunge_status build_overlay(const datamunge_cvec_f64* inputs, size_t count, size_t height, size_t width,
    const datamunge_plot_AttributionMethod* methods, size_t n_methods,
    const datamunge_plot_AttributionOverlayOptions* options, OverlayStorage storage, datamunge_plot_Diagram** out) {
  const size_t pixels = height * width, volume = pixels * count;
  for (size_t i = 0; i < count; ++i) {
    datamunge_text label;
    if (options->n_labels) label = options->input_labels[i];
    else {
      char* index = storage.indices + i * INDEX_SIZE;
      datamunge_text_snprintf(index, INDEX_SIZE, "%zu", i);
      label = datamunge_text_of(index);
    }
    double* grey = storage.values + i * pixels;
    for (size_t j = 0; j < pixels; ++j) grey[j] = unit(datamunge_cvec_f64_get(inputs[i], j));
    storage.images[i] = (datamunge_plot_SheetImage){height, width, 1, grey, pixels, label};
  }
  storage.rows[0] = (datamunge_plot_SheetRow){datamunge_text_of("input"), {0}, storage.images, count, 0, 1, DATAMUNGE_PLOT_SHEET_SCALE_GREY};
  double* rgb = storage.values + volume;
  for (size_t m = 0; m < n_methods; ++m) {
    double scale = 0, total = 0, excess = 0;
    DATAMUNGE_TRY(scale_into(&methods[m], options->quantile, storage.magnitudes, volume, &scale));
    datamunge_plot_SheetImage* row = storage.images + (m + 1) * count;
    for (size_t i = 0; i < count; ++i) {
      const double* grey = storage.images[i].values;
      for (size_t j = 0; j < pixels; ++j) {
        const double value = datamunge_cvec_f64_get(methods[m].maps[i], j);
        const double magnitude = fabs(value);
        total += magnitude;
        const double over = magnitude - scale;
        excess += over > 0 ? over : 0;
        blend(grey[j], value / scale, rgb + 3 * j);
      }
      row[i] = (datamunge_plot_SheetImage){height, width, 3, rgb, 3 * pixels, storage.images[i].label};
      rgb += 3 * pixels;
    }
    char* note = storage.notes + NOTE_SIZE * m;
    const double percent = total > 0 ? 100.0 * excess / total : 0;
    overlay_note(note, scale, percent);
    storage.rows[m + 1] = (datamunge_plot_SheetRow){methods[m].name, datamunge_text_of(note), row, count, 0, 1, DATAMUNGE_PLOT_SHEET_SCALE_GREY};
  }
  datamunge_plot_ImageSheetOptions sheet = datamunge_plot_ImageSheetOptions_default();
  sheet.title = options->title;
  sheet.columns = count;
  sheet.max_side = options->max_side;
  sheet.label_width = 3;
  datamunge_plot_Diagram* diagram;
  DATAMUNGE_TRY(datamunge_plot_image_sheet(storage.rows, n_methods + 1, &sheet, &diagram));
  const datamunge_status status = draw_scale(diagram, n_methods + 1, &sheet, options->value_label);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

datamunge_status datamunge_plot_attribution_overlays(const datamunge_cvec_f64* inputs, size_t count, size_t height,
    size_t width, const datamunge_plot_AttributionMethod* methods, size_t n_methods,
    const datamunge_plot_AttributionOverlayOptions* options, datamunge_plot_Diagram** out) {
  if (!inputs || !count || !height || !width || !methods || !n_methods)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: need inputs, a size and methods");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: missing output");
  *out = NULL;
  const datamunge_plot_AttributionOverlayOptions defaults = {NULL, 0, .99, {0}, 32, datamunge_text_of("attribution")};
  if (!options) options = &defaults;
  if (options->n_labels && (!options->input_labels || options->n_labels != count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_attribution_overlays: one label per input");
  if (height > SIZE_MAX / width || n_methods > (SIZE_MAX - 1) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_attribution_overlays: image dimensions are too large");
  const size_t pixels = height * width;
  DATAMUNGE_TRY(check_shapes(inputs, count, pixels, methods, n_methods));
  if (!(options->quantile > 0 && options->quantile <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "attribution_scale: quantile must be in (0, 1]");
  if (count > SIZE_MAX / sizeof(double) / pixels / (1 + 3 * n_methods) ||
      count > SIZE_MAX / sizeof(datamunge_plot_SheetImage) / (n_methods + 1) ||
      n_methods + 1 > SIZE_MAX / sizeof(datamunge_plot_SheetRow) || count > SIZE_MAX / INDEX_SIZE ||
      n_methods > SIZE_MAX / NOTE_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_attribution_overlays: image dimensions are too large");
  const size_t samples = count * pixels;
  OverlayStorage storage = {
      datamunge_alloc(samples * (1 + 3 * n_methods) * sizeof(double)),
      datamunge_alloc(samples * sizeof(double)),
      datamunge_alloc((n_methods + 1) * count * sizeof(datamunge_plot_SheetImage)),
      datamunge_alloc((n_methods + 1) * sizeof(datamunge_plot_SheetRow)),
      options->n_labels ? NULL : datamunge_alloc(count * INDEX_SIZE),
      datamunge_alloc(n_methods * NOTE_SIZE)};
  const datamunge_status status = storage.values && storage.magnitudes && storage.images && storage.rows && storage.notes &&
      (options->n_labels || storage.indices) ? build_overlay(inputs, count, height, width, methods, n_methods, options, storage, out) : no_memory();
  datamunge_free(storage.values);
  datamunge_free(storage.magnitudes);
  datamunge_free(storage.images);
  datamunge_free(storage.rows);
  datamunge_free(storage.indices);
  datamunge_free(storage.notes);
  return status;
}
