/** @file reconstruction_plots.c
 *  @brief Mean squared errors, ranked selection, and native reconstruction sheets.
 */
#include <datamunge/plot/reconstruction_plots.h>

#include "detail/ranked_scores.h"

#include <datamunge/base/alloc.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief Space for default sample labels, MSE captions and rank captions. */
enum { CAPTION_BYTES = 48 /**< Bytes per caption. */ };

/** @brief Reports inability to allocate reconstruction scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate reconstruction storage");
}

/** @brief Reports a reconstruction count or shape outside the representable range. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reconstruction dimensions are too large");
}

datamunge_status datamunge_plot_reconstruction_errors(const datamunge_cvec_f64* input, size_t count,
    const datamunge_cvec_f64* output, size_t n_output, double* errors) {
  if (!input || !output || !errors || !count || count != n_output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_errors: need one reconstruction per input");
  for (size_t i = 0; i < count; ++i) {
    if (!input[i].data || !output[i].data || !input[i].size || input[i].size != output[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_errors: sizes differ");
    double sum = 0;
    for (size_t k = 0; k < input[i].size; ++k) {
      const double x = datamunge_cvec_f64_get(input[i], k), y = datamunge_cvec_f64_get(output[i], k);
      if (!isfinite(x) || !isfinite(y))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_errors: values must be finite");
      const double delta = x - y;
      sum += delta * delta;
    }
    errors[i] = sum / (double)input[i].size;
  }
  return DATAMUNGE_OK;
}

/** @brief Prepares ascending error ranks, preserving original row order on ties. */
static void rank_errors(datamunge_cvec_f64 errors, RankedScore* order) {
  for (size_t i = 0; i < errors.size; ++i) order[i] = (RankedScore){datamunge_cvec_f64_get(errors, i), i};
  qsort(order, errors.size, sizeof(*order), datamunge_rank_lowest_first);
}

/** @brief Maps a display column to its original sample index using the ascending ranks. */
static size_t chosen_index(const RankedScore* order, size_t n, size_t count,
    datamunge_plot_ReconstructionSelection select, size_t column) {
  if (select == DATAMUNGE_PLOT_RECONSTRUCTION_FIRST) return column;
  if (select == DATAMUNGE_PLOT_RECONSTRUCTION_BEST) return order[column].index;
  if (select == DATAMUNGE_PLOT_RECONSTRUCTION_WORST) return order[n - 1 - column].index;
  const size_t best = count - count / 2;
  return column < best ? order[column].index : order[n - count + column].index;
}

datamunge_status datamunge_plot_select_reconstructions(datamunge_cvec_f64 errors, size_t count,
    datamunge_plot_ReconstructionSelection select, size_t* out) {
  if (count > errors.size) count = errors.size;
  if (!count) return DATAMUNGE_OK;
  if (!errors.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "select_reconstructions: missing errors or output");
  if (select == DATAMUNGE_PLOT_RECONSTRUCTION_FIRST) {
    for (size_t i = 0; i < count; ++i) out[i] = i;
    return DATAMUNGE_OK;
  }
  if (errors.size > SIZE_MAX / sizeof(RankedScore)) return too_large();
  RankedScore* order = datamunge_alloc(errors.size * sizeof(*order));
  if (!order) return no_memory();
  rank_errors(errors, order);
  for (size_t i = 0; i < count; ++i) out[i] = chosen_index(order, errors.size, count, select, i);
  datamunge_free(order);
  return DATAMUNGE_OK;
}

/** @brief Borrowed arrays and dimensions shared by the reconstruction sheet builder. */
typedef struct Reconstruction {
  const datamunge_cvec_f64* input; /**< Original images. */
  const datamunge_cvec_f64* output; /**< Reconstructed images. */
  size_t count; /**< Number of images in each array. */
  size_t height; /**< Common height. */
  size_t width; /**< Common width. */
} Reconstruction;

/** @brief Storage owned until the image-sheet builder copies its images and labels. */
typedef struct SheetStorage {
  datamunge_plot_SheetImage* tiles; /**< Input, reconstruction, and difference image descriptors. */
  char* captions; /**< Three labels per column. */
  double* pixels; /**< Differences and packed copies of any strided selected images. */
} SheetStorage;

/** @brief Writes one decimal loss with std::format-compatible rounding. */
static void decimal_loss(char* text, size_t capacity, const char* format, double value) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(text, capacity, format, value);
  if (restore) (void)fesetround(rounding);
}

/** @brief Borrows a contiguous image or packs a strided image into the next scratch segment. */
static const double* pack_image(datamunge_cvec_f64 view, double** storage) {
  if (view.stride == 1) return view.data;
  double* packed = *storage;
  for (size_t i = 0; i < view.size; ++i) packed[i] = datamunge_cvec_f64_get(view, i);
  *storage += view.size;
  return packed;
}

/** @brief Builds the three native sheet rows after ranking and validating their images. */
static datamunge_status draw_reconstruction(const Reconstruction data, const datamunge_plot_ReconstructionOptions* options,
    const double* errors, const RankedScore* order, const size_t* rank, size_t selected, SheetStorage storage,
    datamunge_plot_Diagram** out) {
  const size_t pixels = data.height * data.width;
  double peak = 0, mean = 0;
  for (size_t i = 0; i < data.count; ++i) mean += errors[i];
  mean /= (double)data.count;
  size_t low = data.count, high = 0;
  double* next = storage.pixels;
  for (size_t column = 0; column < selected; ++column) {
    const size_t i = chosen_index(order, data.count, selected, options->selection, column);
    const double* x = pack_image(data.input[i], &next);
    const double* y = pack_image(data.output[i], &next);
    double* difference = next;
    next += pixels;
    for (size_t k = 0; k < pixels; ++k) {
      difference[k] = fabs(x[k] - y[k]);
      if (peak < difference[k]) peak = difference[k];
    }
    char* caption = storage.captions + 3 * CAPTION_BYTES * column;
    datamunge_text name;
    if (options->n_labels) name = options->labels[i];
    else {
      datamunge_text_snprintf(caption, CAPTION_BYTES, "%zu", i);
      name = datamunge_text_of(caption);
    }
    decimal_loss(caption + CAPTION_BYTES, CAPTION_BYTES, "%.3g", errors[i]);
    datamunge_text_snprintf(caption + 2 * CAPTION_BYTES, CAPTION_BYTES, "rank %zu", rank[i]);
    storage.tiles[column] = (datamunge_plot_SheetImage){data.height, data.width, 1, x, pixels, name};
    storage.tiles[selected + column] = (datamunge_plot_SheetImage){data.height, data.width, 1, y, pixels,
      datamunge_text_of(caption + CAPTION_BYTES)};
    storage.tiles[2 * selected + column] = (datamunge_plot_SheetImage){data.height, data.width, 1, difference, pixels,
      datamunge_text_of(caption + 2 * CAPTION_BYTES)};
    if (rank[i] < low) low = rank[i];
    if (high < rank[i]) high = rank[i];
  }
  char mean_text[CAPTION_BYTES], a[96], b[128], c[96];
  decimal_loss(mean_text, sizeof(mean_text), "%.4g", mean);
  datamunge_text_snprintf(a, sizeof(a), "%zu samples; mean MSE %s", data.count, mean_text);
  datamunge_text_snprintf(b, sizeof(b), "captions: MSE; ranks %zu–%zu of %zu", low, high, data.count);
  decimal_loss(c, sizeof(c), "scale 0 to %.3g", peak);
  const datamunge_plot_SheetRow rows[] = {
      {datamunge_text_of("input"), datamunge_text_of(a), storage.tiles, selected, options->low, options->high, DATAMUNGE_PLOT_SHEET_SCALE_GREY},
      {datamunge_text_of("reconstruction"), datamunge_text_of(b), storage.tiles + selected, selected, options->low, options->high,
       DATAMUNGE_PLOT_SHEET_SCALE_GREY},
      {datamunge_text_of("|difference|"), datamunge_text_of(c), storage.tiles + 2 * selected, selected, 0, peak > 0 ? peak : 1,
       DATAMUNGE_PLOT_SHEET_SCALE_HEAT}};
  datamunge_plot_ImageSheetOptions sheet = datamunge_plot_ImageSheetOptions_default();
  sheet.title = options->title;
  sheet.columns = selected;
  sheet.tile = .85;
  sheet.label_width = 2.6;
  return datamunge_plot_image_sheet(rows, 3, &sheet, out);
}

/** @brief Validates dimensions and allocates only enough image scratch for the selected rows. */
static datamunge_status reconstruction_sheet(Reconstruction data, const datamunge_plot_ReconstructionOptions* options,
    double* errors, datamunge_plot_Diagram** out) {
  if (!data.height || !data.width || data.height > SIZE_MAX / data.width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstructions: images must be height × width");
  const size_t pixels = data.height * data.width;
  for (size_t i = 0; i < data.count; ++i)
    if (data.input[i].size != pixels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstructions: images must be height × width");
  if (options->n_labels && (!options->labels || options->n_labels != data.count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstructions: one label per sample");
  if (!(options->high > options->low))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstructions: high must exceed low");
  if (!options->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_sheet: columns, max_side and tile must be positive");
  const size_t selected = options->count < data.count ? options->count : data.count;
  if (data.count > SIZE_MAX / sizeof(RankedScore) || selected > SIZE_MAX / sizeof(datamunge_plot_SheetImage) / 3 ||
      selected > SIZE_MAX / CAPTION_BYTES / 3 || selected > SIZE_MAX / sizeof(double) / pixels / 3)
    return too_large();
  RankedScore* order = datamunge_alloc(data.count * sizeof(*order));
  size_t* rank = datamunge_alloc(data.count * sizeof(*rank));
  if (!order || !rank) {
    datamunge_free(order);
    datamunge_free(rank);
    return no_memory();
  }
  rank_errors(datamunge_cvec_f64_of(errors, data.count), order);
  for (size_t i = 0; i < data.count; ++i) rank[order[i].index] = i + 1;
  size_t packed = selected;
  for (size_t column = 0; column < selected; ++column) {
    const size_t i = chosen_index(order, data.count, selected, options->selection, column);
    packed += (data.input[i].stride != 1) + (data.output[i].stride != 1);
  }
  SheetStorage storage = {datamunge_alloc(3 * selected * sizeof(*storage.tiles)),
      datamunge_alloc(3 * selected * CAPTION_BYTES), datamunge_alloc(packed * pixels * sizeof(double))};
  const datamunge_status status = storage.tiles && storage.captions && storage.pixels ?
      draw_reconstruction(data, options, errors, order, rank, selected, storage, out) : no_memory();
  datamunge_free(storage.pixels);
  datamunge_free(storage.captions);
  datamunge_free(storage.tiles);
  datamunge_free(rank);
  datamunge_free(order);
  return status;
}

datamunge_status datamunge_plot_reconstructions(const datamunge_cvec_f64* input, size_t count,
    const datamunge_cvec_f64* output, size_t n_output, size_t height, size_t width,
    const datamunge_plot_ReconstructionOptions* options, datamunge_plot_Diagram** out) {
  if (!count || count != n_output || !input || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_errors: need one reconstruction per input");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstructions: missing diagram output");
  *out = NULL;
  const datamunge_plot_ReconstructionOptions defaults = {NULL, 0, 10, DATAMUNGE_PLOT_RECONSTRUCTION_FIRST, {0}, 0, 1};
  if (!options) options = &defaults;
  if (count > SIZE_MAX / sizeof(double)) return too_large();
  double* errors = datamunge_alloc(count * sizeof(*errors));
  if (!errors) return no_memory();
  datamunge_status status = datamunge_plot_reconstruction_errors(input, count, output, n_output, errors);
  if (status == DATAMUNGE_OK)
    status = reconstruction_sheet((Reconstruction){input, output, count, height, width}, options, errors, out);
  datamunge_free(errors);
  return status;
}
