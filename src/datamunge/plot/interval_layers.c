/** @file interval_layers.c
 *  @brief Native interval plotting primitives.
 */
#include <datamunge/plot/interval_layers.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

datamunge_status datamunge_plot_add_step_ribbon(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper, double x_end,
    datamunge_plot_RGB color) {
  const size_t n = x.size;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_step_ribbon: need at least one step");
  if (lower.size != n || upper.size != n || !x.data || !lower.data || !upper.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_step_ribbon: vectors must have matching sizes");
  for (size_t i = 1; i < n; ++i)
    if (!(datamunge_cvec_f64_get(x, i) > datamunge_cvec_f64_get(x, i - 1)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_step_ribbon: x must increase");
  for (size_t i = 0; i < n; ++i)
    if (datamunge_cvec_f64_get(lower, i) > datamunge_cvec_f64_get(upper, i))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_step_ribbon: lower above upper");
  const double last = datamunge_cvec_f64_get(x, n - 1);
  if (isnan(x_end)) x_end = n > 1 ? last + (last - datamunge_cvec_f64_get(x, n - 2)) : last + 1.0;
  if (!(x_end > last))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_step_ribbon: x_end must exceed the last step");
  if (n > SIZE_MAX / (8 * sizeof(double)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "add_step_ribbon: could not allocate polygon");
  double* px = datamunge_alloc(n * 8 * sizeof(double));
  if (!px) return datamunge_error(DATAMUNGE_NO_MEMORY, "add_step_ribbon: could not allocate polygon");
  double* py = px + 4 * n;
  for (size_t i = 0; i < n; ++i) {
    const double left = datamunge_cvec_f64_get(x, i);
    const double right = i + 1 < n ? datamunge_cvec_f64_get(x, i + 1) : x_end;
    const size_t forward = 2 * i, backward = 4 * n - 2 * i - 2;
    px[forward] = px[backward + 1] = left;
    px[forward + 1] = px[backward] = right;
    py[forward] = py[forward + 1] = datamunge_cvec_f64_get(upper, i);
    py[backward] = py[backward + 1] = datamunge_cvec_f64_get(lower, i);
  }
  const datamunge_status status = datamunge_plot_polygon(plot, px, 4 * n, py, 4 * n, color, true);
  datamunge_free(px);
  return status;
}

/** @brief Counts match and nonempty views have backing storage. */
static bool matches(datamunge_cvec_f64 values, size_t count) {
  return values.size == count && (!count || values.data);
}

/** @brief Checks the strict x ordering used by bands and count charts. */
static bool increasing(datamunge_cvec_f64 x) {
  for (size_t i = 1; i < x.size; ++i)
    if (!(datamunge_cvec_f64_get(x, i - 1) < datamunge_cvec_f64_get(x, i))) return false;
  return true;
}

/** @brief An index and its numeric sort key. */
typedef struct ordered_row {
  double key; /**< Sort key, reversed for descending coverage. */
  size_t index; /**< Original row, used to preserve ties. */
} ordered_row;

/** @brief Ascending numeric keys, then missing keys, with ties in input order. */
static int compare_rows(const void* a, const void* b) {
  const ordered_row* x = a;
  const ordered_row* y = b;
  if (x->key < y->key) return -1;
  if (x->key > y->key) return 1;
  if (isnan(x->key) != isnan(y->key)) return isnan(x->key) ? 1 : -1;
  return (x->index > y->index) - (x->index < y->index);
}

/** @brief Reports a mismatched bound or centre vector. */
static datamunge_status mismatched(const char* who) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: vectors must have matching sizes", who);
}

/** @brief Reports failure to allocate plot scratch storage. */
static datamunge_status layer_no_memory(const char* who) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: could not allocate plot data", who);
}

/** @brief Maximum size of a six-digit general-format percentage label including terminator. */
enum { FAN_LABEL_SIZE = 32 /**< Bytes reserved for each fan legend label. */ };

/** @brief Formats the general six-significant-digit percentage, as C++ general format does. */
static datamunge_text format_fan_level(double level, char label[FAN_LABEL_SIZE]) {
  const double percent = level * 100.0;
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int n = datamunge_text_snprintf(label, FAN_LABEL_SIZE, "%g%%", percent);
  if (restore) (void)fesetround(rounding);
  return n >= 0 && n < FAN_LABEL_SIZE ? (datamunge_text){label, (size_t)n} : (datamunge_text){NULL, 0};
}

datamunge_status datamunge_plot_add_fan(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 center, const datamunge_plot_FanBand* bands, size_t count,
    datamunge_plot_RGB color) {
  const size_t n = x.size;
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_fan: need at least 2 positions");
  if (!plot || !x.data || !matches(center, n) || (count && !bands)) return mismatched("add_fan");
  if (!increasing(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_fan: x must increase");
  for (size_t k = 0; k < count; ++k) {
    const datamunge_plot_FanBand* band = &bands[k];
    if (!matches(band->lower, n) || !matches(band->upper, n)) return mismatched("add_fan");
    for (size_t i = 0; i < n; ++i)
      if (datamunge_cvec_f64_get(band->lower, i) > datamunge_cvec_f64_get(band->upper, i))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_fan: band lower bound above upper bound");
  }
  if (!count && x.stride == 1 && center.stride == 1)
    return datamunge_plot_line(plot, x.data, n, center.data, n, (datamunge_text){0}, color, 2);

  double* points = datamunge_calloc(n, (count ? 4 : 2) * sizeof(double));
  ordered_row* order = count ? datamunge_calloc(count, sizeof(*order)) : NULL;
  if (!points || (count && !order)) {
    datamunge_free(points);
    datamunge_free(order);
    return layer_no_memory("add_fan");
  }
  double* px = points;
  double* py = points + (count ? 2 * n : n);
  for (size_t i = 0; i < n; ++i) {
    px[i] = datamunge_cvec_f64_get(x, i);
    if (count) px[2 * n - 1 - i] = px[i];
  }
  for (size_t k = 0; k < count; ++k) order[k] = (ordered_row){-bands[k].level, k};
  if (count > 1) qsort(order, count, sizeof(*order), compare_rows);
  datamunge_status status = DATAMUNGE_OK;
  datamunge_plot_RGB fill = color;
  for (size_t k = 0; status == DATAMUNGE_OK && k < count; ++k) {
    const datamunge_plot_FanBand* band = &bands[order[k].index];
    for (size_t i = 0; i < n; ++i) {
      py[i] = datamunge_cvec_f64_get(band->upper, i);
      py[2 * n - 1 - i] = datamunge_cvec_f64_get(band->lower, i);
    }
    fill.alpha = 0.18 + 0.32 * (double)k / (double)count;
    status = datamunge_plot_polygon(plot, px, 2 * n, py, 2 * n, fill, true);
  }
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) py[i] = datamunge_cvec_f64_get(center, i);
    status = datamunge_plot_line(plot, px, n, py, n, (datamunge_text){0}, color, 2);
  }
  for (size_t k = 0; status == DATAMUNGE_OK && k < count; ++k) {
    char label[FAN_LABEL_SIZE];
    const datamunge_text text = format_fan_level(bands[order[k].index].level, label);
    fill.alpha = 0.18 + 0.32 * (double)k / (double)count;
    status = datamunge_plot_legend(plot, &text, 1, &fill, 1);
  }
  datamunge_free(order);
  datamunge_free(points);
  return status;
}

/** @brief Tests ascending interval order, with missing values following finite values and infinities. */
static bool estimate_before(datamunge_cvec_f64 values, size_t a, size_t b) {
  const double x = datamunge_cvec_f64_get(values, a), y = datamunge_cvec_f64_get(values, b);
  return x < y || (isnan(y) && !isnan(x));
}

/** @brief Stable merge sort over initialized input indices; scratch holds @p n indices. */
static void sort_estimates(datamunge_cvec_f64 values, size_t* order, size_t* scratch, size_t n) {
  const size_t block = 16;
  for (size_t lo = 0; lo < n; lo += block) {
    const size_t hi = n - lo < block ? n : lo + block;
    for (size_t j = lo + 1; j < hi; ++j) {
      const size_t k = order[j];
      size_t i = j;
      while (i > lo && estimate_before(values, k, order[i - 1])) {
        order[i] = order[i - 1];
        --i;
      }
      order[i] = k;
    }
  }
  size_t* src = order;
  size_t* dst = scratch;
  for (size_t width = block; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo < width ? n : lo + width;
      const size_t hi = n - mid < width ? n : mid + width;
      size_t a = lo, b = mid;
      for (size_t i = lo; i < hi; ++i)
        dst[i] = b < hi && (a == mid || estimate_before(values, src[b], src[a])) ? src[b++] : src[a++];
    }
    size_t* swap = src;
    src = dst;
    dst = swap;
  }
  if (src != order) memcpy(order, src, n * sizeof(*order));
}

datamunge_status datamunge_plot_interval_order(datamunge_cvec_f64 estimate, bool sort, size_t* order) {
  const size_t n = estimate.size;
  if (n && (!estimate.data || !order))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_order: missing input or output array");
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if (!sort || n < 2) return DATAMUNGE_OK;
  size_t* scratch = datamunge_calloc(n, sizeof(*scratch));
  if (!scratch) return layer_no_memory("interval_order");
  sort_estimates(estimate, order, scratch, n);
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

/** @brief Validates interval data before the plot is modified. */
static datamunge_status validate_intervals(datamunge_cvec_f64 estimate, datamunge_cvec_f64 lower,
    datamunge_cvec_f64 upper, const datamunge_plot_IntervalPlotOptions* options, bool inner) {
  const size_t n = estimate.size;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: need at least one estimate");
  if (!estimate.data || !matches(lower, n) || !matches(upper, n)
      || (inner && (!matches(options->inner_lower, n) || !matches(options->inner_upper, n))))
    return mismatched("interval_plot");
  if (options->label_count && (options->label_count != n || !options->labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: one label per estimate");
  if (options->point_color_count && (options->point_color_count != n || !options->point_colors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: one colour per estimate");
  for (size_t i = 0; i < n; ++i) {
    const double mid = datamunge_cvec_f64_get(estimate, i);
    if (datamunge_cvec_f64_get(lower, i) > mid || datamunge_cvec_f64_get(upper, i) < mid
        || (inner && (datamunge_cvec_f64_get(options->inner_lower, i) > mid
            || datamunge_cvec_f64_get(options->inner_upper, i) < mid)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: bounds must enclose their estimate");
    if (options->label_count && options->labels[i].size && !options->labels[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: missing label text");
  }
  return DATAMUNGE_OK;
}

/** @brief Sets a title and axis labels on a new interval or count plot. */
static datamunge_status layer_titles(datamunge_plot_PlotBuilder* plot, const char* title, const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief The decimal representation of a size_t occupies at most three digits per byte. */
enum { ROW_LABEL_SIZE = 3 * sizeof(size_t) + 1 /**< Bytes reserved for each decimal row label. */ };

/** @brief Writes a locale-independent decimal row label backwards into its slot. */
static datamunge_text number_label(size_t row, char label[ROW_LABEL_SIZE]) {
  char* end = label + ROW_LABEL_SIZE;
  char* start = end;
  do {
    *--start = (char)('0' + row % 10);
    row /= 10;
  } while (row);
  return (datamunge_text){start, (size_t)(end - start)};
}

datamunge_status datamunge_plot_interval_plot(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 estimate, datamunge_cvec_f64 lower, datamunge_cvec_f64 upper,
    const datamunge_plot_IntervalPlotOptions* options) {
  const datamunge_plot_IntervalPlotOptions defaults = {.reference = NAN, .color = {37, 99, 235, 1}};
  if (!options) options = &defaults;
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interval_plot: missing plot");
  const bool inner = options->inner_lower.size || options->inner_upper.size;
  DATAMUNGE_TRY(validate_intervals(estimate, lower, upper, options, inner));
  const size_t n = estimate.size;
  size_t* order = datamunge_calloc(n, sizeof(*order));
  double* columns = datamunge_calloc(n, (inner ? 6 : 4) * sizeof(double));
  datamunge_text* labels = datamunge_calloc(n, sizeof(*labels));
  datamunge_plot_RGB* colors = datamunge_calloc(n, sizeof(*colors));
  char* numbers = options->label_count ? NULL : datamunge_calloc(n, ROW_LABEL_SIZE);
  datamunge_status status;
  if (!order || !columns || !labels || !colors || (!options->label_count && !numbers)) {
    status = layer_no_memory("interval_plot");
    goto done;
  }
  status = datamunge_plot_interval_order(estimate, options->sort, order);
  if (status != DATAMUNGE_OK) goto done;

  double* x = columns;
  double* y = columns + n;
  double* lo = columns + 2 * n;
  double* hi = columns + 3 * n;
  double* il = inner ? columns + 4 * n : NULL;
  double* ih = inner ? columns + 5 * n : NULL;
  for (size_t row = 0; row < n; ++row) {
    const size_t i = order[row];
    x[row] = datamunge_cvec_f64_get(estimate, i);
    y[row] = (double)row;
    lo[row] = datamunge_cvec_f64_get(lower, i);
    hi[row] = datamunge_cvec_f64_get(upper, i);
    if (inner) {
      il[row] = datamunge_cvec_f64_get(options->inner_lower, i);
      ih[row] = datamunge_cvec_f64_get(options->inner_upper, i);
    }
    colors[row] = options->point_color_count ? options->point_colors[i] : options->color;
    labels[row] = options->label_count ? options->labels[i] : number_label(i + 1, numbers + row * ROW_LABEL_SIZE);
  }
  status = layer_titles(plot, "", "estimate", "");
  if (status == DATAMUNGE_OK && !isnan(options->reference))
    status = datamunge_plot_abline_v(plot, options->reference, (datamunge_plot_RGB){148, 163, 184, 1}, 1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_segments(plot, lo, n, y, n, hi, n, y, n, options->color, 1.5);
  if (status == DATAMUNGE_OK && inner)
    status = datamunge_plot_segments(plot, il, n, y, n, ih, n, y, n, options->color, 4.5);
  if (status == DATAMUNGE_OK) status = datamunge_plot_points_colored(plot, x, n, y, n, colors, n, 4.5);
  if (status == DATAMUNGE_OK) status = datamunge_plot_y_ticks(plot, y, n, labels, n);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), -0.7, (double)n - 0.3);
done:
  datamunge_free(numbers);
  datamunge_free(colors);
  datamunge_free(labels);
  datamunge_free(columns);
  datamunge_free(order);
  return status;
}

datamunge_status datamunge_plot_rootogram(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 counts, datamunge_cvec_f64 observed, datamunge_cvec_f64 expected,
    datamunge_plot_RootogramStyle style) {
  const size_t n = counts.size;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rootogram: need at least one count");
  if (!plot || !counts.data || !matches(observed, n) || !matches(expected, n)) return mismatched("rootogram");
  if (!increasing(counts)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rootogram: x must increase");
  for (size_t i = 0; i < n; ++i)
    if (datamunge_cvec_f64_get(observed, i) < 0 || datamunge_cvec_f64_get(expected, i) < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rootogram: frequencies must be nonnegative");
  double* curve = style != DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED ? datamunge_calloc(n, 2 * sizeof(double)) : NULL;
  if (style != DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED && !curve) return layer_no_memory("rootogram");
  const double width = n > 1 ? 0.8 * (datamunge_cvec_f64_get(counts, 1) - datamunge_cvec_f64_get(counts, 0)) : 0.8;
  double half = width / 2;
  const datamunge_plot_RGB grey = {148, 163, 184, 1}, axis = {55, 65, 81, 1}, red = {220, 38, 38, 1};
  datamunge_status status = layer_titles(plot, "Rootogram", "count", "sqrt(Frequency)");
  for (size_t i = 0; status == DATAMUNGE_OK && i < n; ++i) {
    const double k = datamunge_cvec_f64_get(counts, i);
    const double so = sqrt(datamunge_cvec_f64_get(observed, i));
    const double sx = sqrt(datamunge_cvec_f64_get(expected, i));
    if (curve) {
      curve[i] = k;
      curve[n + i] = sx;
    }
    double lo = 0, hi = so;
    if (style == DATAMUNGE_PLOT_ROOTOGRAM_HANGING) lo = sx - so, hi = sx;
    if (style == DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED) hi = sx - so;
    const double bottom = hi < lo ? hi : lo, top = lo < hi ? hi : lo;
    const double x[] = {k - half, k + half, k + half, k - half};
    const double y[] = {bottom, bottom, top, top};
    status = datamunge_plot_polygon(plot, x, 4, y, 4, grey, true);
  }
  if (status == DATAMUNGE_OK) status = datamunge_plot_abline(plot, 0, 0, axis, 1);
  if (status == DATAMUNGE_OK && curve)
    status = datamunge_plot_line(plot, curve, n, curve + n, n, (datamunge_text){0}, red, 2);
  if (status == DATAMUNGE_OK && curve)
    status = datamunge_plot_points(plot, curve, n, curve + n, n, (datamunge_text){0}, red, 3);
  datamunge_free(curve);
  return status;
}

datamunge_status datamunge_plot_small_multiples(const datamunge_text* levels, size_t count,
    datamunge_plot_FacetPanel panel, datamunge_plot_FacetDraw draw, void* context,
    const datamunge_plot_SmallMultipleOptions* options, datamunge_plot_SmallMultipleGrid* grid) {
  const datamunge_plot_SmallMultipleOptions defaults = {0, true, true, 360, 300, {NULL, 0}};
  if (!options) options = &defaults;
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: need at least one level");
  if (!levels || !panel || !draw || !grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: missing levels, callback or output");
  double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    datamunge_plot_PlotBuilder plot;
    if (levels[i].size && !levels[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: missing level text");
    DATAMUNGE_TRY(panel(context, i, &plot));
    DATAMUNGE_TRY(datamunge_plot_set_text(&plot, DATAMUNGE_PLOT_TITLE, levels[i]));
    DATAMUNGE_TRY(draw(context, i, &plot));
    double bounds[4];
    datamunge_plot_data_bounds(&plot, bounds);
    if (!isnan(bounds[0])) {
      if (bounds[0] < x0) x0 = bounds[0];
      if (x1 < bounds[1]) x1 = bounds[1];
    }
    if (!isnan(bounds[2])) {
      if (bounds[2] < y0) y0 = bounds[2];
      if (y1 < bounds[3]) y1 = bounds[3];
    }
  }
  const double px = x1 > x0 ? 0.05 * (x1 - x0) : 0.5;
  const double py = y1 > y0 ? 0.05 * (y1 - y0) : 0.5;
  const size_t cols = options->columns ? options->columns : (size_t)ceil(sqrt((double)count));
  const size_t rows = (count + cols - 1) / cols;
  if (!rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RLayout::create: rows and cols must be positive");
  const bool share_x = options->share_x && x0 <= x1, share_y = options->share_y && y0 <= y1;
  for (size_t i = 0; (share_x || share_y) && i < count; ++i) {
    datamunge_plot_PlotBuilder plot;
    DATAMUNGE_TRY(panel(context, i, &plot));
    datamunge_plot_PlotSettings* settings = datamunge_plot_settings(&plot);
    if (share_x) DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x0 - px, x1 + px));
    if (share_y) DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, y0 - py, y1 + py));
  }
  *grid = (datamunge_plot_SmallMultipleGrid){rows, cols, cols * options->panel_width,
      rows * options->panel_height + (options->title.size ? 40 : 0)};
  return DATAMUNGE_OK;
}

/** @brief Endpoints of one group's row list, indexed by first occurrence of its label. */
typedef struct facet_rows {
  size_t first; /**< First input row. */
  size_t last; /**< Most recent input row. */
} facet_rows;

/** @brief Temporary inputs and reused point buffers for grouped facet drawing. */
typedef struct scatter_facets {
  datamunge_plot_FacetPanel panel; /**< Caller-supplied panel provider. */
  void* context; /**< Caller-supplied state. */
  datamunge_cvec_f64 x; /**< Horizontal coordinates. */
  datamunge_cvec_f64 y; /**< Vertical coordinates. */
  const facet_rows* rows; /**< Groups in first-occurrence order. */
  const size_t* next; /**< Successor of each input row, or SIZE_MAX at the last row in each group. */
  double* px; /**< Horizontal scratch array. */
  double* py; /**< Vertical scratch array. */
} scatter_facets;

/** @brief Requests one of the caller's plots for a scatter facet. */
static datamunge_status scatter_panel(void* context, size_t index, datamunge_plot_PlotBuilder* out) {
  const scatter_facets* facets = context;
  return facets->panel(facets->context, index, out);
}

/** @brief Emits the points of a group in their original order. */
static datamunge_status draw_scatter(void* context, size_t index, datamunge_plot_PlotBuilder* plot) {
  const scatter_facets* facets = context;
  size_t n = 0;
  for (size_t i = facets->rows[index].first; i != SIZE_MAX; i = facets->next[i]) {
    facets->px[n] = datamunge_cvec_f64_get(facets->x, i);
    facets->py[n] = datamunge_cvec_f64_get(facets->y, i);
    ++n;
  }
  return datamunge_plot_points(plot, facets->px, n, facets->py, n, (datamunge_text){0},
      (datamunge_plot_RGB){37, 99, 235, 1}, 3);
}

/** @brief Compares the full contents of two possibly empty text views. */
static bool same_level(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (!a.size || memcmp(a.data, b.data, a.size) == 0);
}

datamunge_status datamunge_plot_scatter_facets(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    const datamunge_text* groups, size_t group_count, datamunge_plot_FacetPanel panel, void* context,
    const datamunge_plot_SmallMultipleOptions* options, datamunge_plot_SmallMultipleGrid* grid) {
  const size_t n = x.size;
  if (!n || !x.data || !matches(y, n) || !groups || group_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: x, y and group must be nonempty and equally long");
  if (!panel || !grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: missing callback or output");
  for (size_t i = 0; i < n; ++i)
    if (groups[i].size && !groups[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "small_multiples: missing group text");
  datamunge_text* levels = datamunge_calloc(n, sizeof(*levels));
  facet_rows* rows = datamunge_calloc(n, sizeof(*rows));
  size_t* next = datamunge_calloc(n, sizeof(*next));
  double* data = datamunge_calloc(n, 2 * sizeof(double));
  datamunge_status status;
  if (!levels || !rows || !next || !data) {
    status = layer_no_memory("small_multiples");
    goto done;
  }
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t group = 0;
    while (group < count && !same_level(levels[group], groups[i])) ++group;
    if (group == count) {
      levels[count++] = groups[i];
      rows[group].first = i;
    } else next[rows[group].last] = i;
    rows[group].last = i;
    next[i] = SIZE_MAX;
  }
  scatter_facets facets = {panel, context, x, y, rows, next, data, data + n};
  status = datamunge_plot_small_multiples(levels, count, scatter_panel, draw_scatter, &facets, options, grid);
done:
  datamunge_free(data);
  datamunge_free(next);
  datamunge_free(rows);
  datamunge_free(levels);
  return status;
}
