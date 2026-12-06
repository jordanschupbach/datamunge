/** @file density_layers.c
 *  @brief Native densities, lattice counts and distribution plot layers.
 */
#include <datamunge/plot/density_layers.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief The double-precision value of pi. */
static const double pi = 0x1.921fb54442d18p+1;
/** @brief Grid and curve resolution used by convenience layers. */
enum {
  contour_points = 60,  /**< Number of points per contour grid axis. */
  ellipse_segments = 72 /**< Segments in the closed convenience ellipse. */
};
/** @brief Maximum optional squared-offset workspace for a density grid. */
static const size_t density_cache_bytes = 8 * 1024 * 1024;
/** @brief Historical categorical colors for the stacked ridge layers. */
static const datamunge_plot_RGB ridge_colors[] = {{37,99,235,1}, {234,88,12,1}, {22,163,74,1}, {147,51,234,1},
                                                 {220,38,38,1}, {8,145,178,1}, {202,138,4,1}, {219,39,119,1}};

/** @brief Reports that a density workspace allocation failed.
 *  @return DATAMUNGE_NO_MEMORY.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "density layers: out of memory");
}

/** @brief Reports a workspace exceeding addressable storage.
 *  @return DATAMUNGE_LENGTH_ERROR.
 */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "density layers: workspace exceeds storage capacity");
}

/** @brief Checks a matrix-shaped allocation for byte-count overflow.
 *  @param n Row count.
 *  @param columns Column count.
 *  @return Whether the double storage fits in a single object.
 */
static bool fits(size_t n, size_t columns) {
  return !n || columns <= (size_t)PTRDIFF_MAX / sizeof(double) / n;
}

/** @brief Checks that a plot builder can accept layers.
 *  @param plot Destination builder.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
static datamunge_status require_plot(datamunge_plot_PlotBuilder* plot) {
  return plot && plot->vt ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density layers: missing plot");
}

/** @brief Validates finite, equally long coordinate samples.
 *  @param x Horizontal values.
 *  @param y Vertical values.
 *  @param minimum Required sample length.
 *  @param who Operation name for the diagnostic.
 *  @return DATAMUNGE_OK or an input error.
 */
static datamunge_status require_xy(datamunge_cvec_f64 x, datamunge_cvec_f64 y, size_t minimum, const char* who) {
  if (x.size != y.size || x.size < minimum || (x.size && (!x.data || !y.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need equally long coordinate vectors with enough points", who);
  if (!fits(x.size, 1)) return too_large();
  for (size_t i = 0; i < x.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(x, i)) || !isfinite(datamunge_cvec_f64_get(y, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: nonfinite coordinate", who);
  return DATAMUNGE_OK;
}

/** @brief Computes sample mean, preserving input summation order.
 *  @param v Nonempty borrowed sample.
 *  @return Arithmetic mean.
 */
static double mean_of(datamunge_cvec_f64 v) {
  double sum = 0;
  for (size_t i = 0; i < v.size; ++i) sum += datamunge_cvec_f64_get(v, i);
  return sum / (double)v.size;
}

/** @brief Finds sample bounds, retaining the first minimum and last maximum.
 *  @param v Nonempty borrowed sample.
 *  @param low Receives the minimum.
 *  @param high Receives the maximum.
 */
static void minmax(datamunge_cvec_f64 v, double* low, double* high) {
  *low = *high = datamunge_cvec_f64_get(v, 0);
  for (size_t i = 1; i < v.size; ++i) {
    const double value = datamunge_cvec_f64_get(v, i);
    if (value < *low) *low = value;
    if (!(value < *high)) *high = value;
  }
}

/** @brief Sort callback for double samples.
 *  @param a First value address.
 *  @param b Second value address.
 *  @return Negative, zero or positive as a compares to b.
 */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Linear-interpolated type-7 quantile of a sorted, nonempty sample.
 *  @param sorted Ascending sample values.
 *  @param n Positive array length.
 *  @param probability Quantile in [0, 1].
 *  @return Interpolated sample quantile.
 */
static double quantile(const double* sorted, size_t n, double probability) {
  const double h = probability * (double)(n - 1);
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : n - 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

/** @brief Copies a sample into a sorted contiguous workspace.
 *  @param v Borrowed sample.
 *  @param out Receives library-owned sorted values.
 *  @return DATAMUNGE_OK or a storage error.
 */
static datamunge_status sorted_copy(datamunge_cvec_f64 v, double** out) {
  if (!fits(v.size, 1)) return too_large();
  *out = datamunge_alloc(v.size * sizeof(double));
  if (!*out) return no_memory();
  for (size_t i = 0; i < v.size; ++i) (*out)[i] = datamunge_cvec_f64_get(v, i);
  qsort(*out, v.size, sizeof(double), ascending);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_silverman_bandwidth(datamunge_cvec_f64 sample, double* out) {
  if (sample.size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "silverman_bandwidth: need at least 2 values");
  if (!sample.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "silverman_bandwidth: missing sample or output");
  double* s;
  DATAMUNGE_TRY(sorted_copy(sample, &s));
  const double mean = mean_of(datamunge_cvec_f64_of(s, sample.size));
  double ss = 0;
  for (size_t i = 0; i < sample.size; ++i) {
    const double d = s[i] - mean;
    ss += d * d;
  }
  const double sd = sqrt(ss / (double)(sample.size - 1));
  const double iqr = quantile(s, sample.size, .75) - quantile(s, sample.size, .25);
  const double robust = iqr / 1.34;
  double a = robust < sd ? robust : sd;
  if (!(a > 0)) a = sd > 0 ? sd : 1.0;
  *out = .9 * a * pow((double)sample.size, -.2);
  datamunge_free(s);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_kernel_density(datamunge_cvec_f64 sample, datamunge_cvec_f64 grid,
    double bandwidth, double* out) {
  if (sample.size < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_density: need at least 2 values");
  if (bandwidth < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_density: bandwidth must be nonnegative");
  if (!sample.data || (grid.size && (!grid.data || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_density: missing sample, grid or output");
  if (!fits(sample.size, 1) || !fits(grid.size, 1)) return too_large();
  double h = bandwidth;
  if (!(h > 0)) DATAMUNGE_TRY(datamunge_plot_silverman_bandwidth(sample, &h));
  const double c = 1.0 / ((double)sample.size * h * sqrt(2 * pi));
  for (size_t g = 0; g < grid.size; ++g) {
    double s = 0;
    const double at = datamunge_cvec_f64_get(grid, g);
    for (size_t i = 0; i < sample.size; ++i) {
      const double u = (at - datamunge_cvec_f64_get(sample, i)) / h;
      s += exp(-.5 * u * u);
    }
    out[g] = c * s;
  }
  return DATAMUNGE_OK;
}

/** @brief Doubled coordinates on the common lattice, even or odd on both axes. */
typedef struct HexKey {
  long x; /**< Doubled horizontal lattice position. */
  long y; /**< Doubled vertical lattice position. */
} HexKey;

/** @brief Converts a lattice key and its count to a data-space cell.
 *  @param bins Lattice dimensions and origin.
 *  @param x Doubled lattice x index.
 *  @param y Doubled lattice y index.
 *  @param count Number of contributing points.
 *  @return Cell center and count.
 */
static datamunge_plot_HexCell make_cell(const datamunge_plot_HexbinResult* bins, long x, long y, size_t count) {
  return (datamunge_plot_HexCell){bins->box[0] + .5 * (double)x * bins->width,
                                  bins->box[2] + .5 * (double)y * bins->height, count};
}

/** @brief Counts directly into a bounded dense lattice when its size is comparable to the sample.
 *  @param keys Borrowed doubled lattice positions.
 *  @param count Number of sample positions.
 *  @param bins Geometry and destination for occupied cells.
 *  @return True when the bins were filled. False lets the caller sort sparse keys instead.
 */
static bool dense_bins(const HexKey* keys, size_t count, datamunge_plot_HexbinResult* bins) {
  long max_x = 0, max_y = 0;
  for (size_t i = 0; i < count; ++i) {
    const HexKey k = keys[i];
    if (k.x < 0 || k.y < 0) return false;
    if (k.x > max_x) max_x = k.x;
    if (k.y > max_y) max_y = k.y;
  }
  if ((uintmax_t)max_x >= SIZE_MAX || (uintmax_t)max_y >= SIZE_MAX) return false;
  const size_t width = (size_t)max_x + 1, height = (size_t)max_y + 1;
  if (width > count * 4 / height || height > (size_t)PTRDIFF_MAX / sizeof(size_t) / width) return false;
  size_t* lattice = datamunge_calloc(width * height, sizeof(*lattice));
  if (!lattice) return false;
  size_t occupied = 0;
  for (size_t i = 0; i < count; ++i)
    if (!lattice[(size_t)keys[i].x * height + (size_t)keys[i].y]++) ++occupied;
  datamunge_plot_HexCell* cells = datamunge_alloc(occupied * sizeof(*cells));
  if (!cells) {
    datamunge_free(lattice);
    return false;
  }
  size_t next = 0;
  for (size_t x = 0; x < width; ++x)
    for (size_t y = 0; y < height; ++y) {
      const size_t n = lattice[x * height + y];
      if (n) cells[next++] = make_cell(bins, (long)x, (long)y, n);
    }
  datamunge_free(lattice);
  bins->cells = cells;
  bins->count = occupied;
  return true;
}

/** @brief Orders lattice keys lexicographically for bin aggregation.
 *  @param a First key address.
 *  @param b Second key address.
 *  @return Negative, zero or positive as a compares to b.
 */
static int hex_order(const void* a, const void* b) {
  const HexKey x = *(const HexKey*)a, y = *(const HexKey*)b;
  if (x.x != y.x) return (x.x > y.x) - (x.x < y.x);
  return (x.y > y.y) - (x.y < y.y);
}

/** @brief Picks the closest offset hexagonal center, preferring the integer grid on ties.
 *  @param u Scaled horizontal position.
 *  @param v Scaled vertical position.
 *  @param out Selected key.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW when a key is not representable.
 */
static datamunge_status hex_key(double u, double v, HexKey* out) {
  const double i1 = round(u), j1 = round(v);
  const double i2 = floor(u) + .5, j2 = floor(v) + .5;
  const double d1 = (u - i1) * (u - i1) + 3 * (v - j1) * (v - j1);
  const double d2 = (u - i2) * (u - i2) + 3 * (v - j2) * (v - j2);
  const double x = 2 * (d1 <= d2 ? i1 : i2), y = 2 * (d1 <= d2 ? j1 : j2);
  const double lower = (double)LONG_MIN;
  const double upper = LONG_MIN < -LONG_MAX ? -lower : (double)LONG_MAX + 1.0;
  if (!isfinite(x) || !isfinite(y) || x >= upper || x < lower || y >= upper || y < lower)
    return datamunge_error(DATAMUNGE_OVERFLOW, "hexbin: lattice coordinates overflow");
  *out = (HexKey){(long)x, (long)y};
  return DATAMUNGE_OK;
}

void datamunge_plot_HexbinResult_clear(datamunge_plot_HexbinResult* result) {
  if (!result) return;
  datamunge_free(result->cells);
  *result = (datamunge_plot_HexbinResult){0};
}

datamunge_status datamunge_plot_hexbin(datamunge_cvec_f64 x, datamunge_cvec_f64 y, size_t gridsize,
    datamunge_plot_HexbinResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hexbin: missing output");
  *out = (datamunge_plot_HexbinResult){0};
  DATAMUNGE_TRY(require_xy(x, y, 1, "hexbin"));
  if (x.size > (size_t)PTRDIFF_MAX / sizeof(HexKey) || x.size > (size_t)PTRDIFF_MAX / sizeof(datamunge_plot_HexCell))
    return too_large();
  if (!gridsize) gridsize = 1;
  double xmin, xmax, ymin, ymax;
  minmax(x, &xmin, &xmax);
  minmax(y, &ymin, &ymax);
  if (xmax == xmin) xmin -= .5, xmax += .5;
  if (ymax == ymin) ymin -= .5, ymax += .5;
  const double rounded = round((double)gridsize / sqrt(3.0));
  const double ny = rounded < 1.0 ? 1.0 : rounded;
  const double w = (xmax - xmin) / (double)gridsize, h = (ymax - ymin) / ny;
  HexKey* keys = datamunge_alloc(x.size * sizeof(*keys));
  if (!keys) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < x.size; ++i) {
    status = hex_key((datamunge_cvec_f64_get(x, i) - xmin) / w, (datamunge_cvec_f64_get(y, i) - ymin) / h, &keys[i]);
    if (status != DATAMUNGE_OK) goto done;
  }
  datamunge_plot_HexbinResult bins = {NULL, 0, w, h, {xmin, xmax, ymin, ymax}};
  if (dense_bins(keys, x.size, &bins)) {
    *out = bins;
    goto done;
  }
  qsort(keys, x.size, sizeof(*keys), hex_order);
  size_t count = 1;
  for (size_t i = 1; i < x.size; ++i) count += hex_order(&keys[i - 1], &keys[i]) != 0;
  datamunge_plot_HexCell* cells = datamunge_alloc(count * sizeof(*cells));
  if (!cells) {
    status = no_memory();
    goto done;
  }
  size_t cell = 0;
  for (size_t i = 0; i < x.size;) {
    size_t end = i + 1;
    while (end < x.size && hex_order(&keys[i], &keys[end]) == 0) ++end;
    cells[cell++] = make_cell(&bins, keys[i].x, keys[i].y, end - i);
    i = end;
  }
  bins.cells = cells;
  bins.count = count;
  *out = bins;
done:
  datamunge_free(keys);
  return status;
}

/** @brief Draws a prepared binning using a fitted or caller-supplied scale.
 *  @param plot Destination builder.
 *  @param bins Borrowed bin geometry and counts.
 *  @param options Coloring and color bar settings.
 *  @param values Scratch array with room for all counts.
 *  @return DATAMUNGE_OK or a drawing error.
 */
static datamunge_status draw_bins(datamunge_plot_PlotBuilder* plot, const datamunge_plot_HexbinResult* bins,
    datamunge_plot_HexbinOptions options, double* values) {
  for (size_t k = 0; k < bins->count; ++k) {
    const double count = (double)bins->cells[k].count;
    values[k] = options.log_counts ? log10(count) : count;
  }
  datamunge_plot_RGB palette[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];
  datamunge_plot_ColorScale fitted;
  const datamunge_plot_ColorScale* scale = options.scale;
  if (!scale) {
    double lo, hi;
    datamunge_plot_ColorScale_fit_range(values, bins->count, &lo, &hi);
    DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, palette));
    DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(lo, hi, palette, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &fitted));
    scale = &fitted;
  }
  const double du[] = {0, .5, .5, 0, -.5, -.5};
  const double dv[] = {1.0 / 3, 1.0 / 6, -1.0 / 6, -1.0 / 3, -1.0 / 6, 1.0 / 6};
  for (size_t k = 0; k < bins->count; ++k) {
    double x[6], y[6];
    for (size_t j = 0; j < 6; ++j) {
      x[j] = bins->cells[k].x + du[j] * bins->width * 1.02;
      y[j] = bins->cells[k].y + dv[j] * bins->height * 1.02;
    }
    datamunge_plot_RGB color;
    DATAMUNGE_TRY(datamunge_plot_ColorScale_color(scale, values[k], &color));
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 6, y, 6, color, true));
  }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, bins->box[0] - .5 * bins->width,
      bins->box[1] + .5 * bins->width));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, bins->box[2] - .5 * bins->height,
      bins->box[3] + .5 * bins->height));
  if (options.color_bar) {
    datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
    bar.label = options.log_counts ? datamunge_text_of("log10 count") : options.color_bar_label;
    DATAMUNGE_TRY(datamunge_plot_add_color_bar(plot, scale, &bar));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_hexbin(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_plot_HexbinOptions options, datamunge_plot_HexbinResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_hexbin: missing output");
  *out = (datamunge_plot_HexbinResult){0};
  DATAMUNGE_TRY(require_plot(plot));
  DATAMUNGE_TRY(datamunge_plot_hexbin(x, y, options.gridsize, out));
  double* values = datamunge_alloc(out->count * sizeof(double));
  const datamunge_status status = values ? draw_bins(plot, out, options, values) : no_memory();
  datamunge_free(values);
  if (status != DATAMUNGE_OK) datamunge_plot_HexbinResult_clear(out);
  return status;
}

void datamunge_plot_Density2D_clear(datamunge_plot_Density2D* density) {
  if (!density) return;
  datamunge_free(density->x);
  datamunge_free(density->y);
  datamunge_free(density->z);
  datamunge_free(density->at_points);
  *density = (datamunge_plot_Density2D){0};
}

/** @brief Borrowed bivariate sample with fixed product bandwidths and normalization. */
typedef struct ProductKernel {
  datamunge_cvec_f64 x; /**< Horizontal sample. */
  datamunge_cvec_f64 y; /**< Vertical sample. */
  double hx;           /**< Horizontal kernel standard deviation. */
  double hy;           /**< Vertical kernel standard deviation. */
  double scale;        /**< Normalization including the sample count. */
} ProductKernel;

/** @brief Evaluates the product kernel with summation in sample order.
 *  @param kernel Prepared sample and bandwidths.
 *  @param x Horizontal evaluation coordinate.
 *  @param y Vertical evaluation coordinate.
 *  @return Density at the supplied point.
 */
static double product_density(const ProductKernel* kernel, double x, double y) {
  double s = 0;
  for (size_t i = 0; i < kernel->x.size; ++i) {
    const double u = (x - datamunge_cvec_f64_get(kernel->x, i)) / kernel->hx;
    const double v = (y - datamunge_cvec_f64_get(kernel->y, i)) / kernel->hy;
    s += exp(-.5 * (u * u + v * v));
  }
  return kernel->scale * s;
}

/** @brief Stores squared one-axis distances for reuse across evaluation points.
 *  @param sample Borrowed coordinates on one axis.
 *  @param at Evaluation coordinate.
 *  @param bandwidth Kernel standard deviation.
 *  @param out Receives one squared offset per observation.
 */
static void squared_offsets(datamunge_cvec_f64 sample, double at, double bandwidth, double* out) {
  for (size_t i = 0; i < sample.size; ++i) {
    const double u = (at - datamunge_cvec_f64_get(sample, i)) / bandwidth;
    out[i] = u * u;
  }
}

/** @brief Evaluates grid points, reusing squared offsets whenever the workspace is available.
 *  @param kernel Prepared sample and bandwidths.
 *  @param density Grid whose z array receives evaluations.
 */
static void density_grid(const ProductKernel* kernel, datamunge_plot_Density2D* density) {
  const size_t n = density->n, points = kernel->x.size;
  double* offsets = n >= 8 && points <= density_cache_bytes / sizeof(double) / (n + 1)
      ? datamunge_alloc((n + 1) * points * sizeof(double)) : NULL;
  if (!offsets) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        density->z[i * n + j] = product_density(kernel, density->x[i], density->y[j]);
    return;
  }
  double* x2 = offsets + n * points;
  for (size_t j = 0; j < n; ++j)
    squared_offsets(kernel->y, density->y[j], kernel->hy, offsets + j * points);
  for (size_t i = 0; i < n; ++i) {
    squared_offsets(kernel->x, density->x[i], kernel->hx, x2);
    for (size_t j = 0; j < n; ++j) {
      const double* y2 = offsets + j * points;
      double sum = 0;
      for (size_t p = 0; p < points; ++p) sum += exp(-.5 * (x2[p] + y2[p]));
      density->z[i * n + j] = kernel->scale * sum;
    }
  }
  datamunge_free(offsets);
}

datamunge_status datamunge_plot_kernel_density_2d(datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    size_t n, double bandwidth_x, double bandwidth_y, datamunge_plot_Density2D* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel_density_2d: missing output");
  *out = (datamunge_plot_Density2D){0};
  DATAMUNGE_TRY(require_xy(x, y, 2, "kernel_density_2d"));
  if (n < 2) n = 2;
  if (!fits(n, n)) return too_large();
  if (!(bandwidth_x > 0)) DATAMUNGE_TRY(datamunge_plot_silverman_bandwidth(x, &bandwidth_x));
  if (!(bandwidth_y > 0)) DATAMUNGE_TRY(datamunge_plot_silverman_bandwidth(y, &bandwidth_y));
  datamunge_plot_Density2D result = {0};
  result.n = n;
  result.point_count = x.size;
  result.bandwidth_x = bandwidth_x;
  result.bandwidth_y = bandwidth_y;
  result.x = datamunge_alloc(n * sizeof(double));
  result.y = datamunge_alloc(n * sizeof(double));
  result.z = datamunge_alloc(n * n * sizeof(double));
  result.at_points = datamunge_alloc(x.size * sizeof(double));
  if (!result.x || !result.y || !result.z || !result.at_points) {
    datamunge_plot_Density2D_clear(&result);
    return no_memory();
  }

  double x0, x1, y0, y1;
  minmax(x, &x0, &x1);
  minmax(y, &y0, &y1);
  for (size_t i = 0; i < n; ++i) {
    const double t = (double)i / (double)(n - 1);
    result.x[i] = x0 - 3 * bandwidth_x + t * (x1 - x0 + 6 * bandwidth_x);
    result.y[i] = y0 - 3 * bandwidth_y + t * (y1 - y0 + 6 * bandwidth_y);
  }
  const ProductKernel kernel = {x, y, bandwidth_x, bandwidth_y,
      1.0 / ((double)x.size * 2 * pi * bandwidth_x * bandwidth_y)};
  density_grid(&kernel, &result);
  for (size_t i = 0; i < x.size; ++i)
    result.at_points[i] = product_density(&kernel, datamunge_cvec_f64_get(x, i), datamunge_cvec_f64_get(y, i));
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_density_levels(datamunge_cvec_f64 at_points, datamunge_cvec_f64 coverage, double* out) {
  if (!at_points.size || !at_points.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density_levels: density has no point values");
  if (coverage.size && (!coverage.data || !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density_levels: missing coverage or output");
  double* sorted;
  DATAMUNGE_TRY(sorted_copy(at_points, &sorted));
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < coverage.size; ++i) {
    const double p = datamunge_cvec_f64_get(coverage, i);
    if (!(p > 0 && p < 1)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density_levels: coverage must lie in (0, 1)");
      break;
    }
    out[i] = quantile(sorted, at_points.size, 1 - p);
  }
  datamunge_free(sorted);
  return status;
}

/** @brief Draws highest-density contours with strided views of the transposed grid.
 *  @param plot Destination builder.
 *  @param density Borrowed 60-by-60 density grid.
 *  @param coverage Requested sample shares.
 *  @param color Line color.
 *  @param width Line width.
 *  @param levels Workspace with one slot per requested share.
 *  @return DATAMUNGE_OK or a contour or threshold error.
 */
static datamunge_status draw_density_contours(datamunge_plot_PlotBuilder* plot, const datamunge_plot_Density2D* density,
    datamunge_cvec_f64 coverage, datamunge_plot_RGB color, double width, double* levels) {
  DATAMUNGE_TRY(datamunge_plot_density_levels(datamunge_cvec_f64_of(density->at_points, density->point_count),
      coverage, levels));
  const size_t n = density->n;
  datamunge_cvec_f64 rows[contour_points];
  for (size_t j = 0; j < n; ++j) rows[j] = (datamunge_cvec_f64){density->z + j, n, (ptrdiff_t)n};
  for (size_t i = 0; i < coverage.size; ++i)
    DATAMUNGE_TRY(datamunge_plot_contour(plot, density->x, n, density->y, n, rows, n, levels[i], color, width));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_density_contours(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_cvec_f64 coverage, datamunge_plot_RGB color, double stroke_width,
    datamunge_plot_Density2D* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_density_contours: missing output");
  *out = (datamunge_plot_Density2D){0};
  DATAMUNGE_TRY(require_plot(plot));
  if (!fits(coverage.size, 1)) return too_large();
  DATAMUNGE_TRY(datamunge_plot_kernel_density_2d(x, y, contour_points, 0, 0, out));
  double* levels = datamunge_alloc(coverage.size * sizeof(double));
  const datamunge_status status = levels ? draw_density_contours(plot, out, coverage, color, stroke_width, levels)
      : no_memory();
  datamunge_free(levels);
  if (status != DATAMUNGE_OK) datamunge_plot_Density2D_clear(out);
  return status;
}

datamunge_status datamunge_plot_ellipse_radius(double level, double* out) {
  if (!(level > 0 && level < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipse_radius: level must lie in (0, 1)");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipse_radius: missing output");
  *out = sqrt(-2.0 * log1p(-level));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_ellipse_points(const double center[2], const double covariance[3], double radius,
    size_t segments, double* x, double* y) {
  if (!center || !covariance || !x || !y)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ellipse_points: missing center, covariance or output");
  const double sxx = covariance[0], sxy = covariance[1], syy = covariance[2];
  if (!(radius >= 0) || !(sxx >= 0) || !(syy >= 0) || sxy * sxy > sxx * syy * (1 + 1e-12))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "ellipse_points: covariance must be positive semidefinite and radius nonnegative");
  if (segments < 8) segments = 8;
  if (segments == SIZE_MAX || !fits(segments + 1, 1)) return too_large();
  const double l11 = sqrt(sxx), l21 = l11 > 0 ? sxy / l11 : 0.0;
  const double remainder = syy - l21 * l21;
  const double l22 = sqrt(remainder > 0 ? remainder : 0);
  for (size_t k = 0; k <= segments; ++k) {
    const double t = 2 * pi * (double)(k % segments) / (double)segments;
    const double a = radius * cos(t), b = radius * sin(t);
    const double px = center[0] + l11 * a, py = center[1] + l21 * a + l22 * b;
    x[k] = fabs(px) < 1e-12 ? 0.0 : px;
    y[k] = fabs(py) < 1e-12 ? 0.0 : py;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_add_ellipse(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, double level, datamunge_plot_EllipseKind kind, datamunge_plot_RGB color,
    double fill_alpha, double out_x[73], double out_y[73]) {
  DATAMUNGE_TRY(require_plot(plot));
  DATAMUNGE_TRY(require_xy(x, y, 3, "add_ellipse"));
  const double center[] = {mean_of(x), mean_of(y)};
  const double n = (double)x.size;
  double sxx = 0, sxy = 0, syy = 0;
  for (size_t i = 0; i < x.size; ++i) {
    const double u = datamunge_cvec_f64_get(x, i) - center[0], v = datamunge_cvec_f64_get(y, i) - center[1];
    sxx += u * u;
    sxy += u * v;
    syy += v * v;
  }
  double div = n - 1;
  if (kind == DATAMUNGE_PLOT_ELLIPSE_MEAN) div *= n;
  const double covariance[] = {sxx / div, sxy / div, syy / div};
  double radius;
  DATAMUNGE_TRY(datamunge_plot_ellipse_radius(level, &radius));
  const size_t count = ellipse_segments + 1;
  DATAMUNGE_TRY(datamunge_plot_ellipse_points(center, covariance, radius, ellipse_segments, out_x, out_y));
  if (fill_alpha > 0) {
    datamunge_plot_RGB fill = color;
    fill.alpha = fill_alpha;
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, out_x, count, out_y, count, fill, true));
  }
  return datamunge_plot_line(plot, out_x, count, out_y, count, datamunge_text_of(""), color, 1.5);
}

/** @brief Finds the first maximum of a nonempty density profile.
 *  @param values Density values.
 *  @param count Positive array length.
 *  @return Maximum density.
 */
static double maximum(const double* values, size_t count) {
  double out = values[0];
  for (size_t i = 1; i < count; ++i)
    if (values[i] > out) out = values[i];
  return out;
}

/** @brief Draws the filled ridges from highest to lowest baseline.
 *  @param plot Destination builder.
 *  @param grid Shared grid of m positions.
 *  @param density Packed density rows.
 *  @param count Number of groups.
 *  @param m Number of grid points per group.
 *  @param hmax Overall largest density.
 *  @param options Rise and coloring controls.
 *  @param px Workspace for m + 2 path x values.
 *  @param py Workspace for m + 2 path y values.
 *  @return DATAMUNGE_OK or a drawing error.
 */
static datamunge_status draw_ridges(datamunge_plot_PlotBuilder* plot, const double* grid, const double* density,
    size_t count, size_t m, double hmax, datamunge_plot_RidgelineOptions options, double* px, double* py) {
  const datamunge_plot_RGB* palette = options.palette_count ? options.palette : ridge_colors;
  const size_t colors = options.palette_count ? options.palette_count : sizeof(ridge_colors) / sizeof(ridge_colors[0]);
  const datamunge_plot_RGB outline = {31, 41, 55, 1};
  px[0] = grid[0];
  memcpy(px + 1, grid, m * sizeof(double));
  px[m + 1] = grid[m - 1];
  for (size_t r = count; r-- > 0;) {
    const double* ridge = density + r * m;
    const double top = options.common_scale ? hmax : maximum(ridge, m);
    py[0] = py[m + 1] = (double)r;
    for (size_t k = 0; k < m; ++k)
      py[k + 1] = (double)r + options.overlap * ridge[k] / (top > 0 ? top : 1.0);
    datamunge_plot_RGB fill = palette[r % colors];
    fill.alpha = options.fill_alpha;
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, px, m + 2, py, m + 2, fill, true));
    DATAMUNGE_TRY(datamunge_plot_line(plot, grid, m, py + 1, m, datamunge_text_of(""), outline, 1.0));
  }
  return DATAMUNGE_OK;
}

/** @brief Sets ridge tick labels, generating one-based labels when none were supplied.
 *  @param plot Destination builder.
 *  @param labels Borrowed names.
 *  @param label_count Zero or count.
 *  @param count Number of groups.
 *  @param positions Scratch tick positions.
 *  @return DATAMUNGE_OK or a storage or drawing error.
 */
static datamunge_status ridge_ticks(datamunge_plot_PlotBuilder* plot, const datamunge_text* labels,
    size_t label_count, size_t count, double* positions) {
  for (size_t g = 0; g < count; ++g) positions[g] = (double)g;
  if (label_count) return datamunge_plot_y_ticks(plot, positions, count, labels, count);
  enum { bytes = 32 };
  if (count > (size_t)PTRDIFF_MAX / bytes || count > (size_t)PTRDIFF_MAX / sizeof(datamunge_text)) return too_large();
  char* text = datamunge_alloc(count * bytes);
  datamunge_text* names = datamunge_alloc(count * sizeof(*names));
  datamunge_status status;
  if (!text || !names) {
    status = no_memory();
  } else {
    for (size_t g = 0; g < count; ++g) {
      char* name = text + g * bytes;
      datamunge_text_snprintf(name, bytes, "%zu", g + 1);
      names[g] = datamunge_text_of(name);
    }
    status = datamunge_plot_y_ticks(plot, positions, count, names, count);
  }
  datamunge_free(names);
  datamunge_free(text);
  return status;
}

/** @brief Estimates each ridge on a shared grid and draws the stacked profiles.
 *  @param plot Destination builder.
 *  @param groups Borrowed sample rows.
 *  @param count Number of groups.
 *  @param labels Optional group names.
 *  @param label_count Number of supplied names.
 *  @param options Ridge settings.
 *  @param m Shared grid length.
 *  @param bw Workspace for bandwidths or tick positions.
 *  @param density Workspace for count rows of m densities.
 *  @param grid Scratch grid of m points.
 *  @param px Polygon x workspace of length m + 2.
 *  @param py Polygon y workspace of length m + 2.
 *  @return DATAMUNGE_OK or an input, storage or drawing error.
 */
static datamunge_status ridge_scene(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* groups,
    size_t count, const datamunge_text* labels, size_t label_count, datamunge_plot_RidgelineOptions options,
    size_t m, double* bw, double* density, double* grid, double* px, double* py) {
  double lo = INFINITY, hi = -INFINITY;
  for (size_t g = 0; g < count; ++g) {
    const datamunge_cvec_f64 group = groups[g];
    if (group.size < 2 || !group.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_ridgeline: each group needs at least 2 values");
    bw[g] = options.bandwidth;
    if (!(bw[g] > 0)) DATAMUNGE_TRY(datamunge_plot_silverman_bandwidth(group, &bw[g]));
    for (size_t i = 0; i < group.size; ++i) {
      const double v = datamunge_cvec_f64_get(group, i);
      if (v - 3 * bw[g] < lo) lo = v - 3 * bw[g];
      if (v + 3 * bw[g] > hi) hi = v + 3 * bw[g];
    }
  }
  for (size_t k = 0; k < m; ++k) grid[k] = lo + (hi - lo) * (double)k / (double)(m - 1);
  const datamunge_cvec_f64 coordinates = datamunge_cvec_f64_of(grid, m);
  double peak = 0;
  for (size_t g = 0; g < count; ++g) {
    DATAMUNGE_TRY(datamunge_plot_kernel_density(groups[g], coordinates, bw[g], density + g * m));
    const double local = maximum(density + g * m, m);
    if (local > peak) peak = local;
  }
  DATAMUNGE_TRY(draw_ridges(plot, grid, density, count, m, peak, options, px, py));
  DATAMUNGE_TRY(ridge_ticks(plot, labels, label_count, count, bw));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, lo, hi));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -.1, (double)(count - 1) + options.overlap + .1);
}

datamunge_status datamunge_plot_add_ridgeline(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* groups,
    size_t count, const datamunge_text* labels, size_t label_count, datamunge_plot_RidgelineOptions options) {
  if (!count || !groups)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_ridgeline: need at least one group");
  if (label_count && (label_count != count || !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_ridgeline: one label per group");
  DATAMUNGE_TRY(require_plot(plot));
  if (options.palette_count && !options.palette)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_ridgeline: missing palette");
  const size_t m = options.points < 16 ? 16 : options.points;
  if (m > SIZE_MAX - 2 || !fits(count, m) || !fits(m + 2, 2)) return too_large();
  double* bw = datamunge_alloc(count * sizeof(double));
  double* density = datamunge_alloc(count * m * sizeof(double));
  double* grid = datamunge_alloc(m * sizeof(double));
  double* path = datamunge_alloc((m + 2) * 2 * sizeof(double));
  const datamunge_status status = bw && density && grid && path ?
      ridge_scene(plot, groups, count, labels, label_count, options, m, bw, density, grid, path, path + m + 2)
      : no_memory();
  datamunge_free(path);
  datamunge_free(grid);
  datamunge_free(density);
  datamunge_free(bw);
  return status;
}

/** @brief Draws one normalized marginal profile along the given axis.
 *  @param plot Destination builder.
 *  @param sample Coordinates along the profile axis.
 *  @param lo Lower position of the evaluation grid or histogram.
 *  @param hi Upper position of the grid or histogram.
 *  @param base Baseline position on the perpendicular axis.
 *  @param stretch Perpendicular profile size.
 *  @param horizontal Whether this is the top profile.
 *  @param options Binning, smoothing and fill settings.
 *  @return DATAMUNGE_OK or an estimation, storage or drawing error.
 */
static datamunge_status marginal_profile(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 sample,
    double lo, double hi, double base, double stretch, bool horizontal, datamunge_plot_MarginalOptions options) {
  const size_t bins = options.bins ? options.bins : 1;
  const size_t m = options.density ? 128 : bins;
  if (m > SIZE_MAX - 2 || !fits(m + 2, 2)) return too_large();
  double* at = datamunge_alloc((m + 2) * sizeof(double));
  double* heights = datamunge_calloc(m + 2, sizeof(double));
  datamunge_status status;
  if (!at || !heights) {
    status = no_memory();
    goto done;
  }
  if (options.density) {
    for (size_t k = 0; k < m; ++k) at[k + 1] = lo + (hi - lo) * (double)k / 127.0;
    status = datamunge_plot_kernel_density(sample, datamunge_cvec_f64_of(at + 1, m), 0, heights + 1);
    if (status != DATAMUNGE_OK) goto done;
    const double mx = maximum(heights + 1, m);
    for (size_t k = 1; k <= m; ++k) {
      heights[k] /= mx > 0 ? mx : 1.0;
      heights[k] = base + stretch * heights[k];
    }
    at[0] = at[1];
    at[m + 1] = at[m];
    heights[0] = heights[m + 1] = base;
    status = datamunge_plot_polygon(plot, horizontal ? at : heights, m + 2, horizontal ? heights : at,
        m + 2, options.margin_color, true);
  } else {
    status = DATAMUNGE_OK;
    for (size_t i = 0; i < sample.size; ++i) {
      const double raw = (datamunge_cvec_f64_get(sample, i) - lo) / (hi - lo) * (double)bins;
      if (!isfinite(raw) || raw < 0) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "marginal_plot: histogram coordinates overflow");
        goto done;
      }
      const size_t bin = raw >= (double)bins ? bins - 1 : (size_t)raw;
      heights[bin] += 1;
    }
    for (size_t k = 0; k <= m; ++k) at[k] = lo + (hi - lo) * (double)k / (double)m;
    const double mx = maximum(heights, m);
    for (size_t k = 0; k < m; ++k) {
      const double value = heights[k] / (mx > 0 ? mx : 1.0);
      if (value <= 0) continue;
      const double top = base + stretch * value;
      const double x[] = {at[k], at[k + 1], at[k + 1], at[k]};
      const double y[] = {base, base, top, top};
      const double right[] = {base, top, top, base};
      const double vertical[] = {at[k], at[k], at[k + 1], at[k + 1]};
      status = datamunge_plot_polygon(plot, horizontal ? x : right, 4, horizontal ? y : vertical,
          4, options.margin_color, true);
      if (status != DATAMUNGE_OK) break;
    }
  }
done:
  datamunge_free(heights);
  datamunge_free(at);
  return status;
}

/** @brief Labels ticks only within the scatter area, excluding the marginal layers.
 *  @param plot Destination builder.
 *  @param lo Lower coordinate of the scatter area.
 *  @param hi Upper coordinate of the scatter area.
 *  @param horizontal Whether the ticks go on x.
 *  @return DATAMUNGE_OK or a storage or tick error.
 */
static datamunge_status scatter_ticks(datamunge_plot_PlotBuilder* plot, double lo, double hi, bool horizontal) {
  double* positions = NULL;
  size_t n = 0;
  DATAMUNGE_TRY(datamunge_plot_pretty_ticks(lo, hi, 5, &positions, &n));
  datamunge_status status;
  if (n > (size_t)PTRDIFF_MAX / DATAMUNGE_PLOT_FORMAT_VALUE_SIZE || n > (size_t)PTRDIFF_MAX / sizeof(datamunge_text)) {
    status = too_large();
  } else {
    char* text = datamunge_alloc(n * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
    datamunge_text* labels = datamunge_alloc(n * sizeof(*labels));
    if (!text || !labels) {
      status = no_memory();
    } else {
      for (size_t i = 0; i < n; ++i) {
        char* label = text + i * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE;
        datamunge_plot_format_value(positions[i], 3, label, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
        labels[i] = datamunge_text_of(label);
      }
      status = horizontal ? datamunge_plot_x_ticks(plot, positions, n, labels, n)
                          : datamunge_plot_y_ticks(plot, positions, n, labels, n);
    }
    datamunge_free(labels);
    datamunge_free(text);
  }
  datamunge_free(positions);
  return status;
}

/** @brief Draws the observed coordinates, packing either input only when strided.
 *  @param plot Destination builder.
 *  @param x Horizontal coordinates.
 *  @param y Vertical coordinates.
 *  @param color Marker color.
 *  @return DATAMUNGE_OK or a storage or drawing error.
 */
static datamunge_status marginal_points(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_plot_RGB color) {
  if (x.stride == 1 && y.stride == 1)
    return datamunge_plot_points(plot, x.data, x.size, y.data, y.size, datamunge_text_of(""), color, 3);
  if (!fits(x.size, 2)) return too_large();
  double* points = datamunge_alloc(2 * x.size * sizeof(double));
  if (!points) return no_memory();
  for (size_t i = 0; i < x.size; ++i) {
    points[i] = datamunge_cvec_f64_get(x, i);
    points[x.size + i] = datamunge_cvec_f64_get(y, i);
  }
  const datamunge_status status = datamunge_plot_points(plot, points, x.size, points + x.size, x.size,
      datamunge_text_of(""), color, 3);
  datamunge_free(points);
  return status;
}

datamunge_status datamunge_plot_marginal_plot(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x,
    datamunge_cvec_f64 y, datamunge_plot_MarginalOptions options) {
  DATAMUNGE_TRY(require_plot(plot));
  DATAMUNGE_TRY(require_xy(x, y, 2, "marginal_plot"));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y")));
  double x0, x1, y0, y1;
  minmax(x, &x0, &x1);
  minmax(y, &y0, &y1);
  const double xs = x1 > x0 ? x1 - x0 : 1.0, ys = y1 > y0 ? y1 - y0 : 1.0;
  const double xlo = x0 - .04 * xs, xhi = x1 + .04 * xs, ylo = y0 - .04 * ys, yhi = y1 + .04 * ys;
  const double top = yhi + .03 * ys, right = xhi + .03 * xs;
  DATAMUNGE_TRY(marginal_profile(plot, x, xlo, xhi, top, options.margin_share * ys, true, options));
  DATAMUNGE_TRY(marginal_profile(plot, y, ylo, yhi, right, options.margin_share * xs, false, options));
  DATAMUNGE_TRY(marginal_points(plot, x, y, options.point_color));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, xlo, right + options.margin_share * xs * 1.05));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, ylo, top + options.margin_share * ys * 1.05));
  DATAMUNGE_TRY(scatter_ticks(plot, xlo, xhi, true));
  DATAMUNGE_TRY(scatter_ticks(plot, ylo, yhi, false));
  settings->show_grid = false;
  return DATAMUNGE_OK;
}
