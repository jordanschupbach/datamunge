/** @file loss_landscape.c
 *  @brief Native filter-normalized perturbations, loss sampling and plots.
 */
#include <datamunge/plot/loss_landscape.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/log_axis.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/random.h>

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

/** @brief Seeded polar normal sampler with a cached first variate. */
typedef struct Gaussian {
  datamunge_random_MersenneTwister64 rng; /**< Raw 64-bit generator. */
  double saved; /**< First variate of the preceding pair. */
  bool ready; /**< Whether saved is available. */
} Gaussian;

/** @brief Maps one full engine word to a canonical double in [0, 1). */
static double canonical(Gaussian* state) {
  const double value = (0.0 + (double)datamunge_random_MersenneTwister64_next(&state->rng)) / 0x1p64;
  return value < 1.0 ? value : 0x1.fffffffffffffp-1;
}

/** @brief Samples the polar Box–Muller pair in the legacy libstdc++ order. */
static double normal(Gaussian* state) {
  if (state->ready) {
    state->ready = false;
    return state->saved + 0.0;
  }
  double x, y, radius;
  do {
    x = 2.0 * canonical(state) - 1.0;
    y = 2.0 * canonical(state) - 1.0;
    radius = x * x + y * y;
  } while (radius > 1 || radius == 0);
  const double multiplier = sqrt(-2 * log(radius) / radius);
  state->saved = x * multiplier;
  state->ready = true;
  return y * multiplier + 0.0;
}

datamunge_status datamunge_plot_filter_normalized_direction(datamunge_cvec_f64 weights,
    const datamunge_plot_ParameterGroup* groups, size_t count, uint64_t seed, double* out) {
  if ((count && !groups) || (weights.size && (!weights.data || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter_normalized_direction: missing groups, weights or output");
  size_t left = weights.size;
  for (size_t g = 0; g < count; ++g) {
    if (groups[g].size > left)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter_normalized_direction: group sizes must sum to the parameter count");
    left -= groups[g].size;
  }
  if (left)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "filter_normalized_direction: group sizes must sum to the parameter count");
  Gaussian state;
  datamunge_random_MersenneTwister64_seed(&state.rng, seed);
  state.ready = false;
  for (size_t g = 0, begin = 0; g < count; ++g) {
    const size_t end = begin + groups[g].size;
    double wn = 0, dn = 0;
    for (size_t k = begin; k < end; ++k) {
      out[k] = normal(&state);
      const double w = datamunge_cvec_f64_get(weights, k);
      wn += w * w;
      dn += out[k] * out[k];
    }
    const double scale = groups[g].perturb && wn > 0 && dn > 0 ? sqrt(wn / dn) : 0.0;
    for (size_t k = begin; k < end; ++k) out[k] *= scale;
    begin = end;
  }
  return DATAMUNGE_OK;
}

/** @brief Checks the center and each direction before sampling. */
static datamunge_status check_direction(datamunge_cvec_f64 theta, datamunge_cvec_f64 d) {
  if (!theta.size || theta.size != d.size || !theta.data || !d.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss_landscape: directions must match the parameters");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_loss_slice(datamunge_plot_LossAtParameters loss, void* user,
    datamunge_cvec_f64 theta, datamunge_cvec_f64 direction, datamunge_cvec_f64 alphas, double* workspace, double* out) {
  DATAMUNGE_TRY(check_direction(theta, direction));
  if (alphas.size && (!loss || !workspace || !out || !alphas.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss_landscape: missing sampling storage or callback");
  for (size_t i = 0; i < alphas.size; ++i) {
    const double a = datamunge_cvec_f64_get(alphas, i);
    for (size_t k = 0; k < theta.size; ++k)
      workspace[k] = datamunge_cvec_f64_get(theta, k) + a * datamunge_cvec_f64_get(direction, k);
    DATAMUNGE_TRY(loss(user, workspace, theta.size, &out[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_loss_surface(datamunge_plot_LossAtParameters loss, void* user,
    datamunge_cvec_f64 theta, datamunge_cvec_f64 first, datamunge_cvec_f64 second, datamunge_cvec_f64 alphas,
    datamunge_cvec_f64 betas, double* workspace, double* out) {
  DATAMUNGE_TRY(check_direction(theta, first));
  DATAMUNGE_TRY(check_direction(theta, second));
  if (!alphas.size || !betas.size) return DATAMUNGE_OK;
  if (alphas.size > SIZE_MAX / sizeof(double) / betas.size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "loss_landscape: grid is too large");
  if (!loss || !workspace || !out || !alphas.data || !betas.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loss_landscape: missing sampling storage or callback");
  for (size_t i = 0; i < alphas.size; ++i) {
    const double a = datamunge_cvec_f64_get(alphas, i);
    for (size_t j = 0; j < betas.size; ++j) {
      const double b = datamunge_cvec_f64_get(betas, j);
      for (size_t k = 0; k < theta.size; ++k)
        workspace[k] = datamunge_cvec_f64_get(theta, k) + a * datamunge_cvec_f64_get(first, k) + b * datamunge_cvec_f64_get(second, k);
      DATAMUNGE_TRY(loss(user, workspace, theta.size, &out[i * betas.size + j]));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Validates a plotted loss before a possible log transformation. */
static datamunge_status check_value(double value, bool logarithmic) {
  return isfinite(value) && (!logarithmic || value > 0) ? DATAMUNGE_OK :
      datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: losses must be finite (and positive on a log scale)");
}

/** @brief Formats a loss with the nearest rounding used by the legacy std::format. */
static void loss_number(double value, char out[32]) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_snprintf(out, 32, "%.3g", value);
  if (restore) (void)fesetround(rounding);
}

/** @brief Assigns the four labels used by a loss panel. */
static datamunge_status panel_text(datamunge_plot_PlotBuilder* p, const char* title, const char* subtitle,
    const char* x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y);
}

/** @brief Combines an optional prefix and suffix with the borrowed loss label. */
static void loss_label(datamunge_text_buffer* b, const char* prefix, datamunge_text label, const char* suffix) {
  datamunge_text_append(b, datamunge_text_of(prefix));
  datamunge_text_append(b, label);
  datamunge_text_append(b, datamunge_text_of(suffix));
}

/** @brief Adapts the logarithmic tick strings to the plot builder for one call. */
static datamunge_status curve_ticks(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  datamunge_plot_AxisTicks ticks;
  DATAMUNGE_TRY(datamunge_plot_log10_ticks(lo, hi, &ticks));
  datamunge_text* labels = ticks.n ? datamunge_alloc(ticks.n * sizeof(*labels)) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!ticks.n || labels) {
    for (size_t k = 0; k < ticks.n; ++k) labels[k] = datamunge_text_of(ticks.labels[k]);
    status = datamunge_plot_y_ticks(p, ticks.positions, ticks.n, labels, ticks.n);
  } else status = datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss axis labels");
  datamunge_free(labels);
  datamunge_plot_AxisTicks_free(&ticks);
  return status;
}

/** @brief Builds loss curves and reports the largest rise at the sampled points nearest ±1. */
static datamunge_status draw_curves(datamunge_plot_PlotBuilder* p, const double* alphas, size_t count,
    const datamunge_plot_LossCurve* curves, size_t n_curves, size_t center, const datamunge_plot_LossLandscapeOptions* options,
    double* shown) {
  const bool log_scale = options->log_scale;
  if (center >= curves[0].losses.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "plot_loss_landscape: first curve has no center value");
  if (!curves[0].losses.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: one loss per alpha");
  size_t minus = 0, plus = 0;
  for (size_t i = 0; i < count; ++i) {
    if (fabs(alphas[i] + 1) < fabs(alphas[minus] + 1)) minus = i;
    if (fabs(alphas[i] - 1) < fabs(alphas[plus] - 1)) plus = i;
  }
  char number[32], subtitle[256];
  loss_number(datamunge_cvec_f64_get(curves[0].losses, center), number);
  const int prefix = datamunge_text_snprintf(subtitle, sizeof(subtitle), "at α = 0: %s; rise at |α| = 1:", number);
  if (prefix < 0 || (size_t)prefix >= sizeof(subtitle))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "could not format loss curve subtitle");
  size_t used = (size_t)prefix;
  const datamunge_plot_RGB* palette;
  const size_t n_palette = datamunge_plot_class_palette(&palette);
  double lo = 1e300, hi = -1e300;
  for (size_t c = 0; c < n_curves; ++c) {
    const datamunge_cvec_f64 row = curves[c].losses;
    if (!row.data || row.size != count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: one loss per alpha");
    for (size_t k = 0; k < count; ++k) {
      const double v = datamunge_cvec_f64_get(row, k);
      DATAMUNGE_TRY(check_value(v, log_scale));
      if (v < lo) lo = v;
      if (hi < v) hi = v;
      shown[k] = log_scale ? log10(v) : v;
    }
    DATAMUNGE_TRY(datamunge_plot_line(p, alphas, count, shown, count, curves[c].name, palette[c % n_palette], 2.2));
    if (c < 4) {
      const double a = datamunge_cvec_f64_get(row, minus), b = datamunge_cvec_f64_get(row, plus);
      loss_number((a < b ? b : a) - datamunge_cvec_f64_get(row, center), number);
      const int added = datamunge_text_snprintf(subtitle + used, sizeof(subtitle) - used, "%s %s", c ? "," : "", number);
      if (added < 0 || (size_t)added >= sizeof(subtitle) - used)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "could not format loss curve subtitle");
      used += (size_t)added;
    }
  }
  const double ylo = log_scale ? log10(lo) : lo, yhi = log_scale ? log10(hi) : hi;
  const double span = yhi - ylo > 0 ? yhi - ylo : 1.0;
  const double x[] = {0, 0}, y[] = {ylo, yhi};
  DATAMUNGE_TRY(datamunge_plot_line(p, x, 2, y, 2, (datamunge_text){0}, (datamunge_plot_RGB){100, 116, 139, .6}, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), ylo - .05 * span, yhi + .35 * span));
  if (log_scale) DATAMUNGE_TRY(curve_ticks(p, lo, hi));
  datamunge_text_buffer label = {0};
  if (log_scale) loss_label(&label, "", options->loss_label, " (log scale)");
  const datamunge_status status = label.failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss axis label") :
      panel_text(p, "1-D slices", subtitle, "α (multiples of the filter-normalised direction)",
          log_scale ? datamunge_text_n(label.data, label.size) : options->loss_label);
  datamunge_text_buffer_free(&label);
  return status;
}

/** @brief Borrowed coordinates and rows for one contour surface. */
typedef struct Surface {
  const double* alphas; /**< First-axis coordinates. */
  size_t rows; /**< Number of grid rows. */
  const double* betas; /**< Second-axis coordinates. */
  size_t cols; /**< Number of columns. */
  const datamunge_cvec_f64* values; /**< Untransformed loss rows. */
} Surface;

/** @brief Untransformed summary losses and the location of the first strict minimum. */
typedef struct SurfaceRange {
  double low; /**< Minimum recorded loss. */
  double high; /**< Maximum recorded loss. */
  double alpha; /**< First coordinate of the minimum. */
  double beta; /**< Second coordinate of the minimum. */
  double center; /**< Loss at (0, 0). */
} SurfaceRange;

/** @brief Validates a contour grid and creates optionally transformed row views. */
static datamunge_status grid_values(Surface grid, bool log_scale, double* shown, datamunge_cvec_f64* rows, SurfaceRange* range) {
  *range = (SurfaceRange){1e300, -1e300, 0, 0, NAN};
  for (size_t i = 0; i < grid.rows; ++i) {
    const datamunge_cvec_f64 row = grid.values[i];
    if (!row.data || row.size != grid.cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: surface must be grid_alphas × grid_betas");
    for (size_t j = 0; j < grid.cols; ++j) {
      const double z = datamunge_cvec_f64_get(row, j);
      DATAMUNGE_TRY(check_value(z, log_scale));
      if (z < range->low) {
        range->low = z;
        range->alpha = grid.alphas[i];
        range->beta = grid.betas[j];
      }
      if (range->high < z) range->high = z;
      if (grid.alphas[i] == 0 && grid.betas[j] == 0) range->center = z;
      if (log_scale) shown[j] = log10(z);
    }
    if (log_scale) {
      rows[i] = datamunge_cvec_f64_of(shown, grid.cols);
      shown += grid.cols;
    }
  }
  return isnan(range->center) ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: the grid must contain (0, 0)") : DATAMUNGE_OK;
}

/** @brief Draws the color bar, with whole-decade labels for a logarithmic surface. */
static datamunge_status loss_color_bar(datamunge_plot_PlotBuilder* p, const datamunge_plot_ColorScale* scale,
    const datamunge_plot_LossLandscapeOptions* options) {
  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  bar.label = options->loss_label;
  /* This also covers subnormal values before taking log10. */
  double ticks[DBL_MAX_10_EXP - DBL_MIN_10_EXP + DBL_MANT_DIG + 4];
  datamunge_text_buffer label = {0};
  if (options->log_scale) {
    loss_label(&label, "log10 ", options->loss_label, "");
    bar.label = datamunge_text_n(label.data, label.size);
    size_t n = 0;
    for (double tick = ceil(scale->low); tick <= scale->high && n < sizeof(ticks) / sizeof(*ticks); ++tick)
      ticks[n++] = tick;
    if (n >= 2) {
      bar.ticks = ticks;
      bar.n_ticks = n;
      bar.digits = 0;
    }
  }
  const datamunge_status status = label.failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss color-bar label") :
      datamunge_plot_add_color_bar(p, scale, &bar);
  datamunge_text_buffer_free(&label);
  return status;
}

/** @brief Draws the filled bands and annotates the trained point and grid minimum. */
static datamunge_status draw_surface(datamunge_plot_PlotBuilder* p, Surface grid, SurfaceRange range,
    const datamunge_cvec_f64* rows, const datamunge_plot_LossLandscapeOptions* options, double* levels, size_t count) {
  const double low = options->log_scale ? log10(range.low) : range.low;
  const double high = options->log_scale ? log10(range.high) : range.high;
  if (high > low) {
    for (size_t k = 0; k < count; ++k) levels[k] = low + (high - low) * (double)k / (double)(count - 1);
  } else {
    count = 2;
    levels[0] = low - .5;
    levels[1] = low + .5;
  }
  datamunge_plot_RGB colors[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, colors));
  datamunge_plot_FilledContourOptions bands = datamunge_plot_FilledContourOptions_default();
  bands.levels = levels;
  bands.n_levels = count;
  bands.has_scale = true;
  bands.draw_lines = true;
  bands.line_color = (datamunge_plot_RGB){255, 255, 255, .45};
  bands.line_width = .7;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(levels[0], levels[count - 1], colors, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &bands.scale));
  DATAMUNGE_TRY(datamunge_plot_add_filled_contours(p, grid.alphas, grid.rows, grid.betas, grid.cols, rows, grid.rows, &bands));
  const double zero = 0;
  DATAMUNGE_TRY(datamunge_plot_points(p, &zero, 1, &zero, 1, (datamunge_text){0}, (datamunge_plot_RGB){255, 255, 255, 1}, 9));
  DATAMUNGE_TRY(datamunge_plot_points(p, &zero, 1, &zero, 1, (datamunge_text){0}, (datamunge_plot_RGB){15, 23, 42, 1}, 5));
  DATAMUNGE_TRY(loss_color_bar(p, &bands.scale, options));
  char center[32], min[32], a[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], b[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(a) + sizeof(b) + 128];
  loss_number(range.center, center);
  loss_number(range.low, min);
  datamunge_plot_format_value(range.alpha, 3, a, sizeof(a));
  datamunge_plot_format_value(range.beta, 3, b, sizeof(b));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "centre %s; grid minimum %s at (%s, %s)", center, min, a, b);
  return panel_text(p, "2-D slice", subtitle, "α (direction 1)", datamunge_text_of("β (direction 2)"));
}

/** @brief Builds the contour panel and owns temporary coordinates and transformed values. */
static datamunge_status contour_panel(datamunge_plot_PlotBuilder* p, Surface grid, const datamunge_plot_LossLandscapeOptions* options) {
  const size_t bands = options->levels < 2 ? 2 : options->levels;
  if (bands >= SIZE_MAX / sizeof(double) || grid.rows > SIZE_MAX / sizeof(double) / grid.cols ||
      grid.rows > SIZE_MAX / sizeof(datamunge_cvec_f64))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "loss_landscape: grid is too large");
  double* shown = options->log_scale ? datamunge_alloc(grid.rows * grid.cols * sizeof(double)) : NULL;
  datamunge_cvec_f64* rows = options->log_scale ? datamunge_alloc(grid.rows * sizeof(*rows)) : NULL;
  double* levels = datamunge_alloc((bands + 1) * sizeof(*levels));
  datamunge_status status;
  if (!levels || (options->log_scale && (!shown || !rows))) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss contours");
  } else {
    SurfaceRange range;
    status = grid_values(grid, options->log_scale, shown, rows, &range);
    if (status == DATAMUNGE_OK)
      status = draw_surface(p, grid, range, options->log_scale ? rows : grid.values, options, levels, bands + 1);
  }
  datamunge_free(levels);
  datamunge_free(rows);
  datamunge_free(shown);
  return status;
}

datamunge_status datamunge_plot_loss_landscape(datamunge_plot_PlotBuilder* left, datamunge_plot_PlotBuilder* right,
    const double* alphas, size_t count, const datamunge_plot_LossCurve* curves, size_t n_curves, const double* grid_alphas,
    size_t rows, const double* grid_betas, size_t cols, const datamunge_cvec_f64* surface, size_t n_surface,
    const datamunge_plot_LossLandscapeOptions* options) {
  if (!count || !n_curves || rows < 2 || cols < 2 || n_surface != rows ||
      !left || !right || !alphas || !curves || !grid_alphas || !grid_betas || !surface)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: need curves and a grid of at least 2 × 2");
  size_t center = 0;
  while (center < count && alphas[center] != 0) ++center;
  if (center == count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_loss_landscape: alphas must contain 0");
  if (count > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "loss_landscape: too many alpha values");
  const datamunge_plot_LossLandscapeOptions defaults = {datamunge_text_of("loss"), true, 12};
  if (!options) options = &defaults;
  double* scratch = datamunge_alloc(count * sizeof(*scratch));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate loss curves");
  const datamunge_status status = draw_curves(left, alphas, count, curves, n_curves, center, options, scratch);
  datamunge_free(scratch);
  if (status != DATAMUNGE_OK) return status;
  return contour_panel(right, (Surface){grid_alphas, rows, grid_betas, cols, surface}, options);
}
