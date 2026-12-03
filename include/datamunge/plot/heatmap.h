/** @file heatmap.h
 *  @brief Colour scales, "nice" tick values, value labels, annotated heatmaps, colour bars and
 *         filled contours, written onto a plot builder.
 *
 *  A colour scale (datamunge_plot_ColorScale) borrows its palette. The scene functions validate
 *  their arguments first and then call the plot verbs of plot.h/chart_layers.h in order; an
 *  error raised by a verb part way (an invalid font size, limits that are not finite) leaves
 *  the layers written before it, as the C++ API does.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ API's messages,
 *  DATAMUNGE_NO_MEMORY. The message is in datamunge_last_error().
 *
 *  C++: datamunge/plot/heatmap.hpp (`graphics::ColorScale`, `pretty_ticks()`, `format_value()`,
 *  `add_heatmap()`, `heatmap()`, `add_color_bar()`, `contour_band()`, `add_filled_contours()`,
 *  `data_bounds()`).
 */
#ifndef DATAMUNGE_PLOT_HEATMAP_H
#define DATAMUNGE_PLOT_HEATMAP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ colour scales */

/** @brief A continuous colour scale (C++ `graphics::ColorScale`); the palette is borrowed.
 *
 *  Values map to a position t in [0, 1] (linear between low and high, or piecewise linear with
 *  center at 0.5 when center is finite), which is interpolated across the palette. */
typedef struct datamunge_plot_ColorScale {
  const datamunge_plot_RGB* palette; /**< Colours from low to high; interpolated linearly. */
  size_t n_palette;                  /**< Number of palette colours. */
  double low;                        /**< Value at position 0. */
  double high;                       /**< Value at position 1. */
  double center;                     /**< Value at position 0.5 for a diverging scale; NaN otherwise. */
  datamunge_plot_RGB missing;        /**< Colour for NaN values. */
} datamunge_plot_ColorScale;

/** @brief A scale with no palette, low 0, high 1, center NaN and missing colour (190, 190, 190). */
DATAMUNGE_C_API datamunge_plot_ColorScale datamunge_plot_ColorScale_default(void);

/** @brief Number of colours of the default sequential palette (viridis_colors(256)). */
#define DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE 256
/** @brief Number of colours of the default diverging palette (diverging_colors(255)). */
#define DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE 255

/** @brief Sequential scale from @p low to @p high over @p palette (ColorScale::sequential).
 *  @param palette Borrowed colours; NULL / 0 leaves the palette empty, for the caller to set
 *         (the C++ API uses viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE)).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("ColorScale::sequential: low must be finite", "... high must
 *          be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_ColorScale_sequential(double low, double high,
                                                                     const datamunge_plot_RGB* palette,
                                                                     size_t n_palette,
                                                                     datamunge_plot_ColorScale* out);

/** @brief Diverging scale with @p center at position 0.5 (ColorScale::diverging).
 *  @param palette Borrowed colours; NULL / 0 leaves the palette empty (the C++ API uses
 *         diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE)).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("ColorScale::diverging: low/high/center must be finite",
 *          "ColorScale::diverging: center must lie in [low, high]"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_ColorScale_diverging(double low, double high, double center,
                                                                    const datamunge_plot_RGB* palette,
                                                                    size_t n_palette,
                                                                    datamunge_plot_ColorScale* out);

/** @brief Range of the finite @p values (ColorScale::fit): [0, 1] when there is none. */
DATAMUNGE_C_API void datamunge_plot_ColorScale_fit_range(const double* values, size_t n, double* low,
                                                        double* high);

/** @brief Half-width of ColorScale::fit_diverging: the largest |v - center| over the finite
 *         values, or 1 when that is 0. The scale is [center - m, center + m]. */
DATAMUNGE_C_API double datamunge_plot_ColorScale_fit_diverging_half_width(const double* values, size_t n,
                                                                         double center);

/** @brief Whether the scale is diverging (its center is finite). Inline (hot accessor). */
DATAMUNGE_C_INLINE bool datamunge_plot_ColorScale_is_diverging(const datamunge_plot_ColorScale* s) {
  return isfinite(s->center) != 0;
}

/** @brief Position of @p value in [0, 1] (NaN for NaN; clamped otherwise). Inline (hot accessor). */
DATAMUNGE_C_INLINE double datamunge_plot_ColorScale_position(const datamunge_plot_ColorScale* s, double value) {
  double t = 0.5;
  if (isnan(value)) return value;
  if (datamunge_plot_ColorScale_is_diverging(s)) {
    if (value < s->center)
      t = s->center > s->low ? 0.5 * (value - s->low) / (s->center - s->low) : 0.0;
    else if (value > s->center)
      t = s->high > s->center ? 0.5 + 0.5 * (value - s->center) / (s->high - s->center) : 1.0;
  } else if (s->high > s->low) {
    t = (value - s->low) / (s->high - s->low);
  }
  t = t < 0.0 ? 0.0 : t; /* std::clamp(t, 0, 1) as libstdc++ evaluates it */
  return 1.0 < t ? 1.0 : t;
}

/** @brief Colour of @p value (ColorScale::operator()): the missing colour for NaN; otherwise the
 *         palette interpolated channel by channel (alpha included), channels rounded with lround.
 *         Inline (hot accessor).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("ColorScale: palette is empty"). */
DATAMUNGE_C_INLINE datamunge_status datamunge_plot_ColorScale_color(const datamunge_plot_ColorScale* s, double value,
                                                                   datamunge_plot_RGB* out) {
  double t, u, f;
  size_t k;
  datamunge_plot_RGB a, b;
  if (s->n_palette == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ColorScale: palette is empty");
  t = datamunge_plot_ColorScale_position(s, value);
  if (isnan(t)) {
    *out = s->missing;
    return DATAMUNGE_OK;
  }
  if (s->n_palette == 1) {
    *out = s->palette[0];
    return DATAMUNGE_OK;
  }
  u = t * (double)(s->n_palette - 1);
  k = (size_t)u;
  if (s->n_palette - 2 < k) k = s->n_palette - 2;
  a = s->palette[k];
  b = s->palette[k + 1];
  f = u - (double)k;
  out->r = (int)lround(a.r + (b.r - a.r) * f);
  out->g = (int)lround(a.g + (b.g - a.g) * f);
  out->b = (int)lround(a.b + (b.b - a.b) * f);
  out->alpha = a.alpha + (b.alpha - a.alpha) * f;
  return DATAMUNGE_OK;
}

/** @brief Value at position @p t (clamped to [0, 1]); the inverse of the position map. Inline. */
DATAMUNGE_C_INLINE double datamunge_plot_ColorScale_value_at(const datamunge_plot_ColorScale* s, double t) {
  t = t < 0.0 ? 0.0 : t;
  t = 1.0 < t ? 1.0 : t;
  if (datamunge_plot_ColorScale_is_diverging(s))
    return t <= 0.5 ? s->low + (s->center - s->low) * (t / 0.5) : s->center + (s->high - s->center) * ((t - 0.5) / 0.5);
  return s->low + (s->high - s->low) * t;
}

/** @brief White or near-black (17, 24, 39), whichever contrasts more with @p background
 *         (WCAG relative luminance). */
DATAMUNGE_C_API datamunge_plot_RGB datamunge_plot_contrasting_text(datamunge_plot_RGB background);

/* ------------------------------------------------------------------ ticks and labels */

/** @brief About @p target round tick values (steps 1, 2, 2.5, 5 x 10^k) covering [low, high]
 *         (pretty_ticks()): none for a non-finite bound, {low} when low == high.
 *  @param out Receives a library-allocated array (release with datamunge_free; NULL when empty).
 *  @param n Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_pretty_ticks(double low, double high, size_t target, double** out,
                                                            size_t* n);

/** @brief Buffer size that always holds a datamunge_plot_format_value() result. */
#define DATAMUNGE_PLOT_FORMAT_VALUE_SIZE 352

/** @brief @p value with @p digits decimals (clamped to [0, 12]), trailing zeros and a trailing
 *         point dropped, "-0" as "0", "NA" for NaN (format_value()); locale-independent.
 *  @param buffer Receives the NUL-terminated text (truncated to @p size - 1 bytes).
 *  @param size Buffer size (DATAMUNGE_PLOT_FORMAT_VALUE_SIZE always suffices).
 *  @return The text's full length. */
DATAMUNGE_C_API size_t datamunge_plot_format_value(double value, int digits, char* buffer, size_t size);

/** @brief The data range of a plot as {x0, x1, y0, y1} (data_bounds()): the finite extent of
 *         every layer's coordinates, replaced by the fixed limits where set; NaN for an axis
 *         with no data and no limits. */
DATAMUNGE_C_API void datamunge_plot_data_bounds(datamunge_plot_PlotBuilder* p, double out[4]);

/* ------------------------------------------------------------------ colour bar */

/** @brief Options of datamunge_plot_add_color_bar() (C++ `ColorBarOptions`). */
typedef struct datamunge_plot_ColorBarOptions {
  datamunge_text label;  /**< Title above the bar; empty for none. */
  const double* ticks;   /**< Tick values; NULL / 0 uses pretty_ticks() of the scale's range. */
  size_t n_ticks;        /**< Number of tick values. */
  int digits;            /**< Decimals for tick labels. */
  size_t steps;          /**< Number of colour steps drawn. */
  double width_fraction; /**< Bar width as a share of the plot's x span. */
  double gap_fraction;   /**< Gap between the data and the bar, as a share of the x span. */
  double font_size;      /**< Tick-label size in pixels. */
} datamunge_plot_ColorBarOptions;

/** @brief Defaults: no label or ticks, 2 digits, 64 steps, width 0.045, gap 0.04, 11 px. */
DATAMUNGE_C_API datamunge_plot_ColorBarOptions datamunge_plot_ColorBarOptions_default(void);

/** @brief Draws a vertical colour bar for @p scale to the right of the plot's data, widening the
 *         x range for it and its labels (add_color_bar()). Fixes both axis limits and hides the grid.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("add_color_bar: steps must be positive", "add_color_bar:
 *          plot has no data or limits", "ColorScale: palette is empty", verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_color_bar(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_plot_ColorScale* scale,
                                                             const datamunge_plot_ColorBarOptions* options);

/* ------------------------------------------------------------------ heatmap */

/** @brief Options of datamunge_plot_add_heatmap() (C++ `HeatmapOptions`); arrays are borrowed. */
typedef struct datamunge_plot_HeatmapOptions {
  const datamunge_text* row_labels; /**< One label per row, top to bottom; NULL / 0 for none. */
  size_t n_row_labels;              /**< Number of row labels. */
  const datamunge_text* col_labels; /**< One label per column; NULL / 0 for none. */
  size_t n_col_labels;              /**< Number of column labels. */
  bool has_scale;                   /**< Use @ref scale; otherwise fit one to the data. */
  datamunge_plot_ColorScale scale;  /**< Colour scale when has_scale. */
  bool diverging;                   /**< When fitting: a diverging scale about center. */
  double center;                    /**< Diverging centre used when fitting. */
  bool show_values;                 /**< Write each value in its cell. */
  int digits;                       /**< Decimals for the cell values. */
  /** Cell text replacing the values, row-major: row i holds the next cell_text_row_sizes[i]
   *  entries. NULL / 0 rows for none. */
  const datamunge_text* cell_text;
  const size_t* cell_text_row_sizes; /**< Number of cells in each cell_text row. */
  size_t cell_text_rows;             /**< Number of cell_text rows (0 for none). */
  double font_size;                  /**< Cell-text size in pixels. */
  bool color_bar;                    /**< Add a colour bar to the right. */
  datamunge_text color_bar_label;    /**< Title above the colour bar. */
  datamunge_plot_RGB cell_border;    /**< Line between cells; alpha 0 hides it. */
} datamunge_plot_HeatmapOptions;

/** @brief Defaults: no labels, fitted sequential scale (center 0), no values, 2 digits, 13 px,
 *         colour bar shown, white cell borders. */
DATAMUNGE_C_API datamunge_plot_HeatmapOptions datamunge_plot_HeatmapOptions_default(void);

/** @brief Draws @p values as a grid of coloured cells, row 0 at the top (add_heatmap()).
 *  @param values One view per row, all of the same length.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("add_heatmap: matrix is empty", "... rows differ in
 *          length", "... need one row label per row", "... need one column label per column",
 *          "... cell_text must match the matrix", colour-scale and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_heatmap(datamunge_plot_PlotBuilder* p,
                                                           const datamunge_cvec_f64* values, size_t rows,
                                                           const datamunge_plot_HeatmapOptions* options);

/** @brief heatmap(): clears the title and axis labels, then datamunge_plot_add_heatmap(). */
DATAMUNGE_C_API datamunge_status datamunge_plot_heatmap(datamunge_plot_PlotBuilder* p,
                                                       const datamunge_cvec_f64* values, size_t rows,
                                                       const datamunge_plot_HeatmapOptions* options);

/* ------------------------------------------------------------------ filled contours */

/** @brief Band of @p value between sorted @p levels (contour_band()): the k with
 *         levels[k] <= value < levels[k + 1], clamped to [0, n - 2].
 *  @return DATAMUNGE_INVALID_ARGUMENT ("contour_band: need at least two levels"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_contour_band(const double* levels, size_t n, double value,
                                                            size_t* out);

/** @brief Options of datamunge_plot_add_filled_contours() (C++ `FilledContourOptions`). */
typedef struct datamunge_plot_FilledContourOptions {
  const double* levels;           /**< Band edges, increasing; NULL / 0 uses pretty_ticks() of z. */
  size_t n_levels;                /**< Number of levels. */
  bool has_scale;                 /**< Use @ref scale; otherwise a sequential scale over the levels. */
  datamunge_plot_ColorScale scale;/**< Band colours (each band takes its midpoint's colour). */
  bool draw_lines;                /**< Draw a contour line at every interior level. */
  datamunge_plot_RGB line_color;  /**< Contour-line colour. */
  double line_width;              /**< Contour-line width in pixels. */
  bool color_bar;                 /**< Add a colour bar for the scale. */
  datamunge_text color_bar_label; /**< Colour-bar title. */
} datamunge_plot_FilledContourOptions;

/** @brief Defaults: fitted levels and scale, lines (55, 65, 81, 0.6) of width 0.8, no colour bar. */
DATAMUNGE_C_API datamunge_plot_FilledContourOptions datamunge_plot_FilledContourOptions_default(void);

/** @brief Filled contour bands of z over the grid x x y (add_filled_contours()).
 *  @param z One row per x, each with one value per y.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("add_filled_contours: need at least 2 x and y values and one
 *          row of z per x", "... each row of z needs one value per y", "... x must increase",
 *          "... y must increase", "... levels must increase", colour-scale and verb errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_add_filled_contours(datamunge_plot_PlotBuilder* p, const double* x,
                                                                   size_t nx, const double* y, size_t ny,
                                                                   const datamunge_cvec_f64* z, size_t nz,
                                                                   const datamunge_plot_FilledContourOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_HEATMAP_H */
