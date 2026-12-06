/** @file plot.h
 *  @brief Plot scenes in C: value types, the settings record, the scene builder and view
 *         interfaces, a C-owned plot, colour parsing, the R-style verbs and the palettes.
 *
 *  A plot is a settings record (datamunge_plot_PlotSettings), four texts (title, subtitle and
 *  the axis labels) and four lists: layers (datamunge_plot_DataSeriesView), reference lines
 *  (datamunge_plot_ABLine), manual legend rows and custom tick labels. Layers are drawn in
 *  insertion order.
 *
 *  Verbs are free functions over a datamunge_plot_PlotBuilder, a vtable that writes a scene.
 *  Two storages implement it: the C-owned datamunge_plot_RPlot (datamunge_plot_RPlot_builder())
 *  and the C++ `graphics::Plot` (private adapter in the C++ library). A verb validates its
 *  arguments first, with the C++ API's messages, and only then writes, so a failed verb leaves
 *  the plot unchanged. Every verb copies its inputs; nothing keeps a pointer into caller data.
 *  A datamunge_plot_PlotView borrows a scene for reading, for the duration of one call.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) for bad arguments,
 *  DATAMUNGE_LOGIC_ERROR (std::logic_error) for datamunge_plot_marker() on a non-scatter last
 *  layer, DATAMUNGE_NO_MEMORY when allocation fails. The message is in datamunge_last_error().
 *
 *  C++: datamunge/plot/plot.hpp (`graphics::RGB`, `MarkerShape`, `DataSeries`, `ABLine`,
 *  `Plot`, `RPlot`, `terrain_colors()`, ...).
 */
#ifndef DATAMUNGE_PLOT_PLOT_H
#define DATAMUNGE_PLOT_PLOT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ value types */

/** @brief An sRGB colour with opacity (C++ `graphics::RGB`, layout-identical). */
typedef struct datamunge_plot_RGB {
  int r;        /**< Red channel, 0-255. */
  int g;        /**< Green channel, 0-255. */
  int b;        /**< Blue channel, 0-255. */
  double alpha; /**< Opacity in [0, 1]; 1 is opaque. */
} datamunge_plot_RGB;

/** @brief Marker drawn at each point of a scatter layer (C++ `graphics::MarkerShape`). */
typedef enum datamunge_plot_MarkerShape {
  DATAMUNGE_PLOT_MARKER_CIRCLE = 0,   /**< Filled circle. */
  DATAMUNGE_PLOT_MARKER_SQUARE = 1,   /**< Filled square. */
  DATAMUNGE_PLOT_MARKER_TRIANGLE = 2, /**< Filled upward triangle. */
  DATAMUNGE_PLOT_MARKER_DIAMOND = 3,  /**< Filled square rotated 45 degrees. */
  DATAMUNGE_PLOT_MARKER_CROSS = 4     /**< An x of two strokes. */
} datamunge_plot_MarkerShape;

/** @brief How a layer is drawn (C++ `graphics::DataSeries::Kind`). */
typedef enum datamunge_plot_DataSeriesKind {
  DATAMUNGE_PLOT_KIND_SCATTER = 0, /**< One marker per (x[i], y[i]). */
  DATAMUNGE_PLOT_KIND_LINE = 1,    /**< A polyline. */
  DATAMUNGE_PLOT_KIND_BAR = 2,     /**< Vertical bars from 0 to y[i] centred on x[i]. */
  DATAMUNGE_PLOT_KIND_BOX = 3,     /**< A box: x = {position}, y = {lo, q1, median, q3, hi, outliers...}. */
  DATAMUNGE_PLOT_KIND_POLYGON = 4, /**< A closed polygon. */
  DATAMUNGE_PLOT_KIND_TEXT = 5,    /**< The label drawn at (x[0], y[0]). */
  DATAMUNGE_PLOT_KIND_SEGMENT = 6  /**< Disjoint segments, (x[2i], y[2i]) to (x[2i+1], y[2i+1]). */
} datamunge_plot_DataSeriesKind;

/** @brief A reference line (C++ `graphics::ABLine`, layout-identical). */
typedef struct datamunge_plot_ABLine {
  bool vertical;            /**< True for a vertical line at x = value. */
  double value;             /**< y-intercept, or the x position of a vertical line. */
  double slope;             /**< Change in y per unit x; ignored when vertical. */
  datamunge_plot_RGB color; /**< Line colour. */
  double stroke_width;      /**< Line width in pixels. */
} datamunge_plot_ABLine;

/** @brief One layer, borrowed (C++ `graphics::DataSeries`). */
typedef struct datamunge_plot_DataSeriesView {
  datamunge_plot_DataSeriesKind kind;     /**< How the layer is drawn. */
  const double* x;                        /**< Horizontal coordinates. */
  size_t nx;                              /**< Number of x values. */
  const double* y;                        /**< Vertical coordinates. */
  size_t ny;                              /**< Number of y values. */
  datamunge_text label;                   /**< Legend text, or the drawn text of a Text layer. */
  datamunge_plot_RGB color;               /**< Layer colour. */
  double stroke_width;                    /**< Line, segment and outline width in pixels. */
  double marker_size;                     /**< Marker radius, or text font size, in pixels. */
  double bar_width;                       /**< Bar or box width in data units. */
  bool filled;                            /**< Polygon only: fill (true) or outline. */
  double text_hjust;                      /**< Text only: 0 left, 0.5 centre, 1 right. */
  const datamunge_plot_RGB* point_colors; /**< Scatter only: per-point colours (cycled), or NULL. */
  size_t n_point_colors;                  /**< Number of point colours. */
  datamunge_plot_MarkerShape marker_shape; /**< Scatter only: the marker. */
} datamunge_plot_DataSeriesView;

/** @brief A layer with the C++ `DataSeries` defaults: Line, colour (31, 41, 55), stroke 2,
 *         marker 4, bar width 0.8, unfilled, hjust 0.5, circle markers, no data.
 *  @return The layer. */
DATAMUNGE_C_API datamunge_plot_DataSeriesView datamunge_plot_DataSeriesView_default(void);

/** @brief The scalar settings of a plot (the private scalar fields of C++ `graphics::Plot`). */
typedef struct datamunge_plot_PlotSettings {
  size_t width;                  /**< Canvas width in pixels. */
  size_t height;                 /**< Canvas height in pixels. */
  double dpi;                    /**< PNG/PDF raster resolution in dots per inch. */
  datamunge_plot_RGB background; /**< Canvas fill. */
  datamunge_plot_RGB axis_color; /**< Axis lines and default text colour. */
  datamunge_plot_RGB grid_color; /**< Grid-line colour. */
  bool show_grid;                /**< Whether the background grid is drawn. */
  bool has_x_limits;             /**< True once the x range was fixed. */
  bool has_y_limits;             /**< True once the y range was fixed. */
  bool hide_axes;                /**< Whether axes, ticks, grid and axis labels are hidden. */
  bool has_margins;              /**< True once margins replaced the automatic margins. */
  bool pretty_ticks;             /**< Round-valued numeric ticks instead of six even ones. */
  double x_min;                  /**< Fixed left x limit. */
  double x_max;                  /**< Fixed right x limit. */
  double y_min;                  /**< Fixed bottom y limit. */
  double y_max;                  /**< Fixed top y limit. */
  double aspect;                 /**< Length of one y unit over one x unit; 0 for none. */
  double margin_left;            /**< Left margin in pixels (when has_margins). */
  double margin_right;           /**< Right margin in pixels (when has_margins). */
  double margin_top;             /**< Top margin in pixels (when has_margins). */
  double margin_bottom;          /**< Bottom margin in pixels (when has_margins). */
  double tick_font_size;         /**< Tick-label font size in pixels. */
} datamunge_plot_PlotSettings;

/** @brief Initialiser with today's defaults: 960 x 640 px, 96 dpi, white background, axis
 *         colour (55, 65, 81), grid colour (229, 231, 235), grid shown, no limits, axes shown,
 *         automatic margins (90, 24, 72, 84), 12 px tick font, pretty ticks. */
#define DATAMUNGE_PLOT_PLOT_SETTINGS_INIT                                                         \
  {960, 640, 96.0, {255, 255, 255, 1.0}, {55, 65, 81, 1.0}, {229, 231, 235, 1.0}, true, false, \
   false, false, false, true, 0.0, 1.0, 0.0, 1.0, 0.0, 90.0, 24.0, 72.0, 84.0, 12.0}

/** @brief Sets the canvas size in pixels (no validation, as C++ `Plot::size`). */
DATAMUNGE_C_API void datamunge_plot_PlotSettings_set_size(datamunge_plot_PlotSettings* s, size_t width,
                                                          size_t height);
/** @brief Sets the raster resolution.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("dpi: resolution must be finite and positive") unless
 *          @p dpi is finite and positive. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_dpi(datamunge_plot_PlotSettings* s, double dpi);
/** @brief Sets the aspect ratio (0 for none).
 *  @return DATAMUNGE_INVALID_ARGUMENT unless @p ratio is finite and nonnegative. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_aspect(datamunge_plot_PlotSettings* s,
                                                                       double ratio);
/** @brief Fixes the x range.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless max_x > min_x. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_PlotSettings* s,
                                                                         double min_x, double max_x);
/** @brief Fixes the y range.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless max_y > min_y. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_PlotSettings* s,
                                                                         double min_y, double max_y);
/** @brief Replaces the automatic margins.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless all four are finite and non-negative. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_margins(datamunge_plot_PlotSettings* s,
                                                                        double left, double right, double top,
                                                                        double bottom);
/** @brief Sets the tick-label font size.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless @p pixels is positive and finite. */
DATAMUNGE_C_API datamunge_status datamunge_plot_PlotSettings_set_tick_font_size(datamunge_plot_PlotSettings* s,
                                                                               double pixels);

/* ------------------------------------------------------------------ colours */

/** @brief Parses a colour name (black, white, red, green, blue, yellow, cyan, magenta, gray,
 *         grey, transparent; any case) or `#RRGGBB` / `#RRGGBBAA` hex text.
 *  @param text The colour text.
 *  @param out Receives the colour.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("RGBA: unknown or malformed color <lowercased text>"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_RGB_parse(datamunge_text text, datamunge_plot_RGB* out);

/** @brief Default categorical palette of datamunge_plot_pie() (8 colours).
 *  @param out Receives a pointer to the static table.
 *  @return The number of colours. */
DATAMUNGE_C_API size_t datamunge_plot_default_palette(const datamunge_plot_RGB** out);

/** @brief R's terrain.colors(n).
 *  @param out Receives @p n colours.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("terrain_colors: n must be at least 1") for n = 0. */
DATAMUNGE_C_API datamunge_status datamunge_plot_terrain_colors(size_t n, datamunge_plot_RGB* out);
/** @brief Blue-white-red diverging palette (RColorBrewer RdBu, reversed), interpolated.
 *  @param out Receives @p n colours.
 *  @return DATAMUNGE_INVALID_ARGUMENT for n = 0. */
DATAMUNGE_C_API datamunge_status datamunge_plot_diverging_colors(size_t n, datamunge_plot_RGB* out);
/** @brief viridis(n), interpolated from ten anchors.
 *  @param out Receives @p n colours.
 *  @return DATAMUNGE_INVALID_ARGUMENT for n = 0. */
DATAMUNGE_C_API datamunge_status datamunge_plot_viridis_colors(size_t n, datamunge_plot_RGB* out);
/** @brief Maps each value onto @p palette between @p z_min and @p z_max (NaN: the data range).
 *  @param palette Palette, or NULL / 0 for viridis(256).
 *  @param out Receives @p n colours; NaN values get (190, 190, 190).
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_plot_value_colors(const double* values, size_t n,
                                                            const datamunge_plot_RGB* palette, size_t n_palette,
                                                            double z_min, double z_max, datamunge_plot_RGB* out);

/* ------------------------------------------------------------------ view */

/** @brief Which text of a plot. */
typedef enum datamunge_plot_TextField {
  DATAMUNGE_PLOT_TITLE = 0,    /**< Main heading. */
  DATAMUNGE_PLOT_SUBTITLE = 1, /**< Line under the title. */
  DATAMUNGE_PLOT_X_LABEL = 2,  /**< Horizontal-axis label. */
  DATAMUNGE_PLOT_Y_LABEL = 3   /**< Vertical-axis label. */
} datamunge_plot_TextField;

/** @brief Which axis. */
typedef enum datamunge_plot_Axis {
  DATAMUNGE_PLOT_AXIS_X = 0, /**< Horizontal axis. */
  DATAMUNGE_PLOT_AXIS_Y = 1  /**< Vertical axis. */
} datamunge_plot_Axis;

/** @brief Everything a renderer reads from a plot; borrowed for the duration of one call. */
typedef struct datamunge_plot_PlotView {
  const datamunge_plot_PlotSettings* settings;  /**< Scalar settings. */
  datamunge_text title;                         /**< Main heading. */
  datamunge_text subtitle;                      /**< Subtitle. */
  datamunge_text x_label;                       /**< x-axis label. */
  datamunge_text y_label;                       /**< y-axis label. */
  const datamunge_plot_DataSeriesView* series;  /**< Layers in drawing order. */
  size_t n_series;                              /**< Number of layers. */
  const datamunge_plot_ABLine* ablines;         /**< Reference lines. */
  size_t n_ablines;                             /**< Number of reference lines. */
  const datamunge_text* legend_labels;          /**< Manual legend rows' text. */
  const datamunge_plot_RGB* legend_colors;      /**< Manual legend rows' swatches. */
  size_t n_legend;                              /**< Number of legend rows. */
  const datamunge_text* x_tick_labels;          /**< Custom x tick labels. */
  size_t n_x_tick_labels;                       /**< Number of x tick labels. */
  const double* x_tick_positions;               /**< Their positions (empty: 0, 1, 2, ...). */
  size_t n_x_tick_positions;                    /**< Number of x tick positions. */
  const datamunge_text* y_tick_labels;          /**< Custom y tick labels. */
  size_t n_y_tick_labels;                       /**< Number of y tick labels. */
  const double* y_tick_positions;               /**< Their positions (empty: 0, 1, 2, ...). */
  size_t n_y_tick_positions;                    /**< Number of y tick positions. */
} datamunge_plot_PlotView;

/* ------------------------------------------------------------------ builder */

/** @brief Fields a datamunge_plot_SeriesEdit changes (bit flags). */
enum {
  DATAMUNGE_PLOT_EDIT_COLOR = 1,              /**< Set the layer colour. */
  DATAMUNGE_PLOT_EDIT_CLEAR_POINT_COLORS = 2, /**< Drop the per-point colours. */
  DATAMUNGE_PLOT_EDIT_MARKER_SHAPE = 4        /**< Set the marker shape. */
};

/** @brief An in-place change to an existing layer. */
typedef struct datamunge_plot_SeriesEdit {
  unsigned fields;                         /**< DATAMUNGE_PLOT_EDIT_* flags. */
  datamunge_plot_RGB color;                /**< New colour (DATAMUNGE_PLOT_EDIT_COLOR). */
  datamunge_plot_MarkerShape marker_shape; /**< New shape (DATAMUNGE_PLOT_EDIT_MARKER_SHAPE). */
} datamunge_plot_SeriesEdit;

/** @brief Operations a scene storage provides to the verbs. Each copies what it is given.
 *         A status-returning operation returns DATAMUNGE_NO_MEMORY (or a storage-specific
 *         failure) and then leaves the scene unchanged. */
typedef struct datamunge_plot_PlotBuilderVtable {
  /** @brief The storage's settings record (writable). */
  datamunge_plot_PlotSettings* (*settings)(void* self);
  /** @brief Replaces one of the four texts. */
  datamunge_status (*set_text)(void* self, datamunge_plot_TextField which, datamunge_text text);
  /** @brief Replaces an axis's custom tick labels and positions (npos 0 clears the positions). */
  datamunge_status (*set_ticks)(void* self, datamunge_plot_Axis axis, const double* pos, size_t npos,
                                const datamunge_text* labels, size_t nlabels);
  /** @brief Appends a copy of a layer. */
  datamunge_status (*add_series)(void* self, const datamunge_plot_DataSeriesView* s);
  /** @brief Number of layers. */
  size_t (*series_count)(void* self);
  /** @brief Borrowed view of layer @p i (< series_count), valid until the next write. */
  void (*series_at)(void* self, size_t i, datamunge_plot_DataSeriesView* out);
  /** @brief Changes layer @p i (< series_count) in place. */
  datamunge_status (*edit_series)(void* self, size_t i, const datamunge_plot_SeriesEdit* e);
  /** @brief Appends a reference line. */
  datamunge_status (*add_abline)(void* self, datamunge_plot_ABLine line);
  /** @brief Appends a manual legend row. */
  datamunge_status (*add_legend_entry)(void* self, datamunge_text label, datamunge_plot_RGB color);
  /** @brief Capacity hint: makes room for @p additional more layers so the add_series() calls
   *         that follow do not regrow the storage. Never required; the scene is unchanged. */
  void (*reserve_series)(void* self, size_t additional);
} datamunge_plot_PlotBuilderVtable;

/** @brief A scene being written: a storage and its operations. */
typedef struct datamunge_plot_PlotBuilder {
  void* self;                                /**< The storage. */
  const datamunge_plot_PlotBuilderVtable* vt; /**< Its operations. */
} datamunge_plot_PlotBuilder;

/* ------------------------------------------------------------------ owned plot */

/** @brief A C-owned plot (opaque): settings, texts and copies of every layer. */
typedef struct datamunge_plot_RPlot datamunge_plot_RPlot;

/** @brief Creates an empty plot with the default settings, title "datamunge plot" and axis
 *         labels "x" and "y".
 *  @param out Receives the plot; release it with datamunge_plot_RPlot_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_RPlot_create(datamunge_plot_RPlot** out);
/** @brief Releases a plot (NULL is ignored). */
DATAMUNGE_C_API void datamunge_plot_RPlot_free(datamunge_plot_RPlot* p);
/** @brief Deep copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_RPlot_clone(const datamunge_plot_RPlot* p,
                                                           datamunge_plot_RPlot** out);
/** @brief The plot's builder, for the verbs. */
DATAMUNGE_C_API datamunge_plot_PlotBuilder datamunge_plot_RPlot_builder(datamunge_plot_RPlot* p);
/** @brief Fills a view of the plot; its arrays live inside @p p until the next change. */
DATAMUNGE_C_API void datamunge_plot_RPlot_view(const datamunge_plot_RPlot* p, datamunge_plot_PlotView* out);

/* ------------------------------------------------------------------ texts, ticks */

/** @brief The builder's settings record (to change or read). */
DATAMUNGE_C_API datamunge_plot_PlotSettings* datamunge_plot_settings(datamunge_plot_PlotBuilder* p);
/** @brief Replaces the title, subtitle or an axis label. */
DATAMUNGE_C_API datamunge_status datamunge_plot_set_text(datamunge_plot_PlotBuilder* p,
                                                        datamunge_plot_TextField which, datamunge_text text);
/** @brief Custom x tick labels at 0, 1, 2, ... (clears custom positions). */
DATAMUNGE_C_API datamunge_status datamunge_plot_x_tick_labels(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_text* labels, size_t n);
/** @brief Custom x ticks.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless the counts match. */
DATAMUNGE_C_API datamunge_status datamunge_plot_x_ticks(datamunge_plot_PlotBuilder* p, const double* positions,
                                                       size_t npositions, const datamunge_text* labels,
                                                       size_t nlabels);
/** @brief Custom y tick labels at 0, 1, 2, ... (clears custom positions). */
DATAMUNGE_C_API datamunge_status datamunge_plot_y_tick_labels(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_text* labels, size_t n);
/** @brief Custom y ticks.
 *  @return DATAMUNGE_INVALID_ARGUMENT unless the counts match. */
DATAMUNGE_C_API datamunge_status datamunge_plot_y_ticks(datamunge_plot_PlotBuilder* p, const double* positions,
                                                       size_t npositions, const datamunge_text* labels,
                                                       size_t nlabels);

/* ------------------------------------------------------------------ verbs (RPlot) */

/** @brief "<fn>: x and y must have the same size" / "<fn>: series must not be empty". */
DATAMUNGE_C_API datamunge_status datamunge_plot_require_xy(size_t nx, size_t ny, const char* fn);

/** @brief Scatter layer (RPlot::points). */
DATAMUNGE_C_API datamunge_status datamunge_plot_points(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                      const double* y, size_t ny, datamunge_text label,
                                                      datamunge_plot_RGB color, double marker_size);
/** @brief Scatter layer with per-point colours (RPlot::points_colored). */
DATAMUNGE_C_API datamunge_status datamunge_plot_points_colored(datamunge_plot_PlotBuilder* p, const double* x,
                                                              size_t nx, const double* y, size_t ny,
                                                              const datamunge_plot_RGB* colors, size_t ncolors,
                                                              double marker_size);
/** @brief Sets the marker of the last layer (RPlot::marker).
 *  @return DATAMUNGE_LOGIC_ERROR unless the last layer is a scatter layer. */
DATAMUNGE_C_API datamunge_status datamunge_plot_marker(datamunge_plot_PlotBuilder* p,
                                                      datamunge_plot_MarkerShape shape);
/** @brief Polyline layer (RPlot::line / lines). */
DATAMUNGE_C_API datamunge_status datamunge_plot_line(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                    const double* y, size_t ny, datamunge_text label,
                                                    datamunge_plot_RGB color, double stroke_width);
/** @brief Bar layer (RPlot::bars). */
DATAMUNGE_C_API datamunge_status datamunge_plot_bars(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                    const double* y, size_t ny, datamunge_text label,
                                                    datamunge_plot_RGB color, double bar_width);
/** @brief One box from its statistics (RPlot::box). */
DATAMUNGE_C_API datamunge_status datamunge_plot_box(datamunge_plot_PlotBuilder* p, double position,
                                                   double whisker_lo, double q1, double median, double q3,
                                                   double whisker_hi, const double* outliers, size_t noutliers,
                                                   datamunge_plot_RGB color, double width);
/** @brief Line y = intercept + slope x (RPlot::abline; abline_h with slope 0). */
DATAMUNGE_C_API datamunge_status datamunge_plot_abline(datamunge_plot_PlotBuilder* p, double intercept,
                                                      double slope, datamunge_plot_RGB color, double stroke_width);
/** @brief Vertical line x = @p x_value (RPlot::abline_v). */
DATAMUNGE_C_API datamunge_status datamunge_plot_abline_v(datamunge_plot_PlotBuilder* p, double x_value,
                                                        datamunge_plot_RGB color, double stroke_width);
/** @brief Normal Q-Q reference line through the quartiles (RPlot::qqline). */
DATAMUNGE_C_API datamunge_status datamunge_plot_qqline(datamunge_plot_PlotBuilder* p, const double* data,
                                                      size_t n, datamunge_plot_RGB color, double stroke_width);
/** @brief Manual legend rows (RPlot::legend). */
DATAMUNGE_C_API datamunge_status datamunge_plot_legend(datamunge_plot_PlotBuilder* p, const datamunge_text* labels,
                                                      size_t nlabels, const datamunge_plot_RGB* colors,
                                                      size_t ncolors);
/** @brief Text layer (RPlot::text). */
DATAMUNGE_C_API datamunge_status datamunge_plot_text(datamunge_plot_PlotBuilder* p, double x, double y,
                                                    datamunge_text label, datamunge_plot_RGB color,
                                                    double font_size, double hjust);
/** @brief Polygon layer (RPlot::polygon). */
DATAMUNGE_C_API datamunge_status datamunge_plot_polygon(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                       const double* y, size_t ny, datamunge_plot_RGB color,
                                                       bool filled);
/** @brief Colour image of z over cell centres x, y (RPlot::image).
 *  @param z One row per x, each with one value per y.
 *  @param palette Palette, or NULL / 0 for terrain_colors(12).
 *  @param z_min,z_max Colour range; NaN for the data range. */
DATAMUNGE_C_API datamunge_status datamunge_plot_image(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                     const double* y, size_t ny, const datamunge_cvec_f64* z,
                                                     size_t nz, const datamunge_plot_RGB* palette,
                                                     size_t npalette, double z_min, double z_max);
/** @brief Segment layer from (x0, y0) to (x1, y1) (RPlot::segments). */
DATAMUNGE_C_API datamunge_status datamunge_plot_segments(datamunge_plot_PlotBuilder* p, const double* x0,
                                                        size_t nx0, const double* y0, size_t ny0, const double* x1,
                                                        size_t nx1, const double* y1, size_t ny1,
                                                        datamunge_plot_RGB color, double stroke_width);
/** @brief Recolours every layer and drops per-point colours (RPlot::set_col). */
DATAMUNGE_C_API datamunge_status datamunge_plot_set_col(datamunge_plot_PlotBuilder* p, datamunge_plot_RGB color);

/* The static RPlot constructors write onto a builder (normally an empty plot). */

/** @brief RPlot::plot: type "p" points, "l" line, "b" both. */
DATAMUNGE_C_API datamunge_status datamunge_plot_plot(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                    const double* y, size_t ny, datamunge_text type,
                                                    datamunge_text label, datamunge_plot_RGB color);
/** @brief Adds equal-width histogram bars without changing the plot headings.
 *  @param p Destination builder.
 *  @param data Borrowed finite observations.
 *  @param n Number of observations, positive.
 *  @param bins Number of bins, positive.
 *  @param label Optional legend label.
 *  @param color Bar fill.
 *  @return As datamunge_plot_hist().
 *  @par Example
 *  @code{.c}
 *  const double data[] = {0, 1, 2};
 *  datamunge_plot_hist_layer(&builder, data, 3, 2, datamunge_text_of("n"),
 *      (datamunge_plot_RGB){96, 165, 250, 1});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_hist_layer(datamunge_plot_PlotBuilder* p, const double* data,
    size_t n, size_t bins, datamunge_text label, datamunge_plot_RGB color);
/** @brief RPlot::hist: equal-width bins over the data range. */
DATAMUNGE_C_API datamunge_status datamunge_plot_hist(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                                    size_t bins, datamunge_text label, datamunge_plot_RGB color);
/** @brief RPlot::barplot: bars at 0, 1, 2, ... with optional names. */
DATAMUNGE_C_API datamunge_status datamunge_plot_barplot(datamunge_plot_PlotBuilder* p, const double* heights,
                                                       size_t n, const datamunge_text* names, size_t nnames,
                                                       datamunge_text label, datamunge_plot_RGB color);
/** @brief RPlot::boxplot over groups (Tukey whiskers, type-7 quartiles). */
DATAMUNGE_C_API datamunge_status datamunge_plot_boxplot(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* groups,
                                                       size_t ngroups, const datamunge_text* names, size_t nnames,
                                                       datamunge_plot_RGB color);
/** @brief RPlot::boxplot with one colour per group (cycled). */
DATAMUNGE_C_API datamunge_status datamunge_plot_boxplot_colors(datamunge_plot_PlotBuilder* p,
                                                              const datamunge_cvec_f64* groups, size_t ngroups,
                                                              const datamunge_text* names, size_t nnames,
                                                              const datamunge_plot_RGB* colors, size_t ncolors);
/** @brief RPlot::pie: wedges clockwise from 12 o'clock. */
DATAMUNGE_C_API datamunge_status datamunge_plot_pie(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                                   const datamunge_text* names, size_t nnames,
                                                   const datamunge_plot_RGB* colors, size_t ncolors);
/** @brief RPlot::qqnorm: sorted sample against normal quantiles. */
DATAMUNGE_C_API datamunge_status datamunge_plot_qqnorm(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                                      datamunge_text label, datamunge_plot_RGB color);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_PLOT_H */
