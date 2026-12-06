#ifndef DATAMUNGE_PLOT_SPLOM_H
#define DATAMUNGE_PLOT_SPLOM_H

/** @file splom.h
 *  @brief Builds and renders a matrix of numeric and categorical pairs panels.
 */
#include <datamunge/dstruct/dataframe.h>
#include <datamunge/plot/render.h>

DATAMUNGE_C_BEGIN

/** @brief One aligned column of a pairs matrix. */
typedef struct datamunge_plot_SplomColumn {
  datamunge_text name;           /**< Label and exact name used for group palette selection. */
  const double* values;          /**< Numeric observations; nonfinite values are missing. */
  const int* codes;               /**< Category IDs; negative IDs are missing. */
  const datamunge_text* levels;   /**< Category labels indexed by ID. */
  size_t n_levels;                /**< Number of labels. */
  bool categorical;               /**< Selects codes and levels rather than numeric values. */
} datamunge_plot_SplomColumn;

/** @brief Representation of the diagonal of the pairs matrix. */
typedef enum datamunge_plot_SplomDiagonal {
  DATAMUNGE_PLOT_SPLOM_DENSITY,   /**< Grouped densities, or a categorical stacked bar. */
  DATAMUNGE_PLOT_SPLOM_HISTOGRAM, /**< Histogram, or a categorical stacked bar. */
  DATAMUNGE_PLOT_SPLOM_NAMES      /**< Only the name of each column. */
} datamunge_plot_SplomDiagonal;

/** @brief Borrowed pairs matrix and rendering options. */
typedef struct datamunge_plot_SplomSpec {
  const datamunge_plot_SplomColumn* columns; /**< Columns in panel order. */
  size_t n_columns;                         /**< Number of columns, at least two. */
  size_t n_rows;                            /**< Observations in each column. */
  size_t width;                             /**< Overall width in logical pixels. */
  size_t height;                            /**< Overall height in logical pixels. */
  double dpi;                               /**< Overall raster resolution. */
  datamunge_text title;                    /**< Optional title, reserving a band above the panels. */
  const int* groups;                        /**< Optional group IDs per row, with negative IDs missing. */
  size_t n_groups;                          /**< Number of groups, or zero for ungrouped numeric panels. */
  datamunge_text group_name;                /**< Optional column name whose levels use group_colors. */
  const datamunge_plot_RGB* group_colors;   /**< Group palette. Uses the default palette when empty. */
  size_t n_group_colors;                    /**< Number of entries in group_colors. */
  const datamunge_plot_RGB* point_colors;   /**< Optional row palette, overriding numeric grouping. */
  size_t n_point_colors;                    /**< Number of entries in point_colors. */
  const int* factor;                        /**< Optional one-based row codes used to match a category palette. */
  const datamunge_plot_RGB* factor_colors;  /**< Palette for categories matching factor. */
  size_t n_factor_colors;                   /**< Number of entries in factor_colors. */
  const datamunge_plot_RGB* level_colors;   /**< Alternative palette for the other categorical columns. */
  size_t n_level_colors;                    /**< Number of entries in level_colors. */
  datamunge_plot_RGB color;                 /**< Default numeric point and histogram color. */
  double marker_size;                       /**< Point radius in pixels. */
  datamunge_plot_SplomDiagonal diagonal;     /**< Diagonal appearance. */
  size_t bins;                              /**< Histogram bins. */
  double span;                              /**< Fraction of a group's observations used for smoothing. */
  double prediction_level;                  /**< Prediction band coverage. */
  bool show_grid;                           /**< Whether ordinary panels show grid lines. */
} datamunge_plot_SplomSpec;

/** @brief Initializes a matrix with a square 960 px canvas and density diagonals.
 *  @return Default options. Supply columns, n_columns and n_rows before drawing.
 */
DATAMUNGE_C_API datamunge_plot_SplomSpec datamunge_plot_splom_defaults(void);

/** @brief Returns the built-in ten-color pairs palette in order.
 *  @param count Receives the number of colors when non-null.
 *  @return Borrowed static palette with opaque colors.
 */
DATAMUNGE_C_API const datamunge_plot_RGB* datamunge_plot_splom_default_palette(size_t* count);

/** @brief Draws one matrix cell, replacing settings on an empty destination builder.
 *  @param spec Matrix columns and options.
 *  @param row Vertical variable index.
 *  @param col Horizontal variable index.
 *  @param plot Empty destination builder.
 *  @return DATAMUNGE_OK or a validation, allocation, or builder error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 2, 3}, y[] = {3, 2, 1};
 *  const datamunge_plot_SplomColumn columns[] = {
 *    {datamunge_text_of("x"), x, NULL, NULL, 0, false},
 *    {datamunge_text_of("y"), y, NULL, NULL, 0, false}};
 *  datamunge_plot_SplomSpec spec = datamunge_plot_splom_defaults();
 *  spec.columns = columns; spec.n_columns = 2; spec.n_rows = 3;
 *  datamunge_plot_splom_panel(&spec, 0, 1, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_panel(const datamunge_plot_SplomSpec* spec, size_t row,
    size_t col, datamunge_plot_PlotBuilder* plot);

/** @brief Starts a panel by returning an empty builder valid until the matching finish call. */
typedef datamunge_status (*datamunge_plot_SplomBegin)(size_t row, size_t col, void* user,
    datamunge_plot_PlotBuilder* plot);

/** @brief Consumes a completed panel and releases any temporary state from begin. */
typedef datamunge_status (*datamunge_plot_SplomFinish)(void* user);

/** @brief Builds panels in row-major order, calculating the shared geometry once.
 *  @param spec Matrix columns and options.
 *  @param begin Creates or resets an empty builder for the addressed panel.
 *  @param finish Consumes a panel after successful drawing.
 *  @param user Passed through to both callbacks. If either callback or drawing fails, the
 *              caller owns cleanup of any outstanding builder.
 *  @return The first error, or DATAMUNGE_OK after every panel finishes.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_panels(const datamunge_plot_SplomSpec* spec,
    datamunge_plot_SplomBegin begin, datamunge_plot_SplomFinish finish, void* user);

/** @brief Builds and renders a complete matrix to SVG, PNG, or PDF for a C caller.
 *  @param spec Matrix columns and options.
 *  @param format Output format.
 *  @param out Receives owned bytes or an empty value on failure.
 *  @return DATAMUNGE_OK or a validation, allocation, or rendering error.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_render(const datamunge_plot_SplomSpec* spec,
    datamunge_plot_RenderFormat format, datamunge_plot_Rendered* out);

/** @brief Named input column with an optional null mask. */
typedef struct datamunge_plot_SplomSourceColumn {
  datamunge_text name;                  /**< Name available for explicit selection and grouping. */
  datamunge_dstruct_ColumnView values;  /**< Row-aligned input values. */
} datamunge_plot_SplomSourceColumn;

/** @brief Selected and encoded matrix columns. */
typedef struct datamunge_plot_SplomData {
  datamunge_plot_SplomColumn* columns; /**< Owned encoded columns. Names and label bytes borrow the input. */
  size_t n_columns;                   /**< Number of selected columns, in display order. */
  size_t n_rows;                      /**< Number of observations in every column. */
} datamunge_plot_SplomData;

/** @brief Sorted categorical levels and zero-based row codes. */
typedef struct datamunge_plot_SplomEncoding {
  datamunge_text* levels; /**< Owned label views. The label bytes borrow the input. */
  size_t n_levels;        /**< Number of nonmissing levels. */
  int* codes;             /**< Owned row codes. Missing observations use -1. */
} datamunge_plot_SplomEncoding;

/** @brief Encodes a text column in bytewise order, respecting its null mask.
 *  @param column A text column view.
 *  @param omit_empty Treat valid empty labels as missing, for numeric grouping.
 *  @param out Receives an encoding or an empty result on failure.
 *  @return DATAMUNGE_OK or a validation, allocation, or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_encode(const datamunge_dstruct_ColumnView* column,
    bool omit_empty, datamunge_plot_SplomEncoding* out);

/** @brief Releases an encoding and resets it to zero. */
DATAMUNGE_C_API void datamunge_plot_splom_encoding_clear(datamunge_plot_SplomEncoding* encoding);

/** @brief Selects and encodes columns to feed the native matrix spec.
 *
 *  Explicit requests preserve their order and repetitions. Automatic selection
 *  keeps numeric columns and text columns with one to twelve observed levels.
 *  The source names and label bytes must outlive the output.
 *  @param source Borrowed named columns.
 *  @param n_source Number of columns in source.
 *  @param rows Common row count.
 *  @param requested Optional ordered column names.
 *  @param n_requested Number of names, or zero for automatic selection.
 *  @param out Receives the encoded input or an empty result on failure.
 *  @return DATAMUNGE_OK or a validation, allocation, or size error.
 *  @par Example
 *  @code{.c}
 *  const double x[] = {1, 2}, y[] = {2, 1};
 *  const datamunge_plot_SplomSourceColumn source[] = {
 *    {datamunge_text_of("x"), {0, 2, x, NULL, NULL}},
 *    {datamunge_text_of("y"), {0, 2, y, NULL, NULL}}};
 *  datamunge_plot_SplomData data = {0};
 *  datamunge_plot_splom_prepare(source, 2, 2, NULL, 0, &data);
 *  datamunge_plot_splom_data_clear(&data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_prepare(const datamunge_plot_SplomSourceColumn* source,
    size_t n_source, size_t rows, const datamunge_text* requested, size_t n_requested, datamunge_plot_SplomData* out);

/** @brief Releases an encoded matrix and resets it to zero. */
DATAMUNGE_C_API void datamunge_plot_splom_data_clear(datamunge_plot_SplomData* data);

/** @brief Selects the named text column and encodes it with empty labels omitted.
 *  @param source Borrowed named columns.
 *  @param n_source Number of columns.
 *  @param name Grouping column, or an empty name to clear grouping.
 *  @param out Receives the encoding or zero on clear or failure.
 *  @return DATAMUNGE_OK or a validation, allocation, or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_group(const datamunge_plot_SplomSourceColumn* source,
    size_t n_source, datamunge_text name, datamunge_plot_SplomEncoding* out);

/** @brief Validates the dimensions, DPI, marker size, bins, span, and prediction level.
 *  @param spec Options to validate. Column data and palettes are ignored.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT with the first invalid option.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_check_options(const datamunge_plot_SplomSpec* spec);

/** @brief Maps one-based factor codes to the supplied cyclic point palette.
 *  @param rows Number of expected observations.
 *  @param factor One-based code per row. Nonpositive codes use fallback.
 *  @param n_factor Number of codes.
 *  @param palette Borrowed palette.
 *  @param n_colors Number of entries, positive.
 *  @param fallback Color for missing codes.
 *  @param out Receives an owned array of one color per row, or null on failure or empty input.
 *  @return DATAMUNGE_OK or a validation, allocation, or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_splom_factor_colors(size_t rows, const int* factor,
    size_t n_factor, const datamunge_plot_RGB* palette, size_t n_colors, datamunge_plot_RGB fallback,
    datamunge_plot_RGB** out);

DATAMUNGE_C_END
#endif
