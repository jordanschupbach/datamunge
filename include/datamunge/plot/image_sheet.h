/** @file image_sheet.h
 *  @brief Labelled image sheets: rows of small images (grey, RGB or signed) sharing a colour
 *         scale within a row, drawn as a datamunge_plot_Diagram.
 *
 *  C++: datamunge/plot/image_sheet.hpp (`graphics::SheetImage`, `SheetScale`, `SheetRow`,
 *  `ImageSheetOptions`, `image_sheet()`, `pool_image()`).
 */
#ifndef DATAMUNGE_PLOT_IMAGE_SHEET_H
#define DATAMUNGE_PLOT_IMAGE_SHEET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/diagram.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One image (C++ `SheetImage`): row-major values, height x width x channels (1 or 3),
 *         channel fastest; borrowed. */
typedef struct datamunge_plot_SheetImage {
  size_t height;         /**< Rows. */
  size_t width;          /**< Columns. */
  size_t channels;       /**< 1 (grey or signed) or 3 (RGB). */
  const double* values;  /**< height * width * channels values. */
  size_t n_values;       /**< Number of values. */
  datamunge_text label;  /**< Caption under the tile (may be empty). */
} datamunge_plot_SheetImage;

/** @brief How a sheet row maps values to colour (C++ `SheetScale`). */
typedef enum datamunge_plot_SheetScale {
  DATAMUNGE_PLOT_SHEET_SCALE_GREY = 0,   /**< low black, high white (RGB images: per channel). */
  DATAMUNGE_PLOT_SHEET_SCALE_SIGNED = 1, /**< Blue-white-red, white at zero, +-max(|low|, |high|) at the ends. */
  DATAMUNGE_PLOT_SHEET_SCALE_HEAT = 2    /**< Sequential palette from low to high. */
} datamunge_plot_SheetScale;

/** @brief One labelled row of a sheet (C++ `SheetRow`); all its images share one scale. */
typedef struct datamunge_plot_SheetRow {
  datamunge_text label;                    /**< Row heading on the left. */
  datamunge_text note;                     /**< Small text under the heading. */
  const datamunge_plot_SheetImage* images; /**< Tiles, left to right. */
  size_t n_images;                         /**< Number of tiles. */
  double low;                              /**< Value at the low end of the scale. */
  double high;                             /**< Value at the high end (must exceed low). */
  datamunge_plot_SheetScale scale;         /**< Colour mapping. */
} datamunge_plot_SheetRow;

/** @brief Options of datamunge_plot_image_sheet() (C++ `ImageSheetOptions`). */
typedef struct datamunge_plot_ImageSheetOptions {
  datamunge_text title; /**< Sheet title (empty for none). */
  size_t columns;       /**< Tiles per line before wrapping within a row. */
  double tile;          /**< Tile side in diagram units. */
  size_t max_side;      /**< Larger images are average-pooled to at most this many cells per side. */
  double label_width;   /**< Width reserved for row headings, in diagram units. */
  size_t levels;        /**< Colour steps per scale (0 or 1: continuous). */
} datamunge_plot_ImageSheetOptions;

/** @brief Defaults: no title, 8 columns, tile 1, max_side 32, label width 2.6, 32 levels.
 *  @return The options. */
DATAMUNGE_C_API datamunge_plot_ImageSheetOptions datamunge_plot_ImageSheetOptions_default(void);

/** @brief Average-pools an image to at most @p max_side cells per side (blocks of
 *         ceil(side / max_side) pixels; edge blocks average what they cover) (pool_image()).
 *  @param image Image to reduce.
 *  @param max_side Largest side kept.
 *  @param height Receives the new height.
 *  @param width Receives the new width.
 *  @param values Receives height * width * channels values (a copy when no pooling is needed),
 *         released with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pool_image: max_side must be positive",
 *          "image_sheet: image values must be height × width × channels (1 or 3)", "image_sheet:
 *          values must be finite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_pool_image(const datamunge_plot_SheetImage* image, size_t max_side,
                                                          size_t* height, size_t* width, double** values);

/** @brief Draws rows of images as an equal-aspect sheet (image_sheet()): every tile has the same
 *         side; values are clipped to the row's [low, high] and rounded to the given colour steps;
 *         runs of equal colour in a pixel row are merged.
 *  @param rows Rows (at least one image overall).
 *  @param n Number of rows.
 *  @param options Options (NULL for the defaults).
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("image_sheet: columns, max_side and tile must
 *          be positive", "image_sheet: each row needs finite low < high", image errors as in
 *          datamunge_plot_pool_image(), "image_sheet: no images", Diagram errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_image_sheet(const datamunge_plot_SheetRow* rows, size_t n,
                                                           const datamunge_plot_ImageSheetOptions* options,
                                                           datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_IMAGE_SHEET_H */
