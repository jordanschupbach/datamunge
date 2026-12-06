/** @file confusion_plot.h
 *  @brief Standalone SVG rendering of classification counts. C++: metrics.hpp. */
#ifndef DATAMUNGE_NN_CONFUSION_PLOT_H
#define DATAMUNGE_NN_CONFUSION_PLOT_H

#include <datamunge/base/text.h>
#include <datamunge/nn/binary.h>
#include <datamunge/nn/metrics.h>

DATAMUNGE_C_BEGIN

/** @brief Select how the confusion matrix is displayed.
 *  Zero denominators give zero and all modes retain original counts in tooltips.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrixNormalization mode = DATAMUNGE_NN_CONFUSION_TRUE;
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_to_svg() */
typedef enum datamunge_nn_ConfusionMatrixNormalization {
  DATAMUNGE_NN_CONFUSION_NONE,      /**< Original counts. */
  DATAMUNGE_NN_CONFUSION_TRUE,      /**< Divide each row by its true support. */
  DATAMUNGE_NN_CONFUSION_PREDICTED, /**< Divide each column by its predicted support. */
  DATAMUNGE_NN_CONFUSION_ALL        /**< Divide every cell by the total count. */
} datamunge_nn_ConfusionMatrixNormalization;

/** @brief Presentation and normalization options for an annotated SVG heatmap.
 *  All text and label arrays are borrowed for the duration of the render. Style
 *  values are validated and text is XML-escaped. Start with the default options.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrixPlotOptions options = datamunge_nn_confusion_plot_defaults();
 *  options.normalization = DATAMUNGE_NN_CONFUSION_TRUE;
 *  @endcode
 *  @see datamunge_nn_confusion_plot_defaults() */
typedef struct datamunge_nn_ConfusionMatrixPlotOptions {
  datamunge_text        title;  /**< Accessible heading, wrapped to the canvas width. */
  const datamunge_text* labels; /**< Ordered class names, or null for numeric labels. */
  size_t         label_count;   /**< Zero for numeric labels, otherwise exactly one per class. */
  int            normalization; /**< A datamunge_nn_ConfusionMatrixNormalization code. */
  double         cell_size;     /**< Side of one cell in pixels, in [24, 160]. */
  double         font_size;     /**< Base text size in pixels, in [6, 24]. */
  bool           show_values;   /**< Annotate cells with counts or percentages. */
  datamunge_text low_color;     /**< Six-digit `#RRGGBB` color for a zero-valued cell. */
  datamunge_text high_color;    /**< Six-digit `#RRGGBB` color for the scale maximum. */
} datamunge_nn_ConfusionMatrixPlotOptions;

/** @brief Construct the standard options with a 48 px cell and a raw-count color scale.
 *  @return Options whose title and colors borrow static strings.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrixPlotOptions options = datamunge_nn_confusion_plot_defaults();
 *  options.cell_size = 52;
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_to_svg() */
DATAMUNGE_C_API datamunge_nn_ConfusionMatrixPlotOptions datamunge_nn_confusion_plot_defaults(void);

/** @brief Render true-class rows and predicted-class columns as an accessible SVG heatmap.
 *  The output is UTF-8 and uses a locale-independent decimal point. Empty count
 *  tables render without calling a row accessor. No data is changed.
 *  @param matrix Borrowed count table.
 *  @param options Styling and normalization, or null for the defaults.
 *  @param out Receives an owned NUL-terminated SVG, released with datamunge_free().
 *             Set to null on failure when supplied.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid options or
 *          buffers, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  char* svg;
 *  if (datamunge_nn_ConfusionMatrix_to_svg(matrix, NULL, &svg) == DATAMUNGE_OK)
 *    datamunge_free(svg);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_save_svg() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_to_svg(
    datamunge_nn_ConfusionMatrixView               matrix,
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    char**                                         out);

/** @brief Render a count matrix and replace the file at the supplied path.
 *  The document is fully rendered before opening the destination. Parent
 *  directories must exist.
 *  @param matrix Borrowed count table.
 *  @param options Styling and normalization, or null for the defaults.
 *  @param path NUL-terminated native path.
 *  @return DATAMUNGE_OK, an error from rendering, or DATAMUNGE_IO_ERROR if the write failed.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrix_save_svg(matrix, NULL, path);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_to_svg() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_save_svg(
    datamunge_nn_ConfusionMatrixView               matrix,
    const datamunge_nn_ConfusionMatrixPlotOptions* options,
    const datamunge_nn_PathChar*                   path);

DATAMUNGE_C_END
#endif
