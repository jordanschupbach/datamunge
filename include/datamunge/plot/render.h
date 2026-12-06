/** @file render.h
 *  @brief SVG, PNG, and PDF rendering for borrowed C plot and layout scenes.
 *
 *  C++: datamunge/plot/plot.hpp (Plot and RLayout).
 */
#ifndef DATAMUNGE_PLOT_RENDER_H
#define DATAMUNGE_PLOT_RENDER_H

#include <datamunge/plot/plot.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Logical height of the title band in a layout with a non-empty title. */
#define DATAMUNGE_PLOT_LAYOUT_TITLE_BAND 40

/** @brief The native plot output formats, in file and memory APIs. */
typedef enum datamunge_plot_RenderFormat {
  DATAMUNGE_PLOT_RENDER_SVG, /**< Scalable vector graphics with embedded glyphs. */
  DATAMUNGE_PLOT_RENDER_PNG, /**< Compressed RGB raster. */
  DATAMUNGE_PLOT_RENDER_PDF  /**< Single-page PDF with an embedded RGB raster. */
} datamunge_plot_RenderFormat;

/** @brief Library-owned output bytes, released with datamunge_free(). */
typedef struct datamunge_plot_Rendered {
  uint8_t* data; /**< File contents. SVG has an additional trailing NUL. */
  size_t size;   /**< Content length, excluding the SVG terminator. */
} datamunge_plot_Rendered;

/** @brief Borrowed, row-major layout of plots. */
typedef struct datamunge_plot_LayoutView {
  size_t rows;  /**< Grid rows, at least one. */
  size_t cols;  /**< Grid columns, at least one. */
  size_t width; /**< Logical canvas width in pixels. */
  size_t height; /**< Logical canvas height in pixels. */
  double dpi;   /**< Positive finite output DPI for PNG and PDF. */
  datamunge_text title; /**< Optional heading, reserving 40 logical pixels if present. */
  const datamunge_plot_PlotView* const* panels; /**< One valid plot view per panel. */
  size_t count; /**< Number of panels, up to rows times cols. */
  const datamunge_text* svg_fragments; /**< Optional array of cached SVG bodies, one per panel.
                                          A zero-length body is generated from the panel view. */
} datamunge_plot_LayoutView;

/** @brief Renders a borrowed plot scene as a complete SVG document.
 *  @param plot Valid plot view, e.g. from datamunge_plot_RPlot_view().
 *  @param out Receives the owned document, or an empty result on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing view/output,
 *          DATAMUNGE_RUNTIME_ERROR for invalid plot geometry, DATAMUNGE_LENGTH_ERROR,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Rendered svg = {0};
 *  if (datamunge_plot_render_svg(&scene, &svg) == DATAMUNGE_OK) datamunge_free(svg.data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_svg(const datamunge_plot_PlotView* plot,
    datamunge_plot_Rendered* out);

/** @brief Renders a plot as PNG at the plot settings' DPI.
 *  @param plot Valid plot view.
 *  @param out Receives owned PNG bytes, or an empty result on failure.
 *  @return The same statuses as datamunge_plot_render_svg(), including INVALID_ARGUMENT for invalid DPI.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Rendered png = {0};
 *  if (datamunge_plot_render_png(&scene, &png) == DATAMUNGE_OK) datamunge_free(png.data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_png(const datamunge_plot_PlotView* plot,
    datamunge_plot_Rendered* out);

/** @brief Renders a plot as a one-page PDF at the plot settings' DPI.
 *  @param plot Valid plot view.
 *  @param out Receives owned PDF bytes, or an empty result on failure.
 *  @return The same statuses as datamunge_plot_render_png().
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Rendered pdf = {0};
 *  if (datamunge_plot_render_pdf(&scene, &pdf) == DATAMUNGE_OK) datamunge_free(pdf.data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_pdf(const datamunge_plot_PlotView* plot,
    datamunge_plot_Rendered* out);

/** @brief Renders a row-major layout as SVG, PNG, or PDF.
 *  @param layout Valid borrowed layout view.
 *  @param format File format.
 *  @param out Receives owned bytes, or an empty result on failure.
 *  @return The same statuses as datamunge_plot_render_png(), including INVALID_ARGUMENT for
 *          invalid grid dimensions or format.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_Rendered svg = {0};
 *  if (datamunge_plot_render_layout(&layout, DATAMUNGE_PLOT_RENDER_SVG, &svg) == DATAMUNGE_OK)
 *    datamunge_free(svg.data);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_render_layout(const datamunge_plot_LayoutView* layout,
    datamunge_plot_RenderFormat format, datamunge_plot_Rendered* out);

/** @brief Saves a single plot in the format selected by the filename.
 *  @param plot Valid plot view.
 *  @param path Borrowed UTF-8 pathname. .svg and no extension select SVG, .png selects PNG,
 *              .pdf selects PDF. Matching is case-sensitive. Directories are not created.
 *  @return A rendering status, DATAMUNGE_INVALID_ARGUMENT for an unsupported extension,
 *          or DATAMUNGE_IO_ERROR if opening, writing or closing the file fails.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_save(&scene, datamunge_text_of("chart.svg"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_save(const datamunge_plot_PlotView* plot, datamunge_text path);

/** @brief Saves a single plot in an explicit format, regardless of its filename suffix.
 *  @param plot Valid plot view.
 *  @param format Output format.
 *  @param path Borrowed UTF-8 pathname.
 *  @return The same statuses as datamunge_plot_save().
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_save_as(&scene, DATAMUNGE_PLOT_RENDER_PNG, datamunge_text_of("chart.png"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_save_as(const datamunge_plot_PlotView* plot,
    datamunge_plot_RenderFormat format, datamunge_text path);

/** @brief Saves a grid of plots in the format selected by the filename.
 *  @param layout Valid borrowed layout view.
 *  @param path Borrowed UTF-8 pathname, following datamunge_plot_save() rules.
 *  @return The same statuses as datamunge_plot_save().
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_save_layout(&layout, datamunge_text_of("panels.pdf"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_save_layout(const datamunge_plot_LayoutView* layout,
    datamunge_text path);

/** @brief Saves a grid of plots in an explicit format.
 *  @param layout Valid borrowed layout view.
 *  @param format Output format.
 *  @param path Borrowed UTF-8 pathname.
 *  @return The same statuses as datamunge_plot_save_layout().
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_save_layout_as(&layout, DATAMUNGE_PLOT_RENDER_SVG, datamunge_text_of("panels.svg"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_save_layout_as(const datamunge_plot_LayoutView* layout,
    datamunge_plot_RenderFormat format, datamunge_text path);

/** @brief Shows a plot in the interactive X11 viewer until the window is closed.
 *  @param plot Valid borrowed plot view, kept alive and unchanged for the call.
 *  @param title_hint Optional window title. Empty uses the plot title, then the default title.
 *  @return DATAMUNGE_OK on closure, DATAMUNGE_INVALID_ARGUMENT for a missing view,
 *          DATAMUNGE_RUNTIME_ERROR when the display or plot cannot be used,
 *          DATAMUNGE_LENGTH_ERROR for unrepresentable geometry, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_show(&scene, datamunge_text_of("Chart"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_show(const datamunge_plot_PlotView* plot,
    datamunge_text title_hint);

/** @brief Shows a row-major layout in the interactive X11 viewer until the window is closed.
 *  @param layout Valid borrowed layout view with at least one panel.
 *  @param title_hint Optional window title. Empty uses the layout title, then the default title.
 *  @return The same statuses as datamunge_plot_show(), including
 *          DATAMUNGE_INVALID_ARGUMENT for a layout without panels.
 *  @par Example
 *  @code{.c}
 *  datamunge_plot_show_layout(&layout, datamunge_text_of("Panels"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_show_layout(const datamunge_plot_LayoutView* layout,
    datamunge_text title_hint);

DATAMUNGE_C_END
#endif
