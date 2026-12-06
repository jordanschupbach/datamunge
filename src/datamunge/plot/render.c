/** @file render.c
 *  @brief Native plot rendering and file dispatch over the SVG and raster backends.
 */
#include <datamunge/plot/render.h>

#include "detail/raster_plot.h"
#include "detail/render_file.h"
#include "detail/svg_writer.h"
#include "../base/platform/file.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/units.h>

#include <limits.h>

/** @brief A borrowed plot or layout selected by its caller in the file dispatcher. */
typedef datamunge_status (*RenderCallback)(const void* scene, datamunge_plot_RenderFormat format,
    datamunge_plot_Rendered* out);

/** @brief Transfers the owned native raster file bytes and releases the source pixels. */
static datamunge_status encode(datamunge_plot_Raster image, datamunge_plot_RenderFormat format,
    datamunge_plot_Rendered* out) {
  const datamunge_plot_RasterView view = {
    image.pixels, image.width * image.height * 3, image.width, image.height, image.scale};
  datamunge_plot_RasterBytes bytes = {0};
  const datamunge_status status = format == DATAMUNGE_PLOT_RENDER_PNG
      ? datamunge_plot_encode_raster_png(view, &bytes) : datamunge_plot_encode_raster_pdf(view, &bytes);
  datamunge_free(image.pixels);
  if (status == DATAMUNGE_OK) *out = (datamunge_plot_Rendered){bytes.data, bytes.size};
  return status;
}

/** @brief Renders a single plot in the requested format. */
static datamunge_status render_plot(const void* scene, datamunge_plot_RenderFormat format, datamunge_plot_Rendered* out) {
  const datamunge_plot_PlotView* plot = scene;
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot rendered output");
  *out = (datamunge_plot_Rendered){0};
  if (!plot || !plot->settings) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot view or settings");
  if (format == DATAMUNGE_PLOT_RENDER_SVG) {
    datamunge_plot_SvgText svg;
    DATAMUNGE_TRY(datamunge_plot_svg(plot, true, &svg));
    *out = (datamunge_plot_Rendered){(uint8_t*)svg.data, svg.size};
    return DATAMUNGE_OK;
  }
  if (format != DATAMUNGE_PLOT_RENDER_PNG && format != DATAMUNGE_PLOT_RENDER_PDF)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown plot render format");
  datamunge_plot_Raster image;
  DATAMUNGE_TRY(datamunge_plot_raster_plot(plot, NULL, plot->settings->dpi / DATAMUNGE_PLOT_PIXELS_PER_INCH, &image));
  return encode(image, format, out);
}

datamunge_status datamunge_plot_render_svg(const datamunge_plot_PlotView* plot, datamunge_plot_Rendered* out) {
  return render_plot(plot, DATAMUNGE_PLOT_RENDER_SVG, out);
}

datamunge_status datamunge_plot_render_png(const datamunge_plot_PlotView* plot, datamunge_plot_Rendered* out) {
  return render_plot(plot, DATAMUNGE_PLOT_RENDER_PNG, out);
}

datamunge_status datamunge_plot_render_pdf(const datamunge_plot_PlotView* plot, datamunge_plot_Rendered* out) {
  return render_plot(plot, DATAMUNGE_PLOT_RENDER_PDF, out);
}

/** @brief Renders or borrows each panel body, then wraps them in one SVG document. */
static datamunge_status render_layout_svg(const datamunge_plot_LayoutView* layout, datamunge_plot_RasterGrid grid,
    datamunge_plot_Rendered* out) {
  datamunge_plot_SvgPanel stack[12];
  datamunge_plot_SvgPanel* panels = stack;
  if (layout->count > sizeof(stack) / sizeof(*stack)) {
    if (layout->count > SIZE_MAX / sizeof(*panels))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SVG layout has too many panels");
    panels = datamunge_alloc(layout->count * sizeof(*panels));
    if (!panels) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate SVG panel views");
  }
  datamunge_status status = DATAMUNGE_OK;
  size_t initialized = 0;
  for (; initialized < layout->count; ++initialized) {
    const datamunge_plot_PlotView* plot = layout->panels[initialized];
    datamunge_text fragment = layout->svg_fragments ? layout->svg_fragments[initialized] : (datamunge_text){0};
    if (fragment.size && !fragment.data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing cached SVG bytes");
      break;
    }
    if (!fragment.size) {
      datamunge_plot_SvgText svg;
      status = datamunge_plot_svg(plot, false, &svg);
      if (status != DATAMUNGE_OK) break;
      fragment = datamunge_text_n(svg.data, svg.size);
    }
    panels[initialized] = (datamunge_plot_SvgPanel){fragment, plot->settings->width, plot->settings->height};
  }
  if (status == DATAMUNGE_OK) {
    datamunge_plot_SvgText svg;
    status = datamunge_plot_svg_grid(grid, panels, layout->count, &svg);
    if (status == DATAMUNGE_OK) *out = (datamunge_plot_Rendered){(uint8_t*)svg.data, svg.size};
  }
  for (size_t i = 0; i < initialized; ++i)
    if (!layout->svg_fragments || !layout->svg_fragments[i].size) datamunge_free((void*)panels[i].fragment.data);
  if (panels != stack) datamunge_free(panels);
  return status;
}

/** @brief Validates the layout wrapper and invokes the appropriate native grid renderer. */
static datamunge_status render_layout(const void* scene, datamunge_plot_RenderFormat format,
    datamunge_plot_Rendered* out) {
  const datamunge_plot_LayoutView* layout = scene;
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot rendered output");
  *out = (datamunge_plot_Rendered){0};
  if (!layout || !layout->rows || !layout->cols ||
      (layout->count && (!layout->panels || (layout->count - 1) / layout->cols >= layout->rows)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid plot layout view");
  for (size_t i = 0; i < layout->count; ++i) {
    if (!layout->panels[i] || !layout->panels[i]->settings)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot view or settings");
  }
  const datamunge_plot_RasterGrid grid = {layout->rows, layout->cols, layout->width, layout->height,
    layout->dpi / DATAMUNGE_PLOT_PIXELS_PER_INCH, layout->title, DATAMUNGE_PLOT_LAYOUT_TITLE_BAND};
  if (format == DATAMUNGE_PLOT_RENDER_SVG) return render_layout_svg(layout, grid, out);
  if (format != DATAMUNGE_PLOT_RENDER_PNG && format != DATAMUNGE_PLOT_RENDER_PDF)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown plot render format");

  datamunge_plot_Raster image;
  DATAMUNGE_TRY(datamunge_plot_raster_grid(grid, layout->panels, NULL, layout->count, &image));
  return encode(image, format, out);
}

datamunge_status datamunge_plot_render_layout(const datamunge_plot_LayoutView* layout,
    datamunge_plot_RenderFormat format, datamunge_plot_Rendered* out) {
  return render_layout(layout, format, out);
}

/** @brief Checks whether a path byte separates components on the current platform. */
static bool separator(char byte) {
#ifdef _WIN32
  if (byte == '\\') return true;
#endif
  return byte == '/';
}

/** @brief Returns the selected format, or an invalid format for unsupported extensions. */
static int file_format(datamunge_text path) {
  if (!path.data) return path.size ? -1 : DATAMUNGE_PLOT_RENDER_SVG;
  size_t first = path.size;
  while (first && !separator(path.data[first - 1])) --first;
#ifdef _WIN32
  if (!first && path.size >= 2 && path.data[1] == ':' &&
      ((path.data[0] >= 'A' && path.data[0] <= 'Z') || (path.data[0] >= 'a' && path.data[0] <= 'z'))) first = 2;
  if (first == 2 && separator(path.data[0]) && separator(path.data[1])) return DATAMUNGE_PLOT_RENDER_SVG;
#endif
  const size_t length = path.size - first;
  if (length <= 1 || (length == 2 && !memcmp(path.data + first, "..", 2))) return DATAMUNGE_PLOT_RENDER_SVG;
  size_t dot = path.size;
  while (dot > first && path.data[dot - 1] != '.') --dot;
  if (dot <= first + 1) return DATAMUNGE_PLOT_RENDER_SVG;
  if (path.size - dot != 3) return -1;
  const char* suffix = path.data + dot;
  if (!memcmp(suffix, "svg", 3)) return DATAMUNGE_PLOT_RENDER_SVG;
  if (!memcmp(suffix, "png", 3)) return DATAMUNGE_PLOT_RENDER_PNG;
  if (!memcmp(suffix, "pdf", 3)) return DATAMUNGE_PLOT_RENDER_PDF;
  return -1;
}

/** @brief Records a pathname diagnostic while retaining the underlying status. */
static datamunge_status file_error(datamunge_status status, datamunge_text path, const char* caller,
    const char* operation, bool include_path) {
  if (!include_path)
    return datamunge_error(status, "%s: could not %s output file", caller, operation);
  const int length = path.size > INT_MAX ? INT_MAX : (int)path.size;
  return datamunge_error(status, "%s: could not %s output file %.*s", caller, operation, length,
      path.data ? path.data : "");
}

/** @brief Opens the file using native UTF-8 path conversion and operation-specific diagnostics. */
static datamunge_status open_output(datamunge_text path, const char* caller, bool include_path, FILE** out) {
  const datamunge_status status = datamunge_file_open_write(path, out);
  return status == DATAMUNGE_OK ? status : file_error(status, path, caller, "open", include_path);
}

/** @brief Writes all available bytes and closes the stream, checking delayed I/O errors. */
static datamunge_status finish_output(FILE* stream, datamunge_text path, datamunge_text bytes, const char* caller) {
  const bool complete = !bytes.size || fwrite(bytes.data, 1, bytes.size, stream) == bytes.size;
  const int closed = fclose(stream);
  if (!complete || closed != 0) return file_error(DATAMUNGE_IO_ERROR, path, caller, "write", true);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_write_file(datamunge_text path, datamunge_text bytes, const char* caller) {
  FILE* stream;
  DATAMUNGE_TRY(open_output(path, caller, true, &stream));
  return finish_output(stream, path, bytes, caller);
}

/** @brief Saves SVG after opening the path, and binary formats after successful encoding. */
static datamunge_status save(const void* scene, RenderCallback render, datamunge_plot_RenderFormat format,
    datamunge_text path, const char* caller) {
  FILE* stream = NULL;
  if (format == DATAMUNGE_PLOT_RENDER_SVG) DATAMUNGE_TRY(open_output(path, caller, false, &stream));
  datamunge_plot_Rendered bytes;
  const datamunge_status status = render(scene, format, &bytes);
  if (status != DATAMUNGE_OK) {
    if (stream) fclose(stream);
    return status;
  }
  const datamunge_text contents = datamunge_text_n((const char*)bytes.data, bytes.size);
  const datamunge_status written = stream ? finish_output(stream, path, contents, caller)
      : datamunge_plot_write_file(path, contents, caller);
  datamunge_free(bytes.data);
  return written;
}

datamunge_status datamunge_plot_save_as(const datamunge_plot_PlotView* plot, datamunge_plot_RenderFormat format,
    datamunge_text path) {
  switch (format) {
    case DATAMUNGE_PLOT_RENDER_SVG: return save(plot, render_plot, format, path, "Plot::save_svg");
    case DATAMUNGE_PLOT_RENDER_PNG: return save(plot, render_plot, format, path, "Plot::save_png");
    case DATAMUNGE_PLOT_RENDER_PDF: return save(plot, render_plot, format, path, "Plot::save_pdf");
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown plot render format");
}

datamunge_status datamunge_plot_save(const datamunge_plot_PlotView* plot, datamunge_text path) {
  const int format = file_format(path);
  if (format < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::save: unsupported extension");
  return datamunge_plot_save_as(plot, (datamunge_plot_RenderFormat)format, path);
}

datamunge_status datamunge_plot_save_layout_as(const datamunge_plot_LayoutView* layout, datamunge_plot_RenderFormat format,
    datamunge_text path) {
  switch (format) {
    case DATAMUNGE_PLOT_RENDER_SVG: return save(layout, render_layout, format, path, "RLayout::save_svg");
    case DATAMUNGE_PLOT_RENDER_PNG: return save(layout, render_layout, format, path, "RLayout::save_png");
    case DATAMUNGE_PLOT_RENDER_PDF: return save(layout, render_layout, format, path, "RLayout::save_pdf");
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown plot render format");
}

datamunge_status datamunge_plot_save_layout(const datamunge_plot_LayoutView* layout, datamunge_text path) {
  const int format = file_format(path);
  if (format < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RLayout::save: unsupported extension");
  return datamunge_plot_save_layout_as(layout, (datamunge_plot_RenderFormat)format, path);
}
