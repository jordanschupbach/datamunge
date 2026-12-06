/** @file render_test.c
 *  @brief Exercises the public C plot renderer, file dispatch and diagnostics.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/render.h>

#include "../check.h"

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

/** @brief Makes an isolated output directory for this test invocation. */
static int test_directory(char* root, size_t capacity) {
#ifdef _WIN32
  snprintf(root, capacity, "datamunge-render-%ld.dir", (long)_getpid());
  return _mkdir(root);
#else
  snprintf(root, capacity, "datamunge-render-%ld.dir", (long)getpid());
  return mkdir(root, 0700);
#endif
}

/** @brief Joins the test root and one output name. */
static datamunge_text file_path(const char* root, const char* leaf, char* buffer, size_t capacity) {
  snprintf(buffer, capacity, "%s/%s", root, leaf);
  return datamunge_text_of(buffer);
}

/** @brief Compares a saved file with an in-memory render and removes it. */
static void same_file(const char* path, datamunge_plot_Rendered output) {
  FILE* in = fopen(path, "rb");
  CHECK(in != NULL);
  if (in) {
    unsigned char chunk[4096];
    size_t offset = 0;
    bool same = true;
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), in))) {
      if (n > output.size - offset || memcmp(chunk, output.data + offset, n)) {
        same = false;
        break;
      }
      offset += n;
    }
    CHECK(same && offset == output.size && !ferror(in));
    fclose(in);
    CHECK(remove(path) == 0);
  }
}

int main(void) {
  char root[80], path[128];
  const int created = test_directory(root, sizeof(root));
  CHECK(created == 0);
  if (created != 0) return check_finish();

  datamunge_plot_RPlot* owned = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&owned));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(owned);
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(&builder);
  datamunge_plot_PlotSettings_set_size(settings, 240, 220);
  CHECK_OK(datamunge_plot_PlotSettings_set_dpi(settings, 144.0));
  const double x[] = {0.0, 1.0}, y[] = {2.0, 3.0};
  const datamunge_plot_RGB ink = {34, 71, 124, 1.0};
  CHECK_OK(datamunge_plot_points(&builder, x, 2, y, 2, datamunge_text_of("Legend"), ink, 4.0));
  datamunge_plot_PlotView plot;
  datamunge_plot_RPlot_view(owned, &plot);

  datamunge_plot_Rendered svg, png, pdf;
  CHECK_OK(datamunge_plot_render_svg(&plot, &svg));
  CHECK(svg.data && svg.size > 128 && svg.data[svg.size] == 0);
  CHECK_CONTAINS((const char*)svg.data, "viewBox=\"0 0 240 220\"");
  CHECK_OK(datamunge_plot_render_png(&plot, &png));
  CHECK(png.size > 30 && !memcmp(png.data, "\211PNG\r\n\032\n", 8));
  CHECK(png.data[18] == 1 && png.data[19] == 104); /* 360 device columns at 144 DPI. */
  CHECK_OK(datamunge_plot_render_pdf(&plot, &pdf));
  CHECK(pdf.size > 20 && !memcmp(pdf.data, "%PDF-1.4", 8));

  const char* names[] = {"chart.svg", ".png", "chart", "chart.png", "chart.pdf"};
  const datamunge_plot_Rendered expected[] = {svg, svg, svg, png, pdf};
  for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
    CHECK_OK(datamunge_plot_save(&plot, file_path(root, names[i], path, sizeof(path))));
    same_file(path, expected[i]);
  }
#ifndef _WIN32
  CHECK_OK(datamunge_plot_save(&plot, file_path(root, "chart-é.svg", path, sizeof(path))));
  same_file(path, svg);
#endif
  CHECK_OK(datamunge_plot_save_as(&plot, DATAMUNGE_PLOT_RENDER_PDF, file_path(root, "forced.svg", path, sizeof(path))));
  same_file(path, pdf);
  CHECK_STATUS(datamunge_plot_save(&plot, file_path(root, "bad.PNG", path, sizeof(path))), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Plot::save: unsupported extension");
  CHECK_STATUS(datamunge_plot_save(&plot, file_path(root, "file.", path, sizeof(path))), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_save(&plot, file_path(root, "absent/chart.svg", path, sizeof(path))), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "Plot::save_svg: could not open output file");
  CHECK_STATUS(datamunge_plot_save(&plot, file_path(root, "absent/chart.png", path, sizeof(path))), DATAMUNGE_IO_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), path);

  const datamunge_plot_PlotView* panels[] = {&plot, &plot};
  const datamunge_plot_LayoutView layout = {1, 2, 480, 240, 96.0, {"Panel grid", 10}, panels, 2, NULL};
  datamunge_plot_Rendered grid;
  CHECK_OK(datamunge_plot_render_layout(&layout, DATAMUNGE_PLOT_RENDER_SVG, &grid));
  CHECK_CONTAINS((const char*)grid.data, "<svg x=\"240\" y=\"40\" width=\"240\" height=\"200\"");
  CHECK_OK(datamunge_plot_save_layout(&layout, file_path(root, "grid.svg", path, sizeof(path))));
  same_file(path, grid);
  datamunge_free(grid.data);
  CHECK_OK(datamunge_plot_render_layout(&layout, DATAMUNGE_PLOT_RENDER_PNG, &grid));
  CHECK_OK(datamunge_plot_save_layout_as(&layout, DATAMUNGE_PLOT_RENDER_PNG,
      file_path(root, "grid.unknown", path, sizeof(path))));
  same_file(path, grid);
  datamunge_free(grid.data);
  CHECK_STATUS(datamunge_plot_render_layout(NULL, DATAMUNGE_PLOT_RENDER_SVG, &grid), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!grid.data && !grid.size);
  CHECK_STATUS(datamunge_plot_render_pdf(&plot, NULL), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_PlotView empty = plot;
  empty.n_series = 0;
  CHECK_OK(datamunge_plot_save(&plot, file_path(root, "replace.svg", path, sizeof(path))));
  CHECK_STATUS(datamunge_plot_save(&empty, datamunge_text_of(path)), DATAMUNGE_RUNTIME_ERROR);
  same_file(path, (datamunge_plot_Rendered){0});
  CHECK_OK(datamunge_plot_save(&plot, file_path(root, "retain.png", path, sizeof(path))));
  CHECK_STATUS(datamunge_plot_save(&empty, datamunge_text_of(path)), DATAMUNGE_RUNTIME_ERROR);
  same_file(path, png);
#ifdef __linux__
  FILE* full = fopen("/dev/full", "rb");
  if (full) {
    fclose(full);
    CHECK_STATUS(datamunge_plot_save_as(&plot, DATAMUNGE_PLOT_RENDER_SVG, datamunge_text_of("/dev/full")),
        DATAMUNGE_IO_ERROR);
    CHECK_CONTAINS(datamunge_last_error(), "could not write output file");
  }
#endif

  datamunge_free(svg.data);
  datamunge_free(png.data);
  datamunge_free(pdf.data);
  datamunge_plot_RPlot_free(owned);
#ifdef _WIN32
  CHECK(_rmdir(root) == 0);
#else
  CHECK(rmdir(root) == 0);
#endif
  return check_finish();
}
