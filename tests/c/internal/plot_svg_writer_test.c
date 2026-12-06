/** @file plot_svg_writer_test.c
 *  @brief Checks native SVG markup, glyph definitions and allocation cleanup.
 */
#include "../../../src/datamunge/plot/detail/svg_writer.h"

#include "../check.h"

#include <datamunge/base/alloc.h>

#include <stdlib.h>

/** @brief Records SVG scratch allocations and optionally fails one. */
typedef struct Allocations {
  size_t calls; /**< Allocation or reallocation calls so far. */
  size_t fail;  /**< One-based index of a call to fail, or zero. */
  size_t live;  /**< Scratch blocks still owned by the renderer. */
} Allocations;

/** @brief Tracks one allocation unless it is the selected failpoint. */
static void* tracked_alloc(size_t bytes, void* data) {
  Allocations* state = data;
  if (++state->calls == state->fail) return NULL;
  void* result = malloc(bytes);
  if (result) ++state->live;
  return result;
}

/** @brief Tracks growth attempts while retaining ownership on failure. */
static void* tracked_realloc(void* p, size_t bytes, void* data) {
  if (!p) return tracked_alloc(bytes, data);
  Allocations* state = data;
  if (++state->calls == state->fail) return NULL;
  return realloc(p, bytes);
}

/** @brief Records the release of one live allocation. */
static void tracked_free(void* p, void* data) {
  Allocations* state = data;
  --state->live;
  free(p);
}

/** @brief Counts occurrences of an SVG marker in the NUL-terminated fixture. */
static size_t occurrences(const char* text, const char* needle) {
  size_t count = 0;
  const size_t width = strlen(needle);
  for (const char* p = strstr(text, needle); p; p = strstr(p + width, needle)) ++count;
  return count;
}

int main(void) {
  datamunge_plot_PlotSettings settings = DATAMUNGE_PLOT_PLOT_SETTINGS_INIT;
  settings.width = 320;
  settings.height = 280;
  const double x[] = {1.0, 2.0}, y[] = {3.0, 4.0};
  datamunge_plot_DataSeriesView series = datamunge_plot_DataSeriesView_default();
  series.kind = DATAMUNGE_PLOT_KIND_SCATTER;
  series.marker_shape = DATAMUNGE_PLOT_MARKER_DIAMOND;
  series.color.alpha = 0.5;
  series.x = x;
  series.nx = 2;
  series.y = y;
  series.ny = 2;
  series.label = datamunge_text_of("Legend");
  const char label[] = "Runs with repeated glyphs AVAVA: a very wide line & < > \" ' ∫ ∫";
  const datamunge_plot_PlotView plot = {
    .settings = &settings, .title = {label, sizeof(label) - 1},
    .y_label = {"Tilt", 4}, .series = &series, .n_series = 1,
  };
  datamunge_plot_SvgText svg, fragment;
  CHECK_OK(datamunge_plot_svg(&plot, true, &svg));
  CHECK(svg.data && svg.size == strlen(svg.data));
  CHECK_CONTAINS(svg.data, "<?xml version=\"1.0\"");
  CHECK_CONTAINS(svg.data, "viewBox=\"0 0 320 280\"");
  CHECK_CONTAINS(svg.data, "rotate(-90");
  CHECK_CONTAINS(svg.data, "&amp; &lt; &gt; &quot; &apos;");
  CHECK_CONTAINS(svg.data, "fill-opacity=\"0.5\"");
  CHECK(occurrences(svg.data, "<defs>") == 1);
  CHECK(occurrences(svg.data, "<use href=") > occurrences(svg.data, "<path id="));

  CHECK_OK(datamunge_plot_svg(&plot, false, &fragment));
  CHECK(occurrences(fragment.data, "<defs>") == 0);
  const datamunge_plot_SvgPanel panels[] = {
    {{fragment.data, fragment.size}, 320, 280},
    {{fragment.data, fragment.size}, 320, 280},
  };
  const datamunge_plot_RasterGrid grid = {1, 2, 500, 310, 1.0, {"AVA", 3}, 40};
  datamunge_plot_SvgText tiled;
  CHECK_OK(datamunge_plot_svg_grid(grid, panels, 2, &tiled));
  CHECK_CONTAINS(tiled.data, "<svg x=\"250\" y=\"40\" width=\"250\" height=\"270\"");
  CHECK(occurrences(tiled.data, "<defs>") == 1);
  CHECK(occurrences(tiled.data, "<path id=") == occurrences(svg.data, "<path id="));
  datamunge_free(tiled.data);
  CHECK_STATUS(datamunge_plot_svg_grid(grid, panels, 3, &tiled), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(tiled.data == NULL && tiled.size == 0);
  datamunge_free(svg.data);

  datamunge_plot_PlotView binary_plot = plot;
  const char binary_label[] = {'A', '\0', 'B'};
  binary_plot.title = datamunge_text_n(binary_label, sizeof(binary_label));
  CHECK_OK(datamunge_plot_svg(&binary_plot, true, &svg));
  CHECK(strlen(svg.data) < svg.size);
  CHECK(!memcmp(svg.data + svg.size - 7, "</svg>\n", 7) && svg.data[svg.size] == '\0');
  datamunge_free(svg.data);

  Allocations state = {0};
  const datamunge_allocator allocator = {tracked_alloc, tracked_realloc, tracked_free, &state};
  datamunge_set_allocator(&allocator);
  datamunge_status status = datamunge_plot_svg(&plot, true, &svg);
  CHECK(status == DATAMUNGE_OK);
  datamunge_free(svg.data);
  datamunge_set_allocator(NULL);
  CHECK(state.live == 0 && state.calls > 5);
  const size_t attempts = state.calls;
  for (size_t i = 1; i <= attempts; ++i) {
    state = (Allocations){.fail = i};
    datamunge_set_allocator(&allocator);
    status = datamunge_plot_svg(&plot, true, &svg);
    CHECK(status == DATAMUNGE_NO_MEMORY && svg.data == NULL && svg.size == 0);
    datamunge_free(svg.data);
    datamunge_set_allocator(NULL);
    CHECK(state.live == 0);
  }
  datamunge_free(fragment.data);
  return check_finish();
}
