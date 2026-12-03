/** @file palette.c
 *  @brief Class palette and marker encodings (palette.h).
 */
#include <datamunge/plot/palette.h>

static const datamunge_plot_RGB kClassPalette[6] = {
    {37, 99, 235, 1.0}, {220, 38, 38, 1.0}, {22, 163, 74, 1.0},
    {217, 119, 6, 1.0}, {219, 39, 119, 1.0}, {8, 145, 178, 1.0},
};

size_t datamunge_plot_class_palette(const datamunge_plot_RGB** out) {
  *out = kClassPalette;
  return 6;
}

datamunge_plot_RGB datamunge_plot_class_color(size_t k) { return kClassPalette[k % 6]; }

double datamunge_plot_class_marker_size(size_t k) { return 3.5 + (double)(k % 3); }

datamunge_plot_MarkerShape datamunge_plot_class_marker(size_t k) {
  static const datamunge_plot_MarkerShape shapes[5] = {DATAMUNGE_PLOT_MARKER_CIRCLE, DATAMUNGE_PLOT_MARKER_TRIANGLE,
                                                       DATAMUNGE_PLOT_MARKER_SQUARE, DATAMUNGE_PLOT_MARKER_DIAMOND,
                                                       DATAMUNGE_PLOT_MARKER_CROSS};
  return shapes[k % 5];
}
