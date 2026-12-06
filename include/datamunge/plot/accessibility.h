/** @file accessibility.h
 *  @brief Color-vision simulation, palette checks, and plain-text plot descriptions.
 *  C++: datamunge/plot/accessibility.hpp.
 */
#ifndef DATAMUNGE_PLOT_ACCESSIBILITY_H
#define DATAMUNGE_PLOT_ACCESSIBILITY_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Color-vision modes reported in the palette check. */
typedef enum datamunge_plot_ColorVision {
  DATAMUNGE_PLOT_VISION_NORMAL = 0, /**< Typical trichromatic vision. */
  DATAMUNGE_PLOT_VISION_PROTANOPIA, /**< No long-wavelength cones. */
  DATAMUNGE_PLOT_VISION_DEUTERANOPIA, /**< No medium-wavelength cones. */
  DATAMUNGE_PLOT_VISION_TRITANOPIA, /**< No short-wavelength cones. */
  DATAMUNGE_PLOT_VISION_GREYSCALE, /**< Luminance only. */
  DATAMUNGE_PLOT_VISION_COUNT /**< Number of supported simulations. */
} datamunge_plot_ColorVision;

/** @brief The least distinguishable pair in a palette for one simulated observer. */
typedef struct datamunge_plot_PaletteCheck {
  datamunge_plot_ColorVision vision; /**< Simulated vision. */
  double min_difference; /**< Smallest CIE 1976 difference. */
  size_t first; /**< First index of the closest pair. */
  size_t second; /**< Second index of the closest pair. */
} datamunge_plot_PaletteCheck;

/** @brief Applies a full-severity color-vision simulation in linear RGB.
 *  @param color Color to simulate. RGB channels are clamped and alpha is preserved.
 *  @param vision Simulation mode. Unrecognized modes use normal vision.
 *  @return Simulated sRGB color.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_RGB red = {255, 0, 0, 1};
 *  const datamunge_plot_RGB grey = datamunge_plot_simulate_color_vision(red, DATAMUNGE_PLOT_VISION_GREYSCALE);
 *  // grey has red, green and blue channels of 127.
 *  @endcode
 *  @par References
 *  - G. M. Machado, M. M. Oliveira and L. A. F. Fernandes (2009).
 *    A physiologically-based model for simulation of color vision deficiency. IEEE TVCG 15(6), 1291–1298.
 */
DATAMUNGE_C_API datamunge_plot_RGB datamunge_plot_simulate_color_vision(datamunge_plot_RGB color,
    datamunge_plot_ColorVision vision);

/** @brief Measures distance in D65 CIELAB using CIE 1976 Delta E.
 *  @param a First color. Alpha is ignored.
 *  @param b Second color. Alpha is ignored.
 *  @return Perceptual distance. About 2 is just noticeable.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_RGB black = {0, 0, 0, 1}, white = {255, 255, 255, 1};
 *  const double difference = datamunge_plot_color_difference(black, white); // 100
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_plot_color_difference(datamunge_plot_RGB a, datamunge_plot_RGB b);

/** @brief Finds the least distinct pair under each supported color-vision mode.
 *  @param palette Borrowed sRGB colors.
 *  @param count Number of colors, at least two.
 *  @param out Receives DATAMUNGE_PLOT_VISION_COUNT results in enum order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_RGB palette[] = {{0, 0, 0, 1}, {255, 255, 255, 1}};
 *  datamunge_plot_PaletteCheck checks[DATAMUNGE_PLOT_VISION_COUNT];
 *  datamunge_plot_palette_check(palette, 2, checks); // The closest pair is (0, 1) in every mode.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_palette_check(const datamunge_plot_RGB* palette, size_t count,
    datamunge_plot_PaletteCheck out[DATAMUNGE_PLOT_VISION_COUNT]);

/** @brief Describes a plot's headings, visible axes, and named layers in one paragraph.
 *  @param plot Borrowed scene including valid settings and series views.
 *  @param text Receives allocated NUL-terminated bytes. Release them with datamunge_free().
 *  @param size Optional output for the byte count excluding the trailing terminator.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  char* text;
 *  size_t size;
 *  if (datamunge_plot_describe(&scene, &text, &size) == DATAMUNGE_OK) datamunge_free(text);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_describe(const datamunge_plot_PlotView* plot, char** text, size_t* size);

/** @brief Describes a layout's panels in reading order.
 *  @param title Optional borrowed layout title.
 *  @param panels Borrowed array of valid plot-scene pointers. May be NULL when empty.
 *  @param count Number of panels.
 *  @param text Receives allocated NUL-terminated bytes. Release them with datamunge_free().
 *  @param size Optional output for the byte count excluding the trailing terminator.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  char* text;
 *  size_t size;
 *  if (datamunge_plot_describe_layout((datamunge_text){0}, NULL, 0, &text, &size) == DATAMUNGE_OK) {
 *    // text is "0 panels.".
 *    datamunge_free(text);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_describe_layout(datamunge_text title,
    const datamunge_plot_PlotView* const* panels, size_t count, char** text, size_t* size);

DATAMUNGE_C_END
#endif
