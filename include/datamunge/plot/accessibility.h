/** @file accessibility.h
 *  @brief Figure accessibility checks: colour-vision simulation (Machado et al. 2009), CIE76
 *         colour differences, palette checks, and plain-text plot descriptions.
 *
 *  C++: datamunge/plot/accessibility.hpp (`graphics::simulate_color_vision()`,
 *  `color_difference()`, `palette_check()`, `describe()`).
 */
#ifndef DATAMUNGE_PLOT_ACCESSIBILITY_H
#define DATAMUNGE_PLOT_ACCESSIBILITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A colour-vision condition to simulate (C++ `graphics::ColorVision`). */
typedef enum datamunge_plot_ColorVision {
  DATAMUNGE_PLOT_VISION_NORMAL = 0,       /**< Typical trichromatic vision (no change). */
  DATAMUNGE_PLOT_VISION_PROTANOPIA = 1,   /**< No long-wavelength (red) cones. */
  DATAMUNGE_PLOT_VISION_DEUTERANOPIA = 2, /**< No medium-wavelength (green) cones. */
  DATAMUNGE_PLOT_VISION_TRITANOPIA = 3,   /**< No short-wavelength (blue) cones. */
  DATAMUNGE_PLOT_VISION_GREYSCALE = 4     /**< Luminance only. */
} datamunge_plot_ColorVision;

/** @brief How @p color looks under @p vision: the Machado–Oliveira–Fernandes full-severity
 *         matrix (or Rec. 709 luminance for greyscale) applied in linear sRGB, rounded back to
 *         8-bit channels; alpha is kept. Any other @p vision value leaves the colour unchanged. */
DATAMUNGE_C_API datamunge_plot_RGB datamunge_plot_simulate_color_vision(datamunge_plot_RGB color,
                                                                       datamunge_plot_ColorVision vision);

/** @brief CIE76 difference ΔE*ab between two colours (sRGB → CIE L*a*b* under D65, Euclidean
 *         distance); alpha is ignored. */
DATAMUNGE_C_API double datamunge_plot_color_difference(datamunge_plot_RGB a, datamunge_plot_RGB b);

/** @brief The closest pair of a palette under one simulated vision (C++ `PaletteCheck`). */
typedef struct datamunge_plot_PaletteCheck {
  datamunge_plot_ColorVision vision; /**< Simulated vision. */
  double min_difference;             /**< Smallest ΔE*ab between two simulated colours. */
  size_t first;                      /**< Index of one colour of that pair. */
  size_t second;                     /**< Index of the other. */
} datamunge_plot_PaletteCheck;

/** @brief The closest pair of @p palette under each of the five visions, in enum order.
 *  @param out Receives five checks (a pair stays {inf, 0, 1} when no difference is below inf).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("palette_check: need at least two colours"). */
DATAMUNGE_C_API datamunge_status datamunge_plot_palette_check(const datamunge_plot_RGB* palette, size_t n,
                                                             datamunge_plot_PaletteCheck out[5]);

/** @brief A plain-text description of a plot for alt text (describe()): title, subtitle, axis
 *         names and ranges (unless the axes are hidden), and its named layers.
 *  @param view The plot.
 *  @param out Receives the NUL-terminated text; release it with datamunge_free().
 *  @param size Receives its length in bytes (may be NULL).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_describe(const datamunge_plot_PlotView* view, char** out,
                                                        size_t* size);

/** @brief A description of a multi-panel figure: its title, the panel count, then each panel's
 *         datamunge_plot_describe() text.
 *  @param title Figure title (empty for none).
 *  @param panels The panels, in order.
 *  @param n Number of panels.
 *  @param out Receives the NUL-terminated text; release it with datamunge_free().
 *  @param size Receives its length in bytes (may be NULL).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_describe_layout(datamunge_text title,
                                                               const datamunge_plot_PlotView* const* panels,
                                                               size_t n, char** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_ACCESSIBILITY_H */
