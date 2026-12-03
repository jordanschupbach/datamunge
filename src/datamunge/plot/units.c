/** @file units.c
 *  @brief Length conversions for plot sizes (units.h).
 */
#include <datamunge/plot/units.h>

#include <math.h>

double datamunge_plot_length_pixels(double value, datamunge_plot_LengthUnit unit) {
  switch (unit) {
    case DATAMUNGE_PLOT_INCH: return value * DATAMUNGE_PLOT_PIXELS_PER_INCH;
    case DATAMUNGE_PLOT_CM: return value / 2.54 * DATAMUNGE_PLOT_PIXELS_PER_INCH;
    case DATAMUNGE_PLOT_MM: return value / 25.4 * DATAMUNGE_PLOT_PIXELS_PER_INCH;
    case DATAMUNGE_PLOT_PT: return value / 72.0 * DATAMUNGE_PLOT_PIXELS_PER_INCH;
    case DATAMUNGE_PLOT_PX:
    default: return value;
  }
}

datamunge_status datamunge_plot_length_to_pixels(double pixels, size_t* out) {
  if (!isfinite(pixels) || lround(pixels) < 1) {
    /* "%f" is what std::to_string(double) wrote; datamunge_error formats it locale-free. */
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "units::Length: a plot dimension must be at least one pixel, got %fpx", pixels);
  }
  *out = (size_t)lround(pixels);
  return DATAMUNGE_OK;
}
