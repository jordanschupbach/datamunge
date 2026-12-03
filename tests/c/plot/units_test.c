/** @file units_test.c
 *  @brief Plot length conversions: units, rounding and the error message in every locale. */
#include <datamunge/plot/units.h>
#include <locale.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_plot_length_pixels(1.0, DATAMUNGE_PLOT_INCH) == 96.0);
  CHECK(datamunge_plot_length_pixels(72.0, DATAMUNGE_PLOT_PT) == 96.0);
  CHECK(datamunge_plot_length_pixels(2.54, DATAMUNGE_PLOT_CM) == 96.0);
  CHECK(datamunge_plot_length_pixels(25.4, DATAMUNGE_PLOT_MM) == 96.0);
  CHECK(datamunge_plot_length_pixels(3.5, DATAMUNGE_PLOT_PX) == 3.5);
  size_t px = 0;
  CHECK_OK(datamunge_plot_length_to_pixels(377.95, &px));
  CHECK(px == 378);
  CHECK_OK(datamunge_plot_length_to_pixels(0.5, &px)); /* lround(0.5) = 1 */
  CHECK(px == 1);
  CHECK_STATUS(datamunge_plot_length_to_pixels(0.4, &px), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "units::Length: a plot dimension must be at least one pixel, got 0.400000px");
  CHECK_STATUS(datamunge_plot_length_to_pixels(1.0 / 0.0, &px), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "units::Length: a plot dimension must be at least one pixel, got infpx");
  /* The message uses '.' whatever LC_NUMERIC says. */
  if (setlocale(LC_ALL, "de_DE.UTF-8") || setlocale(LC_ALL, "de_DE")) {
    CHECK_STATUS(datamunge_plot_length_to_pixels(-1.5, &px), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "units::Length: a plot dimension must be at least one pixel, got -1.500000px");
    setlocale(LC_ALL, "C");
  }
  return check_finish();
}
