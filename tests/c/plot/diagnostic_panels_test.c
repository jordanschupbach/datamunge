/** @file diagnostic_panels_test.c
 *  @brief The diagnostic-panel grid rule. */
#include <datamunge/plot/diagnostic_panels.h>

#include "../check.h"

int main(void) {
  size_t r = 0, c = 0, w = 0, h = 0;
  CHECK_STATUS(datamunge_plot_diagnostic_grid(0, false, &r, &c, &w, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "diagnostic_panels: no panels");
  static const size_t rows[8] = {0, 1, 1, 1, 2, 2, 2, 3}, cols[8] = {0, 1, 2, 3, 2, 3, 3, 3};
  for (size_t n = 1; n < 8; ++n) {
    CHECK_OK(datamunge_plot_diagnostic_grid(n, false, &r, &c, &w, &h));
    CHECK(r == rows[n] && c == cols[n] && w == 520 * cols[n] && h == 430 * rows[n]);
  }
  CHECK_OK(datamunge_plot_diagnostic_grid(4, true, &r, &c, &w, &h));
  CHECK(r == 2 && c == 2 && w == 1040 && h == 900);
  CHECK_OK(datamunge_plot_diagnostic_grid(10, true, &r, &c, &w, &h));
  CHECK(r == 4 && c == 3 && w == 1560 && h == 1760);
  return check_finish();
}
