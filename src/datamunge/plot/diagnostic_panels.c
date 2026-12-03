/** @file diagnostic_panels.c
 *  @brief The diagnostic-panel grid rule (diagnostic_panels.h).
 */
#include <datamunge/plot/diagnostic_panels.h>

datamunge_status datamunge_plot_diagnostic_grid(size_t n, bool titled, size_t* rows, size_t* cols, size_t* width,
                                                size_t* height) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diagnostic_panels: no panels");
  const size_t c = n == 4 ? 2 : (3 < n ? 3 : n);
  const size_t r = (n + c - 1) / c;
  *rows = r;
  *cols = c;
  *width = (size_t)(int)(520 * c);
  *height = (size_t)(int)(430 * r + (titled ? 40 : 0));
  return DATAMUNGE_OK;
}
