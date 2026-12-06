/** @file plot_xlib_partial.c
 *  @brief Shared test library with the first required Xlib entry point only.
 */
#include "../../../src/datamunge/plot/detail/xlib.h"

#include <stddef.h>

/** @brief Placeholder for the first Xlib symbol, which the loader resolves without invoking. */
datamunge_xlib_Display* XOpenDisplay(const char* display);
datamunge_xlib_Display* XOpenDisplay(const char* display) {
  (void)display;
  return NULL;
}
