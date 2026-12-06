/** @file plot_xlib_test.c
 *  @brief Checks optional Xlib loading, incomplete libraries and one-time binding.
 */
#include "../../../src/datamunge/base/platform/thread.h"
#include "../../../src/datamunge/plot/detail/xlib.h"
#include "../check.h"

#include <stdlib.h>
#include <string.h>

/** @brief One caller's observations from the process-wide loader. */
typedef struct Probe {
  const datamunge_xlib_Api* api; /**< Native table, expected to stay NULL for this fixture. */
  const char* diagnostic;       /**< Borrowed process-wide failure message. */
  datamunge_status status;      /**< Result of this thread's loader request. */
} Probe;

/** @brief Requests Xlib with a different configured path and checks its thread-local report. */
static int request(void* data) {
  Probe* probe = data;
  probe->status = datamunge_xlib_get("datamunge-missing-x11-library-for-test", &probe->api, &probe->diagnostic);
  return !probe->diagnostic || strcmp(datamunge_last_error(), probe->diagnostic);
}

int main(void) {
#ifndef _WIN32
  /* CTest supplies the incomplete fake library without requiring libX11. */
  if (!getenv("DATAMUNGE_X11_LIBRARY")) return 77;
  const char* expected = "libX11 lacks the symbol XCloseDisplay";
#else
  const char* expected = "the interactive X11 viewer is not available on Windows; use save()";
#endif
  const char* diagnostic = NULL;
  CHECK_STATUS(datamunge_xlib_get(NULL, NULL, &diagnostic), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(diagnostic, "Xlib function-table output is required");

  Probe probes[6] = {0};
  datamunge_thread* threads[6] = {0};
  for (size_t i = 0; i < 6; ++i) CHECK_OK(datamunge_thread_start(&threads[i], request, &probes[i]));
  for (size_t i = 0; i < 6; ++i) {
    if (!threads[i]) continue;
    int result = -1;
    CHECK_OK(datamunge_thread_join(threads[i], &result));
    CHECK(result == 0);
    CHECK(probes[i].status == DATAMUNGE_RUNTIME_ERROR);
    CHECK(probes[i].api == NULL);
    CHECK_STR(probes[i].diagnostic, expected);
#ifndef _WIN32
    if (i && probes[0].diagnostic) CHECK(probes[i].diagnostic == probes[0].diagnostic);
#endif
  }
  Probe current = {0};
  CHECK(request(&current) == 0);
  CHECK(current.status == DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(current.diagnostic, expected);
  CHECK(datamunge_xlib_get(NULL, &current.api, NULL) == DATAMUNGE_RUNTIME_ERROR);
  CHECK(current.api == NULL);
  return check_finish();
}
