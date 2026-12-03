/** @file log_axis_test.c
 *  @brief Decade ticks: positions, labels in both label styles, validation, and locale-free text. */
#include <datamunge/plot/log_axis.h>
#include <locale.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_plot_AxisTicks t;
  CHECK_OK(datamunge_plot_log10_ticks(0.002, 30.0, &t));
  CHECK(t.n == 4);
  CHECK_STR(t.labels[0], "0.01");
  CHECK_STR(t.labels[3], "10");
  CHECK(t.positions[3] == 1.0 && t.positions[0] == -2.0);
  datamunge_plot_AxisTicks_free(&t);
  CHECK(t.n == 0 && t.labels == NULL);

  /* Fewer than two decades: 1, 2, 5 per decade. */
  CHECK_OK(datamunge_plot_log10_ticks(1.0, 20.0, &t));
  CHECK(t.n == 5);
  CHECK_STR(t.labels[1], "2");
  CHECK_STR(t.labels[4], "20");
  CHECK_NEAR(t.positions[2], log10(5.0), 1e-15);
  datamunge_plot_AxisTicks_free(&t);

  /* Outside 1e-3 .. 1e4: exponent labels, including multiples. */
  CHECK_OK(datamunge_plot_log10_ticks(1e5, 6e5, &t));
  CHECK(t.n == 3);
  CHECK_STR(t.labels[0], "1e5");
  CHECK_STR(t.labels[1], "2e5");
  CHECK_STR(t.labels[2], "5e5");
  datamunge_plot_AxisTicks_free(&t);
  CHECK_OK(datamunge_plot_log10_ticks(1e-6, 1e-4, &t));
  CHECK_STR(t.labels[0], "1e-6");
  datamunge_plot_AxisTicks_free(&t);

  CHECK_STATUS(datamunge_plot_log10_ticks(0.0, 1.0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "log10_ticks: need 0 < min <= max, finite");
  CHECK(t.n == 0 && t.positions == NULL);
  CHECK_STATUS(datamunge_plot_log10_ticks(2.0, 1.0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_log10_ticks(1.0, INFINITY, &t), DATAMUNGE_INVALID_ARGUMENT);

  /* Decimal labels use '.' under a comma locale. */
  if (setlocale(LC_ALL, "de_DE.UTF-8") || setlocale(LC_ALL, "de_DE")) {
    CHECK_OK(datamunge_plot_log10_ticks(0.001, 0.1, &t));
    CHECK_STR(t.labels[0], "0.001");
    datamunge_plot_AxisTicks_free(&t);
    setlocale(LC_ALL, "C");
  }
  datamunge_plot_AxisTicks_free(NULL);
  return check_finish();
}
