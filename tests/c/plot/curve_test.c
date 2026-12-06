/** @file curve_test.c
 *  @brief Checks callback order, sampling, early failure and line ownership.
 */
#include <datamunge/plot/curve.h>
#include "../check.h"

typedef struct {
  size_t calls;
  size_t fail;
} State;

static datamunge_status square(double x, void* user, double* out) {
  State* state = user;
  CHECK(x == (double)state->calls);
  if (++state->calls == state->fail) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
  *out = x * x;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  const datamunge_plot_RGB ink = {37,99,235,1};
  const datamunge_text label = datamunge_text_of("square");
  State state = {0,2};
  CHECK_STATUS(datamunge_plot_curve(&plot, square, &state, 0, 2, 1, label, ink), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(state.calls == 0);
  CHECK_STATUS(datamunge_plot_curve(&plot, square, &state, 0, 2, 3, label, ink), DATAMUNGE_RUNTIME_ERROR);
  CHECK(state.calls == 2);
  CHECK_STR(datamunge_last_error(), "callback failed");
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(view.n_series == 0);
  state = (State){0,0};
  CHECK_OK(datamunge_plot_curve(&plot, square, &state, 0, 2, 3, label, ink));
  datamunge_plot_RPlot_view(owner, &view);
  CHECK(state.calls == 3 && view.n_series == 1);
  if (view.n_series == 1) CHECK(view.series[0].ny == 3 && view.series[0].y[2] == 4);
  double x[3], y[3];
  state = (State){0,0};
  CHECK_OK(datamunge_plot_curve_samples(square, &state, 0, 2, 3, x, y));
  CHECK(state.calls == 3 && x[0] == 0 && x[2] == 2 && y[2] == 4);
  datamunge_plot_RPlot_free(owner);
  return check_finish();
}
