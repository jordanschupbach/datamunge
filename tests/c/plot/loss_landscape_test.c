/** @file loss_landscape_test.c
 *  @brief Checks native direction normalization, sampling order and loss contours.
 */
#include <datamunge/plot/loss_landscape.h>
#include "../check.h"

#include <math.h>

/** @brief Counts row-major calls and requests a failure at a chosen visit. */
typedef struct Evaluator {
  size_t calls; /**< Visits so far. */
  size_t fail; /**< One-based visit on which to fail, or zero. */
} Evaluator;

/** @brief Evaluates a quadratic bowl unless the configured visit should fail. */
static datamunge_status bowl(void* user, const double* p, size_t n, double* out) {
  Evaluator* e = user;
  CHECK(n == 2);
  if (++e->calls == e->fail) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "bowl fixture failed");
  *out = 1 + p[0] * p[0] + 4 * p[1] * p[1];
  return DATAMUNGE_OK;
}

int main(void) {
  const double weights[] = {3, 4, 0, 0, 2};
  const datamunge_plot_ParameterGroup groups[] = {{2, true}, {2, true}, {1, false}};
  double direction[5], repeat[5];
  const datamunge_cvec_f64 w = datamunge_cvec_f64_of(weights, 5);
  CHECK_OK(datamunge_plot_filter_normalized_direction(w, groups, 3, 3, direction));
  CHECK_OK(datamunge_plot_filter_normalized_direction(w, groups, 3, 3, repeat));
  CHECK_NEAR(hypot(direction[0], direction[1]), 5.0, 1e-12);
  CHECK_NEAR(direction[0], -0x1.3a313ddd80b9dp+2, 1e-14);
  CHECK_NEAR(direction[1], 0x1.e58347b1658acp-1, 1e-14);
  for (size_t i = 0; i < 5; ++i) CHECK(direction[i] == repeat[i]);
  CHECK(direction[2] == 0 && direction[3] == 0 && direction[4] == 0);
  CHECK_STATUS(datamunge_plot_filter_normalized_direction(w, groups, 2, 3, direction), DATAMUNGE_INVALID_ARGUMENT);

  const double theta[] = {0, 0}, x[] = {1, 0}, y[] = {0, 1}, axis[] = {-1, 0, 1};
  const datamunge_cvec_f64 origin = datamunge_cvec_f64_of(theta, 2), a = datamunge_cvec_f64_of(axis, 3);
  const datamunge_cvec_f64 d1 = datamunge_cvec_f64_of(x, 2), d2 = datamunge_cvec_f64_of(y, 2);
  double workspace[2], slice[3], grid[9] = {0};
  Evaluator eval = {0};
  CHECK_OK(datamunge_plot_loss_slice(bowl, &eval, origin, d1, a, workspace, slice));
  CHECK(eval.calls == 3 && slice[0] == 2 && slice[1] == 1 && slice[2] == 2);
  eval = (Evaluator){.fail = 3};
  CHECK_STATUS(datamunge_plot_loss_surface(bowl, &eval, origin, d1, d2, a, a, workspace, grid), DATAMUNGE_LOGIC_ERROR);
  CHECK(eval.calls == 3 && grid[0] == 6 && grid[1] == 2 && grid[2] == 0);
  CHECK_STR(datamunge_last_error(), "bowl fixture failed");
  eval = (Evaluator){0};
  CHECK_OK(datamunge_plot_loss_surface(bowl, &eval, origin, d1, d2, a, a, workspace, grid));
  CHECK(eval.calls == 9 && grid[4] == 1 && grid[5] == 5 && grid[7] == 2);
  CHECK_OK(datamunge_plot_loss_surface(bowl, &eval, origin, d1, d2, a, (datamunge_cvec_f64){0}, NULL, NULL));
  CHECK(eval.calls == 9);

  datamunge_plot_RPlot* left;
  datamunge_plot_RPlot* right;
  CHECK_OK(datamunge_plot_RPlot_create(&left));
  CHECK_OK(datamunge_plot_RPlot_create(&right));
  datamunge_plot_PlotBuilder lp = datamunge_plot_RPlot_builder(left), rp = datamunge_plot_RPlot_builder(right);
  const datamunge_plot_LossCurve curve = {datamunge_text_of("first"), datamunge_cvec_f64_of(slice, 3)};
  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(grid, 3), datamunge_cvec_f64_of(grid + 3, 3),
                                    datamunge_cvec_f64_of(grid + 6, 3)};
  CHECK_OK(datamunge_plot_loss_landscape(&lp, &rp, axis, 3, &curve, 1, axis, 3, axis, 3, rows, 3, NULL));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(left, &scene);
  CHECK_STR(scene.subtitle.data, "at α = 0: 1; rise at |α| = 1: 1");
  CHECK(scene.n_y_tick_labels > 0);
  datamunge_plot_RPlot_view(right, &scene);
  CHECK_STR(scene.subtitle.data, "centre 1; grid minimum 1 at (0, 0)");
  CHECK(scene.n_series > 0);
  datamunge_plot_RPlot_free(left);
  datamunge_plot_RPlot_free(right);
  return check_finish();
}
