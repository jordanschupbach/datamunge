/** @file floyd_steinberg_test.c
 *  @brief C tests for datamunge/algorithms/floyd_steinberg.h. */
#include <datamunge/algorithms/floyd_steinberg.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* 1 x 2 image: 100 -> 0 with error 100, 7/16 of it moves right: 100 + 43.75 -> 255. */
  const double row0[2] = {100, 100};
  const double* rows[1] = {row0};
  size_t widths[1] = {2};
  int* out = NULL;
  datamunge_algorithms_FloydSteinbergWork w;
  CHECK_OK(datamunge_algorithms_floyd_steinberg_work(rows, widths, 1, &out, &w));
  CHECK(out[0] == 0 && out[1] == 255 && w.white == 1 && w.black == 1 && w.updates == 1);
  CHECK(w.discarded_slots == 7);
  CHECK_NEAR((double)w.balance_residual, 0, 1e-12);
  CHECK_NEAR((double)w.boundary_loss, 100 * 9 / 16.0 + (143.75 - 255), 1e-12);
  CHECK(w.working_min == 100 && w.working_max == 143.75);
  datamunge_free(out);

  datamunge_algorithms_FloydSteinbergTrace t;
  CHECK_OK(datamunge_algorithms_floyd_steinberg_trace(rows, widths, 1, 0, &t));
  CHECK(t.step_count == 2 && t.update_count == 1 && t.updates[0].transfer == 43.75 && t.steps[0].discarded_numerator == 9);
  CHECK(t.input[1] == 100 && t.output[1] == 255);
  datamunge_algorithms_FloydSteinbergTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_floyd_steinberg_trace(rows, widths, 1, 10, &t), DATAMUNGE_LENGTH_ERROR);

  const double bad[2] = {1, NAN};
  const double* brows[1] = {bad};
  CHECK_STATUS(datamunge_algorithms_floyd_steinberg_work(brows, widths, 1, &out, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dither: nonfinite input");
  size_t ragged[2] = {2, 1};
  const double* two[2] = {row0, row0};
  CHECK_STATUS(datamunge_algorithms_threshold_dither(two, ragged, 2, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dither: ragged rows");
  CHECK_OK(datamunge_algorithms_threshold_dither(rows, widths, 1, &out));
  CHECK(out[0] == 0 && out[1] == 0);
  datamunge_free(out);

  double* g = NULL;
  CHECK_OK(datamunge_algorithms_dither_gradient(2, 3, 0, &g));
  CHECK(g[0] == 0 && g[1] == 127.5 && g[5] == 255);
  datamunge_free(g);
  CHECK_STATUS(datamunge_algorithms_dither_gradient(0, 3, 0, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_dither_gradient(2, 3, 5, &g), DATAMUNGE_LENGTH_ERROR);

  const int o0[2] = {0, 255};
  const int* orows[1] = {o0};
  datamunge_algorithms_DitherRegionStats s;
  CHECK_OK(datamunge_algorithms_dither_region_stats(rows, widths, 1, orows, widths, 1, 0, 2, &s));
  CHECK(s.pixels == 2 && s.white == 1);
  CHECK_NEAR((double)s.white_fraction, 0.5, 1e-15);
  CHECK_NEAR((double)s.mean_error, 27.5, 1e-12);
  CHECK_STATUS(datamunge_algorithms_dither_region_stats(rows, widths, 1, orows, widths, 1, 2, 1, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dither stats: invalid column range");

  datamunge_algorithms_FloydSteinbergStencil st = datamunge_algorithms_floyd_steinberg_stencil(2, 2, 0, 0);
  CHECK(st.count == 4 && st.candidates[0].in_bounds && !st.candidates[1].in_bounds && st.candidates[3].row == 1);
  return check_finish();
}
