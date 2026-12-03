/** @file ordered_dither_test.c
 *  @brief C tests for algorithms/ordered_dither.h. */
#include "../check.h"

#include <datamunge/algorithms/ordered_dither.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <math.h>

int main(void) {
  CHECK(datamunge_algorithms_bayer4_rank(0, 0) == 0 && datamunge_algorithms_bayer4_rank(3, 0) == 15);
  CHECK(datamunge_algorithms_bayer4_rank(5, 6) == datamunge_algorithms_bayer4_rank(1, 2));
  CHECK(datamunge_algorithms_bayer4_threshold(0, 0) == .5 / 16. * 255.);

  const double r0[3] = {0, 200, 255}, r1[3] = {128, 128, 128};
  datamunge_cvec_f64 img[2] = {datamunge_cvec_f64_of(r0, 3), datamunge_cvec_f64_of(r1, 3)};
  datamunge_algorithms_OrderedDitherResult r;
  CHECK_OK(datamunge_algorithms_ordered_dither_work(img, 2, &r));
  CHECK(r.work.rows == 2 && r.work.cols == 3 && r.work.pixels == 6 && r.work.white + r.work.black == 6);
  CHECK(r.output[0] == 0 && r.output[1] == 255 && r.output[2] == 255); /* 200 > 135.47, 255 > 23.9 */
  CHECK(r.output[3] == 0 && r.output[4] == 255);                        /* 128 vs 191.25, 71.7 */
  CHECK(r.work.input_sum == 839 && r.work.output_sum == 255.0L * (long double)r.work.white);
  datamunge_algorithms_OrderedDitherResult_free(&r);
  CHECK(r.output == NULL);

  datamunge_algorithms_OrderedDitherTrace t;
  CHECK_OK(datamunge_algorithms_ordered_dither_trace(img, 2, 0, &t));
  CHECK(t.step_count == 6 && t.captured_entries == 20 && t.steps[4].row == 1 && t.steps[4].col == 1);
  CHECK(t.steps[4].rank == 4 && t.steps[4].output == 255);
  datamunge_algorithms_OrderedDitherTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_ordered_dither_trace(img, 2, 19, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ordered dither: complete capture quota");

  const double bad[2] = {1, NAN};
  datamunge_cvec_f64 bimg[1] = {datamunge_cvec_f64_of(bad, 2)};
  CHECK_STATUS(datamunge_algorithms_ordered_dither_work(bimg, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ordered dither: finite intensities required");
  datamunge_cvec_f64 ragged[2] = {datamunge_cvec_f64_of(r0, 3), datamunge_cvec_f64_of(r1, 2)};
  CHECK_STATUS(datamunge_algorithms_ordered_dither_work(ragged, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ordered dither: rectangular grid required");
  CHECK_OK(datamunge_algorithms_ordered_dither_work(img, 0, &r));
  CHECK(r.work.pixels == 0 && r.output == NULL);

  {
    const int b0[2] = {0, 255}, b1[2] = {255, 7};
    datamunge_cvec_i32 bin[2] = {datamunge_cvec_i32_of(b0, 2), datamunge_cvec_i32_of(b0, 2)};
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder pb = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_ordered_dither_image_plot(&pb, bin, 2, 0));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 4 && v.series[1].color.r == 255 && v.series[0].color.r == 0 && v.series[0].nx == 4);
    CHECK(v.settings->x_max == 1.5 && v.settings->y_min == -1.5);
    CHECK_STATUS(datamunge_algorithms_ordered_dither_image_plot(&pb, bin, 2, 3), DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "ordered dither plot: complete cell/coordinate quota");
    bin[1] = datamunge_cvec_i32_of(b1, 2);
    CHECK_STATUS(datamunge_algorithms_ordered_dither_image_plot(&pb, bin, 2, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ordered dither plot: binary0/255 required");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
