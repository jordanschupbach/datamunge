/* C tests for datamunge/algorithms/median_filter.h. */
#include "../check.h"

#include <datamunge/algorithms/median_filter.h>

int main(void) {
  /* An impulse is removed; the 3x3 window at each border pixel replicates edges. */
  const int img[9] = {0, 0, 0, 0, 255, 0, 0, 0, 0};
  datamunge_algorithms_MedianFilterAnalysis a;
  CHECK_OK(datamunge_algorithms_median_filter_analyze(img, 3, 3, 1, &a));
  int zero = 1;
  for (int k = 0; k < 9; ++k) zero &= a.image[k] == 0;
  CHECK(zero);
  CHECK(a.rows == 3 && a.cols == 3 && a.work.pixels == 9 && a.work.samples == 81 && a.work.comparisons > 0);
  datamunge_algorithms_MedianFilterAnalysis_free(&a);

  /* Radius 0 is the identity; median of {1..9} window is 5. */
  const int ramp[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  CHECK_OK(datamunge_algorithms_median_filter_analyze(ramp, 3, 3, 0, &a));
  CHECK(a.image[4] == 5 && a.image[0] == 1 && a.image[8] == 9);
  datamunge_algorithms_MedianFilterAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_median_filter_analyze(ramp, 3, 3, 1, &a));
  CHECK(a.image[4] == 5 && a.image[0] == 2 && a.image[8] == 8);
  datamunge_algorithms_MedianFilterAnalysis_free(&a);
  CHECK_STATUS(datamunge_algorithms_median_filter_analyze(ramp, 3, 3, -1, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "median-filter negative radius");

  datamunge_algorithms_MedianFilterTrace t;
  CHECK_OK(datamunge_algorithms_median_filter_trace(ramp, 3, 3, 1, 0, &t));
  CHECK(t.sample_count == 81 && t.pixel_count == 9 && t.captured_entries == 27 + 81);
  CHECK(t.samples[0].source_row == 0 && t.samples[0].source_col == 0 && t.pixels[8].first == 72);
  datamunge_algorithms_MedianFilterTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_median_filter_trace(ramp, 3, 3, 1, 107, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "median-filter complete capture quota");

  datamunge_algorithms_MedianFilterImageSummary s;
  const int cand[9] = {1, 2, 3, 4, 0, 6, 7, 8, 255};
  CHECK_OK(datamunge_algorithms_median_filter_compare(ramp, 3, 3, cand, 3, 3, &s));
  CHECK(s.pixels == 9 && s.changed == 2 && s.extremes == 2 && s.maximum_absolute_error == 246);
  CHECK_NEAR(s.mean_absolute_error, 251.0 / 9, 1e-12);
  CHECK_STATUS(datamunge_algorithms_median_filter_compare(ramp, 3, 3, cand, 9, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "median-filter comparison shape");

  datamunge_algorithms_MedianFilterDemo d;
  CHECK_OK(datamunge_algorithms_median_filter_demo(&d));
  CHECK(d.clean[0] == 60 && d.clean[39] == 200 && d.corruptions > 0);
  CHECK(d.noisy_summary.changed == d.corruptions && d.noisy_summary.extremes == d.corruptions);
  CHECK(d.filtered_summary.mean_absolute_error < d.noisy_summary.mean_absolute_error);
  datamunge_algorithms_MedianFilterDemo_free(&d);
  return check_finish();
}
