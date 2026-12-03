/* C tests for algorithms/histogram_equalization_analysis.h. */
#include <datamunge/algorithms/histogram_equalization_analysis.h>

#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  int r0[3], r1[3];
  int* rows[2] = {r0, r1};
  datamunge_algorithms_EqualizationOptions none = {0, 0};
  CHECK_OK(datamunge_algorithms_equalization_pattern(2, 3, none, rows));
  CHECK(r0[0] == 96 && r0[1] == 101 && r0[2] == 106);
  CHECK(r1[0] == 103 && r1[2] == 113);
  CHECK_OK(datamunge_algorithms_equalization_pattern(0, 7, none, NULL));
  datamunge_algorithms_EqualizationOptions cap = {1, 0};
  CHECK_STATUS(datamunge_algorithms_equalization_pattern(2, 3, cap, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_equalization_pattern(SIZE_MAX, 2, none, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "equalization pixel count overflow");

  size_t h[256], g[16];
  for (size_t i = 0; i < 256; ++i) h[i] = i;
  CHECK_OK(datamunge_algorithms_equalization_hist16(h, g));
  CHECK(g[0] == 120 && g[15] == 16 * 240 + 120);
  h[17] = SIZE_MAX;
  CHECK_STATUS(datamunge_algorithms_equalization_hist16(h, g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "equalization grouped count overflow");

  const int a0[2] = {-5, 10}, a1[2] = {300, 128};
  const int* img[2] = {a0, a1};
  const size_t sizes[2] = {2, 2};
  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_equalization_image_plot(&b, img, sizes, 2, datamunge_text_of("img"), 16384));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series > 0);
  CHECK(v.settings->hide_axes);
  CHECK(text_is(v.title, "img"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_algorithms_equalization_image_plot(&b, img, sizes, 1, datamunge_text_of("x"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "equalization image view needs at least2x2");
  CHECK_STATUS(datamunge_algorithms_equalization_image_plot(&b, img, sizes, 2, datamunge_text_of("x"), 3),
               DATAMUNGE_LENGTH_ERROR);
  const size_t ragged[2] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_equalization_image_plot(&b, img, ragged, 2, datamunge_text_of("x"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "equalization requires rectangular rows");
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
