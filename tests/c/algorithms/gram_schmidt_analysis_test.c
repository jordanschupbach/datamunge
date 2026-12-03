/* C tests for algorithms/gram_schmidt_analysis.h. */
#include <datamunge/algorithms/gram_schmidt_analysis.h>

#include <float.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double np[12];
  CHECK_OK(datamunge_algorithms_gram_schmidt_near_parallel(.25, np));
  CHECK(np[0] == 1 && np[1] == .25 && np[2] == 0 && np[4] == 1 && np[6] == .25 && np[11] == .25);
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_near_parallel(0, np), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "positive finite perturbation required");

  /* Inputs in the span of e1, e2: exact basis -> zero errors. */
  const double v0[3] = {3, 4, 0}, v1[3] = {1, 0, 0}, e1[3] = {1, 0, 0}, e2[3] = {0, 1, 0};
  const double* vs[2] = {v0, v1};
  const double* bs[2] = {e1, e2};
  const size_t three[2] = {3, 3};
  double q[5];
  CHECK_OK(datamunge_algorithms_gram_schmidt_quality(vs, three, 2, bs, three, 2, q));
  CHECK(q[0] == 2 && q[1] == 3 && q[2] == 2 && q[3] == 0 && q[4] == 0);
  /* Basis e1 only: residual of (3,4,0),(1,0,0) is (0,4,0): 4 / sqrt(26). */
  CHECK_OK(datamunge_algorithms_gram_schmidt_quality(vs, three, 2, bs, three, 1, q));
  CHECK_NEAR(q[4], 4 / sqrt(26), 1e-15);
  const double scaled[3] = {2, 0, 0};
  const double* bad_basis[1] = {scaled};
  CHECK_OK(datamunge_algorithms_gram_schmidt_quality(vs, three, 0, bad_basis, three, 1, q));
  CHECK(q[1] == 3 && q[3] == 3 && q[4] == 0);
  const size_t ragged[2] = {3, 2};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_quality(vs, ragged, 2, bs, three, 2, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quality needs equal row widths");
  const double inf[3] = {INFINITY, 0, 0};
  const double* infs[1] = {inf};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_quality(infs, three, 1, bs, three, 2, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quality needs finite rows");
  const double huge[3] = {1e200, 0, 0};
  const double* huges[1] = {huge};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_quality(vs, three, 2, huges, three, 1, q), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "quality Gram overflow");

  double col[3] = {1, 2, 6};
  CHECK_OK(datamunge_algorithms_gram_schmidt_center(col, 3, true));
  CHECK(col[0] == -2 && col[1] == -1 && col[2] == 3);
  CHECK_OK(datamunge_algorithms_gram_schmidt_center(col, 3, false));
  CHECK(col[0] == -2);
  double big[2] = {DBL_MAX, DBL_MAX};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_center(big, 2, true), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "column mean overflow");
  double nan[1] = {NAN};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_center(nan, 1, false), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "centered columns need finite values");

  const double s1[4] = {1, 2, 3, 4}, s2[4] = {5, 6, 7, 8};
  const datamunge_text labels[4] = {{"b", 1}, {"a", 1}, {"b", 1}, {"ab", 2}};
  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_gram_schmidt_scores_plot(&b, s1, 4, s2, 4, 2, labels, 4));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 3);
  CHECK(text_is(v.series[0].label, "a") && v.series[0].nx == 1 && v.series[0].x[0] == 2);
  CHECK(text_is(v.series[1].label, "ab") && v.series[1].y[0] == 8 && v.series[1].color.r == 220);
  CHECK(text_is(v.series[2].label, "b") && v.series[2].nx == 2 && v.series[2].x[0] == 1 && v.series[2].x[1] == 3);
  CHECK(text_is(v.title, "Ordered Gram-Schmidt coordinates: first two directions"));
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_scores_plot(&b, s1, 4, s2, 4, 1, labels, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "score plot needs two rows and matching labels");
  const double s3[4] = {1, NAN, 3, 4};
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_scores_plot(&b, s1, 4, s3, 4, 2, labels, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite scores required");
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
