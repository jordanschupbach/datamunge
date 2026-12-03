/** @file cnn_classifier_test.c
 *  @brief C tests of datamunge/stats/cnn_classifier.h: validation, learning two separable bar
 *         patterns, probabilities, relevance conservation and the loss plot. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/cnn_classifier.h>
#include <math.h>
#include <string.h>

#include "../check.h"

enum { N = 16, H = 6, W = 6 };

int main(void) {
  datamunge_stats_CNNClassifierOptions o = {4, 3, 2, 8, 0.1, 60, 4, 0.0, 42};
  CHECK_STATUS(datamunge_stats_cnn_classifier_check(0, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CNNClassifier: no images");
  CHECK_STATUS(datamunge_stats_cnn_classifier_check(2, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
  o.learning_rate = 0;
  CHECK_STATUS(datamunge_stats_cnn_classifier_check(2, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CNNClassifier: learning_rate must be positive");
  o.learning_rate = 0.1;

  /* Vertical bars are class 0, horizontal bars class 1. */
  static double pixels[N][H * W];
  datamunge_cmat_f64 images[N];
  size_t target[N];
  for (size_t i = 0; i < N; ++i) {
    target[i] = i % 2;
    const size_t at = 1 + (i / 2) % 4;
    for (size_t r = 0; r < H; ++r)
      for (size_t c = 0; c < W; ++c) pixels[i][r * W + c] = (target[i] == 0 ? c == at : r == at) ? 1.0 : 0.05 * (double)((r + c + i) % 3);
    images[i] = datamunge_cmat_f64_of(pixels[i], H, W);
  }
  datamunge_stats_CNNClassifierResult r;
  CHECK_STATUS(datamunge_stats_cnn_classifier_fit(images, N, target, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CNNClassifier: need at least 2 distinct classes");
  o.kernel_size = 7;
  CHECK_STATUS(datamunge_stats_cnn_classifier_fit(images, N, target, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CNNClassifier: kernel is larger than the image");
  o.kernel_size = 3;
  CHECK_OK(datamunge_stats_cnn_classifier_fit(images, N, target, 2, &o, &r));
  const datamunge_stats_CNNClassifierModel* m = &r.model;
  CHECK(m->conv_h == 4 && m->pool_h == 2 && m->flat_dim == 16 && m->n_classes == 2);
  CHECK(r.epochs == 60 && r.loss_curve[59] < r.loss_curve[0]);
  size_t correct = 0;
  for (size_t i = 0; i < N; ++i) correct += r.fitted[i] == target[i];
  CHECK(correct == N);

  double probs[2];
  CHECK_OK(datamunge_stats_cnn_classifier_forward(m, images[0], probs));
  CHECK_NEAR(probs[0] + probs[1], 1.0, 1e-12);
  CHECK(probs[0] > probs[1]);

  /* z+ relevance is nonnegative and concentrates on the bar. */
  double rel[H * W];
  CHECK_OK(datamunge_stats_cnn_classifier_relevance(m, images[0], -1, datamunge_mat_f64_of(rel, H, W)));
  double on = 0, total = 0;
  int nonnegative = 1;
  for (size_t p = 0; p < H * W; ++p) {
    total += rel[p];
    if (p % W == 1) on += rel[p];
    if (rel[p] < 0) nonnegative = 0;
  }
  CHECK(nonnegative && total > 0 && on > 0.5 * total);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_cnn_classifier_plot_loss(&b, r.loss_curve, r.epochs));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 1 && v.series[0].nx == 60 && v.series[0].x[59] == 60.0);
  CHECK(v.title.size == 23 && memcmp(v.title.data, "CNN Training Loss Curve", 23) == 0);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_CNNClassifierResult_free(&r);
  CHECK(r.loss_curve == NULL);
  return check_finish();
}
