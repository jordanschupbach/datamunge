/* Tests for stats/almeida_pineda_classifier.h. */
#include <datamunge/stats/almeida_pineda_classifier.h>

#include "../check.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

int main(void) {
  /* Two predictors; the second is constant (SD 0 -> 1). */
  const double raw[] = {1, 5, 2, 5, 3, 5, 4, 5};
  double mean[2], sd[2], X[12], T[8];
  const size_t labels[] = {0, 0, 1, 1};
  datamunge_stats_AlmeidaPinedaClassifierOptions o = datamunge_stats_AlmeidaPinedaClassifierOptions_default();
  datamunge_algorithms_AlmeidaPinedaNetwork net;
  double epoch[200], loss[200], err[200], mit[200], mx[200], unc[200];
  const datamunge_stats_AlmeidaPinedaClassifierHistory h = {epoch, loss, err, mit, mx, unc};
  size_t i, best = 9, iterations = 0, predicted[4];
  double out[2], counts[4];

  CHECK(o.hidden == 5 && o.epochs == 300 && o.seed == 1 && o.settle.max_iterations == 500 && o.target == 0.8);
  datamunge_stats_almeida_pineda_classifier_scale(raw, 4, 2, mean, sd);
  CHECK(mean[0] == 2.5 && mean[1] == 5);
  CHECK_NEAR(sd[0], sqrt(5.0 / 3.0), 1e-15);
  CHECK(sd[1] == 1);
  datamunge_stats_almeida_pineda_classifier_inputs(raw, 4, 2, mean, sd, X);
  CHECK(X[0] == 1 && X[3] == 1 && X[5] == 0);
  CHECK_NEAR(X[1], -1.5 / sqrt(5.0 / 3.0), 1e-15);
  {
    const size_t with_unknown[] = {1, SIZE_MAX};
    datamunge_stats_almeida_pineda_classifier_targets(with_unknown, 2, 2, 0.8, T);
    CHECK(T[0] == -0.8 && T[1] == 0.8 && T[2] == -0.8 && T[3] == -0.8);
  }

  /* A separable problem is learned. */
  o.epochs = 200;
  o.hidden = 2;
  o.seed = 3;
  CHECK_OK(datamunge_stats_almeida_pineda_classifier_train(X, labels, 4, 2, 2, &o, &net, &h));
  CHECK(net.num_units == 3 + 2 + 2 && net.num_inputs == 3 && net.output_count == 2);
  CHECK(net.output_units[0] == 5 && net.output_units[1] == 6);
  CHECK(epoch[0] == 1 && epoch[199] == 200);
  CHECK(loss[199] < loss[0]);
  CHECK(err[199] == 0);
  CHECK(mx[0] >= mit[0] && unc[0] >= 0);
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_stats_almeida_pineda_classifier_settle(&net, X + 3 * i, 3, &o.settle, out, &predicted[i],
                                                              &iterations));
    CHECK(predicted[i] == labels[i]);
    CHECK(iterations > 0);
  }
  CHECK_OK(datamunge_stats_almeida_pineda_classifier_settle(&net, X, 3, &o.settle, NULL, &best, &iterations));
  CHECK(best == 0);
  CHECK_STATUS(datamunge_stats_almeida_pineda_classifier_settle(&net, X, 2, &o.settle, NULL, &best, &iterations),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_AlmeidaPinedaNetwork_free(&net);

  /* Confusion and error. */
  {
    const size_t actual[] = {0, 1, 1, SIZE_MAX}, guess[] = {0, 0, 1, 1};
    datamunge_stats_almeida_pineda_classifier_confusion(actual, guess, 4, 2, counts);
    CHECK(counts[0] == 1 && counts[1] == 0 && counts[2] == 1 && counts[3] == 1);
    CHECK(datamunge_stats_almeida_pineda_classifier_error(actual, guess, 4) == 0.5);
    CHECK(datamunge_stats_almeida_pineda_classifier_error(actual, guess, 0) == 0);
  }

  /* Errors. */
  o.epochs = 0;
  CHECK_STATUS(datamunge_stats_AlmeidaPinedaClassifierOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlmeidaPinedaClassifier: epochs must be at least 1");
  CHECK_STATUS(datamunge_stats_almeida_pineda_classifier_train(X, labels, 4, 2, 2, &o, &net, &h),
               DATAMUNGE_INVALID_ARGUMENT);
  o.epochs = 1;
  CHECK_STATUS(datamunge_stats_almeida_pineda_classifier_train(X, labels, 4, 2, 1, &o, &net, &h),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlmeidaPinedaClassifier: the response needs at least 2 classes");
  CHECK(net.W == NULL);
  return check_finish();
}
