/* C tests for datamunge/stats/conformal_calibration.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/conformal_calibration.h>

#include <math.h>
#include <string.h>

typedef struct {
  double value; /* constant prediction */
  int calls;
  int fail_on; /* call number that fails, or 0 */
  int bad_on;  /* call number that returns a wrong number of predictions, or 0 */
} learner;

static datamunge_status constant(datamunge_cvec_sz training, datamunge_cvec_sz held_out,
                                 datamunge_stats_ConformalFoldPredictions* out, void* userdata) {
  learner* l = (learner*)userdata;
  ++l->calls;
  for (size_t i = 1; i < training.size; ++i)
    if (training.data[i] <= training.data[i - 1]) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unsorted training");
  if (l->calls == l->fail_on) return datamunge_error(DATAMUNGE_IO_ERROR, "learner %d failed", l->calls);
  out->held_out_size = held_out.size + (l->calls == l->bad_on);
  out->held_out = (double*)datamunge_calloc(out->held_out_size, sizeof(double));
  out->test_points_size = 1;
  out->test_points = (double*)datamunge_calloc(1, sizeof(double));
  if (!out->held_out || !out->test_points) return datamunge_error(DATAMUNGE_NO_MEMORY, "test");
  for (size_t i = 0; i < out->held_out_size; ++i) out->held_out[i] = l->value;
  out->test_points[0] = l->value;
  return DATAMUNGE_OK;
}

static void test_cv_plus(void) {
  const double y[4] = {1, 2, 3, 4};
  const size_t fold[4] = {0, 0, 1, 1};
  learner l = {2.5, 0, 0, 0};
  datamunge_stats_PredictionInterval* iv = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), constant, &l,
                                             .25, &iv, &n));
  CHECK(l.calls == 2);
  CHECK(n == 1);
  CHECK_NEAR(iv[0].lower, 1, 0);
  CHECK_NEAR(iv[0].upper, 4, 0);
  datamunge_free(iv);

  /* rank 0: unrestricted */
  l.calls = 0;
  CHECK_OK(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), constant, &l,
                                             .1, &iv, &n));
  CHECK(n == 1 && isinf(iv[0].lower) && iv[0].lower < 0 && isinf(iv[0].upper));
  datamunge_free(iv);

  l.calls = 0;
  CHECK_OK(datamunge_stats_jackknife_plus_intervals(datamunge_cvec_f64_of(y, 4), constant, &l, .25, &iv, &n));
  CHECK(l.calls == 4);
  CHECK_NEAR(iv[0].lower, 1, 0);
  datamunge_free(iv);
}

static void test_cv_plus_errors(void) {
  const double y[4] = {1, 2, 3, 4};
  const size_t fold[4] = {0, 0, 1, 1}, one_fold[4] = {5, 5, 5, 5};
  datamunge_stats_PredictionInterval* iv = NULL;
  size_t n = 7;
  learner l = {2.5, 0, 0, 0};
  CHECK_STATUS(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), constant,
                                                 &l, .5, &iv, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(iv == NULL && n == 0);
  CHECK_STATUS(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), NULL, NULL,
                                                 .2, &iv, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(one_fold, 4),
                                                 constant, &l, .2, &iv, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "two nonempty folds");
  /* the learner's own failure propagates unchanged */
  l.fail_on = 2;
  CHECK_STATUS(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), constant,
                                                 &l, .25, &iv, &n),
               DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "learner 2 failed");
  /* wrong prediction count is rejected (and the arrays are released: checked by ASan) */
  l.calls = 0;
  l.fail_on = 0;
  l.bad_on = 2;
  CHECK_STATUS(datamunge_stats_cv_plus_intervals(datamunge_cvec_f64_of(y, 4), datamunge_cvec_sz_of(fold, 4), constant,
                                                 &l, .25, &iv, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CV+: learner returned invalid predictions");
}

static void test_weighted(void) {
  const double s[3] = {1, 2, 3}, w[3] = {1, 1, 1}, w0[3] = {0, 0, 0}, bad[3] = {1, -1, 1};
  datamunge_stats_WeightedConformalCalibration *c = NULL, *copy = NULL;
  double t = 0;
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_create(datamunge_cvec_f64_of(s, 3), datamunge_cvec_f64_of(w, 3), &c));
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_threshold(c, 1, .25, &t));
  CHECK_NEAR(t, 3, 0);
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_clone(c, &copy));
  datamunge_stats_WeightedConformalCalibration_free(c);
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_threshold(copy, 10, .2, &t));
  CHECK(isinf(t));
  CHECK_STATUS(datamunge_stats_WeightedConformalCalibration_threshold(copy, 1, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_WeightedConformalCalibration_free(copy);

  /* all-zero weights: only a positive test weight is valid, giving +inf */
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_create(datamunge_cvec_f64_of(s, 3), datamunge_cvec_f64_of(w0, 3), &c));
  CHECK_STATUS(datamunge_stats_WeightedConformalCalibration_threshold(c, 0, .1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_WeightedConformalCalibration_threshold(c, 1, .1, &t));
  CHECK(isinf(t));
  datamunge_stats_WeightedConformalCalibration_free(c);

  CHECK_STATUS(datamunge_stats_WeightedConformalCalibration_create(datamunge_cvec_f64_of(s, 3),
                                                                   datamunge_cvec_f64_of(bad, 3), &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(c == NULL);
  CHECK_STATUS(datamunge_stats_WeightedConformalCalibration_create(datamunge_cvec_f64_of(s, 0),
                                                                   datamunge_cvec_f64_of(w, 0), &c),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_WeightedConformalCalibration_free(NULL);
}

int main(void) {
  test_cv_plus();
  test_cv_plus_errors();
  test_weighted();
  return check_finish();
}
