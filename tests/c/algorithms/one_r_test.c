/** @file one_r_test.c
 *  @brief The C OneR API: weather data, training, traces, prediction, evaluation and checks. */
#include <datamunge/algorithms/one_r.h>

#include "../check.h"

int main(void) {
  const int* f = NULL;
  const int* y = NULL;
  const char* const* names = NULL;
  datamunge_algorithms_one_r_weather_data(&f, &y, &names);
  CHECK_STR(names[0], "outlook");
  const int* rows[14];
  size_t sizes[14];
  for (int i = 0; i < 14; ++i) {
    rows[i] = f + 4 * i;
    sizes[i] = 4;
  }
  datamunge_algorithms_OneRModel m;
  CHECK_OK(datamunge_algorithms_one_r_train(rows, sizes, 14, y, 14, &m));
  /* Holte's classic result: outlook (feature 0) with 4 errors out of 14 (humidity ties later). */
  CHECK(m.feature == 0 && m.errors == 4 && m.total == 14);
  CHECK(m.default_class == 1 && m.rule_size == 3);
  CHECK(m.values[0] == 0 && m.classes[0] == 0 && m.classes[1] == 1 && m.classes[2] == 1);
  int p = -1;
  const int row[4] = {1, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_one_r_predict(&m, row, 4, &p));
  CHECK(p == 1);
  const int unseen[4] = {9, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_one_r_predict(&m, unseen, 4, &p));
  CHECK(p == m.default_class);
  CHECK_STATUS(datamunge_algorithms_one_r_predict(&m, row, 0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "OneR: selected feature absent");

  datamunge_algorithms_OneREvaluation e;
  CHECK_OK(datamunge_algorithms_one_r_evaluate(&m, rows, sizes, 14, y, 14, &e));
  CHECK(e.rows == 14 && e.correct == 10 && e.fallbacks == 0 && e.class_count == 2);
  CHECK(e.confusion[0] + e.confusion[1] + e.confusion[2] + e.confusion[3] == 14);
  datamunge_algorithms_OneREvaluation_free(&e);

  datamunge_algorithms_OneRTrace t;
  CHECK_OK(datamunge_algorithms_one_r_train_trace(rows, sizes, 14, y, 14, 0, &t));
  CHECK(t.candidate_count == 4 && t.candidates[0].errors == 4 && t.candidates[2].errors == 4);
  CHECK(t.model.feature == 0);
  /* 14*4+14 inputs, 4 candidates, 10 buckets (3+3+2+2) with 2*tallies, 2*3 rule entries. */
  size_t tallies = 0;
  for (size_t b = 0; b < t.bucket_count; ++b) tallies += t.buckets[b].count_size;
  CHECK(t.bucket_count == 10);
  CHECK(t.captured_entries == 70 + 4 + 10 + 2 * tallies + 6);
  datamunge_algorithms_OneRTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_one_r_train_trace(rows, sizes, 14, y, 14, 75, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "OneR: actual capture quota");
  datamunge_algorithms_OneRModel_free(&m);

  CHECK_OK(datamunge_algorithms_one_r_train(NULL, NULL, 0, NULL, 0, &m));
  CHECK(m.total == 0 && m.rule_size == 0);
  CHECK_STATUS(datamunge_algorithms_one_r_predict(&m, row, 4, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_one_r_train(rows, sizes, 14, y, 13, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "OneR: matching rows and labels required");

  const datamunge_text preds[] = {datamunge_text_of("a"), datamunge_text_of("a")};
  CHECK_STATUS(datamunge_algorithms_one_r_check_names(preds, 2, datamunge_text_of("y"), 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_one_r_check_names(preds, 1, datamunge_text_of("y"), 3));
  CHECK_STATUS(datamunge_algorithms_one_r_check_names(preds, 1, datamunge_text_of("a"), 3), DATAMUNGE_INVALID_ARGUMENT);
  const double v[] = {1, 2, 2.5};
  int out[3];
  CHECK_OK(datamunge_algorithms_one_r_categories(v, NULL, 2, out));
  CHECK(out[1] == 2);
  CHECK_STATUS(datamunge_algorithms_one_r_categories(v, NULL, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
