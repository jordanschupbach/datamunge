/** @file nested_cross_validation_test.c
 *  @brief Native nested folds, tuning, held-out predictions, and callback failures.
 */
#include "../check.h"
#include <datamunge/stats/nested_cross_validation.h>

#include <float.h>

typedef struct Candidate {
  double constant;
  size_t calls;
  const double* source_y;
} Candidate;

static datamunge_status predict(datamunge_cmat_f64 train, datamunge_cvec_f64 response,
    datamunge_cmat_f64 query, int first, datamunge_vec_f64 out, void* state) {
  Candidate* candidate = state;
  ++candidate->calls;
  CHECK(train.rows == response.size);
  CHECK(query.rows == out.size);
  CHECK(first || candidate->constant == 1);
  for (size_t i = 0; i < train.rows; ++i) {
    const size_t row = (size_t)datamunge_cmat_f64_get(train, i, 0);
    CHECK(response.data[i] == candidate->source_y[row]);
    for (size_t j = 0; j < query.rows; ++j)
      CHECK((double)row != datamunge_cmat_f64_get(query, j, 0));
  }
  for (size_t i = 0; i < out.size; ++i)
    out.data[i] = candidate->constant;
  return DATAMUNGE_OK;
}

static datamunge_status omit(datamunge_cmat_f64 train, datamunge_cvec_f64 y, datamunge_cmat_f64 test,
    int first, datamunge_vec_f64 out, void* state) {
  (void)train; (void)y; (void)test; (void)first; (void)out; (void)state;
  return DATAMUNGE_OK;
}

static datamunge_text label(void* state) {
  const Candidate* candidate = state;
  return candidate->constant == 0 ? datamunge_text_of("zero") : datamunge_text_n("one\0fit", 7);
}

static datamunge_status absolute_loss(double y, double predicted, double* loss, void* state) {
  ++*(int*)state;
  *loss = fabs(y - predicted);
  return DATAMUNGE_OK;
}

static datamunge_status loss_failure(double y, double predicted, double* loss, void* state) {
  (void)y; (void)predicted; (void)loss; (void)state;
  return datamunge_error(DATAMUNGE_IO_ERROR, "user loss stopped");
}

static datamunge_status reverse(size_t* rows, size_t size, uint64_t seed, void* state) {
  uint64_t* first_seed = state;
  if (!*first_seed)
    *first_seed = seed;
  for (size_t i = 0; i < size / 2; ++i) {
    size_t saved = rows[i];
    rows[i] = rows[size - 1 - i];
    rows[size - 1 - i] = saved;
  }
  return DATAMUNGE_OK;
}

int main(void) {
  const double x[] = {6, 5, 4, 3, 2, 1, 0};
  const double y[] = {0, 0, 0, 1, 1, 1, .2};
  const datamunge_cmat_f64 design = {x + 6, 7, 1, -1, 1};
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 7);
  Candidate c0 = {0, 0, y}, c1 = {1, 0, y};
  const datamunge_stats_NestedCandidate choices[] = {{predict, &c0, label}, {predict, &c1, label}};
  datamunge_stats_NestedCVOptions opts = {3, 2, 17, 0, NULL, NULL};
  datamunge_stats_NestedCVResult result = {0};
  CHECK_OK(datamunge_stats_nested_cross_validate(design, response, choices, 2, &opts, NULL, NULL, &result));
  CHECK(result.size == 7 && result.fold_count == 3);
  if (result.fold_count != 3) return 1;
  CHECK(c0.calls + c1.calls == 15);
  const double expected[] = {1, 1, 1, 0, 0, 0, 0};
  CHECK(memcmp(result.predictions, expected, sizeof expected) == 0);
  CHECK(result.folds[0].selected_index == 1 && result.folds[1].selected_index == 0);
  CHECK(result.folds[0].name_size == 7 && !memcmp(result.folds[0].selected_name, "one\0fit", 8));
  CHECK_STR(result.folds[1].selected_name, "zero");
  CHECK(result.folds[0].size == 3 && result.folds[0].test_rows[2] == 2);
  CHECK_NEAR(result.folds[0].inner_loss[1], .16, 1e-14);
  CHECK_NEAR(result.folds[2].test_loss, .52, 1e-14);
  CHECK_NEAR(result.mean_loss, 6.04 / 7, 1e-14);
  datamunge_stats_NestedCVResult_clear(&result);
  CHECK(!result.predictions && !result.folds && !result.size && !result.fold_count);

  int losses = 0;
  uint64_t seed = 0;
  opts.shuffle = 1;
  opts.permute = reverse;
  opts.shuffle_context = &seed;
  CHECK_OK(datamunge_stats_nested_cross_validate(design, response, choices, 2, &opts, absolute_loss, &losses, &result));
  CHECK(seed == 17 && losses == 35);
  if (result.fold_count != 3) return 1;
  CHECK(result.folds[0].test_rows[0] == 6 && result.folds[0].test_rows[2] == 4);
  datamunge_stats_NestedCVResult_clear(&result);

  const datamunge_stats_NestedCandidate missing = {omit, NULL, NULL};
  CHECK_STATUS(datamunge_stats_nested_cross_validate(design, response, &missing, 1, &opts, NULL, NULL, &result),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "nested cross-validation: nonfinite prediction");
  CHECK(!result.predictions && !result.folds);
  CHECK_STATUS(datamunge_stats_nested_cross_validate(design, response, choices, 2, &opts, loss_failure, NULL, &result),
      DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "user loss stopped");
  c0.constant = DBL_MAX;
  CHECK_STATUS(datamunge_stats_nested_cross_validate(design, response, choices, 1, &opts, NULL, NULL, &result),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "nested cross-validation: loss is outside finite range");
  opts.inner_folds = 5;
  CHECK_STATUS(datamunge_stats_nested_cross_validate(design, response, choices, 2, &opts, NULL, NULL, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nested cross-validation: inner folds exceed the smallest outer training size");
  return check_finish();
}
