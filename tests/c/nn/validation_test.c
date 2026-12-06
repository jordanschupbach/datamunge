/** @file validation_test.c
 *  @brief Native fold coverage, class balance, callback and weighting checks.
 */
#include "../check.h"
#include <datamunge/nn/validation.h>
#include <limits.h>

static datamunge_status reverse(size_t* rows, size_t count, void* context) {
  ++*(size_t*)context;
  for (size_t i = 0; i < count / 2; ++i) {
    size_t saved = rows[i];
    rows[i] = rows[count - 1 - i];
    rows[count - 1 - i] = saved;
  }
  return DATAMUNGE_OK;
}

static datamunge_status evaluate(size_t index, datamunge_nn_Fold fold, double* loss, void* context) {
  CHECK(index == *(size_t*)context);
  ++*(size_t*)context;
  CHECK(fold.training.size + fold.validation.size == 7);
  *loss = (double)(index + 1);
  return DATAMUNGE_OK;
}

static datamunge_status fail(size_t index, datamunge_nn_Fold fold, double* loss, void* context) {
  (void)index;
  (void)fold;
  (void)loss;
  (void)context;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "validation callback error");
}

int main(void) {
  datamunge_nn_Folds folds = {0};
  size_t calls = 0;
  CHECK_OK(datamunge_nn_kfold(7, 3, 17, 1, reverse, &calls, &folds));
  CHECK(calls == 1);
  CHECK(folds.size == 3);
  if (folds.size != 3) return 1;
  CHECK(folds.data[0].validation.size == 3);
  CHECK(folds.data[0].validation.data[0] == 6);
  CHECK(folds.data[0].training.data[0] == 0);
  CHECK(folds.data[0].training.data[3] == 3);
  double losses[5] = {0}, mean = 0;
  const datamunge_vec_f64 stride = {losses, 3, 2};
  calls = 0;
  CHECK_OK(datamunge_nn_cross_validate(folds.data, folds.size, evaluate, &calls, stride, &mean));
  CHECK(calls == 3);
  CHECK_NEAR(mean, 13. / 7, 0);
  CHECK(losses[0] == 1 && losses[1] == 0 && losses[2] == 2 && losses[3] == 0 && losses[4] == 3);
  CHECK_STATUS(datamunge_nn_cross_validate(folds.data, folds.size, fail, NULL, stride, &mean), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "validation callback error");
  datamunge_nn_Folds_clear(&folds);
  CHECK(!folds.data && !folds.indices && !folds.size);

  const size_t a[] = {1, 0}, b[] = {2, 3};
  const datamunge_cvec_sz valid[] = {{a + 1, 2, -1}, datamunge_cvec_sz_of(b, 2)};
  CHECK_OK(datamunge_nn_complete_folds(4, valid, 2, &folds));
  CHECK(folds.size == 2);
  if (folds.size != 2) return 1;
  CHECK(folds.data[0].validation.data[0] == 0);
  CHECK(folds.data[1].training.data[1] == 1);
  datamunge_nn_Folds_clear(&folds);
  const datamunge_cvec_sz duplicate[] = {valid[0], valid[0]};
  CHECK_STATUS(datamunge_nn_complete_folds(4, duplicate, 2, &folds), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "each row must be held out exactly once");
  const datamunge_cvec_sz duplicate_within[] = {{a, 2, 0}, valid[1]};
  CHECK_STATUS(datamunge_nn_complete_folds(4, duplicate_within, 2, &folds), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid validation index");
  CHECK_OK(datamunge_nn_complete_folds(0, NULL, 0, &folds));

  const int labels[] = {-3, 7, -3, 7, -3, 7, -3, 7, -3, 7, 7, 7};
  calls = 0;
  CHECK_OK(datamunge_nn_stratified_kfold(labels, 12, 3, 17, reverse, &calls, &folds));
  CHECK(calls == 2);
  CHECK(folds.size == 3);
  if (folds.size != 3) return 1;
  CHECK(folds.data[0].validation.data[0] == 8);
  CHECK(folds.data[0].validation.data[1] == 2);
  CHECK(folds.data[0].validation.data[2] == 10);
  CHECK(folds.data[0].validation.data[3] == 5);
  datamunge_nn_Folds_clear(&folds);
  const int sparse[] = {INT_MAX, INT_MIN, 0, INT_MAX, INT_MIN, 0, INT_MAX, INT_MIN, 0};
  calls = 0;
  CHECK_OK(datamunge_nn_stratified_kfold(sparse, 9, 3, 1, reverse, &calls, &folds));
  CHECK(calls == 3);
  if (folds.size != 3) return 1;
  CHECK(folds.data[0].validation.data[0] == 7);
  CHECK(folds.data[0].validation.data[1] == 8);
  CHECK(folds.data[0].validation.data[2] == 6);
  datamunge_nn_Folds_clear(&folds);
  CHECK_STATUS(datamunge_nn_stratified_kfold(labels, 4, 3, 17, NULL, NULL, &folds), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "each class needs at least k rows");
  CHECK_OK(datamunge_nn_kfold(33, 4, 17, 1, NULL, NULL, &folds));
  datamunge_nn_Folds repeat = {0};
  CHECK_OK(datamunge_nn_kfold(33, 4, 17, 1, NULL, NULL, &repeat));
  CHECK(folds.size == 4 && repeat.size == 4);
  if (folds.size == 4 && repeat.size == 4)
    CHECK(memcmp(folds.indices, repeat.indices, 33 * 4 * sizeof(size_t)) == 0);
  datamunge_nn_Folds_clear(&folds);
  datamunge_nn_Folds_clear(&repeat);
  return check_finish();
}
