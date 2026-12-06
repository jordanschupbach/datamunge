#include <datamunge/nn/dropout_variants.h>

#include "../check.h"

/** @brief Compare all variants with scalar draws and the original rounding order. */
static void check_float32(datamunge_nn_DropoutVariant variant) {
  const int64_t          shape[] = {3, 2, 5};
  const float            rate    = .2f;
  const double           keep    = 1.0 - (double)rate;
  datamunge_nn_Generator actual, reference;
  datamunge_nn_Generator_seed(&actual, 291);
  reference = actual;
  float x[30], y[30], mask[30];
  for (size_t i = 0; i < 30; ++i)
    x[i] = (float)i / 3 - 4;
  x[4] = -0.0f;
  CHECK_OK(datamunge_nn_dropout_forward(
      variant, &actual, rate, true, x, DATAMUNGE_NN_FLOAT32, shape, 3, y));
  const bool   gaussian = variant == DATAMUNGE_NN_GAUSSIAN_DROPOUT;
  const size_t draws    = variant == DATAMUNGE_NN_DROP_PATH         ? 3
                          : variant == DATAMUNGE_NN_SPATIAL_DROPOUT ? 15
                                                                    : 30;
  for (size_t i = 0; i < draws; ++i) {
    if (gaussian)
      mask[i] = (float)(1 + sqrt((double)rate / keep) * datamunge_nn_Generator_normal(&reference));
    else
      mask[i] = datamunge_nn_Generator_uniform01(&reference) < keep ? 1 : 0;
  }
  const double saturation = -1.0507009873554804934193349852946 * 1.6732632423543772848170429916717;
  const double scale      = 1.0 / sqrt(keep * (1.0 + (double)rate * saturation * saturation));
  for (size_t i = 0; i < 30; ++i) {
    const size_t index    = variant == DATAMUNGE_NN_DROP_PATH         ? i / 10
                            : variant == DATAMUNGE_NN_SPATIAL_DROPOUT ? i / 10 * 5 + i % 5
                                                                      : i;
    const float  m        = mask[index];
    const float  product  = x[i] * m;
    float        expected = product;
    if (variant == DATAMUNGE_NN_ALPHA_DROPOUT) {
      const volatile float dropped    = (1.0f - m) * (float)saturation;
      const volatile float normalized = (product + dropped) * (float)scale;
      expected                        = normalized + (float)(-scale * (double)rate * saturation);
    } else if (!gaussian)
      expected /= (float)keep;
    CHECK(!memcmp(&y[i], &expected, sizeof(expected)));
  }
  for (size_t i = 0; i < 4; ++i)
    CHECK(datamunge_nn_Generator_next_u64(&actual) == datamunge_nn_Generator_next_u64(&reference));
}

/** @brief Test scalar and empty shapes, atomic identity and validation order. */
static void check_shapes(void) {
  datamunge_nn_DropoutPlan plan = {0};
  CHECK_STATUS(
      datamunge_nn_dropout_plan(DATAMUNGE_NN_SPATIAL_DROPOUT, 1, false, -1, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spatial_dropout: rate must be in [0, 1)");
  CHECK_STATUS(
      datamunge_nn_dropout_plan(DATAMUNGE_NN_SPATIAL_DROPOUT, 0, false, 1, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_dropout_plan(DATAMUNGE_NN_DROP_PATH, 0, false, 0, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_dropout_plan(DATAMUNGE_NN_GAUSSIAN_DROPOUT, 0, true, -1, &plan));
  CHECK(!plan.active);
  CHECK_OK(datamunge_nn_dropout_plan(DATAMUNGE_NN_SPATIAL_DROPOUT, .3, true, 4, &plan));
  int64_t shape[] = {2, 3, 4, 5};
  CHECK_OK(datamunge_nn_dropout_mask_shape(&plan, shape, 4, shape));
  CHECK(shape[0] == 2 && shape[1] == 1 && shape[2] == 1 && shape[3] == 5);
  CHECK_OK(datamunge_nn_dropout_plan(DATAMUNGE_NN_DROP_PATH, .3, true, 4, &plan));
  CHECK_OK(datamunge_nn_dropout_mask_shape(&plan, shape, 4, shape));
  CHECK(shape[3] == 1);

  datamunge_nn_Generator actual, reference;
  datamunge_nn_Generator_seed(&actual, 63);
  reference = actual;
  double x = -0.0, result = 0.0;
  CHECK_OK(datamunge_nn_dropout_forward(
      DATAMUNGE_NN_ALPHA_DROPOUT, &actual, .3, false, &x, DATAMUNGE_NN_FLOAT64, NULL, 0, &result));
  CHECK(!memcmp(&x, &result, sizeof(x)));
  CHECK(datamunge_nn_Generator_next_u64(&actual) == datamunge_nn_Generator_next_u64(&reference));
  CHECK_OK(datamunge_nn_dropout_forward(
      DATAMUNGE_NN_SPATIAL_DROPOUT,
      &actual,
      .3,
      true,
      NULL,
      DATAMUNGE_NN_FLOAT64,
      (const int64_t[]){2, 0, 3},
      3,
      NULL));
  for (size_t i = 0; i < 6; ++i)
    datamunge_nn_Generator_uniform01(&reference);
  CHECK(datamunge_nn_Generator_next_u64(&actual) == datamunge_nn_Generator_next_u64(&reference));
  x = 2;
  CHECK_OK(datamunge_nn_dropout_forward(
      DATAMUNGE_NN_GAUSSIAN_DROPOUT, &actual, .5, true, &x, DATAMUNGE_NN_FLOAT64, NULL, 0, &x));
  CHECK(x == 2 * (1 + datamunge_nn_Generator_normal(&reference)));
  CHECK(actual.has_spare && actual.spare == reference.spare);

  CHECK_STATUS(
      datamunge_nn_dropout_forward(
          DATAMUNGE_NN_ALPHA_DROPOUT,
          &actual,
          NAN,
          false,
          &x,
          DATAMUNGE_NN_FLOAT64,
          NULL,
          0,
          &result),
      DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  for (int variant = DATAMUNGE_NN_GAUSSIAN_DROPOUT; variant <= DATAMUNGE_NN_DROP_PATH; ++variant)
    check_float32((datamunge_nn_DropoutVariant)variant);
  check_shapes();
  return check_finish();
}
