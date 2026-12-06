/** @file generators_test.c
 *  @brief Native geometry, draw order, benchmark sampling and checked ownership. */
#include <datamunge/datasets/generators.h>
#include <stdbool.h>
#include "../../../src/datamunge/datasets/generators_impl.h"
#include "../check.h"

/** @brief Read a column-major coordinate from a result. */
static double at(datamunge_mat_f64 m, size_t row, size_t column) {
  return *datamunge_mat_f64_at(m, row, column);
}

/** @brief Count draws and allow an injected failure after the intrinsic pairs. */
typedef struct Draws {
  size_t count; /**< Draws made so far. */
  bool fail;    /**< Fail on the first normal draw. */
} Draws;

/** @brief Produce a deterministic intrinsic draw. */
static datamunge_status uniform_draw(void* context, double* out) {
  Draws* state = context;
  ++state->count;
  *out = 0.25;
  return DATAMUNGE_OK;
}

/** @brief Require all intrinsic draws before coordinate noise. */
static datamunge_status normal_draw(void* context, double* out) {
  Draws* state = context;
  CHECK(state->count >= 4);
  ++state->count;
  if (state->fail) return datamunge_error(DATAMUNGE_IO_ERROR, "fixture draw failed");
  *out = 2.0;
  return DATAMUNGE_OK;
}

/** @brief Check geometry, intrinsic invariance and native engine selection. */
static void roll_checks(void) {
  datamunge_mat_f64 clean, noisy, mt;
  CHECK_OK(datamunge_datasets_swiss_roll(20, 0.0, 7, &clean));
  CHECK_OK(datamunge_datasets_swiss_roll(20, 0.2, 7, &noisy));
  CHECK_OK(datamunge_datasets_swiss_roll_engine(20, 0.0, 7, DATAMUNGE_DATASETS_SWISS_ROLL_MT19937, &mt));
  CHECK(clean.rows == 20 && clean.cols == 6 && clean.col_stride == 20);
  if (clean.data && noisy.data && mt.data) {
    CHECK(at(clean, 0, 3) != at(mt, 0, 3));
    CHECK(at(clean, 0, 0) != at(noisy, 0, 0));
    for (size_t i = 0; i < clean.rows; ++i) {
      const double t = at(clean, i, 3);
      CHECK_NEAR(hypot(at(clean, i, 0), at(clean, i, 2)), t, 1e-13);
      CHECK(at(clean, i, 1) == at(clean, i, 4));
      for (size_t col = 3; col < 6; ++col) CHECK(at(clean, i, col) == at(noisy, i, col));
    }
  }
  datamunge_free(clean.data);
  datamunge_free(noisy.data);
  datamunge_free(mt.data);
  CHECK_OK(datamunge_datasets_swiss_roll(0, INFINITY, 0, &clean));
  CHECK(clean.data == NULL && clean.rows == 0 && clean.cols == 6);
  CHECK_STATUS(datamunge_datasets_swiss_roll(1, INFINITY, 0, &clean), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_swiss_roll_engine(0, INFINITY, 0, DATAMUNGE_DATASETS_SWISS_ROLL_MT19937, &mt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_swiss_roll(SIZE_MAX, 0.0, 0, &clean), DATAMUNGE_LENGTH_ERROR);
  Draws state = {0, false};
  CHECK_OK(datamunge_datasets_swiss_roll_with_draws(2, 0.5, uniform_draw, normal_draw, &state, &clean));
  CHECK(state.count == 10);
  if (clean.data) CHECK_NEAR(at(clean, 1, 1), 6.25, 1e-15);
  datamunge_free(clean.data);
  state = (Draws){0, true};
  CHECK_STATUS(datamunge_datasets_swiss_roll_with_draws(2, 1, uniform_draw, normal_draw, &state, &clean),
               DATAMUNGE_IO_ERROR);
  CHECK(clean.data == NULL && state.count == 5);
}

/** @brief Check empty shapes, deterministic draws and flip-probability extremes. */
static void benchmark_checks(void) {
  datamunge_datasets_ClassificationSample first, second;
  CHECK_OK(datamunge_datasets_twonorm(0, 3, 1, &first));
  CHECK(first.features.rows == 0 && first.features.cols == 3 && first.labels.size == 0);
  datamunge_datasets_ClassificationSample_free(&first);
  CHECK_STATUS(datamunge_datasets_threenorm(4, 0, 1, &first), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "threenorm: d must be at least 1");
  CHECK_STATUS(datamunge_datasets_ringnorm(SIZE_MAX, 2, 1, &first), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_datasets_circle(1, 2, NAN, 1, &first), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_datasets_ringnorm(20, 4, 1, &first));
  CHECK_OK(datamunge_datasets_ringnorm(20, 4, 1, &second));
  if (first.features.data && second.features.data) {
    CHECK(memcmp(first.features.data, second.features.data, 80 * sizeof(double)) == 0);
    CHECK(memcmp(first.labels.data, second.labels.data, 20) == 0);
  }
  datamunge_datasets_ClassificationSample_free(&first);
  datamunge_datasets_ClassificationSample_free(&second);

  CHECK_OK(datamunge_datasets_circle(20, 2, 0, 4, &first));
  CHECK_OK(datamunge_datasets_circle(20, 2, 1, 4, &second));
  if (first.labels.data && second.labels.data) {
    CHECK(memcmp(first.features.data, second.features.data, 40 * sizeof(double)) == 0);
    for (size_t i = 0; i < 20; ++i) CHECK(first.labels.data[i] + second.labels.data[i] == 3);
  }
  datamunge_datasets_ClassificationSample_free(&first);
  datamunge_datasets_ClassificationSample_free(&second);
  CHECK(first.features.data == NULL && first.labels.data == NULL);
}

int main(void) {
  roll_checks();
  benchmark_checks();
  return check_finish();
}
