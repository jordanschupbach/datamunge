/** @file gaussian_blobs_test.c
 *  @brief Native Gaussian draws, strided centres and failure cleanup. */
#include <datamunge/datasets/gaussian_blobs.h>
#include <datamunge/random/random.h>
#include "../check.h"

/** @brief Return one adjusted offset, then fail with the fixture's status. */
static datamunge_status fail_draw(void* context, double sd, double* out) {
  size_t* count = context;
  if (++*count > 1) return datamunge_error(DATAMUNGE_IO_ERROR, "fixture draw failed");
  *out = sd;
  return DATAMUNGE_OK;
}

int main(void) {
  const double a[] = {2.0, 0.0, 1.0};
  const double b[] = {3.0, 4.0};
  const datamunge_cvec_f64 centres[] = {{a + 2, 2, -2}, {b, 2, 1}};
  datamunge_datasets_GaussianBlobs sample;
  CHECK_OK(datamunge_datasets_gaussian_blobs(centres, 2, 3, 0.0, 5, &sample));
  CHECK(sample.features.rows == 6 && sample.features.cols == 2 && sample.labels.size == 6);
  if (sample.features.data && sample.labels.data) {
    for (size_t i = 0; i < 6; ++i) {
      CHECK(sample.labels.data[i] == (int32_t)(i / 3));
      for (size_t j = 0; j < 2; ++j)
        CHECK(*datamunge_mat_f64_at(sample.features, i, j) == datamunge_cvec_f64_get(centres[i / 3], j));
    }
  }
  datamunge_datasets_GaussianBlobs_free(&sample);
  CHECK(sample.features.data == NULL && sample.labels.data == NULL);

  CHECK_OK(datamunge_datasets_gaussian_blobs(centres, 2, 3, 0.6, 5, &sample));
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, 5);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&mt);
  if (sample.features.data) {
    for (size_t i = 0; i < 6; ++i)
      for (size_t j = 0; j < 2; ++j) {
        double noise = 0.0;
        CHECK_OK(datamunge_random_normal_scaled(&source, 0.0, 0.6, &noise));
        CHECK(*datamunge_mat_f64_at(sample.features, i, j) ==
              datamunge_cvec_f64_get(centres[i / 3], j) + noise);
      }
  }
  datamunge_datasets_GaussianBlobs_free(&sample);
  CHECK_STATUS(datamunge_datasets_gaussian_blobs(centres, 2, SIZE_MAX, 1, 5, &sample), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_datasets_gaussian_blobs(centres, 2, 0, NAN, 5, &sample), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_cvec_f64 ragged[] = {{a, 1, 1}, {b, 2, 1}};
  CHECK_STATUS(datamunge_datasets_gaussian_blobs(ragged, 2, 0, 0, 5, &sample), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_blobs: invalid centre shape");
  CHECK_OK(datamunge_datasets_gaussian_blobs(NULL, 0, 4, 1, 5, &sample));
  CHECK(sample.features.rows == 0 && sample.labels.size == 0);
  size_t count = 0;
  CHECK_STATUS(datamunge_datasets_gaussian_blobs_with_draws(centres, 2, 1, 1, fail_draw, &count, &sample),
               DATAMUNGE_IO_ERROR);
  CHECK(sample.features.data == NULL && sample.labels.data == NULL && count == 2);
  return check_finish();
}
