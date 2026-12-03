/* C tests for datamunge/algorithms/histogram_equalization.h */
#include "../check.h"
#include <datamunge/algorithms/histogram_equalization.h>
#include <stdint.h>

int main(void) {
  const int r0[] = {100, 100, 101, 102};
  const int r1[] = {-5, 300, 7};
  const int* rows[2] = {r0, r0};
  const size_t sizes[2] = {4, 4};
  const size_t ragged[2] = {4, 3};
  datamunge_algorithms_EqualizationOptions none = {0, 0};
  datamunge_algorithms_EqualizationOptions cap = {0, 7};
  datamunge_algorithms_EqualizationTrace t;
  size_t p = 0;
  CHECK_OK(datamunge_algorithms_histogram_equalize_trace(rows, sizes, 1, none, &t));
  /* cdf: 100 -> 2, 101 -> 3, 102 -> 4; cdf_min 2; map = (cdf - 2) / 2 * 255 */
  CHECK(t.pixels == 4 && t.cdf_min == 2 && !t.identity_mapping);
  CHECK(t.image[0] == 0 && t.image[1] == 0 && t.image[2] == 128 && t.image[3] == 255);
  CHECK(t.mapping[0] == 0 && t.mapping[255] == 255 && t.output_histogram[128] == 1);
  CHECK(t.work.cdf_bins == 256 && t.work.mapping_bins == 256 && t.work.output_pixels == 4);
  datamunge_algorithms_EqualizationTrace_free(&t);
  rows[0] = r1;
  {
    const size_t s1[1] = {3};
    CHECK_OK(datamunge_algorithms_histogram_equalize_trace(rows, s1, 1, none, &t));
    CHECK(t.work.clamped_pixels == 2 && t.histogram[0] == 1 && t.histogram[255] == 1 && t.histogram[7] == 1);
    CHECK(t.image[0] == 0 && t.image[1] == 255);
    datamunge_algorithms_EqualizationTrace_free(&t);
  }
  rows[0] = r0;
  CHECK_OK(datamunge_algorithms_histogram_equalize_trace(rows, sizes, 0, none, &t));
  CHECK(t.rows == 0 && t.identity_mapping && t.mapping[17] == 17 && t.image == NULL);
  datamunge_algorithms_EqualizationTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_histogram_equalize_trace(rows, ragged, 2, none, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "equalization requires rectangular rows");
  CHECK_STATUS(datamunge_algorithms_histogram_equalize_trace(rows, sizes, 2, cap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "equalization complete input limit");
  CHECK_STATUS(datamunge_algorithms_equalization_dimensions(SIZE_MAX, 2, none, &p), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "equalization pixel count overflow");
  CHECK_OK(datamunge_algorithms_equalization_geometry(sizes, 2, none, &p));
  CHECK(p == 8);
  return check_finish();
}
