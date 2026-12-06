/** @file image_io_test.c
 *  @brief Packed image conversion and native sample-sheet geometry. */
#include <datamunge/nn/image_io.h>
#include "../check.h"

int main(void) {
  const double source[] = {-INFINITY, 0, nextafter(0.5, 0), 0.5, 12.5, 254.75, INFINITY, NAN};
  uint8_t pixels[8];
  CHECK_OK(datamunge_nn_image_to_u8(source, 8, DATAMUNGE_NN_FLOAT64, 0, 255, pixels));
  CHECK(memcmp(pixels, (uint8_t[]){0, 0, 0, 1, 13, 255, 255, 0}, sizeof pixels) == 0);
  CHECK_STATUS(datamunge_nn_image_to_u8(source, 8, DATAMUNGE_NN_FLOAT64, NAN, 255, pixels),
               DATAMUNGE_INVALID_ARGUMENT);
  int64_t expanded[8];
  CHECK_OK(datamunge_nn_image_from_u8(pixels, 8, DATAMUNGE_NN_INT64, expanded));
  CHECK(expanded[4] == 13 && expanded[5] == 255);
  uint8_t truth[8];
  CHECK_OK(datamunge_nn_image_from_u8(pixels, 8, DATAMUNGE_NN_BOOL, truth));
  CHECK(truth[4] == 1 && truth[7] == 0);

  int w = 0, h = 0;
  datamunge_image_ImageMode mode;
  CHECK_OK(datamunge_nn_image_dimensions((int64_t[]){1, 2, 3, 4}, 4, &w, &h, &mode));
  CHECK(w == 3 && h == 2 && mode == DATAMUNGE_IMAGE_RGBA);
  CHECK_STATUS(datamunge_nn_image_dimensions((int64_t[]){2, 3, 5}, 3, &w, &h, &mode),
               DATAMUNGE_INVALID_ARGUMENT);

  datamunge_nn_ImageGridPlan plan;
  CHECK_OK(datamunge_nn_image_grid_plan((int64_t[]){3, 1, 1, 2}, 4, 2, 1, 2, &plan));
  CHECK(memcmp(plan.shape, (int64_t[]){5, 5, 2}, sizeof plan.shape) == 0);
  int32_t tiled[50];
  const int32_t tiles[] = {3, -3, 8, -8, 15, -15};
  CHECK_OK(datamunge_nn_image_grid_packed(&plan, tiles, DATAMUNGE_NN_INT32, -1, tiled));
  CHECK(tiled[0] == 3 && tiled[1] == -3 && tiled[2] == 3 && tiled[3] == -3);
  CHECK(tiled[4] == -1 && tiled[5] == -1 && tiled[6] == 8 && tiled[7] == -8);
  CHECK(memcmp(tiled, tiled + 10, 10 * sizeof *tiled) == 0);
  CHECK(tiled[30] == 15 && tiled[31] == -15 && tiled[36] == -1 && tiled[48] == -1);
  CHECK_STATUS(datamunge_nn_image_grid_packed(&plan, tiles, DATAMUNGE_NN_INT32, INFINITY, tiled),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_image_grid_plan((int64_t[]){1, INT64_MAX, 1}, 3, 1, 0, 2, &plan),
               DATAMUNGE_OVERFLOW);
  return check_finish();
}
