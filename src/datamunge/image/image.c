/** @file image.c
 *  @brief Image buffer sizing and fill. */
#include <datamunge/image/image.h>

datamunge_status datamunge_image_buffer_size(int width, int height, int mode, size_t* out) {
  if (width < 0 || height < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Image: width and height must be non-negative");
  *out = (size_t)width * (size_t)height * (size_t)datamunge_image_channel_count(mode);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_fill(uint8_t* data, int width, int height, int mode, datamunge_image_Pixel p) {
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) DATAMUNGE_TRY(datamunge_image_set_pixel(data, width, height, mode, x, y, p));
  return DATAMUNGE_OK;
}
