/** @file gradient.c
 *  @brief Sobel gradient field on a grey-level grid. */
#include <datamunge/cv/gradient.h>

/** @brief Pixel (x, y) with coordinates clamped to the grid. */
static double at(const double* gray, int width, int height, int x, int y) {
  x = x < 0 ? 0 : (width - 1 < x ? width - 1 : x);
  y = y < 0 ? 0 : (height - 1 < y ? height - 1 : y);
  return gray[(size_t)y * (size_t)width + (size_t)x];
}

datamunge_status datamunge_cv_sobel_gradient(const double* gray, size_t size, int width, int height, double* gx,
                                             double* gy) {
  if (width < 1 || height < 1 || size != (size_t)width * (size_t)height)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sobel_gradient: gray must hold width*height values");
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      const double dx = (at(gray, width, height, x + 1, y - 1) + 2 * at(gray, width, height, x + 1, y) +
                         at(gray, width, height, x + 1, y + 1)) -
                        (at(gray, width, height, x - 1, y - 1) + 2 * at(gray, width, height, x - 1, y) +
                         at(gray, width, height, x - 1, y + 1));
      const double dy = (at(gray, width, height, x - 1, y + 1) + 2 * at(gray, width, height, x, y + 1) +
                         at(gray, width, height, x + 1, y + 1)) -
                        (at(gray, width, height, x - 1, y - 1) + 2 * at(gray, width, height, x, y - 1) +
                         at(gray, width, height, x + 1, y - 1));
      const size_t i = (size_t)y * (size_t)width + (size_t)x;
      gx[i] = dx / 8.0;
      gy[i] = dy / 8.0;
    }
  return DATAMUNGE_OK;
}
