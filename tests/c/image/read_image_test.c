/** @file read_image_test.c
 *  @brief C tests for image/read_image.h: signature dispatch and errors. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/image/bmp.h>
#include <datamunge/image/netpbm.h>
#include <datamunge/image/png.h>
#include <datamunge/image/read_image.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/** @brief A writable temporary path for @p name. */
static void temp_path(char* out, size_t size, const char* name) {
  const char* dir = getenv("TMPDIR");
  if (!dir) dir = getenv("TEMP");
  if (!dir) dir = "/tmp";
  snprintf(out, size, "%s/datamunge_c_%lu_%s", dir, (unsigned long)time(NULL), name);
}

/** @brief Reads @p path and checks geometry, mode and (when @p expect is set) bytes. */
static void expect_image(const char* path, int w, int h, int mode, const uint8_t* expect) {
  uint8_t* data = NULL;
  int gw = -1, gh = -1, gm = -1;
  CHECK_OK(datamunge_image_read_image(path, &data, &gw, &gh, &gm));
  CHECK(gw == w && gh == h && gm == mode);
  if (expect && data) CHECK(memcmp(data, expect, (size_t)(w * h * mode)) == 0);
  datamunge_free(data);
}

int main(void) {
  char path[512], msg[700];
  uint8_t rgb[3 * 4 * 3], gray[4 * 3], rgba[4 * 4 * 3];
  uint8_t* data = NULL;
  int w, h, m, i;
  for (i = 0; i < 36; ++i) rgb[i] = (uint8_t)(i * 7);
  for (i = 0; i < 12; ++i) gray[i] = (uint8_t)(i * 20);
  for (i = 0; i < 48; ++i) rgba[i] = (uint8_t)(255 - i);

  datamunge_image_ImageRef rgb_ref = {rgb, 4, 3, DATAMUNGE_IMAGE_RGB};
  datamunge_image_ImageRef gray_ref = {gray, 4, 3, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_image_ImageRef rgba_ref = {rgba, 4, 3, DATAMUNGE_IMAGE_RGBA};

  temp_path(path, sizeof path, "read_image_test.anyext");
  CHECK_OK(datamunge_image_write_png(rgba_ref, path));
  expect_image(path, 4, 3, DATAMUNGE_IMAGE_RGBA, rgba);
  CHECK_OK(datamunge_image_write_bmp(rgb_ref, path));
  expect_image(path, 4, 3, DATAMUNGE_IMAGE_RGB, rgb);
  CHECK_OK(datamunge_image_write_ppm(rgb_ref, path));
  expect_image(path, 4, 3, DATAMUNGE_IMAGE_RGB, rgb);
  CHECK_OK(datamunge_image_write_pgm(gray_ref, path));
  expect_image(path, 4, 3, DATAMUNGE_IMAGE_GRAYSCALE, gray);
  CHECK_OK(datamunge_image_write_pbm(gray_ref, path, 128));
  expect_image(path, 4, 3, DATAMUNGE_IMAGE_GRAYSCALE, NULL);

  /* Unknown signature. */
  {
    FILE* f = fopen(path, "wb");
    if (f) {
      fputs("P3 not binary", f);
      fclose(f);
    }
  }
  CHECK_STATUS(datamunge_image_read_image(path, &data, &w, &h, &m), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_image: unrecognised image format in %s", path);
  CHECK_STR(datamunge_last_error(), msg);
  /* A truncated JPEG signature goes to the JPEG reader. */
  {
    FILE* f = fopen(path, "wb");
    if (f) {
      fputs("\xff\xd8\xff", f);
      fclose(f);
    }
  }
  CHECK_STATUS(datamunge_image_read_image(path, &data, &w, &h, &m), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "decode_jpeg");
  remove(path);

  CHECK_STATUS(datamunge_image_read_image(path, &data, &w, &h, &m), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_image: cannot open %s", path);
  CHECK_STR(datamunge_last_error(), msg);
  return check_finish();
}
