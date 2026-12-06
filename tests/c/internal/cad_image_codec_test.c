/** @file cad_image_codec_test.c
 *  @brief Tests native CAD image signature dispatch and dimension probes.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/image_codec.h"
#include "../../../src/datamunge/cad/detail/jpeg_codec.h"
#include "../../../src/datamunge/cad/detail/png_codec.h"

#include <datamunge/base/alloc.h>

static void check_image(const unsigned char* data, size_t size, const unsigned char expected[4]) {
  int w = 0, h = 0;
  CHECK_OK(datamunge_cad_image_dimensions(data, size, &w, &h));
  CHECK(w == 1 && h == 1);
  w = h = 0;
  unsigned char* rgba = NULL;
  CHECK_OK(datamunge_cad_image_decode(data, size, &w, &h, &rgba, NULL));
  CHECK(w == 1 && h == 1);
  CHECK(rgba != NULL);
  if (w == 1 && h == 1 && rgba) CHECK(memcmp(rgba, expected, 4) == 0);
  datamunge_free(rgba);
}

static void check_file(const datamunge_cad_PngBuffer* png, const unsigned char expected[4]) {
  const char* path = "datamunge-cad-image-codec-test.png";
  FILE* file = fopen(path, "wb");
  CHECK(file != NULL);
  if (!file || !png->data) {
    if (file) fclose(file);
    return;
  }
  CHECK(fwrite(png->data, 1, png->size, file) == png->size);
  CHECK(fclose(file) == 0);
  int w = 0, h = 0;
  CHECK_OK(datamunge_cad_image_dimensions_file(path, &w, &h));
  CHECK(w == 1 && h == 1);
  unsigned char* rgba = NULL;
  CHECK_OK(datamunge_cad_image_decode_file(path, &w, &h, &rgba, NULL));
  CHECK(rgba != NULL);
  if (w == 1 && h == 1 && rgba) CHECK(memcmp(rgba, expected, 4) == 0);
  datamunge_free(rgba);

  file = fopen(path, "wb");
  CHECK(file != NULL);
  if (file) CHECK(fclose(file) == 0);
  CHECK_STATUS(datamunge_cad_image_dimensions_file(path, &w, &h), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "empty or unreadable file");
  CHECK(remove(path) == 0);
  CHECK_STATUS(datamunge_cad_image_dimensions_file(path, &w, &h), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "could not open file");
}

int main(void) {
  unsigned char bmp[58] = {
      [0] = 'B', [1] = 'M', [10] = 54, [14] = 40, [18] = 1,
      [22] = 1, [26] = 1, [28] = 24, [54] = 14, [55] = 13, [56] = 12};
  const unsigned char bgr[] = {12, 13, 14, 255};
  check_image(bmp, sizeof(bmp), bgr);
  memset(bmp + 22, 0xff, 4);
  check_image(bmp, sizeof(bmp), bgr);

  const unsigned char gif[] = {'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0, 0x80, 0, 0,
      12, 13, 14, 0, 0, 0, 0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 0x01, 0, 0x3b};
  check_image(gif, sizeof(gif), bgr);

  datamunge_cad_PngBuffer png = {0};
  CHECK_OK(datamunge_cad_png_encode(1, 1, 4, bgr, 4, &png));
  check_image(png.data, png.size, bgr);
  check_file(&png, bgr);
  datamunge_free(png.data);

  char* jpeg = NULL;
  size_t size = 0;
  const unsigned char gray[] = {128, 128, 128, 255};
  CHECK_OK(datamunge_cad_jpeg_encode(1, 1, 1, gray, 1, 95, &jpeg, &size));
  check_image((const unsigned char*)jpeg, size, gray);
  datamunge_free(jpeg);

  const unsigned char sof2[] = {0xff, 0xd8, 0xff, 0xe1, 0, 3, 0,
                                0xff, 0xc2, 0, 11, 8, 0, 3, 0, 5};
  int width = -1;
  CHECK_OK(datamunge_cad_image_dimensions(sof2, sizeof(sof2), &width, NULL));
  CHECK(width == 5);
  CHECK_STATUS(datamunge_cad_image_dimensions(NULL, 0, &width, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "unrecognized image format (not PNG/JPEG/BMP/GIF)");
  memset(bmp + 22, 0, 4);
  bmp[25] = 0x80;
  CHECK_STATUS(datamunge_cad_image_dimensions(bmp, sizeof(bmp), &width, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "truncated or malformed image header");
  CHECK(width == 5);
  return check_finish();
}
