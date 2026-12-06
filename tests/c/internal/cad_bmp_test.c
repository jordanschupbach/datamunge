/** @file cad_bmp_test.c
 *  @brief Tests CAD bitmap decoding, orientation, bitfields and errors.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/bmp_codec.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>

static void put_u32(unsigned char* bytes, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i)
    bytes[i] = (unsigned char)(value >> (8 * i));
}

static void header(unsigned char* bmp, uint32_t dib, uint32_t offset, uint32_t height,
                   unsigned depth, uint32_t compression) {
  bmp[0] = 'B';
  bmp[1] = 'M';
  put_u32(bmp + 10, offset);
  put_u32(bmp + 14, dib);
  put_u32(bmp + 18, 1);
  put_u32(bmp + 22, height);
  bmp[26] = 1;
  bmp[28] = (unsigned char)depth;
  put_u32(bmp + 30, compression);
}

static void check_pixels(const unsigned char* bmp, size_t length,
                         const unsigned char* expected, int rows) {
  int w = 0, h = 0;
  unsigned char* out = NULL;
  CHECK_OK(datamunge_cad_bmp_decode(bmp, length, &w, &h, &out, NULL));
  CHECK(w == 1);
  CHECK(h == rows);
  CHECK(out != NULL);
  if (out && w == 1 && h == rows) CHECK(memcmp(out, expected, (size_t)rows * 4) == 0);
  datamunge_free(out);
}

static void* fail_alloc(size_t bytes) {
  CHECK(bytes == 4);
  return NULL;
}

int main(void) {
  unsigned char bmp[74] = {0};
  const unsigned char red_blue[] = {255, 0, 0, 255, 0, 0, 255, 255};
  const unsigned char blue_red[] = {0, 0, 255, 255, 255, 0, 0, 255};
  header(bmp, 40, 54, 2, 24, 0);
  bmp[54] = bmp[60] = 255;
  check_pixels(bmp, 62, red_blue, 2);
  put_u32(bmp + 22, UINT32_MAX - 1);
  check_pixels(bmp, 62, blue_red, 2);

  header(bmp, 40, 54, 1, 16, 0);
  put_u32(bmp + 54, 0x7c00);
  check_pixels(bmp, 58, red_blue, 1);

  header(bmp, 40, 66, 1, 16, 3);
  put_u32(bmp + 54, 0xf800);
  put_u32(bmp + 58, 0x07e0);
  put_u32(bmp + 62, 0x001f);
  put_u32(bmp + 66, 0x07e0);
  const unsigned char green[] = {0, 255, 0, 255};
  check_pixels(bmp, 70, green, 1);
  header(bmp, 52, 66, 1, 16, 3);
  check_pixels(bmp, 70, green, 1);

  header(bmp, 56, 70, 1, 32, 3);
  put_u32(bmp + 54, 0xff0000);
  put_u32(bmp + 58, 0x00ff00);
  put_u32(bmp + 62, 0x0000ff);
  put_u32(bmp + 66, 0xff000000);
  put_u32(bmp + 70, 0x80402010);
  const unsigned char rgba[] = {64, 32, 16, 128};
  check_pixels(bmp, sizeof(bmp), rgba, 1);

  header(bmp, 40, 70, 1, 32, 0);
  const unsigned char opaque[] = {64, 32, 16, 255};
  check_pixels(bmp, sizeof(bmp), opaque, 1);

  int w = 21, h = 22;
  unsigned char* out = NULL;
  CHECK_STATUS(datamunge_cad_bmp_decode(bmp, sizeof(bmp), &w, &h, &out, fail_alloc),
               DATAMUNGE_NO_MEMORY);
  CHECK_STR(datamunge_last_error(), "BMP: out of memory");
  CHECK_STATUS(datamunge_cad_bmp_decode(bmp, sizeof(bmp) - 1, &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "BMP: truncated pixel data");
  put_u32(bmp + 22, UINT32_C(0x80000000));
  CHECK_STATUS(datamunge_cad_bmp_decode(bmp, sizeof(bmp), &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "BMP: invalid height");
  put_u32(bmp + 14, UINT32_MAX);
  CHECK_STATUS(datamunge_cad_bmp_decode(bmp, sizeof(bmp), &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "BMP: unsupported or truncated DIB header");
  header(bmp, 40, 66, 1, 16, 3);
  CHECK_STATUS(datamunge_cad_bmp_decode(bmp, 65, &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "BMP: truncated bitfield masks");
  CHECK(w == 21);
  CHECK(h == 22);
  CHECK(out == NULL);
  return check_finish();
}
