/** @file cad_jpeg_test.c
 *  @brief Tests native CAD JPEG encoding, progressive decoding and errors.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/jpeg_codec.h"

#include <datamunge/base/alloc.h>

static void* reject_output(size_t size) {
  CHECK(size == 4);
  return NULL;
}

static void check_pixel(const unsigned char* jpeg, size_t size, const unsigned char expected[4]) {
  int w = 0, h = 0;
  unsigned char* pixels = NULL;
  CHECK_OK(datamunge_cad_jpeg_decode(jpeg, size, &w, &h, &pixels, NULL));
  CHECK(w == 1 && h == 1);
  CHECK(pixels != NULL);
  if (w == 1 && h == 1 && pixels) CHECK(memcmp(pixels, expected, 4) == 0);
  datamunge_free(pixels);
}

int main(void) {
  const unsigned char black[] = {0};
  char* jpeg = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_cad_jpeg_encode(1, 1, 1, black, 1, 100, &jpeg, &size));
  if (jpeg) {
    CHECK(size > 4);
    CHECK((unsigned char)jpeg[0] == 0xff && (unsigned char)jpeg[1] == 0xd8);
    const unsigned char expected[] = {0, 0, 0, 255};
    check_pixel((const unsigned char*)jpeg, size, expected);

    int w = -1, h = -1;
    unsigned char* out = NULL;
    CHECK_STATUS(datamunge_cad_jpeg_decode((const unsigned char*)jpeg, size, &w, &h, &out,
                                          reject_output), DATAMUNGE_NO_MEMORY);
    CHECK_STR(datamunge_last_error(), "JPEG: out of memory");
    CHECK(w == -1 && h == -1 && !out);
  }
  datamunge_free(jpeg);

  const unsigned char rgba[] = {128, 128, 128, 0};
  const unsigned char rgb[] = {128, 128, 128};
  char* encoded_rgb = NULL;
  size_t rgb_size = 0;
  jpeg = NULL;
  CHECK_OK(datamunge_cad_jpeg_encode(1, 1, 4, rgba, 4, 110, &jpeg, &size));
  CHECK_OK(datamunge_cad_jpeg_encode(1, 1, 3, rgb, 3, 100, &encoded_rgb, &rgb_size));
  CHECK(jpeg && encoded_rgb && size == rgb_size);
  if (jpeg && encoded_rgb && size == rgb_size) CHECK(memcmp(jpeg, encoded_rgb, size) == 0);
  if (jpeg) {
    const unsigned char expected[] = {128, 128, 128, 255};
    check_pixel((const unsigned char*)jpeg, size, expected);
  }
  datamunge_free(jpeg);
  datamunge_free(encoded_rgb);

  /* Two progressive scans with one-symbol Huffman tables. Both the DC
   * coefficient and the AC band decode to zero, yielding mid-gray. */
  const unsigned char progressive[] = {
      0xff, 0xd8,
      0xff, 0xc2, 0, 11, 8, 0, 1, 0, 1, 1, 1, 0x11, 0,
      0xff, 0xc4, 0, 38,
      0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0xff, 0xda, 0, 8, 1, 1, 0, 0, 0, 0, 0x7f,
      0xff, 0xda, 0, 8, 1, 1, 0, 1, 63, 0, 0x7f,
      0xff, 0xd9};
  const unsigned char expected[] = {128, 128, 128, 255};
  check_pixel(progressive, sizeof(progressive), expected);

  /* Two sequential gray blocks, with a restart between the blocks. */
  const unsigned char restarted[] = {
      0xff, 0xd8,
      0xff, 0xc0, 0, 11, 8, 0, 1, 0, 9, 1, 1, 0x11, 0,
      0xff, 0xc4, 0, 38,
      0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      0xff, 0xdd, 0, 4, 0, 1,
      0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 0x3f, 0xff, 0xd0, 0x3f, 0xff, 0xd9};
  int w = 0, h = 0;
  unsigned char* out = NULL;
  CHECK_OK(datamunge_cad_jpeg_decode(restarted, sizeof(restarted), &w, &h, &out, NULL));
  CHECK(w == 9 && h == 1);
  if (out && w == 9 && h == 1)
    for (int i = 0; i < 9; ++i) CHECK(memcmp(out + 4 * i, expected, 4) == 0);
  datamunge_free(out);
  out = NULL;

  const unsigned char short_dri[] = {0xff, 0xd8, 0xff, 0xdd, 0, 2, 0xff, 0xd9};
  CHECK_STATUS(datamunge_cad_jpeg_decode(short_dri, sizeof(short_dri), &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "JPEG: truncated restart interval");
  CHECK_STATUS(datamunge_cad_jpeg_decode(progressive, 12, &w, &h, &out, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "JPEG: truncated marker segment");
  CHECK_STATUS(datamunge_cad_jpeg_encode(1, 1, 2, black, 1, 70, &jpeg, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_jpeg_encode(65536, 1, 1, black, 1, 70, &jpeg, &size), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
