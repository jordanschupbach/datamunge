/** @file cad_png_test.c
 *  @brief Exercises the in-memory CAD PNG and APNG scanline codec.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/deflate.h"
#include "../../../src/datamunge/cad/detail/png_codec.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <stdint.h>

static void put_u32(unsigned char* bytes, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) bytes[i] = (unsigned char)(value >> (24 - 8 * i));
}

static uint32_t get_u32(const unsigned char* bytes) {
  return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) |
         ((uint32_t)bytes[2] << 8) | bytes[3];
}

static unsigned char* chunk(unsigned char* at, const char* type, const unsigned char* data,
                            size_t count) {
  put_u32(at, (uint32_t)count);
  memcpy(at + 4, type, 4);
  if (count) memcpy(at + 8, data, count);
  put_u32(at + 8 + count, 0); /* The CAD decoder ignores incoming chunk CRCs. */
  return at + count + 12;
}

static size_t fixture(unsigned char* png, int width, int height, int depth, int color,
                      const unsigned char* palette, size_t colors,
                      const unsigned char* alpha, size_t keys,
                      const unsigned char* rows, size_t row_size) {
  const unsigned char signature[] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
  unsigned char ihdr[13] = {0};
  put_u32(ihdr, (uint32_t)width);
  put_u32(ihdr + 4, (uint32_t)height);
  ihdr[8] = (unsigned char)depth;
  ihdr[9] = (unsigned char)color;
  memcpy(png, signature, sizeof(signature));
  unsigned char* at = chunk(png + sizeof(signature), "IHDR", ihdr, sizeof(ihdr));
  if (colors) at = chunk(at, "PLTE", palette, colors);
  if (keys) at = chunk(at, "tRNS", alpha, keys);
  datamunge_cad_DeflateBuffer compressed = {0};
  CHECK_OK(datamunge_cad_deflate_zlib(rows, row_size, &compressed));
  if (!compressed.data) return 0;
  const size_t half = compressed.size / 2;
  at = chunk(at, "IDAT", compressed.data, half);
  at = chunk(at, "IDAT", compressed.data + half, compressed.size - half);
  datamunge_free(compressed.data);
  return (size_t)(chunk(at, "IEND", NULL, 0) - png);
}

static void check_pixels(const unsigned char* png, size_t size, int width, int height,
                         const unsigned char* expected) {
  int w = 0, h = 0;
  unsigned char* out = NULL;
  CHECK_OK(datamunge_cad_png_decode(png, size, &w, &h, &out, NULL));
  CHECK(w == width);
  CHECK(h == height);
  CHECK(out != NULL);
  if (out && w == width && h == height)
    CHECK(memcmp(out, expected, (size_t)width * (size_t)height * 4) == 0);
  datamunge_free(out);
}

static void check_encoding(void) {
  const unsigned char rows[] = {10, 20, 30, 40, 99, 60, 70, 80, 90, 99};
  for (int channels = 1; channels <= 4; ++channels) {
    datamunge_cad_PngBuffer png = {0}, payload = {0};
    CHECK_OK(datamunge_cad_png_encode(1, 2, channels, rows, 5, &png));
    CHECK_OK(datamunge_cad_png_encode_data(1, 2, channels, rows, 5, &payload));
    if (png.data && payload.data && png.size == payload.size + 57) {
      CHECK(get_u32(png.data + 33) == payload.size);
      CHECK(memcmp(png.data + 41, payload.data, payload.size) == 0);
      CHECK(get_u32(png.data + 41 + payload.size) ==
            datamunge_image_crc32_update(0, png.data + 37, payload.size + 4));
    } else {
      CHECK(0);
    }
    unsigned char expected[8];
    for (size_t y = 0; y < 2; ++y) {
      const unsigned char* row = rows + y * 5;
      expected[y * 4] = row[0];
      expected[y * 4 + 1] = channels <= 2 ? row[0] : row[1];
      expected[y * 4 + 2] = channels <= 2 ? row[0] : row[2];
      expected[y * 4 + 3] = channels % 2 == 0 ? row[channels - 1] : 255;
    }
    check_pixels(png.data, png.size, 1, 2, expected);
    datamunge_free(png.data);
    datamunge_free(payload.data);
  }
  datamunge_cad_PngBuffer unused = {0};
  CHECK_STATUS(datamunge_cad_png_encode(1, 1, 5, rows, 5, &unused), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_png_encode_data(1, 2, 4, rows, -1, &unused), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  check_encoding();
  unsigned char png[512];
  const unsigned char indices[] = {0, 0x1b};
  const unsigned char palette[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const unsigned char alpha[] = {0, 64, 128};
  const unsigned char indexed[] = {1, 2, 3, 0, 4, 5, 6, 64, 7, 8, 9, 128, 10, 11, 12, 255};
  size_t length = fixture(png, 4, 1, 2, 3, palette, sizeof(palette), alpha, sizeof(alpha),
                          indices, sizeof(indices));
  check_pixels(png, length, 4, 1, indexed);

  const unsigned char gray_key[] = {0, 1};
  const unsigned char gray[] = {0, 0, 0, 255, 85, 85, 85, 0, 170, 170, 170, 255, 255, 255, 255, 255};
  length = fixture(png, 4, 1, 2, 0, NULL, 0, gray_key, sizeof(gray_key), indices, sizeof(indices));
  check_pixels(png, length, 4, 1, gray);

  const unsigned char rgb_rows[] = {0, 1, 2, 3, 4, 5, 6, 1, 3, 3, 4, 5, 6};
  const unsigned char rgb_key[] = {1, 2, 3, 4, 5, 6};
  const unsigned char rgb[] = {1, 3, 5, 0, 1, 3, 5, 255};
  length = fixture(png, 2, 1, 16, 2, NULL, 0, rgb_key, sizeof(rgb_key), rgb_rows, sizeof(rgb_rows));
  check_pixels(png, length, 2, 1, rgb);

  const unsigned char filtered[] = {0, 10, 20, 1, 13, 12, 2, 2, 0, 3, 23, 8, 4, 3, 5};
  const unsigned char values[] = {10, 20, 13, 25, 15, 25, 30, 35, 33, 40};
  unsigned char rgba[40];
  for (size_t i = 0; i < sizeof(values); ++i) {
    memset(rgba + i * 4, values[i], 3);
    rgba[i * 4 + 3] = 255;
  }
  length = fixture(png, 2, 5, 8, 0, NULL, 0, NULL, 0, filtered, sizeof(filtered));
  check_pixels(png, length, 2, 5, rgba);

  int w = 0, h = 0;
  unsigned char* out = NULL;
  const unsigned char invalid_filter[] = {5, 11};
  length = fixture(png, 1, 1, 8, 0, NULL, 0, NULL, 0, invalid_filter, sizeof(invalid_filter));
  CHECK_STATUS(datamunge_cad_png_decode(png, length, &w, &h, &out, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "PNG: invalid scanline filter type");
  png[41] = 0;
  CHECK_STATUS(datamunge_cad_png_decode(png, length, &w, &h, &out, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "PNG: failed to decompress IDAT (corrupt or unsupported zlib stream)");
  png[28] = 1;
  CHECK_STATUS(datamunge_cad_png_decode(png, length, &w, &h, &out, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "PNG: interlaced (Adam7) images aren't supported");
  CHECK(w == 0 && h == 0 && out == NULL);
  return check_finish();
}
