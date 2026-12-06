/** @file plot_raster_encode_test.c
 *  @brief Tests native plot PNG scanlines and chunk checksums, and PDF stream offsets.
 */
#include "../../../src/datamunge/plot/detail/raster_encode.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/zlib_codec.h>

#include "../check.h"

#include <stdlib.h>

/** @brief Reads a PNG big-endian integer. */
static uint32_t be32(const uint8_t* bytes) {
  return ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) | ((uint32_t)bytes[2] << 8) | bytes[3];
}

/** @brief Extracts a named PNG chunk while checking the framing and preceding checksums. */
static const uint8_t* chunk(datamunge_plot_RasterBytes png, const char* type, size_t* size) {
  const uint8_t signature[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  *size = 0;
  if (png.size < sizeof(signature) || memcmp(png.data, signature, sizeof(signature))) return NULL;
  for (size_t pos = sizeof(signature); png.size - pos >= 12;) {
    const size_t bytes = be32(png.data + pos);
    if (bytes > png.size - pos - 12) return NULL;
    const uint8_t* name = png.data + pos + 4;
    CHECK(be32(name + 4 + bytes) == datamunge_image_crc32_update(0, name, 4 + bytes));
    if (!memcmp(name, type, 4)) {
      *size = bytes;
      return name + 4;
    }
    pos += 12 + bytes;
  }
  return NULL;
}

/** @brief Checks scanline order and physical dimensions of a non-default-DPI image. */
static void check_png(datamunge_plot_RasterView raster) {
  datamunge_plot_RasterBytes encoded;
  const datamunge_status status = datamunge_plot_encode_raster_png(raster, &encoded);
  CHECK_STATUS(status, DATAMUNGE_OK);
  if (status != DATAMUNGE_OK) return;
  size_t n;
  const uint8_t* geometry = chunk(encoded, "IHDR", &n);
  CHECK(geometry && n == 13);
  if (geometry && n == 13) CHECK(be32(geometry) == 2 && be32(geometry + 4) == 2 && geometry[8] == 8 && geometry[9] == 2);
  const uint8_t* resolution = chunk(encoded, "pHYs", &n);
  CHECK(resolution && n == 9);
  if (resolution && n == 9) CHECK(be32(resolution) == 5669 && be32(resolution + 4) == 5669 && resolution[8] == 1);
  const uint8_t* compressed = chunk(encoded, "IDAT", &n);
  CHECK(compressed && n > 6);
  if (compressed && n > 6) {
    uint8_t raw[14];
    const datamunge_status inflate_status = datamunge_image_zlib_decompress(compressed, n, raw, sizeof(raw));
    CHECK_STATUS(inflate_status, DATAMUNGE_OK);
    if (inflate_status == DATAMUNGE_OK) {
      CHECK(raw[0] == 0 && raw[7] == 0);
      CHECK(memcmp(raw + 1, raster.pixels, 6) == 0 && memcmp(raw + 8, raster.pixels + 6, 6) == 0);
    }
  }
  CHECK(chunk(encoded, "IEND", &n) && n == 0);
  datamunge_free(encoded.data);
}

/** @brief Checks the stored fallback at and beyond the maximum 65,535-byte block size. */
static void check_stored(void) {
  enum { width = 1456, height = 16, row = width * 3 + 1 };
  uint8_t pixels[width * height * 3];
  uint32_t r = UINT32_C(0x1247cafe);
  for (size_t i = 0; i < sizeof(pixels); ++i) {
    r ^= r << 13;
    r ^= r >> 17;
    r ^= r << 5;
    pixels[i] = (uint8_t)r;
  }
  for (size_t rows = 15; rows <= 16; ++rows) {
    const datamunge_plot_RasterView raster = {pixels, width * rows * 3, width, rows, 1.0};
    datamunge_plot_RasterBytes encoded;
    const datamunge_status status = datamunge_plot_encode_raster_png(raster, &encoded);
    CHECK_STATUS(status, DATAMUNGE_OK);
    if (status != DATAMUNGE_OK) continue;
    size_t n;
    const uint8_t* compressed = chunk(encoded, "IDAT", &n);
    const size_t overhead = rows == 15 ? 11 : 16;
    CHECK(compressed && n == row * rows + overhead);
    if (compressed && n >= 7) {
      CHECK(compressed[0] == 0x78 && compressed[1] == 1);
      CHECK(compressed[2] == (rows == 15 ? 1 : 0));
      CHECK(compressed[3] == 0xff && compressed[4] == 0xff);
    }
    datamunge_free(encoded.data);
  }
}

/** @brief Checks the page geometry, ASCIIHex stream and absolute PDF cross-reference positions. */
static void check_pdf(datamunge_plot_RasterView raster) {
  datamunge_plot_RasterBytes encoded;
  const datamunge_status status = datamunge_plot_encode_raster_pdf(raster, &encoded);
  CHECK_STATUS(status, DATAMUNGE_OK);
  if (status != DATAMUNGE_OK) return;
  char pdf[4096];
  CHECK(encoded.size < sizeof(pdf));
  if (encoded.size < sizeof(pdf)) {
    memcpy(pdf, encoded.data, encoded.size);
    pdf[encoded.size] = 0;
    CHECK_CONTAINS(pdf, "/MediaBox [0 0 1 1]");
    CHECK_CONTAINS(pdf, "/Width 2 /Height 2");
    CHECK_CONTAINS(pdf, "/Length 25 >>\nstream\nFF000000FF000000FF7F3020>\n");
    const char* startxref = strstr(pdf, "startxref\n");
    CHECK(startxref != NULL);
    if (startxref) {
      const size_t start = (size_t)strtoul(startxref + 10, NULL, 10);
      const char header[] = "xref\n0 6\n0000000000 65535 f \n";
      CHECK(start < encoded.size && strncmp(pdf + start, header, sizeof(header) - 1) == 0);
      if (start < encoded.size && strncmp(pdf + start, header, sizeof(header) - 1) == 0) {
        const char* xref = pdf + start + sizeof(header) - 1;
        for (unsigned i = 1; i <= 5; ++i) {
          const size_t offset = (size_t)strtoul(xref + (i - 1) * 20, NULL, 10);
          char object[16];
          (void)snprintf(object, sizeof(object), "%u 0 obj\n", i);
          CHECK(offset < encoded.size && strncmp(pdf + offset, object, strlen(object)) == 0);
        }
      }
    }
  }
  datamunge_free(encoded.data);
}

int main(void) {
  const uint8_t rgb[] = {255, 0, 0, 0, 255, 0, 0, 0, 255, 0x7f, 0x30, 0x20};
  const datamunge_plot_RasterView raster = {rgb, sizeof(rgb), 2, 2, 1.5};
  check_png(raster);
  check_stored();
  check_pdf(raster);

  datamunge_plot_RasterBytes encoded;
  CHECK_STATUS(datamunge_plot_encode_raster_png((datamunge_plot_RasterView){rgb, 2, 2, 2, 1.0}, &encoded),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(encoded.data == NULL && encoded.size == 0);
  CHECK_STATUS(datamunge_plot_encode_raster_pdf((datamunge_plot_RasterView){rgb, sizeof(rgb), 2, 2, 0.0}, &encoded),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(encoded.data == NULL && encoded.size == 0);
  CHECK_STATUS(datamunge_plot_encode_raster_pdf((datamunge_plot_RasterView){NULL, 0, SIZE_MAX, 2, 1.0}, &encoded),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(encoded.data == NULL && encoded.size == 0);
  CHECK_STATUS(datamunge_plot_encode_raster_png(raster, NULL), DATAMUNGE_INVALID_ARGUMENT);

  const datamunge_status empty = datamunge_plot_encode_raster_png((datamunge_plot_RasterView){NULL, 0, 0, 0, 1.0}, &encoded);
  CHECK_STATUS(empty, DATAMUNGE_OK);
  if (empty == DATAMUNGE_OK) {
    size_t n;
    const uint8_t* payload = chunk(encoded, "IDAT", &n);
    const uint8_t expected[] = {0x78, 0x01, 0, 0, 0, 1};
    CHECK(payload && n == sizeof(expected) && memcmp(payload, expected, n) == 0);
    datamunge_free(encoded.data);
  }
  return check_finish();
}
