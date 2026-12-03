/** @file png_test.c
 *  @brief C tests for image/png.h: write/read round trips in every mode, file layout, and
 *         errors. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/png.h>
#include <datamunge/image/zlib_codec.h>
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

/** @brief Writes a big-endian u32. */
static void put_u32(unsigned char* p, uint32_t v) {
  p[0] = (unsigned char)(v >> 24);
  p[1] = (unsigned char)(v >> 16);
  p[2] = (unsigned char)(v >> 8);
  p[3] = (unsigned char)v;
}

/** @brief Appends a chunk with a valid CRC to @p f. */
static void write_chunk(FILE* f, const char* type, const unsigned char* data, uint32_t n) {
  unsigned char b[4];
  uint32_t      crc = datamunge_image_crc32_update(0, (const unsigned char*)type, 4);
  if (n) crc = datamunge_image_crc32_update(crc, data, n);
  put_u32(b, n);
  fwrite(b, 1, 4, f);
  fwrite(type, 1, 4, f);
  if (n) fwrite(data, 1, n, f);
  put_u32(b, crc);
  fwrite(b, 1, 4, f);
}

/** @brief Writes a 2x2 grayscale PNG whose scanlines are @p raw (2 rows of filter + 2 bytes). */
static void write_gray2x2(const char* path, const unsigned char* raw, unsigned char color_type, unsigned char depth) {
  static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  unsigned char  ihdr[13] = {0};
  unsigned char* z        = NULL;
  size_t         zn       = 0;
  FILE*          f        = fopen(path, "wb");
  if (!f) return;
  put_u32(ihdr, 2);
  put_u32(ihdr + 4, 2);
  ihdr[8] = depth;
  ihdr[9] = color_type;
  datamunge_image_zlib_compress(raw, 6, 6, &z, &zn);
  fwrite(sig, 1, 8, f);
  write_chunk(f, "IHDR", ihdr, 13);
  write_chunk(f, "tEXt", (const unsigned char*)"k\0v", 3);
  write_chunk(f, "IDAT", z, (uint32_t)(zn / 2));
  write_chunk(f, "IDAT", z + zn / 2, (uint32_t)(zn - zn / 2));
  write_chunk(f, "IEND", NULL, 0);
  fclose(f);
  datamunge_free(z);
}

int main(void) {
  char           path[512], msg[700];
  uint8_t        pixels[5 * 3 * 4];
  uint8_t*       data = NULL;
  int            w, h, mode, m, i;
  FILE*          f;
  unsigned char  head[33];

  for (i = 0; i < (int)sizeof pixels; ++i) pixels[i] = (uint8_t)(i * 37 + 11);
  temp_path(path, sizeof path, "png_test.png");

  /* Round trip in every mode. */
  for (m = DATAMUNGE_IMAGE_GRAYSCALE; m <= DATAMUNGE_IMAGE_RGBA; ++m) {
    datamunge_image_ImageRef ref = {pixels, 5, 3, m};
    CHECK_OK(datamunge_image_write_png(ref, path));
    w = h = mode = -1;
    CHECK_OK(datamunge_image_read_png(path, &data, &w, &h, &mode));
    CHECK(w == 5 && h == 3 && mode == m && data != NULL);
    if (data) CHECK(memcmp(data, pixels, (size_t)(5 * 3 * m)) == 0);
    datamunge_free(data);
    data = NULL;
  }

  /* Layout: signature, IHDR of length 13 with the RGBA color type 6. */
  f = fopen(path, "rb");
  CHECK(f != NULL);
  if (f) {
    CHECK(fread(head, 1, 33, f) == 33);
    fclose(f);
    CHECK(head[0] == 137 && head[1] == 'P' && head[2] == 'N' && head[3] == 'G');
    CHECK(head[11] == 13 && memcmp(head + 12, "IHDR", 4) == 0);
    CHECK(head[19] == 5 && head[23] == 3 && head[24] == 8 && head[25] == 6);
  }

  /* Every scanline filter (Sub, Up, Average, Paeth), split IDAT, ignored ancillary chunk. */
  {
    /* Row 0 is Sub {10, 10} = {10, 20}; row 1 decodes to {13, 25} under each filter. */
    const unsigned char expect[4][2] = {{13, 25}, {13, 25}, {13, 25}, {13, 25}};
    const unsigned char rows[4][3]   = {{1, 13, 12}, {2, 3, 5}, {3, 8, 9}, {4, 3, 5}};
    int                 k;
    for (k = 0; k < 4; ++k) {
      unsigned char raw[6] = {1, 10, 10, 0, 0, 0};
      raw[3] = rows[k][0];
      raw[4] = rows[k][1];
      raw[5] = rows[k][2];
      write_gray2x2(path, raw, 0, 8);
      CHECK_OK(datamunge_image_read_png(path, &data, &w, &h, &mode));
      CHECK(w == 2 && h == 2 && mode == DATAMUNGE_IMAGE_GRAYSCALE);
      if (data) {
        CHECK(data[0] == 10 && data[1] == 20);
        CHECK(data[2] == expect[k][0] && data[3] == expect[k][1]);
      }
      datamunge_free(data);
      data = NULL;
    }
  }

  /* Errors. */
  {
    const unsigned char raw[6] = {7, 1, 2, 0, 3, 4};
    write_gray2x2(path, raw, 0, 8);
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "read_png: invalid scanline filter type (7)");
    write_gray2x2(path, raw, 3, 8);
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(),
              "read_png: unsupported PNG color type (3); only grayscale/RGB/RGBA/grayscale+alpha (color types 0/2/4/6) "
              "are supported, not indexed-color");
    write_gray2x2(path, raw, 0, 16);
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "read_png: only 8-bit depth PNGs are supported (got bit depth 16)");
    write_gray2x2(path, raw, 2, 8); /* RGB needs 2 * (6 + 1) bytes: the stream is short */
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    snprintf(msg, sizeof msg,
             "read_png: failed to decompress IDAT stream in '%s' (deflate_decompress: decompressed size does not match "
             "the expected size)",
             path);
    CHECK_STR(datamunge_last_error(), msg);
  }
  f = fopen(path, "wb");
  if (f) {
    fwrite("not a png", 1, 9, f);
    fclose(f);
  }
  CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_png: not a PNG file (bad signature) in '%s'", path);
  CHECK_STR(datamunge_last_error(), msg);
  /* A corrupted CRC. */
  {
    datamunge_image_ImageRef ref = {pixels, 5, 3, DATAMUNGE_IMAGE_RGB};
    CHECK_OK(datamunge_image_write_png(ref, path));
    f = fopen(path, "r+b");
    if (f) {
      fseek(f, 30, SEEK_SET);
      fputc(0xEE, f);
      fclose(f);
    }
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "read_png: chunk CRC mismatch (corrupt file)");
  }
  /* Truncated after the IHDR chunk. */
  {
    unsigned char buf[33];
    datamunge_image_ImageRef ref = {pixels, 5, 3, DATAMUNGE_IMAGE_RGB};
    CHECK_OK(datamunge_image_write_png(ref, path));
    f = fopen(path, "rb");
    if (f) {
      CHECK(fread(buf, 1, 33, f) == 33);
      fclose(f);
    }
    f = fopen(path, "wb");
    if (f) {
      fwrite(buf, 1, 33, f);
      fclose(f);
    }
    CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "read_png: unexpected end of file");
  }
  remove(path);
  CHECK_STATUS(datamunge_image_read_png(path, &data, &w, &h, &mode), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_png: cannot open '%s' for reading", path);
  CHECK_STR(datamunge_last_error(), msg);
  CHECK(data == NULL);

  {
    datamunge_image_ImageRef empty = {NULL, 0, 4, DATAMUNGE_IMAGE_RGB};
    datamunge_image_ImageRef ok    = {pixels, 1, 1, DATAMUNGE_IMAGE_RGB};
    CHECK_STATUS(datamunge_image_write_png(empty, path), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "write_png: image must be non-empty");
    CHECK_STATUS(datamunge_image_write_png(ok, "/nonexistent_dir_datamunge/x.png"), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "write_png: cannot open '/nonexistent_dir_datamunge/x.png' for writing");
  }
  return check_finish();
}
