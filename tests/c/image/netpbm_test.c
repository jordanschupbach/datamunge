/** @file netpbm_test.c
 *  @brief C tests for image/netpbm.h: P4/P5/P6 round trips, header parsing and errors. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/netpbm.h>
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

static void write_text(const char* path, const char* bytes, size_t n) {
  FILE* f = fopen(path, "wb");
  if (f) {
    fwrite(bytes, 1, n, f);
    fclose(f);
  }
}

int main(void) {
  char     path[512], msg[600];
  uint8_t  rgb[3 * 9 * 2];
  uint8_t* data = NULL;
  int      w = -1, h = -1, i;
  datamunge_image_ImageRef ref = {rgb, 9, 2, DATAMUNGE_IMAGE_RGB};

  for (i = 0; i < 54; ++i) rgb[i] = (uint8_t)(i * 5);
  temp_path(path, sizeof path, "netpbm_test.pnm");

  CHECK_OK(datamunge_image_write_ppm(ref, path));
  CHECK_OK(datamunge_image_read_ppm(path, &data, &w, &h));
  CHECK(w == 9 && h == 2 && data && memcmp(data, rgb, sizeof rgb) == 0);
  datamunge_free(data);

  CHECK_OK(datamunge_image_write_pgm(ref, path));
  CHECK_OK(datamunge_image_read_pgm(path, &data, &w, &h));
  CHECK(w == 9 && h == 2 && data && data[0] == 4); /* lround(0.587 * 5 + 0.114 * 10) */
  datamunge_free(data);

  /* P4: luma below 128 becomes black (0) on reading. */
  CHECK_OK(datamunge_image_write_pbm(ref, path, 128));
  CHECK_OK(datamunge_image_read_pbm(path, &data, &w, &h));
  CHECK(w == 9 && h == 2 && data && data[0] == 0 && data[14] == 255);
  datamunge_free(data);

  /* Comments and whitespace in the header. */
  write_text(path, "P5\n# a comment\n 2\t1 # more\n255\n\x07\x09", 34);
  CHECK_OK(datamunge_image_read_pgm(path, &data, &w, &h));
  CHECK(w == 2 && h == 1 && data && data[0] == 7 && data[1] == 9);
  datamunge_free(data);

  write_text(path, "P5\n2 1\n255\n\x07", 12);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_pgm: truncated pixel data in '%s'", path);
  CHECK_STR(datamunge_last_error(), msg);
  write_text(path, "P5\n2 x1\n255\n", 12);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: expected an integer in the header, got 'x1'");
  write_text(path, "P5\n2 0\n255\n", 11);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: width and height must be positive");
  write_text(path, "P5\n2 1\n65535\n", 13);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "read_pgm: only 8-bit (maxval <= 255) files are supported");
  write_text(path, "P6\n2 1\n255\n", 11);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: expected magic number 'P5', got 'P6'");
  write_text(path, "P5\n2", 4);
  CHECK_STATUS(datamunge_image_read_pgm(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: unexpected end of file while reading header");
  remove(path);

  CHECK_STATUS(datamunge_image_read_ppm("/nonexistent-dir/x.ppm", &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: cannot open '/nonexistent-dir/x.ppm' for reading");
  CHECK_STATUS(datamunge_image_write_pbm(ref, "/nonexistent-dir/x.pbm", 1), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "netpbm: cannot open '/nonexistent-dir/x.pbm' for writing");
  return check_finish();
}
