/** @file bmp_test.c
 *  @brief C tests for image/bmp.h: write/read round trips, header layout and errors. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/bmp.h>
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

int main(void) {
  char     path[512], msg[600];
  uint8_t  rgba[3 * 2 * 4];
  uint8_t* data = NULL;
  int      w = -1, h = -1, i;
  FILE*    f;
  unsigned char header[54];
  datamunge_image_ImageRef ref = {rgba, 3, 2, DATAMUNGE_IMAGE_RGBA};

  for (i = 0; i < 24; ++i) rgba[i] = (uint8_t)(i * 10);
  temp_path(path, sizeof path, "bmp_test.bmp");
  CHECK_OK(datamunge_image_write_bmp(ref, path));

  f = fopen(path, "rb");
  CHECK(f != NULL);
  if (f) {
    CHECK(fread(header, 1, 54, f) == 54);
    fclose(f);
    CHECK(header[0] == 'B' && header[1] == 'M');
    CHECK(header[2] == 54 + 2 * 12); /* file size: two rows of 9 bytes padded to 12 */
    CHECK(header[18] == 3 && header[22] == 2 && header[28] == 24);
  }

  CHECK_OK(datamunge_image_read_bmp(path, &data, &w, &h));
  CHECK(w == 3 && h == 2 && data != NULL);
  if (data) {
    for (i = 0; i < 6; ++i) {
      CHECK(data[3 * i] == rgba[4 * i]);
      CHECK(data[3 * i + 1] == rgba[4 * i + 1]);
      CHECK(data[3 * i + 2] == rgba[4 * i + 2]);
    }
  }
  datamunge_free(data);

  /* Truncate the pixel data. */
  f = fopen(path, "wb");
  if (f) {
    fwrite(header, 1, 54, f);
    fwrite(rgba, 1, 5, f);
    fclose(f);
  }
  CHECK_STATUS(datamunge_image_read_bmp(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_bmp: truncated pixel data in '%s'", path);
  CHECK_STR(datamunge_last_error(), msg);

  /* Unsupported depth. */
  header[28] = 16;
  f = fopen(path, "wb");
  if (f) {
    fwrite(header, 1, 54, f);
    fclose(f);
  }
  CHECK_STATUS(datamunge_image_read_bmp(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_bmp: unsupported bit depth (16) in '%s'", path);
  CHECK_STR(datamunge_last_error(), msg);

  /* Bad magic. */
  header[0] = 'X';
  f = fopen(path, "wb");
  if (f) {
    fwrite(header, 1, 54, f);
    fclose(f);
  }
  CHECK_STATUS(datamunge_image_read_bmp(path, &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_bmp: not a BMP file (bad magic) in '%s'", path);
  CHECK_STR(datamunge_last_error(), msg);
  remove(path);

  CHECK_STATUS(datamunge_image_read_bmp("/nonexistent-dir/x.bmp", &data, &w, &h), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "read_bmp: cannot open '/nonexistent-dir/x.bmp' for reading");
  CHECK_STATUS(datamunge_image_write_bmp(ref, "/nonexistent-dir/x.bmp"), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "write_bmp: cannot open '/nonexistent-dir/x.bmp' for writing");
  return check_finish();
}
