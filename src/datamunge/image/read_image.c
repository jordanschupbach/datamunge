/** @file read_image.c
 *  @brief Signature-dispatched image reading (read_image.h). */
#include <datamunge/image/read_image.h>

#include <datamunge/base/alloc.h>
#include <datamunge/image/bmp.h>
#include <datamunge/image/jpeg.h>
#include <datamunge/image/netpbm.h>
#include <datamunge/image/png.h>

#include <stddef.h>
#include <stdio.h>

/** @brief Reads with a fixed-mode reader. */
static datamunge_status read_fixed(datamunge_status (*reader)(const char*, uint8_t**, int*, int*), const char* path,
                                   int fixed_mode, uint8_t** data, int* width, int* height, int* mode) {
  datamunge_status st = reader(path, data, width, height);
  if (st == DATAMUNGE_OK) *mode = fixed_mode;
  return st;
}

/** @brief Reads a JPEG file and decodes it with default options. */
static datamunge_status read_jpeg_default(const char* path, uint8_t** data, int* width, int* height, int* mode) {
  uint8_t* bytes = NULL;
  size_t size = 0;
  datamunge_status st = datamunge_image_jpeg_read_file(path, "read_jpeg", &bytes, &size);
  if (st != DATAMUNGE_OK) return st;
  int channels = 0;
  st = datamunge_image_decode_jpeg(bytes, size, NULL, NULL, data, width, height, &channels);
  datamunge_free(bytes);
  if (st == DATAMUNGE_OK) *mode = channels == 1 ? DATAMUNGE_IMAGE_GRAYSCALE : DATAMUNGE_IMAGE_RGB;
  return st;
}

datamunge_status datamunge_image_read_image(const char* path, uint8_t** data, int* width, int* height, int* mode) {
  FILE* f = fopen(path, "rb");
  if (!f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_image: cannot open %s", path);
  unsigned char sig[8] = {0};
  const size_t got = fread(sig, 1, sizeof sig, f);
  fclose(f);
  if (got >= 8 && sig[0] == 0x89 && sig[1] == 'P' && sig[2] == 'N' && sig[3] == 'G')
    return datamunge_image_read_png(path, data, width, height, mode);
  if (got >= 3 && datamunge_image_is_jpeg(sig, got)) return read_jpeg_default(path, data, width, height, mode);
  if (got >= 2 && sig[0] == 'B' && sig[1] == 'M')
    return read_fixed(datamunge_image_read_bmp, path, DATAMUNGE_IMAGE_RGB, data, width, height, mode);
  if (got >= 2 && sig[0] == 'P') {
    if (sig[1] == '6') return read_fixed(datamunge_image_read_ppm, path, DATAMUNGE_IMAGE_RGB, data, width, height, mode);
    if (sig[1] == '5')
      return read_fixed(datamunge_image_read_pgm, path, DATAMUNGE_IMAGE_GRAYSCALE, data, width, height, mode);
    if (sig[1] == '4')
      return read_fixed(datamunge_image_read_pbm, path, DATAMUNGE_IMAGE_GRAYSCALE, data, width, height, mode);
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_image: unrecognised image format in %s", path);
}
