/** @file image_codec.c
 *  @brief Native format detection, file reading, and CAD image dispatch.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/image_codec.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "detail/bmp_codec.h"
#include "detail/gif_codec.h"
#include "detail/jpeg_codec.h"
#include "detail/png_codec.h"

/** @brief CAD image formats recognized by leading signature bytes. */
typedef enum cad_image_format {
  CAD_IMAGE_UNKNOWN, /**< No recognized format. */
  CAD_IMAGE_PNG,     /**< Portable Network Graphics. */
  CAD_IMAGE_JPEG,    /**< JPEG. */
  CAD_IMAGE_BMP,     /**< Bitmap. */
  CAD_IMAGE_GIF      /**< Graphics Interchange Format. */
} cad_image_format;

/** @brief Identifies a probable format, leaving full validation to its decoder. */
static cad_image_format identify(const unsigned char* data, size_t size) {
  if (size >= 8 && memcmp(data, "\x89PNG", 4) == 0)
    return CAD_IMAGE_PNG;
  if (size >= 2 && data[0] == 0xff && data[1] == 0xd8)
    return CAD_IMAGE_JPEG;
  if (size >= 2 && data[0] == 'B' && data[1] == 'M')
    return CAD_IMAGE_BMP;
  if (size >= 6 && memcmp(data, "GIF", 3) == 0)
    return CAD_IMAGE_GIF;
  return CAD_IMAGE_UNKNOWN;
}

/** @brief Records the shared error for an unknown file signature. */
static datamunge_status unknown_format(void) {
  return datamunge_error(
      DATAMUNGE_RUNTIME_ERROR, "unrecognized image format (not PNG/JPEG/BMP/GIF)");
}

/** @brief Reads a nonempty file in the legacy narrow-path mode. */
static datamunge_status read_file(const char* path, unsigned char** data, size_t* size) {
  if (!path)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing image file path");
  FILE* file = fopen(path, "rb");
  if (!file)
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not open file");
  const long count = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
  if (count <= 0 || fseek(file, 0, SEEK_SET) != 0) {
    fclose(file);
    return datamunge_error(DATAMUNGE_IO_ERROR, "empty or unreadable file");
  }
  if ((uintmax_t)count > SIZE_MAX) {
    fclose(file);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "image file is too large");
  }
  unsigned char* bytes = datamunge_alloc((size_t)count);
  if (!bytes) {
    fclose(file);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate image file contents");
  }
  const size_t actual = fread(bytes, 1, (size_t)count, file);
  fclose(file);
  if (actual != (size_t)count) {
    datamunge_free(bytes);
    return datamunge_error(DATAMUNGE_IO_ERROR, "short read");
  }
  *data = bytes;
  *size = actual;
  return DATAMUNGE_OK;
}

/** @brief Reads a big-endian JPEG 16-bit field. */
static unsigned be16(const unsigned char* data) {
  return ((unsigned)data[0] << 8) | data[1];
}

/** @brief Reads a big-endian PNG 32-bit field. */
static uint32_t be32(const unsigned char* data) {
  return ((uint32_t)data[0] << 24) | ((uint32_t)data[1] << 16) | ((uint32_t)data[2] << 8) | data[3];
}

/** @brief Reads a 16-bit little-endian BMP or GIF field. */
static uint32_t le16(const unsigned char* data) {
  return data[0] | ((uint32_t)data[1] << 8);
}

/** @brief Reads a little-endian BMP 32-bit field. */
static uint32_t le32(const unsigned char* data) {
  return le16(data) | (le16(data + 2) << 16);
}

/** @brief Reads a JPEG marker chain through its first frame header. */
static void jpeg_dimensions(const unsigned char* data, size_t size, uint32_t* w, uint32_t* h) {
  for (size_t pos = 2; size - pos >= 2;) {
    const unsigned marker = data[pos + 1];
    if (data[pos] != 0xff || marker == 0xff) {
      ++pos;
      continue;
    }
    if (marker == 1 || marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) {
      pos += 2;
      continue;
    }
    if (marker == 0xd9 || marker == 0xda || size - pos < 4)
      return;
    const unsigned span = be16(data + pos + 2);
    if (span < 2)
      return;
    if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc) {
      if (size - pos >= 9) {
        *h = be16(data + pos + 5);
        *w = be16(data + pos + 7);
      }
      return;
    }
    if (span > size - pos - 2)
      return;
    pos += 2 + span;
  }
}

/** @brief Returns the magnitude of a signed 16- or 32-bit BMP dimension. */
static uint32_t bmp_magnitude(uint32_t value, uint32_t sign, uint32_t mask) {
  return value & sign ? (0u - value) & mask : value;
}

datamunge_status datamunge_cad_image_decode(
    const unsigned char* data,
    size_t               size,
    int*                 width,
    int*                 height,
    unsigned char**      pixels,
    void* (*allocate)(size_t)) {
  if (!data && size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing image bytes");
  switch (identify(data, size)) {
    case CAD_IMAGE_PNG:
      return datamunge_cad_png_decode(data, size, width, height, pixels, allocate);
    case CAD_IMAGE_JPEG:
      return datamunge_cad_jpeg_decode(data, size, width, height, pixels, allocate);
    case CAD_IMAGE_BMP:
      return datamunge_cad_bmp_decode(data, size, width, height, pixels, allocate);
    case CAD_IMAGE_GIF:
      return datamunge_cad_gif_decode(data, size, width, height, pixels, allocate);
    default:
      return unknown_format();
  }
}

datamunge_status datamunge_cad_image_decode_file(
    const char*     path,
    int*            width,
    int*            height,
    unsigned char** pixels,
    void* (*allocate)(size_t)) {
  unsigned char* data = NULL;
  size_t         size = 0;
  DATAMUNGE_TRY(read_file(path, &data, &size));
  const datamunge_status status =
      datamunge_cad_image_decode(data, size, width, height, pixels, allocate);
  datamunge_free(data);
  return status;
}

datamunge_status
datamunge_cad_image_dimensions(const unsigned char* data, size_t size, int* width, int* height) {
  if (!data && size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing image bytes");
  uint32_t w = 0, h = 0;
  switch (identify(data, size)) {
    case CAD_IMAGE_PNG:
      if (size >= 24 && memcmp(data + 12, "IHDR", 4) == 0) {
        w = be32(data + 16);
        h = be32(data + 20);
      }
      break;
    case CAD_IMAGE_JPEG:
      jpeg_dimensions(data, size, &w, &h);
      break;
    case CAD_IMAGE_BMP:
      if (size >= 22 && le32(data + 14) == 12) {
        w = bmp_magnitude(le16(data + 18), 0x8000, UINT16_MAX);
        h = bmp_magnitude(le16(data + 20), 0x8000, UINT16_MAX);
      } else if (size >= 26) {
        w = bmp_magnitude(le32(data + 18), UINT32_C(0x80000000), UINT32_MAX);
        h = bmp_magnitude(le32(data + 22), UINT32_C(0x80000000), UINT32_MAX);
      }
      break;
    case CAD_IMAGE_GIF:
      if (size < 10)
        return unknown_format();
      w = le16(data + 6);
      h = le16(data + 8);
      break;
    default:
      return unknown_format();
  }
  if (!w || !h || w > INT_MAX || h > INT_MAX)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated or malformed image header");
  if (width)
    *width = (int)w;
  if (height)
    *height = (int)h;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_image_dimensions_file(const char* path, int* width, int* height) {
  unsigned char* data = NULL;
  size_t         size = 0;
  DATAMUNGE_TRY(read_file(path, &data, &size));
  const datamunge_status status = datamunge_cad_image_dimensions(data, size, width, height);
  datamunge_free(data);
  return status;
}
