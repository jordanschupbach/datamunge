/** @file bmp_codec.c
 *  @brief In-memory BMP to RGBA8 decoding for CAD.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/bmp_codec.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>

/** @brief Reads a little-endian unsigned 32-bit word. */
static uint32_t read_u32(const unsigned char* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

/** @brief Reads a little-endian unsigned 16-bit word. */
static uint16_t read_u16(const unsigned char* p) {
  return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

/** @brief Reads a signed 32-bit value stored in little-endian two's complement. */
static int32_t read_i32(const unsigned char* p) {
  const uint32_t bits = read_u32(p);
  if (bits <= INT32_MAX) return (int32_t)bits;
  return -1 - (int32_t)(UINT32_MAX - bits);
}

/** @brief Extracts a channel using the contiguous run of low set bits in a nonzero mask. */
static unsigned char extract_channel(uint32_t pixel, uint32_t mask) {
  if (mask == 0) return 0;
  unsigned shift = 0, width = 0;
  uint32_t bits = mask;
  while ((bits & 1) == 0) {
    bits >>= 1;
    ++shift;
  }
  while (bits & 1) {
    bits >>= 1;
    ++width;
  }
  const uint32_t raw = (pixel & mask) >> shift;
  if (width == 8) return (unsigned char)raw;
  const uint32_t max_raw = width == 32 ? UINT32_MAX : (UINT32_C(1) << width) - 1;
  return (unsigned char)((raw * 255u + max_raw / 2u) / max_raw);
}

datamunge_status datamunge_cad_bmp_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t)) {
  if (!width || !height || !pixels || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BMP: missing input or output storage");
  if (size < 54 || data[0] != 'B' || data[1] != 'M')
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a BMP file");

  const size_t pixel_start = read_u32(data + 10);
  const uint32_t dib_size = read_u32(data + 14);
  if (dib_size < 40 || dib_size > size - 14)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: unsupported or truncated DIB header");

  const unsigned char* dib = data + 14;
  const int32_t raw_width = read_i32(dib + 4);
  const int32_t raw_height = read_i32(dib + 8);
  const uint16_t bitcount = read_u16(dib + 14);
  const uint32_t compression = read_u32(dib + 16);
  if (raw_width <= 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: invalid width");
  if (raw_height == 0 || raw_height == INT32_MIN)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: invalid height");
  if (bitcount != 16 && bitcount != 24 && bitcount != 32)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: only 16/24/32-bit images are supported");
  if (compression != 0 && compression != 3)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "BMP: only uncompressed (BI_RGB/BI_BITFIELDS) images are supported");

  uint32_t r_mask, g_mask, b_mask, a_mask = 0;
  if (compression == 3) {
    /* Larger DIB headers carry the masks inline. A classic 40-byte header
     * leaves three masks immediately after it. The first mask is at the
     * same offset in both layouts. */
    if (dib_size < 52 && size < 66)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: truncated bitfield masks");
    r_mask = read_u32(dib + 40);
    g_mask = read_u32(dib + 44);
    b_mask = read_u32(dib + 48);
    if (dib_size >= 56) a_mask = read_u32(dib + 52);
  } else if (bitcount == 16) {
    r_mask = 0x7c00;
    g_mask = 0x03e0;
    b_mask = 0x001f;
  } else {
    /* BI_RGB stores BGR or BGRX. The unused fourth byte carries no alpha. */
    r_mask = 0xff0000;
    g_mask = 0x00ff00;
    b_mask = 0x0000ff;
  }

  const size_t w = (size_t)raw_width;
  const size_t h = (size_t)(raw_height < 0 ? -raw_height : raw_height);
  const size_t bytes_per_pixel = bitcount / 8;
  if (w > (SIZE_MAX - 3) / bytes_per_pixel || pixel_start > size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: truncated pixel data");
  const size_t stride = (w * bytes_per_pixel + 3) & ~(size_t)3;
  if (h > (size - pixel_start) / stride)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "BMP: truncated pixel data");
  if (w > SIZE_MAX / 4 / h)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "BMP: decoded image is too large");
  if (!allocate) allocate = datamunge_alloc;
  unsigned char* out = allocate(w * h * 4);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "BMP: out of memory");

  for (size_t y = 0; y < h; ++y) {
    const size_t src_row = raw_height < 0 ? y : h - 1 - y;
    const unsigned char* row = data + pixel_start + stride * src_row;
    for (size_t x = 0; x < w; ++x) {
      const unsigned char* px = row + x * bytes_per_pixel;
      uint32_t pixel;
      if (bytes_per_pixel == 2) pixel = read_u16(px);
      else if (bytes_per_pixel == 3)
        pixel = (uint32_t)px[0] | ((uint32_t)px[1] << 8) | ((uint32_t)px[2] << 16);
      else pixel = read_u32(px);

      const size_t dest = (y * w + x) * 4;
      out[dest] = extract_channel(pixel, r_mask);
      out[dest + 1] = extract_channel(pixel, g_mask);
      out[dest + 2] = extract_channel(pixel, b_mask);
      out[dest + 3] = a_mask ? extract_channel(pixel, a_mask) : 255;
    }
  }
  *width = (int)w;
  *height = (int)h;
  *pixels = out;
  return DATAMUNGE_OK;
}
