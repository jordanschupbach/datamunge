/** @file png_codec.c
 *  @brief In-memory PNG decoding and adaptive scanline encoding for CAD.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/png_codec.h"
#include "detail/deflate.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/image/detail/crc32.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief PNG file signature. */
static const unsigned char signature[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};

/** @brief Image format and borrowed palette and transparency chunks. */
typedef struct png_image {
  int width;             /**< Image width. */
  int height;            /**< Image height. */
  unsigned depth;        /**< Bits per channel. */
  unsigned color;        /**< PNG color type. */
  datamunge_text palette; /**< RGB triples from the last PLTE chunk. */
  datamunge_text alpha;   /**< Transparency values from the last tRNS chunk. */
} png_image;

/** @brief Reads a big-endian PNG integer. */
static uint32_t read_u32(const unsigned char* data) {
  return ((uint32_t)data[0] << 24) | ((uint32_t)data[1] << 16) |
         ((uint32_t)data[2] << 8) | data[3];
}

/** @brief Writes a big-endian PNG integer. */
static void write_u32(unsigned char* data, uint32_t value) {
  data[0] = (unsigned char)(value >> 24);
  data[1] = (unsigned char)(value >> 16);
  data[2] = (unsigned char)(value >> 8);
  data[3] = (unsigned char)value;
}

/** @brief Reads the image description and collects IDAT payloads in order. */
static datamunge_status parse_chunks(const unsigned char* data, size_t size,
                                     png_image* image, datamunge_text_buffer* idat) {
  for (size_t pos = sizeof(signature); size - pos >= 8;) {
    const size_t count = read_u32(data + pos);
    if (size - pos < 12 || count > size - pos - 12)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: truncated chunk");
    const unsigned char* type = data + pos + 4;
    const unsigned char* payload = data + pos + 8;
    if (memcmp(type, "IHDR", 4) == 0) {
      if (count < 13)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: malformed IHDR");
      const uint32_t width = read_u32(payload);
      const uint32_t height = read_u32(payload + 4);
      if (width == 0 || height == 0 || width > INT_MAX || height > INT_MAX)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: invalid dimensions");
      if (payload[12] != 0)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: interlaced (Adam7) images aren't supported");
      image->width = (int)width;
      image->height = (int)height;
      image->depth = payload[8];
      image->color = payload[9];
    } else if (memcmp(type, "PLTE", 4) == 0) {
      image->palette = datamunge_text_n((const char*)payload, count);
    } else if (memcmp(type, "tRNS", 4) == 0) {
      image->alpha = datamunge_text_n((const char*)payload, count);
    } else if (memcmp(type, "IDAT", 4) == 0) {
      datamunge_text_append(idat, datamunge_text_n((const char*)payload, count));
      if (idat->failed) return datamunge_error(DATAMUNGE_NO_MEMORY, "PNG: out of memory");
    } else if (memcmp(type, "IEND", 4) == 0) {
      break;
    }
    pos += count + 12;
  }
  if (!image->width) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: missing IHDR");
  if (!idat->size) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: missing IDAT");
  return DATAMUNGE_OK;
}

/** @brief Maps PNG color types 0 through 6 to their sample counts. */
static const unsigned color_channels[] = {1, 0, 3, 1, 2, 0, 4};

/** @brief Verifies the format and calculates the packed row width and filter byte distance. */
static datamunge_status layout(const png_image* image, size_t* row_bytes, size_t* bpp) {
  const unsigned channels = image->color <= 6 ? color_channels[image->color] : 0;
  if (!channels) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported PNG color type");
  if (image->color == 3 && !image->palette.size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: indexed color image with no PLTE chunk");
  const unsigned depth = image->depth;
  if (depth != 1 && depth != 2 && depth != 4 && depth != 8 && depth != 16)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: unsupported bit depth");
  const size_t bits = (size_t)channels * depth;
  if ((size_t)image->width > (SIZE_MAX - 7) / bits ||
      (size_t)image->width > SIZE_MAX / 4 / (size_t)image->height)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG: decoded image is too large");
  *row_bytes = ((size_t)image->width * bits + 7) / 8;
  *bpp = bits < 8 ? 1 : bits / 8;
  if ((size_t)image->height > SIZE_MAX / (*row_bytes + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG: decoded image is too large");
  return DATAMUNGE_OK;
}

/** @brief Selects the PNG Paeth prediction, breaking ties left, up, upper-left. */
static int paeth(int left, int up, int corner) {
  const int estimate = left + up - corner;
  const int a = abs(estimate - left);
  const int b = abs(estimate - up);
  const int c = abs(estimate - corner);
  if (a <= b && a <= c) return left;
  return b <= c ? up : corner;
}

/** @brief Computes the neighbor prediction for a valid PNG filter type. */
static int predict(unsigned filter, int left, int up, int corner) {
  switch (filter) {
    case 0: return 0;
    case 1: return left;
    case 2: return up;
    case 3: return (left + up) / 2;
    default: return paeth(left, up, corner);
  }
}

/** @brief Reverses filters in-place, leaving the filter byte before each row. */
static datamunge_status unfilter(datamunge_cad_DeflateBuffer buffer, size_t row_bytes,
                                 size_t bpp, size_t height) {
  const size_t stride = row_bytes + 1;
  if (buffer.size < stride * height)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: truncated pixel data");
  const unsigned char* prior = NULL;
  unsigned char* row = buffer.data;
  for (size_t y = 0; y < height; ++y, row += stride) {
    const unsigned filter = row[0];
    if (filter > 4)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "PNG: invalid scanline filter type");
    unsigned char* current = row + 1;
    if (filter) {
      for (size_t x = 0; x < row_bytes; ++x) {
        const int left = x >= bpp ? current[x - bpp] : 0;
        const int up = prior ? prior[x] : 0;
        const int corner = prior && x >= bpp ? prior[x - bpp] : 0;
        current[x] = (unsigned char)(current[x] + predict(filter, left, up, corner));
      }
    }
    prior = current;
  }
  return DATAMUNGE_OK;
}

/** @brief Reads an MSB-first packed sample, retaining both bytes for 16-bit transparency tests. */
static unsigned sample(const unsigned char* row, unsigned depth, size_t index) {
  if (depth == 8) return row[index];
  if (depth == 16) return ((unsigned)row[index * 2] << 8) | row[index * 2 + 1];
  const size_t bit = index * depth;
  return (row[bit / 8] >> (8 - depth - bit % 8)) & ((1u << depth) - 1);
}

/** @brief Converts a packed sample to the legacy 8-bit representation. */
static unsigned char scale(unsigned value, unsigned depth) {
  if (depth == 16) return (unsigned char)(value >> 8);
  if (depth == 8) return (unsigned char)value;
  return (unsigned char)(value * 255u / ((1u << depth) - 1));
}

/** @brief Expands unfiltered PNG rows to RGBA8. */
static void paint(const png_image* image, const unsigned char* raw, size_t row_bytes,
                  unsigned char* pixels) {
  const unsigned color = image->color, depth = image->depth;
  const unsigned channels = color_channels[color];
  const unsigned char* alpha = (const unsigned char*)image->alpha.data;
  const unsigned char* palette = (const unsigned char*)image->palette.data;
  const int gray_key = color == 0 && image->alpha.size >= 2 ? (int)sample(alpha, 16, 0) : -1;
  const int rgb_key = color == 2 && image->alpha.size >= 6;
  const unsigned key_r = rgb_key ? sample(alpha, 16, 0) : 0;
  const unsigned key_g = rgb_key ? sample(alpha, 16, 1) : 0;
  const unsigned key_b = rgb_key ? sample(alpha, 16, 2) : 0;
  for (int y = 0; y < image->height; ++y) {
    const unsigned char* row = raw + (size_t)y * (row_bytes + 1) + 1;
    for (size_t x = 0; x < (size_t)image->width; ++x, pixels += 4) {
      const size_t base = x * channels;
      const unsigned first = sample(row, depth, base);
      pixels[3] = 255;
      if (color == 3) {
        const unsigned index = depth == 16 ? first >> 8 : first;
        if (index * 3 + 2 < image->palette.size) memcpy(pixels, palette + index * 3, 3);
        else memset(pixels, 0, 3);
        if (index < image->alpha.size) pixels[3] = alpha[index];
      } else if (color == 0 || color == 4) {
        pixels[0] = pixels[1] = pixels[2] = scale(first, depth);
        if (color == 4) pixels[3] = scale(sample(row, depth, base + 1), depth);
        else if ((int)first == gray_key) pixels[3] = 0;
      } else {
        const unsigned green = sample(row, depth, base + 1);
        const unsigned blue = sample(row, depth, base + 2);
        pixels[0] = scale(first, depth);
        pixels[1] = scale(green, depth);
        pixels[2] = scale(blue, depth);
        if (color == 6) pixels[3] = scale(sample(row, depth, base + 3), depth);
        else if (rgb_key && first == key_r && green == key_g && blue == key_b) pixels[3] = 0;
      }
    }
  }
}

datamunge_status datamunge_cad_png_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t)) {
  if (!width || !height || !pixels || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PNG: missing input or output storage");
  if (size < sizeof(signature) || memcmp(data, signature, sizeof(signature)) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a PNG file");

  png_image image = {0};
  datamunge_text_buffer idat = {0};
  datamunge_cad_DeflateBuffer inflated = {0};
  size_t row_bytes = 0, bpp = 0;
  datamunge_status status = parse_chunks(data, size, &image, &idat);
  if (status == DATAMUNGE_OK) status = layout(&image, &row_bytes, &bpp);
  if (status == DATAMUNGE_OK) {
    status = datamunge_cad_inflate_zlib((const unsigned char*)idat.data, idat.size, PTRDIFF_MAX, &inflated);
    if (status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_INVALID_ARGUMENT)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                               "PNG: failed to decompress IDAT (corrupt or unsupported zlib stream)");
  }
  datamunge_text_buffer_free(&idat);
  if (status == DATAMUNGE_OK) status = unfilter(inflated, row_bytes, bpp, (size_t)image.height);
  if (status == DATAMUNGE_OK) {
    if (!allocate) allocate = datamunge_alloc;
    unsigned char* out = allocate((size_t)image.width * (size_t)image.height * 4);
    if (out) {
      paint(&image, inflated.data, row_bytes, out);
      *width = image.width;
      *height = image.height;
      *pixels = out;
    } else {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "PNG: out of memory");
    }
  }
  datamunge_free(inflated.data);
  return status;
}

/** @brief Maps encoder channel counts 1 through 4 to PNG color types. */
static const unsigned char channel_colors[] = {0, 4, 2, 6};

/** @brief Scores a filter residual by the magnitude of its signed byte. */
static unsigned residual_cost(int residual) {
  const unsigned value = (unsigned char)residual;
  return value < 128 ? value : 256u - value;
}

/** @brief Emits the smallest signed-byte score among the five row filters. */
static void filter_row(const unsigned char* row, const unsigned char* prior, size_t bytes,
                        size_t bpp, unsigned char* output) {
  uint64_t scores[5] = {0};
  for (size_t x = 0; x < bytes; ++x) {
    const int value = row[x];
    const int left = x >= bpp ? row[x - bpp] : 0;
    const int up = prior ? prior[x] : 0;
    const int corner = prior && x >= bpp ? prior[x - bpp] : 0;
    scores[0] += residual_cost(value);
    scores[1] += residual_cost(value - left);
    scores[2] += residual_cost(value - up);
    scores[3] += residual_cost(value - (left + up) / 2);
    scores[4] += residual_cost(value - paeth(left, up, corner));
  }
  unsigned best = 0;
  for (unsigned filter = 1; filter <= 4; ++filter) {
    if (scores[filter] < scores[best]) best = filter;
  }
  *output++ = (unsigned char)best;
  if (best == 0) {
    memcpy(output, row, bytes);
    return;
  }
  for (size_t x = 0; x < bytes; ++x) {
    const int left = x >= bpp ? row[x - bpp] : 0;
    const int up = prior ? prior[x] : 0;
    const int corner = prior && x >= bpp ? prior[x - bpp] : 0;
    output[x] = (unsigned char)(row[x] - predict(best, left, up, corner));
  }
}

datamunge_status datamunge_cad_png_encode_data(int width, int height, int channels,
    const unsigned char* pixels, int stride, datamunge_cad_PngBuffer* out) {
  if (!out || !pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || stride < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PNG: invalid image for encoding");
  const size_t h = (size_t)height, step = (size_t)stride;
  if ((size_t)width > (SIZE_MAX - 1) / (size_t)channels)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG: image data is too large");
  const size_t bytes = (size_t)width * (size_t)channels;
  if (h > SIZE_MAX / (bytes + 1) ||
      (h > 1 && step > (SIZE_MAX - bytes) / (h - 1)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG: image data is too large");

  const size_t filtered_size = h * (bytes + 1);
  unsigned char* filtered = datamunge_alloc(filtered_size);
  if (!filtered) return datamunge_error(DATAMUNGE_NO_MEMORY, "PNG: out of memory");
  const unsigned char* prior = NULL;
  for (size_t y = 0; y < h; ++y) {
    const unsigned char* row = pixels + y * step;
    filter_row(row, prior, bytes, (size_t)channels, filtered + y * (bytes + 1));
    prior = row;
  }

  datamunge_cad_DeflateBuffer compressed = {0};
  const datamunge_status status = datamunge_cad_deflate_zlib(filtered, filtered_size, &compressed);
  datamunge_free(filtered);
  if (status == DATAMUNGE_OK) *out = (datamunge_cad_PngBuffer){compressed.data, compressed.size};
  else datamunge_free(compressed.data);
  return status;
}

/** @brief Writes a complete PNG chunk and returns the next output location. */
static unsigned char* write_chunk(unsigned char* out, const char type[4],
                                  const unsigned char* data, size_t size) {
  write_u32(out, (uint32_t)size);
  memcpy(out + 4, type, 4);
  if (size) memcpy(out + 8, data, size);
  write_u32(out + 8 + size, datamunge_image_crc32_update(0, out + 4, size + 4));
  return out + 12 + size;
}

datamunge_status datamunge_cad_png_encode(int width, int height, int channels,
    const unsigned char* pixels, int stride, datamunge_cad_PngBuffer* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PNG: missing output storage");
  datamunge_cad_PngBuffer compressed = {0};
  DATAMUNGE_TRY(datamunge_cad_png_encode_data(width, height, channels, pixels, stride, &compressed));
  unsigned char ihdr[13] = {0};
  const size_t overhead = sizeof(signature) + sizeof(ihdr) + 3 * 12;
  if (compressed.size > UINT32_MAX || compressed.size > SIZE_MAX - overhead) {
    datamunge_free(compressed.data);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG: IDAT chunk is too large");
  }

  const size_t size = overhead + compressed.size;
  unsigned char* png = datamunge_alloc(size);
  if (!png) {
    datamunge_free(compressed.data);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "PNG: out of memory");
  }
  write_u32(ihdr, (uint32_t)width);
  write_u32(ihdr + 4, (uint32_t)height);
  ihdr[8] = 8;
  ihdr[9] = channel_colors[channels - 1];
  memcpy(png, signature, sizeof(signature));
  unsigned char* next = write_chunk(png + sizeof(signature), "IHDR", ihdr, sizeof(ihdr));
  next = write_chunk(next, "IDAT", compressed.data, compressed.size);
  write_chunk(next, "IEND", NULL, 0);
  datamunge_free(compressed.data);
  *out = (datamunge_cad_PngBuffer){png, size};
  return DATAMUNGE_OK;
}
