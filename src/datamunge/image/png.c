/** @file png.c
 *  @brief PNG reader and writer (png.h), from the PNG specification (ISO/IEC 15948): chunk
 *         framing with CRC-32, zlib-compressed scanlines, and the five scanline filters. */
#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/image.h>
#include <datamunge/image/png.h>
#include <datamunge/image/zlib_codec.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned char png_signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};

/** @brief Reads a big-endian u32. */
static datamunge_status png_read_u32be(FILE* f, uint32_t* out) {
  unsigned char b[4];
  if (fread(b, 1, 4, f) != 4) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: unexpected end of file");
  *out = ((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3];
  return DATAMUNGE_OK;
}

/** @brief CRC-32 over a chunk's type and data. */
static uint32_t png_crc32(const char type[4], const unsigned char* data, size_t size) {
  uint32_t crc = datamunge_image_crc32_update(0, (const unsigned char*)type, 4);
  if (size > 0) crc = datamunge_image_crc32_update(crc, data, size);
  return crc;
}

/** @brief A chunk read from a file (data library-allocated). */
typedef struct png_chunk {
  char           type[4]; /**< Chunk type. */
  unsigned char* data;    /**< Chunk data. */
  size_t         size;    /**< Its size. */
} png_chunk;

/** @brief Reads one chunk (length, type, data, CRC) and checks its CRC. */
static datamunge_status png_read_chunk(FILE* f, png_chunk* chunk) {
  uint32_t         length = 0, expected_crc = 0;
  datamunge_status status;
  chunk->data = NULL;
  chunk->size = 0;
  DATAMUNGE_TRY(png_read_u32be(f, &length));
  if (fread(chunk->type, 1, 4, f) != 4) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: truncated chunk header");
  chunk->data = (unsigned char*)datamunge_alloc(length);
  if (!chunk->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_png: out of memory");
  chunk->size = length;
  if (length > 0 && fread(chunk->data, 1, length, f) != length) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: truncated chunk data");
    goto fail;
  }
  if ((status = png_read_u32be(f, &expected_crc)) != DATAMUNGE_OK) goto fail;
  if (expected_crc != png_crc32(chunk->type, chunk->data, chunk->size)) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: chunk CRC mismatch (corrupt file)");
    goto fail;
  }
  return DATAMUNGE_OK;

fail:
  datamunge_free(chunk->data);
  chunk->data = NULL;
  return status;
}

/** @brief The Paeth predictor of left @p a, up @p b and upper-left @p c. */
static uint8_t png_paeth(int a, int b, int c) {
  const int p  = a + b - c;
  const int pa = abs(p - a);
  const int pb = abs(p - b);
  const int pc = abs(p - c);
  if (pa <= pb && pa <= pc) return (uint8_t)a;
  if (pb <= pc) return (uint8_t)b;
  return (uint8_t)c;
}

/** @brief Big-endian u32 at @p p. */
static uint32_t png_u32(const unsigned char* p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

datamunge_status datamunge_image_read_png(const char* path, uint8_t** data, int* width_out, int* height_out,
                                          int* mode_out) {
  FILE*            f;
  unsigned char    signature[8];
  png_chunk        ihdr = {{0, 0, 0, 0}, NULL, 0}, chunk;
  uint32_t         width, height, y;
  uint8_t          bit_depth, color_type;
  int              mode, seen_iend = 0;
  size_t           bpp, stride, raw_size, image_size, x, raw_pos, compressed_size = 0, compressed_cap = 0;
  unsigned char*   compressed = NULL;
  unsigned char*   raw        = NULL;
  unsigned char*   prior_row  = NULL;
  unsigned char*   current_row = NULL;
  uint8_t*         img        = NULL;
  datamunge_status status     = DATAMUNGE_OK;

  *data       = NULL;
  *width_out  = 0;
  *height_out = 0;
  *mode_out   = 0;
  f = fopen(path, "rb");
  if (!f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: cannot open '%s' for reading", path);

  if (fread(signature, 1, 8, f) != 8 || memcmp(signature, png_signature, 8) != 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: not a PNG file (bad signature) in '%s'", path);
    goto done;
  }

  if ((status = png_read_chunk(f, &ihdr)) != DATAMUNGE_OK) goto done;
  if (memcmp(ihdr.type, "IHDR", 4) != 0 || ihdr.size != 13) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: missing or malformed IHDR chunk in '%s'", path);
    goto done;
  }
  width      = png_u32(ihdr.data);
  height     = png_u32(ihdr.data + 4);
  bit_depth  = ihdr.data[8];
  color_type = ihdr.data[9];
  if (width == 0 || height == 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: invalid dimensions in '%s'", path);
    goto done;
  }
  if (bit_depth != 8) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: only 8-bit depth PNGs are supported (got bit depth %d)",
                             (int)bit_depth);
    goto done;
  }
  if (ihdr.data[10] != 0 || ihdr.data[11] != 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: unsupported PNG compression/filter method");
    goto done;
  }
  if (ihdr.data[12] != 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: Adam7-interlaced PNGs are not supported");
    goto done;
  }
  switch (color_type) {
    case 0: mode = DATAMUNGE_IMAGE_GRAYSCALE; break;
    case 2: mode = DATAMUNGE_IMAGE_RGB; break;
    case 4: mode = DATAMUNGE_IMAGE_GRAYSCALE_ALPHA; break;
    case 6: mode = DATAMUNGE_IMAGE_RGBA; break;
    default:
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                               "read_png: unsupported PNG color type (%d); only grayscale/RGB/RGBA/grayscale+alpha "
                               "(color types 0/2/4/6) are supported, not indexed-color",
                               (int)color_type);
      goto done;
  }
  bpp = (size_t)datamunge_image_channel_count(mode);

  while (!seen_iend) {
    if ((status = png_read_chunk(f, &chunk)) != DATAMUNGE_OK) goto done;
    if (memcmp(chunk.type, "IDAT", 4) == 0) {
      if (chunk.size > compressed_cap - compressed_size) {
        size_t         want = compressed_cap * 2;
        unsigned char* p;
        if (want < compressed_size + chunk.size) want = compressed_size + chunk.size;
        p = (unsigned char*)datamunge_realloc(compressed, want);
        if (!p) {
          datamunge_free(chunk.data);
          status = datamunge_error(DATAMUNGE_NO_MEMORY, "read_png: out of memory");
          goto done;
        }
        compressed     = p;
        compressed_cap = want;
      }
      if (chunk.size > 0) memcpy(compressed + compressed_size, chunk.data, chunk.size);
      compressed_size += chunk.size;
    } else if (memcmp(chunk.type, "IEND", 4) == 0) {
      seen_iend = 1;
    }
    /* Ancillary/unused chunks (PLTE for non-palette files, tEXt, gAMA, etc.) are ignored. */
    datamunge_free(chunk.data);
  }
  if (compressed_size == 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: no IDAT data in '%s'", path);
    goto done;
  }

  stride   = (size_t)width * bpp;
  raw_size = (stride + 1) * (size_t)height; /* wraps like the C++ original for absurd sizes */
  if (raw_size > (size_t)PTRDIFF_MAX) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
    goto done;
  }
  raw = (unsigned char*)datamunge_alloc(raw_size);
  if (!raw) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "read_png: out of memory");
    goto done;
  }
  status = datamunge_image_zlib_decompress(compressed, compressed_size, raw, raw_size);
  if (status == DATAMUNGE_RUNTIME_ERROR) {
    char inner[4096];
    snprintf(inner, sizeof inner, "%s", datamunge_last_error());
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: failed to decompress IDAT stream in '%s' (%s)", path,
                             inner);
  }
  if (status != DATAMUNGE_OK) goto done;

  if ((status = datamunge_image_buffer_size((int)width, (int)height, mode, &image_size)) != DATAMUNGE_OK) goto done;
  /* A width * height * channels or (stride + 1) * height past SIZE_MAX (undefined behaviour
   * in the C++ original) is refused here. */
  if (stride > (SIZE_MAX - 1) / height || image_size / height != stride) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "read_png: image dimensions overflow");
    goto done;
  }
  img         = (uint8_t*)datamunge_alloc(image_size);
  prior_row   = (unsigned char*)datamunge_calloc(stride, 1);
  current_row = (unsigned char*)datamunge_alloc(stride);
  if (!img || !prior_row || !current_row) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "read_png: out of memory");
    goto done;
  }

  raw_pos = 0;
  for (y = 0; y < height; ++y) {
    const uint8_t  filter_type = raw[raw_pos++];
    unsigned char* swap;
    if (filter_type > 4) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_png: invalid scanline filter type (%d)", (int)filter_type);
      goto done;
    }
    for (x = 0; x < stride; ++x) {
      const uint8_t filtered = raw[raw_pos + x];
      const int     a        = x >= bpp ? current_row[x - bpp] : 0; /* left */
      const int     b        = prior_row[x];                        /* up */
      const int     c        = x >= bpp ? prior_row[x - bpp] : 0;   /* upper-left */
      uint8_t       value    = 0;
      switch (filter_type) {
        case 0: value = filtered; break;
        case 1: value = (uint8_t)(filtered + a); break;
        case 2: value = (uint8_t)(filtered + b); break;
        case 3: value = (uint8_t)(filtered + ((a + b) / 2)); break;
        default: value = (uint8_t)(filtered + png_paeth(a, b, c)); break;
      }
      current_row[x] = value;
    }
    raw_pos += stride;
    memcpy(img + (size_t)y * stride, current_row, stride);
    swap        = prior_row;
    prior_row   = current_row;
    current_row = swap;
  }

  *data       = img;
  img         = NULL;
  *width_out  = (int)width;
  *height_out = (int)height;
  *mode_out   = mode;

done:
  fclose(f);
  datamunge_free(ihdr.data);
  datamunge_free(compressed);
  datamunge_free(raw);
  datamunge_free(prior_row);
  datamunge_free(current_row);
  datamunge_free(img);
  return status;
}

/** @brief Writes a big-endian u32. */
static void png_put_u32be(FILE* f, uint32_t v) {
  const unsigned char b[4] = {(unsigned char)((v >> 24) & 0xFF), (unsigned char)((v >> 16) & 0xFF),
                              (unsigned char)((v >> 8) & 0xFF), (unsigned char)(v & 0xFF)};
  fwrite(b, 1, 4, f);
}

/** @brief Writes one chunk: length, type, data, CRC. */
static void png_write_chunk(FILE* f, const char type[4], const unsigned char* data, size_t size) {
  png_put_u32be(f, (uint32_t)size);
  fwrite(type, 1, 4, f);
  if (size > 0) fwrite(data, 1, size, f);
  png_put_u32be(f, png_crc32(type, data, size));
}

datamunge_status datamunge_image_write_png(datamunge_image_ImageRef img, const char* path) {
  size_t           stride, row_size, y;
  unsigned char*   raw        = NULL;
  unsigned char*   compressed = NULL;
  size_t           compressed_size = 0;
  unsigned char    ihdr[13];
  int              color_type;
  FILE*            f;
  datamunge_status status = DATAMUNGE_OK;

  if (img.width <= 0 || img.height <= 0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "write_png: image must be non-empty");
  }
  stride   = (size_t)img.width * (size_t)datamunge_image_channel_count(img.mode);
  row_size = stride + 1;
  raw      = (unsigned char*)datamunge_alloc(row_size * (size_t)img.height);
  if (!raw) return datamunge_error(DATAMUNGE_NO_MEMORY, "write_png: out of memory");
  for (y = 0; y < (size_t)img.height; ++y) {
    raw[y * row_size] = 0; /* filter type: None */
    memcpy(raw + y * row_size + 1, img.data + y * stride, stride);
  }
  status = datamunge_image_zlib_compress(raw, row_size * (size_t)img.height, 6, &compressed, &compressed_size);
  datamunge_free(raw);
  if (status != DATAMUNGE_OK) return status;

  f = fopen(path, "wb");
  if (!f) {
    datamunge_free(compressed);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "write_png: cannot open '%s' for writing", path);
  }
  fwrite(png_signature, 1, 8, f);

  switch (img.mode) {
    case DATAMUNGE_IMAGE_GRAYSCALE: color_type = 0; break;
    case DATAMUNGE_IMAGE_RGB: color_type = 2; break;
    case DATAMUNGE_IMAGE_GRAYSCALE_ALPHA: color_type = 4; break;
    case DATAMUNGE_IMAGE_RGBA: color_type = 6; break;
    default:
      status = datamunge_error(DATAMUNGE_LOGIC_ERROR, "write_png: unreachable mode");
      goto done;
  }
  ihdr[0]  = (unsigned char)(((uint32_t)img.width >> 24) & 0xFF);
  ihdr[1]  = (unsigned char)(((uint32_t)img.width >> 16) & 0xFF);
  ihdr[2]  = (unsigned char)(((uint32_t)img.width >> 8) & 0xFF);
  ihdr[3]  = (unsigned char)((uint32_t)img.width & 0xFF);
  ihdr[4]  = (unsigned char)(((uint32_t)img.height >> 24) & 0xFF);
  ihdr[5]  = (unsigned char)(((uint32_t)img.height >> 16) & 0xFF);
  ihdr[6]  = (unsigned char)(((uint32_t)img.height >> 8) & 0xFF);
  ihdr[7]  = (unsigned char)((uint32_t)img.height & 0xFF);
  ihdr[8]  = 8; /* bit depth */
  ihdr[9]  = (unsigned char)color_type;
  ihdr[10] = 0; /* compression method */
  ihdr[11] = 0; /* filter method */
  ihdr[12] = 0; /* interlace method */

  png_write_chunk(f, "IHDR", ihdr, 13);
  png_write_chunk(f, "IDAT", compressed, compressed_size);
  png_write_chunk(f, "IEND", NULL, 0);
  if (ferror(f)) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "write_png: I/O error while writing '%s'", path);

done:
  fclose(f);
  datamunge_free(compressed);
  return status;
}
