/** @file bmp.c
 *  @brief BMP reader and writer (bmp.h).
 *
 *  The reader keeps the C++ std::istream semantics: a short read fails the stream, and every
 *  later read and seek of a failed stream does nothing (header fields then read as 0). */
#include <datamunge/base/alloc.h>
#include <datamunge/image/bmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief A read stream that stays failed after its first short read. */
typedef struct bmp_in {
  FILE* f;      /**< The file. */
  int   failed; /**< Whether a read came up short. */
} bmp_in;

/** @brief Reads @p n bytes (zeros once the stream has failed). */
static int bmp_read(bmp_in* in, unsigned char* b, size_t n) {
  if (in->failed) {
    memset(b, 0, n);
    return 0;
  }
  if (fread(b, 1, n, in->f) != n) in->failed = 1;
  return !in->failed;
}

static uint16_t bmp_u16(bmp_in* in) {
  unsigned char b[2] = {0, 0};
  bmp_read(in, b, 2);
  return (uint16_t)(b[0] | (b[1] << 8));
}

static uint32_t bmp_u32(bmp_in* in) {
  unsigned char b[4] = {0, 0, 0, 0};
  bmp_read(in, b, 4);
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

/** @brief Seeks (no-op on a failed stream). */
static void bmp_seek(bmp_in* in, long offset, int whence) {
  if (in->failed) return;
  if (fseek(in->f, offset, whence) != 0) in->failed = 1;
}

/** @brief Row size rounded up to 4 bytes. */
static size_t bmp_row_stride(int width, int bytes_per_pixel) {
  return ((size_t)width * (size_t)bytes_per_pixel + 3) & ~(size_t)3;
}

datamunge_status datamunge_image_read_bmp(const char* path, uint8_t** data, int* width, int* height) {
  bmp_in                in;
  unsigned char         magic[2] = {0, 0};
  uint32_t              pixel_offset, dib_header_size, compression, colors_used, i;
  int32_t               raw_width, raw_height;
  uint16_t              bpp;
  int                   w, h, top_down, bytes_per_pixel, file_row, x;
  size_t                stride;
  datamunge_image_Pixel palette[256];
  unsigned char*        row = NULL;
  uint8_t*              img = NULL;
  datamunge_status      status = DATAMUNGE_OK;

  *data   = NULL;
  *width  = 0;
  *height = 0;
  in.f      = fopen(path, "rb");
  in.failed = 0;
  if (!in.f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: cannot open '%s' for reading", path);

  bmp_read(&in, magic, 2);
  if (magic[0] != 'B' || magic[1] != 'M') {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: not a BMP file (bad magic) in '%s'", path);
    goto done;
  }
  bmp_u32(&in); /* file size */
  bmp_u16(&in); /* reserved1 */
  bmp_u16(&in); /* reserved2 */
  pixel_offset    = bmp_u32(&in);
  dib_header_size = bmp_u32(&in);
  if (dib_header_size < 40) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "read_bmp: unsupported (pre-BITMAPINFOHEADER) DIB header in '%s'", path);
    goto done;
  }
  raw_width  = (int32_t)bmp_u32(&in);
  raw_height = (int32_t)bmp_u32(&in);
  bmp_u16(&in); /* planes */
  bpp         = bmp_u16(&in);
  compression = bmp_u32(&in);
  bmp_u32(&in); /* image size */
  bmp_u32(&in); /* x pixels per metre */
  bmp_u32(&in); /* y pixels per metre */
  colors_used = bmp_u32(&in);
  bmp_u32(&in); /* colors important */
  if (dib_header_size > 40) bmp_seek(&in, (long)(dib_header_size - 40), SEEK_CUR);

  if (compression != 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: only uncompressed (BI_RGB) BMP files are supported");
    goto done;
  }
  if (raw_width <= 0) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: invalid width in '%s'", path);
    goto done;
  }
  w        = raw_width;
  h        = raw_height < 0 ? -raw_height : raw_height;
  top_down = raw_height < 0;

  for (i = 0; i < 256; ++i) {
    palette[i].r = palette[i].g = palette[i].b = 0;
    palette[i].a = 255;
  }
  if (bpp == 8) {
    if (colors_used == 0) colors_used = 256;
    /* Every entry is consumed; only the first 256 can be indexed by a byte. */
    for (i = 0; i < colors_used && !in.failed; ++i) {
      unsigned char bgra[4] = {0, 0, 0, 0};
      bmp_read(&in, bgra, 4);
      if (i < 256) {
        palette[i].r = bgra[2];
        palette[i].g = bgra[1];
        palette[i].b = bgra[0];
        palette[i].a = 255;
      }
    }
  } else if (bpp != 24 && bpp != 32) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: unsupported bit depth (%u) in '%s'", (unsigned)bpp,
                             path);
    goto done;
  }

  bmp_seek(&in, (long)pixel_offset, SEEK_SET);
  bytes_per_pixel = bpp == 8 ? 1 : bpp / 8;
  stride          = bmp_row_stride(w, bytes_per_pixel);
  row             = (unsigned char*)datamunge_alloc(stride);
  if (h > 0) img = (uint8_t*)datamunge_alloc((size_t)w * (size_t)h * 3);
  if (!row || (h > 0 && !img)) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "read_bmp: out of memory");
    goto done;
  }
  for (file_row = 0; file_row < h; ++file_row) {
    int y;
    if (!bmp_read(&in, row, stride)) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_bmp: truncated pixel data in '%s'", path);
      goto done;
    }
    y = top_down ? file_row : h - 1 - file_row;
    for (x = 0; x < w; ++x) {
      uint8_t* out = img + ((size_t)y * (size_t)w + (size_t)x) * 3;
      if (bpp == 8) {
        const datamunge_image_Pixel p = palette[row[x]];
        out[0] = p.r;
        out[1] = p.g;
        out[2] = p.b;
      } else {
        const size_t base = (size_t)x * (size_t)bytes_per_pixel;
        out[0]            = row[base + 2];
        out[1]            = row[base + 1];
        out[2]            = row[base];
      }
    }
  }
  *data   = img;
  *width  = w;
  *height = h;
  img     = NULL;

done:
  datamunge_free(row);
  datamunge_free(img);
  fclose(in.f);
  return status;
}

static void bmp_put_u16(FILE* f, uint16_t v) {
  const unsigned char b[2] = {(unsigned char)(v & 0xFF), (unsigned char)((v >> 8) & 0xFF)};
  fwrite(b, 1, 2, f);
}

static void bmp_put_u32(FILE* f, uint32_t v) {
  const unsigned char b[4] = {(unsigned char)(v & 0xFF), (unsigned char)((v >> 8) & 0xFF),
                              (unsigned char)((v >> 16) & 0xFF), (unsigned char)((v >> 24) & 0xFF)};
  fwrite(b, 1, 4, f);
}

datamunge_status datamunge_image_write_bmp(datamunge_image_ImageRef img, const char* path) {
  const size_t     n         = (size_t)img.width * (size_t)img.height;
  uint8_t*         converted = NULL;
  const uint8_t*   rgb       = img.data;
  unsigned char*   row       = NULL;
  size_t           stride;
  uint32_t         pixel_data_size, file_size;
  const uint32_t   pixel_offset = 14 + 40;
  FILE*            f;
  int              file_row, x;
  datamunge_status status = DATAMUNGE_OK;

  if (img.mode != DATAMUNGE_IMAGE_RGB && n > 0) {
    converted = (uint8_t*)datamunge_alloc(3 * n);
    if (!converted) return datamunge_error(DATAMUNGE_NO_MEMORY, "write_bmp: out of memory");
    status = datamunge_image_to_rgb(img, converted);
    if (status != DATAMUNGE_OK) {
      datamunge_free(converted);
      return status;
    }
    rgb = converted;
  }
  stride          = bmp_row_stride(img.width, 3);
  pixel_data_size = (uint32_t)(stride * (size_t)img.height);
  file_size       = pixel_offset + pixel_data_size;

  f = fopen(path, "wb");
  if (!f) {
    datamunge_free(converted);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "write_bmp: cannot open '%s' for writing", path);
  }
  row = (unsigned char*)datamunge_calloc(stride ? stride : 1, 1);
  if (!row) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "write_bmp: out of memory");
    goto done;
  }
  fwrite("BM", 1, 2, f);
  bmp_put_u32(f, file_size);
  bmp_put_u16(f, 0);
  bmp_put_u16(f, 0);
  bmp_put_u32(f, pixel_offset);
  bmp_put_u32(f, 40);
  bmp_put_u32(f, (uint32_t)img.width);
  bmp_put_u32(f, (uint32_t)img.height); /* positive: bottom-up rows */
  bmp_put_u16(f, 1);
  bmp_put_u16(f, 24);
  bmp_put_u32(f, 0);
  bmp_put_u32(f, pixel_data_size);
  bmp_put_u32(f, 2835);
  bmp_put_u32(f, 2835);
  bmp_put_u32(f, 0);
  bmp_put_u32(f, 0);
  for (file_row = 0; file_row < img.height; ++file_row) {
    const int y = img.height - 1 - file_row;
    for (x = 0; x < img.width; ++x) {
      const uint8_t* p     = rgb + ((size_t)y * (size_t)img.width + (size_t)x) * 3;
      row[(size_t)x * 3 + 0] = p[2];
      row[(size_t)x * 3 + 1] = p[1];
      row[(size_t)x * 3 + 2] = p[0];
    }
    fwrite(row, 1, stride, f);
  }
  if (ferror(f)) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "write_bmp: I/O error while writing '%s'", path);

done:
  fclose(f);
  datamunge_free(row);
  datamunge_free(converted);
  return status;
}
