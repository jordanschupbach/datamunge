/** @file netpbm.c
 *  @brief Netpbm P4/P5/P6 reader and writer (netpbm.h).
 *
 *  The reader keeps the C++ std::istream semantics: reaching end of file fails every later
 *  peek, get and read. Integer tokens parse as std::stoi (strtol base 10 of a prefix; no
 *  digits or a value outside int fails). */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/image/netpbm.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief An input stream with the istream eof/fail states. */
typedef struct pnm_in {
  FILE* f;   /**< The file. */
  int   eof; /**< End of file seen. */
  int   bad; /**< Failed (every later operation fails). */
} pnm_in;

static int pnm_peek(pnm_in* in) {
  int c;
  if (in->eof || in->bad) {
    in->bad = 1;
    return EOF;
  }
  c = getc(in->f);
  if (c == EOF) {
    in->eof = 1;
    return EOF;
  }
  ungetc(c, in->f);
  return c;
}

static int pnm_get(pnm_in* in) {
  int c;
  if (in->eof || in->bad) {
    in->bad = 1;
    return EOF;
  }
  c = getc(in->f);
  if (c == EOF) in->eof = in->bad = 1;
  return c;
}

/** @brief Reads exactly @p n bytes; returns whether the stream is still good. */
static int pnm_read(pnm_in* in, uint8_t* out, size_t n) {
  if (in->eof || in->bad) {
    in->bad = 1;
    return 0;
  }
  if (fread(out, 1, n, in->f) != n) in->eof = in->bad = 1;
  return !in->bad;
}

static void pnm_skip(pnm_in* in) {
  int c;
  while ((c = pnm_peek(in)) != EOF) {
    if (isspace(c)) {
      pnm_get(in);
      continue;
    }
    if (c == '#') {
      while ((c = pnm_get(in)) != EOF && c != '\n') {
      }
      continue;
    }
    break;
  }
}

/** @brief Reads one token into a text buffer (taken into *out, NUL-terminated). */
static datamunge_status pnm_token(pnm_in* in, char** out, size_t* length) {
  datamunge_text_buffer buf;
  int                   c;
  char                  ch;
  size_t                size = 0;
  memset(&buf, 0, sizeof buf);
  *out = NULL;
  pnm_skip(in);
  while ((c = pnm_peek(in)) != EOF && !isspace(c)) {
    ch = (char)pnm_get(in);
    datamunge_text_append(&buf, datamunge_text_n(&ch, 1));
    ++size;
  }
  if (size == 0) {
    datamunge_text_buffer_free(&buf);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: unexpected end of file while reading header");
  }
  *length = size;
  return datamunge_text_take(&buf, out);
}

/** @brief The closing quote of a token in a message: none when the token holds a NUL byte (the
 *         C++ message was a std::string whose what() ended at that byte). */
static const char* pnm_quote(const char* token, size_t length) {
  return memchr(token, 0, length) ? "" : "'";
}

static datamunge_status pnm_int(pnm_in* in, int* out) {
  char*            token = NULL;
  char*            end   = NULL;
  long             v;
  int              saved;
  size_t           length = 0;
  DATAMUNGE_TRY(pnm_token(in, &token, &length));
  saved = errno;
  errno = 0;
  v     = strtol(token, &end, 10);
  if (end == token || errno == ERANGE || v < INT_MIN || v > INT_MAX) {
    const datamunge_status s =
        datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: expected an integer in the header, got '%s%s", token,
                        pnm_quote(token, length));
    errno = saved ? saved : errno;
    datamunge_free(token);
    return s;
  }
  if (errno == 0) errno = saved;
  datamunge_free(token);
  *out = (int)v;
  return DATAMUNGE_OK;
}

static datamunge_status pnm_magic(pnm_in* in, const char* expected) {
  char*  magic  = NULL;
  size_t length = 0;
  DATAMUNGE_TRY(pnm_token(in, &magic, &length));
  if (length != strlen(expected) || memcmp(magic, expected, length) != 0) {
    const datamunge_status s =
        datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: expected magic number '%s', got '%s%s", expected, magic,
                        pnm_quote(magic, length));
    datamunge_free(magic);
    return s;
  }
  datamunge_free(magic);
  return DATAMUNGE_OK;
}

static datamunge_status pnm_dimensions(pnm_in* in, int* width, int* height) {
  DATAMUNGE_TRY(pnm_int(in, width));
  DATAMUNGE_TRY(pnm_int(in, height));
  if (*width <= 0 || *height <= 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: width and height must be positive");
  return DATAMUNGE_OK;
}

/** @brief Shared P5/P6 reader (@p channels 1 or 3). */
static datamunge_status pnm_read_bytes(const char* path, const char* magic, const char* who, size_t channels,
                                       uint8_t** data, int* width, int* height) {
  pnm_in           in;
  int              w = 0, h = 0, maxval = 0;
  size_t           size;
  uint8_t*         img;
  datamunge_status s;
  *data   = NULL;
  *width  = 0;
  *height = 0;
  in.f    = fopen(path, "rb");
  in.eof = in.bad = 0;
  if (!in.f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: cannot open '%s' for reading", path);
  s = pnm_magic(&in, magic);
  if (s == DATAMUNGE_OK) s = pnm_dimensions(&in, &w, &h);
  if (s == DATAMUNGE_OK) s = pnm_int(&in, &maxval);
  if (s == DATAMUNGE_OK && (maxval <= 0 || maxval > 255))
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: only 8-bit (maxval <= 255) files are supported", who);
  if (s != DATAMUNGE_OK) {
    fclose(in.f);
    return s;
  }
  pnm_get(&in);
  size = (size_t)w * (size_t)h * channels;
  img  = (uint8_t*)datamunge_alloc(size);
  if (!img) {
    fclose(in.f);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", who);
  }
  if (!pnm_read(&in, img, size)) {
    fclose(in.f);
    datamunge_free(img);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: truncated pixel data in '%s'", who, path);
  }
  fclose(in.f);
  *data   = img;
  *width  = w;
  *height = h;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_read_ppm(const char* path, uint8_t** data, int* width, int* height) {
  return pnm_read_bytes(path, "P6", "read_ppm", 3, data, width, height);
}

datamunge_status datamunge_image_read_pgm(const char* path, uint8_t** data, int* width, int* height) {
  return pnm_read_bytes(path, "P5", "read_pgm", 1, data, width, height);
}

datamunge_status datamunge_image_read_pbm(const char* path, uint8_t** data, int* width, int* height) {
  pnm_in           in;
  int              w = 0, h = 0, x, y;
  size_t           bytes_per_row;
  uint8_t *        raster, *img;
  datamunge_status s;
  *data   = NULL;
  *width  = 0;
  *height = 0;
  in.f    = fopen(path, "rb");
  in.eof = in.bad = 0;
  if (!in.f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: cannot open '%s' for reading", path);
  s = pnm_magic(&in, "P4");
  if (s == DATAMUNGE_OK) s = pnm_dimensions(&in, &w, &h);
  if (s != DATAMUNGE_OK) {
    fclose(in.f);
    return s;
  }
  pnm_get(&in);
  bytes_per_row = ((size_t)w + 7) / 8;
  raster        = (uint8_t*)datamunge_alloc(bytes_per_row * (size_t)h);
  if (!raster) {
    fclose(in.f);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "read_pbm: out of memory");
  }
  if (!pnm_read(&in, raster, bytes_per_row * (size_t)h)) {
    fclose(in.f);
    datamunge_free(raster);
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_pbm: truncated pixel data in '%s'", path);
  }
  fclose(in.f);
  img = (uint8_t*)datamunge_alloc((size_t)w * (size_t)h);
  if (!img) {
    datamunge_free(raster);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "read_pbm: out of memory");
  }
  for (y = 0; y < h; ++y)
    for (x = 0; x < w; ++x) {
      const unsigned char byte = raster[(size_t)y * bytes_per_row + (size_t)x / 8];
      img[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)(((byte >> (7 - (x % 8))) & 1) ? 0 : 255);
    }
  datamunge_free(raster);
  *data   = img;
  *width  = w;
  *height = h;
  return DATAMUNGE_OK;
}

/** @brief Writes "<magic>\n<w> <h>\n<tail>" and @p size bytes; checks the stream before closing. */
static datamunge_status pnm_write(const char* path, const char* who, const char* magic, int w, int h,
                                  const char* tail, const uint8_t* bytes, size_t size) {
  FILE*            f = fopen(path, "wb");
  datamunge_status s = DATAMUNGE_OK;
  if (!f) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "netpbm: cannot open '%s' for writing", path);
  fprintf(f, "%s\n%d %d\n%s", magic, w, h, tail);
  if (size) fwrite(bytes, 1, size, f);
  if (ferror(f)) s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: I/O error while writing '%s'", who, path);
  fclose(f);
  return s;
}

/** @brief The image converted to @p mode (1 grey or 3 RGB) when it is not already. */
static datamunge_status pnm_convert(datamunge_image_ImageRef img, int mode, int always, uint8_t** owned,
                                    const uint8_t** bytes) {
  const size_t n = (size_t)img.width * (size_t)img.height;
  *owned         = NULL;
  *bytes         = img.data;
  if ((img.mode == mode && !always) || n == 0) return DATAMUNGE_OK;
  *owned = (uint8_t*)datamunge_alloc(n * (size_t)mode);
  if (!*owned) return datamunge_error(DATAMUNGE_NO_MEMORY, "netpbm: out of memory");
  {
    const datamunge_status s =
        mode == 3 ? datamunge_image_to_rgb(img, *owned) : datamunge_image_to_grayscale(img, *owned);
    if (s != DATAMUNGE_OK) {
      datamunge_free(*owned);
      *owned = NULL;
      return s;
    }
  }
  *bytes = *owned;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_write_ppm(datamunge_image_ImageRef img, const char* path) {
  uint8_t*         owned;
  const uint8_t*   bytes;
  datamunge_status s;
  DATAMUNGE_TRY(pnm_convert(img, 3, 0, &owned, &bytes));
  s = pnm_write(path, "write_ppm", "P6", img.width, img.height, "255\n", bytes,
                (size_t)img.width * (size_t)img.height * 3);
  datamunge_free(owned);
  return s;
}

datamunge_status datamunge_image_write_pgm(datamunge_image_ImageRef img, const char* path) {
  uint8_t*         owned;
  const uint8_t*   bytes;
  datamunge_status s;
  DATAMUNGE_TRY(pnm_convert(img, 1, 0, &owned, &bytes));
  s = pnm_write(path, "write_pgm", "P5", img.width, img.height, "255\n", bytes,
                (size_t)img.width * (size_t)img.height);
  datamunge_free(owned);
  return s;
}

datamunge_status datamunge_image_write_pbm(datamunge_image_ImageRef img, const char* path, uint8_t threshold) {
  uint8_t*         owned;
  const uint8_t*   gray;
  uint8_t*         raster;
  const size_t     bytes_per_row = ((size_t)img.width + 7) / 8;
  const size_t     size          = bytes_per_row * (size_t)img.height;
  int              x, y;
  datamunge_status s;
  DATAMUNGE_TRY(pnm_convert(img, 1, 1, &owned, &gray));
  raster = (uint8_t*)datamunge_calloc(size ? size : 1, 1);
  if (!raster) {
    datamunge_free(owned);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "write_pbm: out of memory");
  }
  for (y = 0; y < img.height; ++y)
    for (x = 0; x < img.width; ++x)
      if (gray[(size_t)y * (size_t)img.width + (size_t)x] < threshold)
        raster[(size_t)y * bytes_per_row + (size_t)x / 8] |= (unsigned char)(1u << (7 - (x % 8)));
  s = pnm_write(path, "write_pbm", "P4", img.width, img.height, "", raster, size);
  datamunge_free(raster);
  datamunge_free(owned);
  return s;
}
