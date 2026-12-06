/** @file raster_encode.c
 *  @brief Raster encoders that preserve the plot renderer's PNG and PDF layout.
 */
#include "raster_encode.h"

#include "../../cad/detail/deflate.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>
#include <datamunge/image/zlib_codec.h>
#include <datamunge/plot/units.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

/** @brief Reports the first invalid raster field or byte count. */
static datamunge_status check_raster(datamunge_plot_RasterView raster, datamunge_plot_RasterBytes* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing plot raster output");
  *out = (datamunge_plot_RasterBytes){0};
  if (!isfinite(raster.scale) || raster.scale <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot raster scale must be finite and positive");
  if (raster.width > SIZE_MAX / 3 || (raster.width && raster.height > SIZE_MAX / (3 * raster.width)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot raster is too large");
  if (raster.size != raster.width * raster.height * 3 || (raster.size && !raster.pixels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot raster byte count does not match RGB dimensions");
  return DATAMUNGE_OK;
}

/** @brief Writes a 32-bit big-endian value to four bytes. */
static void store_be32(uint8_t* out, uint32_t value) {
  out[0] = (uint8_t)(value >> 24);
  out[1] = (uint8_t)(value >> 16);
  out[2] = (uint8_t)(value >> 8);
  out[3] = (uint8_t)value;
}

/** @brief Adds a complete PNG chunk to preallocated output and returns the next position. */
static uint8_t* png_chunk(uint8_t* out, const char type[4], const uint8_t* data, size_t size) {
  store_be32(out, (uint32_t)size);
  memcpy(out + 4, type, 4);
  if (size) memcpy(out + 8, data, size);
  store_be32(out + 8 + size, datamunge_image_crc32_update(0, out + 4, 4 + size));
  return out + 12 + size;
}

/** @brief Builds IDAT contents from unfiltered scanlines using the smaller of the two legacy streams. */
static datamunge_status png_data(datamunge_plot_RasterView raster, datamunge_cad_DeflateBuffer* packed) {
  const size_t row = raster.width * 3;
  if (row == SIZE_MAX || raster.height > SIZE_MAX / (row + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG scanlines are too large");
  const size_t raw_size = raster.height * (row + 1);
  if (!raw_size) {
    /* The old plot writer emits just the stored stream's header and checksum
       for zero rows. Preserve those bytes for an empty legacy plot. */
    const uint8_t empty[] = {0x78, 0x01, 0x00, 0x00, 0x00, 0x01};
    packed->data = datamunge_alloc(sizeof(empty));
    if (!packed->data) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate PNG data");
    memcpy(packed->data, empty, sizeof(empty));
    packed->size = sizeof(empty);
    return DATAMUNGE_OK;
  }

  uint8_t* raw = datamunge_alloc(raw_size);
  if (!raw) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate PNG scanlines");
  for (size_t y = 0; y < raster.height; ++y) {
    uint8_t* dst = raw + y * (row + 1);
    dst[0] = 0;
    if (row) memcpy(dst + 1, raster.pixels + y * row, row);
  }

  datamunge_status status = datamunge_cad_deflate_zlib(raw, raw_size, packed);
  /* Level zero uses the original zlib framing and 65,535-byte blocks. We
     can compare lengths before allocating the stored stream. A tie picks stored. */
  const size_t framed = 6 + (1 + (raw_size - 1) / 65535) * 5;
  if (status == DATAMUNGE_OK && packed->size >= framed && packed->size - framed >= raw_size) {
    datamunge_free(packed->data);
    status = datamunge_image_zlib_compress(raw, raw_size, 0, &packed->data, &packed->size);
  }
  datamunge_free(raw);
  return status;
}

datamunge_status datamunge_plot_encode_raster_png(datamunge_plot_RasterView raster, datamunge_plot_RasterBytes* out) {
  DATAMUNGE_TRY(check_raster(raster, out));
  if (raster.width > UINT32_MAX || raster.height > UINT32_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG dimensions exceed 32 bits");
  uint32_t pixels_per_metre = 0;
  if (raster.scale != 1.0) {
    const double ppm = round(DATAMUNGE_PLOT_PIXELS_PER_INCH * raster.scale / 0.0254);
    if (ppm > UINT32_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG resolution exceeds 32 bits");
    pixels_per_metre = (uint32_t)ppm;
  }

  datamunge_cad_DeflateBuffer packed = {0};
  DATAMUNGE_TRY(png_data(raster, &packed));
  static const uint8_t signature[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  uint8_t header[13] = {0}, resolution[9] = {0};
  const size_t overhead = sizeof(signature) + sizeof(header) + 3 * 12
      + (raster.scale == 1.0 ? 0 : sizeof(resolution) + 12);
  if (packed.size > UINT32_MAX || packed.size > SIZE_MAX - overhead) {
    datamunge_free(packed.data);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PNG data chunk is too large");
  }
  const size_t size = packed.size + overhead;
  uint8_t* bytes = datamunge_alloc(size);
  if (!bytes) {
    datamunge_free(packed.data);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate PNG output");
  }

  memcpy(bytes, signature, sizeof(signature));
  store_be32(header, (uint32_t)raster.width);
  store_be32(header + 4, (uint32_t)raster.height);
  header[8] = 8;
  header[9] = 2;
  uint8_t* next = png_chunk(bytes + sizeof(signature), "IHDR", header, sizeof(header));
  if (raster.scale != 1.0) {
    store_be32(resolution, pixels_per_metre);
    store_be32(resolution + 4, pixels_per_metre);
    resolution[8] = 1;
    next = png_chunk(next, "pHYs", resolution, sizeof(resolution));
  }
  next = png_chunk(next, "IDAT", packed.data, packed.size);
  png_chunk(next, "IEND", NULL, 0);
  datamunge_free(packed.data);
  *out = (datamunge_plot_RasterBytes){bytes, size};
  return DATAMUNGE_OK;
}

/** @brief Converts a device extent to the renderer's nearest logical page extent. */
static bool page_extent(size_t pixels, double factor, size_t* points) {
  if (factor == 1.0) {
    *points = pixels;
    return true;
  }
  const double logical = round((double)pixels * factor);
  if (!isfinite(logical) || logical >= ldexp(1.0, (int)(sizeof(size_t) * CHAR_BIT))) return false;
  *points = logical < 1.0 ? 1 : (size_t)logical;
  return true;
}

/** @brief Bounded storage for constant PDF syntax and decimal fields. */
typedef struct PdfText {
  char data[1024]; /**< Room for either metadata section or the short drawing command. */
  size_t size;    /**< Bytes appended so far. */
  bool full;      /**< Set when an append would exceed the array. */
} PdfText;

/** @brief Adds literal syntax or a decimal field without copying a terminator. */
static void pdf_text(PdfText* text, const char* data, size_t size) {
  if (text->full || size > sizeof(text->data) - text->size) {
    text->full = true;
    return;
  }
  memcpy(text->data + text->size, data, size);
  text->size += size;
}

/** @brief Appends a literal PDF fragment at its compile-time byte length. */
#define PDF_LITERAL(text, literal) pdf_text(text, literal, sizeof(literal) - 1)

/** @brief Writes an ungrouped decimal PDF integer, padded with zeroes when required. */
static void pdf_number(PdfText* text, size_t number, size_t width) {
  char digits[sizeof(size_t) * CHAR_BIT];
  char* end = digits + sizeof(digits);
  char* pos = end;
  do {
    *--pos = (char)('0' + number % 10);
    number /= 10;
  } while (number);
  while ((size_t)(end - pos) < width) *--pos = '0';
  pdf_text(text, pos, (size_t)(end - pos));
}

/** @brief Writes the PDF prefix up to the start of the ASCIIHex image payload. */
static void pdf_prefix(PdfText* before, datamunge_plot_RasterView raster,
    size_t page_w, size_t page_h, size_t hex_size, size_t* offsets) {
  PDF_LITERAL(before, "%PDF-1.4\n");
  offsets[1] = before->size;
  PDF_LITERAL(before, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
  offsets[2] = before->size;
  PDF_LITERAL(before, "2 0 obj\n<< /Type /Pages /Count 1 /Kids [3 0 R] >>\nendobj\n");
  offsets[3] = before->size;
  PDF_LITERAL(before, "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ");
  pdf_number(before, page_w, 0);
  PDF_LITERAL(before, " ");
  pdf_number(before, page_h, 0);
  PDF_LITERAL(before, "] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n");
  offsets[4] = before->size;
  PDF_LITERAL(before, "4 0 obj\n<< /Type /XObject /Subtype /Image /Width ");
  pdf_number(before, raster.width, 0);
  PDF_LITERAL(before, " /Height ");
  pdf_number(before, raster.height, 0);
  PDF_LITERAL(before, " /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /ASCIIHexDecode /Length ");
  pdf_number(before, hex_size, 0);
  PDF_LITERAL(before, " >>\nstream\n");
}

/** @brief Adds the content stream and writes the xref using absolute byte offsets. */
static datamunge_status pdf_suffix(PdfText* after, size_t image_end, size_t page_w,
    size_t page_h, size_t* offsets) {
  PdfText content = {.size = 0, .full = false};
  PDF_LITERAL(&content, "q\n");
  pdf_number(&content, page_w, 0);
  PDF_LITERAL(&content, " 0 0 ");
  pdf_number(&content, page_h, 0);
  PDF_LITERAL(&content, " 0 0 cm\n/Im0 Do\nQ\n");
  if (content.full) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF page content is too large");

  PDF_LITERAL(after, "\nendstream\nendobj\n");
  if (image_end > SIZE_MAX - after->size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF image is too large");
  offsets[5] = image_end + after->size;
  PDF_LITERAL(after, "5 0 obj\n<< /Length ");
  pdf_number(after, content.size, 0);
  PDF_LITERAL(after, " >>\nstream\n");
  pdf_text(after, content.data, content.size);
  PDF_LITERAL(after, "endstream\nendobj\n");
  if (image_end > SIZE_MAX - after->size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF image is too large");
  const size_t xref = image_end + after->size;
  if (xref > UINT64_C(9999999999))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF cross-reference offset exceeds ten digits");
  PDF_LITERAL(after, "xref\n0 6\n0000000000 65535 f \n");
  for (size_t i = 1; i <= 5; ++i) {
    pdf_number(after, offsets[i], 10);
    PDF_LITERAL(after, " 00000 n \n");
  }
  PDF_LITERAL(after, "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n");
  pdf_number(after, xref, 0);
  PDF_LITERAL(after, "\n%%EOF\n");
  return after->full ? datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF metadata is too large") : DATAMUNGE_OK;
}
#undef PDF_LITERAL

/** @brief Joins the prepared PDF metadata and RGB bytes in one allocation. */
static datamunge_status assemble_pdf(datamunge_plot_RasterView raster, const PdfText* before,
    const PdfText* after, size_t image_end, datamunge_plot_RasterBytes* out) {
  if (image_end > SIZE_MAX - after->size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF output is too large");
  const size_t size = image_end + after->size;
  uint8_t* bytes = datamunge_alloc(size);
  if (!bytes) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate PDF output");
  static const char hex[] = "0123456789ABCDEF";
  memcpy(bytes, before->data, before->size);
  uint8_t* next = bytes + before->size;
  for (size_t i = 0; i < raster.size; ++i) {
    const uint8_t pixel = raster.pixels[i];
    *next++ = (uint8_t)hex[pixel >> 4];
    *next++ = (uint8_t)hex[pixel & 15];
  }
  *next++ = '>';
  memcpy(next, after->data, after->size);
  *out = (datamunge_plot_RasterBytes){bytes, size};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_encode_raster_pdf(datamunge_plot_RasterView raster, datamunge_plot_RasterBytes* out) {
  DATAMUNGE_TRY(check_raster(raster, out));
  if (raster.size > (SIZE_MAX - 1) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF image is too large");
  size_t page_w, page_h;
  const double factor = 1.0 / raster.scale;
  if (!page_extent(raster.width, factor, &page_w) || !page_extent(raster.height, factor, &page_h))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF page dimensions are too large");
  const size_t hex_size = raster.size * 2 + 1;
  size_t offsets[6] = {0};
  PdfText before = {.size = 0, .full = false};
  PdfText after = {.size = 0, .full = false};
  pdf_prefix(&before, raster, page_w, page_h, hex_size, offsets);
  if (before.full || before.size > SIZE_MAX - hex_size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PDF image is too large");
  const size_t image_end = before.size + hex_size;
  DATAMUNGE_TRY(pdf_suffix(&after, image_end, page_w, page_h, offsets));
  return assemble_pdf(raster, &before, &after, image_end, out);
}
