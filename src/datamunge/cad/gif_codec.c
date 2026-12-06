/** @file gif_codec.c
 *  @brief First-frame GIF decoding and compositing for CAD.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/gif_codec.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Borrowed RGB palette packed as three bytes per entry. */
typedef struct gif_palette {
  const unsigned char* colors; /**< First color entry. */
  unsigned count;              /**< Number of entries, or zero when absent. */
} gif_palette;

/** @brief Geometry and palette of the first GIF image. */
typedef struct gif_frame {
  int left;            /**< Horizontal offset on the logical screen. */
  int top;             /**< Vertical offset on the logical screen. */
  int width;           /**< Image width in pixels. */
  int height;          /**< Image height in pixels. */
  int interlaced;      /**< Nonzero for four-pass row order. */
  gif_palette palette; /**< Palette used by the image data. */
} gif_frame;

/** @brief State for compositing decoded indices in GIF stream order. */
typedef struct gif_painter {
  const gif_frame* frame; /**< Image being drawn. */
  unsigned char* pixels;  /**< Row-major RGBA8 logical screen. */
  int width;             /**< Logical screen width. */
  int height;            /**< Logical screen height. */
  int transparent;        /**< Transparent color index, or -1. */
  int column;            /**< Column of the next image pixel. */
  int row;               /**< Row of the next image pixel. */
  int pass;               /**< Current interlace pass. */
} gif_painter;

/** @brief Initial rows of the four GIF interlace passes. */
static const int interlace_starts[] = {0, 4, 2, 1};
/** @brief Row increments of the four GIF interlace passes. */
static const int interlace_steps[] = {8, 8, 4, 2};

/** @brief Draws one palette index, then advances the interlaced or sequential cursor. */
static void paint_index(gif_painter* painter, unsigned char index) {
  const gif_frame* frame = painter->frame;
  const int x = frame->left + painter->column;
  const int y = frame->top + painter->row;
  if (x < painter->width && y < painter->height && index < frame->palette.count &&
      index != painter->transparent) {
    unsigned char* pixel = painter->pixels + ((size_t)y * (size_t)painter->width + (size_t)x) * 4;
    memcpy(pixel, frame->palette.colors + (size_t)index * 3, 3);
    pixel[3] = 255;
  }

  if (++painter->column != frame->width) return;
  painter->column = 0;
  if (!frame->interlaced) {
    ++painter->row;
  } else {
    painter->row += interlace_steps[painter->pass];
    while (painter->row >= frame->height && painter->pass < 3)
      painter->row = interlace_starts[++painter->pass];
  }
}

/** @brief GIF sub-block and little-endian bit state for one LZW stream. */
typedef struct gif_reader {
  const unsigned char* next; /**< Next length byte or payload byte. */
  unsigned remaining;        /**< Unread payload bytes in the current sub-block. */
  uint32_t pending;          /**< Buffered bits, with the next code at the low end. */
  unsigned bits;             /**< Number of bits in pending. */
} gif_reader;

/** @brief Reads a code, or -1 when a validated sub-block sequence ends. */
static int read_code(gif_reader* reader, unsigned width) {
  while (reader->bits < width) {
    if (reader->remaining == 0) {
      reader->remaining = *reader->next++;
      if (reader->remaining == 0) return -1;
    }
    reader->pending |= (uint32_t)*reader->next++ << reader->bits;
    --reader->remaining;
    reader->bits += 8;
  }
  const unsigned value = reader->pending & ((1u << width) - 1);
  reader->pending >>= width;
  reader->bits -= width;
  return (int)value;
}

/** @brief An LZW entry extends an older code by one palette index. */
typedef struct gif_code {
  uint16_t prefix;      /**< Code for all but the last index. */
  uint16_t length;      /**< Expanded sequence length. */
  unsigned char first;  /**< First index, cached for extending the dictionary. */
  unsigned char suffix; /**< Last index. */
} gif_code;

/** @brief Reads LZW to the end code, optionally drawing the required prefix of the indices.
 *
 *  The caller checks the sub-block boundaries first. A null painter makes
 *  this a validation pass that counts indices without expanding entries.
 *  Extra indices beyond the frame are ignored, but their codes are validated.
 */
static datamunge_status decode_lzw(const unsigned char* blocks, unsigned minimum,
                                    size_t needed, gif_painter* painter) {
  gif_code table[4096];
  unsigned char expanded[4096];
  gif_reader reader = {blocks, 0, 0, 0};
  const int clear = 1 << minimum;
  const int end = clear + 1;
  unsigned width = minimum + 1;
  int next = end + 1;
  int previous = -1;
  size_t produced = 0;
  for (;;) {
    const int code = read_code(&reader, width);
    if (code < 0 || code > next || (code == next && previous < 0))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: corrupt LZW data");
    if (code == clear) {
      width = minimum + 1;
      next = end + 1;
      previous = -1;
      continue;
    }
    if (code == end) break;

    const int known = code == next ? previous : code;
    const unsigned char first = known < clear ? (unsigned char)known : table[known].first;
    if (previous >= 0 && next < 4096) {
      const unsigned length = previous < clear ? 1 : table[previous].length;
      const unsigned char initial = previous < clear ? (unsigned char)previous : table[previous].first;
      table[next++] = (gif_code){(uint16_t)previous, (uint16_t)(length + 1), initial, first};
      if (width < 12 && next == (1 << width)) ++width;
    }

    const size_t length = code < clear ? 1 : table[code].length;
    const size_t available = needed - produced;
    const size_t take = length < available ? length : available;
    if (painter && take) {
      size_t remaining = length;
      int entry = code;
      while (entry >= clear) {
        expanded[--remaining] = table[entry].suffix;
        entry = table[entry].prefix;
      }
      expanded[--remaining] = (unsigned char)entry;
      for (size_t i = 0; i < take; ++i) paint_index(painter, expanded[i]);
    }
    produced += take;
    previous = code;
  }
  if (produced < needed)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: LZW stream shorter than image dimensions");
  return DATAMUNGE_OK;
}

/** @brief Reads a little-endian 16-bit GIF dimension or offset. */
static int read_dimension(const unsigned char* data) {
  return data[0] | ((int)data[1] << 8);
}

/** @brief Validates and skips length-prefixed sub-blocks through their zero terminator. */
static int skip_blocks(const unsigned char* data, size_t size, size_t* pos) {
  while (*pos < size) {
    const unsigned length = data[(*pos)++];
    if (length == 0) return 1;
    if (length > size - *pos) break;
    *pos += length;
  }
  return 0;
}

/** @brief Borrows a palette and advances the cursor past it. */
static int read_palette(const unsigned char* data, size_t size, size_t* pos,
                        unsigned packed, gif_palette* palette) {
  const unsigned count = 2u << (packed & 7);
  if (count * 3 > size - *pos) return 0;
  *palette = (gif_palette){data + *pos, count};
  *pos += count * 3;
  return 1;
}

/** @brief Skips extensions until the first image separator and records transparency. */
static datamunge_status find_frame(const unsigned char* data, size_t size, size_t* pos,
                                    int* transparent) {
  while (*pos < size) {
    const unsigned type = data[(*pos)++];
    if (type == 0x2c) return DATAMUNGE_OK;
    if (type == 0x3b)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: no image descriptor found (file ends at trailer)");
    if (type != 0x21)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: unexpected block type in stream");
    if (*pos == size)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated extension");

    if (data[(*pos)++] == 0xf9) {
      if (*pos == size)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated graphic control extension");
      if (data[*pos] != 4 || size - *pos < 5)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: malformed graphic control extension");
      if (data[*pos + 1] & 1) *transparent = data[*pos + 4];
      *pos += 5;
      if (*pos < size && data[*pos] == 0) ++*pos;
    } else if (!skip_blocks(data, size, pos)) {
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated extension sub-blocks");
    }
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: unexpected end of file before an image descriptor");
}

datamunge_status datamunge_cad_gif_decode(const unsigned char* data, size_t size,
    int* width, int* height, unsigned char** pixels, void* (*allocate)(size_t)) {
  if (!width || !height || !pixels || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GIF: missing input or output storage");
  if (size < 13 || (memcmp(data, "GIF87a", 6) != 0 && memcmp(data, "GIF89a", 6) != 0))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a GIF file");

  const int screen_w = read_dimension(data + 6);
  const int screen_h = read_dimension(data + 8);
  gif_palette global = {0};
  size_t pos = 13;
  if ((data[10] & 0x80) && !read_palette(data, size, &pos, data[10], &global))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated global color table");
  if (screen_w == 0 || screen_h == 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: invalid logical screen size");

  int transparent = -1;
  DATAMUNGE_TRY(find_frame(data, size, &pos, &transparent));
  if (size - pos < 9)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated image descriptor");
  const unsigned packed = data[pos + 8];
  gif_frame frame = {
      read_dimension(data + pos), read_dimension(data + pos + 2),
      read_dimension(data + pos + 4), read_dimension(data + pos + 6),
      (packed & 0x40) != 0, global};
  pos += 9;
  if ((packed & 0x80) && !read_palette(data, size, &pos, packed, &frame.palette))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated local color table");
  if (!frame.palette.count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: no color table available for image data");
  if (frame.width == 0 || frame.height == 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: invalid image dimensions");
  if (pos == size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated image data");
  const unsigned minimum = data[pos++];
  if (minimum < 2 || minimum > 8)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: invalid LZW minimum code size");

  const unsigned char* blocks = data + pos;
  if (!skip_blocks(data, size, &pos))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GIF: truncated image sub-blocks");
  if ((size_t)frame.width > SIZE_MAX / (size_t)frame.height ||
      (size_t)screen_w > SIZE_MAX / 4 / (size_t)screen_h)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GIF: decoded image is too large");
  const size_t needed = (size_t)frame.width * (size_t)frame.height;
  DATAMUNGE_TRY(decode_lzw(blocks, minimum, needed, NULL));

  const size_t count = (size_t)screen_w * (size_t)screen_h;
  if (!allocate) allocate = datamunge_alloc;
  unsigned char* out = allocate(count * 4);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "GIF: out of memory");
  unsigned char background[4] = {0, 0, 0, transparent < 0 ? 255 : 0};
  if (data[11] < global.count) memcpy(background, global.colors + (size_t)data[11] * 3, 3);
  for (size_t i = 0; i < count; ++i) memcpy(out + i * 4, background, 4);
  gif_painter painter = {&frame, out, screen_w, screen_h, transparent, 0, 0, 0};
  /* The same immutable stream has already been validated above. */
  (void)decode_lzw(blocks, minimum, needed, &painter);
  *width = screen_w;
  *height = screen_h;
  *pixels = out;
  return DATAMUNGE_OK;
}
