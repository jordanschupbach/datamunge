/** @file jpeg_codec.c
 *  @brief CAD Huffman JPEG decoding and baseline Motion-JPEG encoding.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/jpeg_codec.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Zigzag scan order mapped to natural coefficient positions. */
static const int zigzag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                               12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                               35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                               58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

/** @brief Builds the cosine basis used by both legacy floating-point transforms. */
static void init_cosine(float cosine[8][8]) {
  for (int x = 0; x < 8; ++x)
    for (int u = 0; u < 8; ++u)
      cosine[x][u] = cosf((float)((2 * x + 1) * u) * 3.14159265358979323846f / 16.0f);
}

/** @brief DC normalization of one transform axis. */
static float dc_scale(int index) {
  return index == 0 ? 0.70710678118654752440f : 1.0f;
}

/** @brief Canonical JPEG Huffman decode table. */
typedef struct jpeg_huffman {
  bool    present;      /**< Whether a DHT supplied this table. */
  int     min_code[17]; /**< First canonical code at each length. */
  int     max_code[17]; /**< Last canonical code, or -1 if absent. */
  int     val_ptr[17];  /**< Starting symbol index at each length. */
  int     count;        /**< Number of symbols. */
  uint8_t values[256];  /**< Symbols in code order. */
} jpeg_huffman;

/** @brief JPEG entropy reader handling stuffed bytes. */
typedef struct jpeg_reader {
  const unsigned char* data; /**< Entropy stream start. */
  size_t               len;  /**< Available input bytes. */
  size_t               pos;  /**< Next input byte. */
  unsigned char        byte; /**< Partially consumed byte. */
  int                  bits; /**< Number of remaining low-order bits. */
} jpeg_reader;

/** @brief Reads one entropy bit, or -1 at EOF or before a marker. */
static int read_bit(jpeg_reader* reader) {
  if (!reader->bits) {
    if (reader->pos >= reader->len)
      return -1;
    const unsigned char byte = reader->data[reader->pos];
    if (byte == 0xff) {
      if (reader->len - reader->pos < 2 || reader->data[reader->pos + 1] != 0)
        return -1;
      reader->pos += 2;
    } else {
      ++reader->pos;
    }
    reader->byte = byte;
    reader->bits = 8;
  }
  return (reader->byte >> --reader->bits) & 1;
}

/** @brief Reads an MSB-first magnitude field of at most 16 bits. */
static long read_bits(jpeg_reader* reader, int count) {
  long value = 0;
  for (int i = 0; i < count; ++i) {
    const int bit = read_bit(reader);
    if (bit < 0)
      return -1;
    value = (value << 1) | bit;
  }
  return value;
}

/** @brief Updates a DC predictor and checks that its stepped coefficient fits. */
static bool update_dc(int* predictor, int delta, int scale, int* coef) {
  const int64_t next = (int64_t)*predictor + delta;
  if (next > INT_MAX / scale || next < INT_MIN / scale)
    return false;
  *predictor = (int)next;
  *coef      = (int)next * scale;
  return true;
}

/** @brief Applies a progressive AC refinement without overflowing a coefficient. */
static bool refine(jpeg_reader* reader, int step, int* coef) {
  const int bit = read_bit(reader);
  if (bit < 0)
    return false;
  if (bit && (*coef & step) == 0) {
    if (*coef >= 0) {
      if (*coef > INT_MAX - step)
        return false;
      *coef += step;
    } else {
      if (*coef < INT_MIN + step)
        return false;
      *coef -= step;
    }
  }
  return true;
}
/** @brief Decodes one canonical Huffman symbol, or returns -1 on invalid input. */
static int read_symbol(jpeg_reader* br, const jpeg_huffman* table) {
  int code = 0;
  for (int len = 1; len <= 16; len++) {
    int bit = read_bit(br);
    if (bit < 0)
      return -1;
    code = (code << 1) | bit;
    if (table->max_code[len] >= 0 && code <= table->max_code[len] && code >= table->min_code[len]) {
      int idx = table->val_ptr[len] + (code - table->min_code[len]);
      if (idx < 0 || idx >= (int)(table->count))
        return -1;
      return table->values[(size_t)(idx)];
    }
  }
  return -1;
}

// Reads a JPEG-encoded signed value of `size` bits (spec Annex F.1.2.1's
// "EXTEND" procedure): the raw bits are the magnitude in an offset
// encoding where the top half of the range represents positive values
// and the bottom half represents negative ones.
/** @brief Converts a JPEG magnitude field into a signed coefficient. */
static int extend_sign(long raw, int size) {
  if (size == 0)
    return 0;
  long vt = 1L << (size - 1);
  if (raw < vt)
    return (int)(raw - (1L << size) + 1);
  return (int)(raw);
}

/** @brief Decodes one complete sequential DCT block. */
static bool sequential_block(
    jpeg_reader*        br,
    const jpeg_huffman* dc_table,
    const jpeg_huffman* ac_table,
    int*                dc_pred,
    int                 block[64]) {
  memset(block, 0, 64 * sizeof(int));
  int dc_sym = read_symbol(br, dc_table);
  if (dc_sym < 0 || dc_sym > 11)
    return false;
  long dc_bits = dc_sym > 0 ? read_bits(br, dc_sym) : 0;
  if (dc_sym > 0 && dc_bits < 0)
    return false;
  int diff = extend_sign(dc_bits, dc_sym);
  if (!update_dc(dc_pred, diff, 1, &block[0]))
    return false;

  int k = 1;
  while (k < 64) {
    int rs = read_symbol(br, ac_table);
    if (rs < 0)
      return false;
    int run = rs >> 4, size = rs & 0x0F;
    if (size == 0) {
      if (run == 15) {
        k += 16; // ZRL: 16 zero coefficients
        continue;
      }
      break; // EOB
    }
    k += run;
    if (k >= 64)
      return false;
    long bits = read_bits(br, size);
    if (bits < 0)
      return false;
    block[zigzag[k]] = extend_sign(bits, size);
    k++;
  }
  return true;
}

// Separable 1D-row-then-1D-column IDCT (AAN-style scaled algorithm is
// faster, but this direct floating-point form is simpler to verify
// correct and fast enough -- these are decoded once, not per-frame; see
// STB_IMAGE_REMOVAL_PLAN.md's own Phase 3 note that correctness matters
// more than raw speed here). Operates in place: `block` holds
// dequantized natural-order coefficients in, spatial-domain samples
// (still centered on 0, caller adds the level shift) out.
/** @brief Reconstructs a spatial block using the legacy separable floating-point inverse DCT. */
static void idct(float block[64], float cosine[8][8]) {
  float tmp[64];
  // Rows: for each row `y`, compute 1D IDCT along x.
  for (int y = 0; y < 8; y++) {
    for (int x = 0; x < 8; x++) {
      float sum = 0.0f;
      for (int u = 0; u < 8; u++)
        sum += dc_scale(u) * block[y * 8 + u] * cosine[x][u];
      tmp[y * 8 + x] = sum * 0.5f;
    }
  }
  // Columns: for each column `x`, compute 1D IDCT along y.
  for (int x = 0; x < 8; x++) {
    for (int y = 0; y < 8; y++) {
      float sum = 0.0f;
      for (int v = 0; v < 8; v++)
        sum += dc_scale(v) * tmp[v * 8 + x] * cosine[y][v];
      block[y * 8 + x] = sum * 0.5f;
    }
  }
}

/** @brief Loads a big-endian JPEG segment field. */
static uint16_t read_u16(const unsigned char* p) {
  return (uint16_t)((p[0] << 8) | p[1]);
}

// --- Progressive scans (spec Annex G) ----------------------------------
//
// A progressive JPEG sends each block's coefficients over several scans:
// the DC terms first (then their lower bits), the AC bands after, each
// band first at reduced precision (successive approximation, `al` bits
// short) and then refined a bit at a time. The coefficients therefore
// accumulate in per-block buffers across scans and only become pixels
// once the last scan is in. Coefficients are kept in natural order.

/** @brief Decodes the first DC scan of a progressive block. */
static bool dc_first(jpeg_reader* br, const jpeg_huffman* dc, int* pred, int al, int* coef) {
  const int s = read_symbol(br, dc);
  if (s < 0 || s > 11)
    return false;
  const long bits = s > 0 ? read_bits(br, s) : 0;
  if (s > 0 && bits < 0)
    return false;
  return update_dc(pred, extend_sign(bits, s), 1 << al, coef);
}

/** @brief Applies one low-bit refinement to a progressive DC coefficient. */
static bool dc_refine(jpeg_reader* br, int al, int* coef) {
  const int bit = read_bit(br);
  if (bit < 0)
    return false;
  if (bit)
    coef[0] |= 1 << al;
  return true;
}

// `eobrun`: how many more blocks of this band are all zero (an EOBn code
// covers a run of blocks, not just the rest of one).
/** @brief Decodes an initial progressive AC band and updates its end-of-band run. */
static bool
ac_first(jpeg_reader* br, const jpeg_huffman* ac, int ss, int se, int al, int* eobrun, int* coef) {
  if (*eobrun > 0) {
    --*eobrun;
    return true;
  }
  for (int k = ss; k <= se;) {
    const int rs = read_symbol(br, ac);
    if (rs < 0)
      return false;
    int       r  = rs >> 4;
    const int sz = rs & 0x0F;
    if (sz == 0) {
      if (r < 15) {
        *eobrun = (1 << r) - 1;
        if (r > 0) {
          const long extra = read_bits(br, r);
          if (extra < 0)
            return false;
          *eobrun += (int)(extra);
        }
        break;
      }
      k += 16; // ZRL
      continue;
    }
    k += r;
    if (k > 63)
      return false;
    const long bits = read_bits(br, sz);
    if (bits < 0)
      return false;
    coef[zigzag[k]] = extend_sign(bits, sz) * (1 << al);
    k++;
  }
  return true;
}

// The refinement pass for an AC band: one more bit for every coefficient
// already nonzero, and newly nonzero ones (always +-1 << al) placed
// among the zeros (libjpeg's decode_mcu_AC_refine, step for step).
/** @brief Refines a progressive AC band, including end-of-band runs. */
static bool
ac_refine(jpeg_reader* br, const jpeg_huffman* ac, int ss, int se, int al, int* eobrun, int* coef) {
  const int p1 = 1 << al;
  const int m1 = -p1;
  int       k  = ss;
  if (*eobrun <= 0) {
    for (; k <= se; k++) {
      const int rs = read_symbol(br, ac);
      if (rs < 0)
        return false;
      int       r     = rs >> 4;
      const int sz    = rs & 0x0F;
      int       value = 0;
      if (sz != 0) {
        if (sz != 1)
          return false;
        const int bit = read_bit(br);
        if (bit < 0)
          return false;
        value = bit ? p1 : m1;
      } else if (r != 15) {
        *eobrun = 1 << r;
        if (r > 0) {
          const long extra = read_bits(br, r);
          if (extra < 0)
            return false;
          *eobrun += (int)(extra);
        }
        break;
      }
      // Skip `r` zero coefficients (refining the nonzero ones passed
      // on the way); the new value goes in the zero after them.
      while (k <= se) {
        int* c = &coef[zigzag[k]];
        if (*c != 0) {
          if (!refine(br, p1, c))
            return false;
        } else {
          if (r == 0)
            break;
          r--;
        }
        k++;
      }
      if (value != 0 && k <= se)
        coef[zigzag[k]] = value;
    }
  }
  if (*eobrun > 0) {
    // The rest of the band is in an end-of-band run: only refinements.
    for (; k <= se; k++) {
      int* c = &coef[zigzag[k]];
      if (*c != 0 && !refine(br, p1, c))
        return false;
    }
    --*eobrun;
  }
  return true;
}

/** @brief One component and its padded coefficient and sample grids. */
typedef struct jpeg_component {
  int            id;        /**< Frame component ID. */
  int            h;         /**< Horizontal sampling factor. */
  int            v;         /**< Vertical sampling factor. */
  int            quant;     /**< Quantization table number. */
  int            dc;        /**< DC Huffman table number. */
  int            ac;        /**< AC Huffman table number. */
  int            predictor; /**< Running DC predictor. */
  int            blocks_w;  /**< Padded block columns. */
  int            blocks_h;  /**< Padded block rows. */
  int*           coefs;     /**< Natural-order coefficients for all blocks. */
  unsigned char* samples;   /**< Reconstructed padded plane. */
} jpeg_component;

/** @brief Frame dimensions, tables, and decoder-owned allocations. */
typedef struct jpeg_frame {
  int            width;         /**< Frame width. */
  int            height;        /**< Frame height. */
  int            count;         /**< Number of components. */
  int            h_max;         /**< Largest horizontal sampling factor. */
  int            v_max;         /**< Largest vertical sampling factor. */
  int            mcus_x;        /**< Interleaved MCU columns. */
  int            mcus_y;        /**< Interleaved MCU rows. */
  int            restart;       /**< Restart interval in scan units. */
  bool           progressive;   /**< Progressive frame flag. */
  uint16_t       quant[4][64];  /**< Quantization tables in natural order. */
  jpeg_huffman   dc[4];         /**< DC Huffman tables. */
  jpeg_huffman   ac[4];         /**< AC Huffman tables. */
  jpeg_component components[3]; /**< Grayscale or YCbCr planes. */
} jpeg_frame;

/** @brief Scan order, spectral band, and entropy state. */
typedef struct jpeg_scan {
  jpeg_reader bits;          /**< Entropy stream cursor. */
  int         components[4]; /**< Component indices in scan order. */
  int         count;         /**< Number of scan components. */
  int         first;         /**< First coefficient in the spectral band. */
  int         last;          /**< Last coefficient in the spectral band. */
  int         high;          /**< Previous approximation level. */
  int         low;           /**< Current approximation level. */
  int         eobrun;        /**< Remaining progressive end-of-band run. */
  int         units;         /**< Units decoded since the most recent restart. */
} jpeg_scan;

/** @brief Imports a DQT segment, dezigzagging its values. */
static datamunge_status read_quant(jpeg_frame* frame, const unsigned char* data, size_t size) {
  for (size_t p = 0; p < size;) {
    const unsigned packed = data[p++];
    const unsigned index  = packed & 15;
    const bool     wide   = (packed >> 4) != 0;
    if (index > 3)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid quantization table id");
    if (size - p < (wide ? 128u : 64u))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated quantization table");
    for (int i = 0; i < 64; ++i) {
      frame->quant[index][zigzag[i]] = wide ? read_u16(data + p) : data[p];
      p += wide ? 2 : 1;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Imports DHT counts and symbols into canonical code ranges. */
static datamunge_status read_huffman(jpeg_frame* frame, const unsigned char* data, size_t size) {
  for (size_t p = 0; p < size;) {
    const unsigned packed = data[p++];
    const unsigned index  = packed & 15;
    if (index > 3)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid Huffman table id");
    if (size - p < 16)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated Huffman table");
    jpeg_huffman*        table  = packed >> 4 ? &frame->ac[index] : &frame->dc[index];
    const unsigned char* counts = data + p;
    p += 16;
    int total = 0;
    int code  = 0;
    for (int len = 1; len <= 16; ++len) {
      const int count = counts[len - 1];
      if (code + count > (1 << len))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid Huffman table");
      table->val_ptr[len]  = total;
      table->min_code[len] = code;
      table->max_code[len] = count ? code + count - 1 : -1;
      total += count;
      code = (code + count) << 1;
    }
    if ((size_t)total > size - p)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated Huffman table");
    if (total > (int)sizeof(table->values))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid Huffman table");
    memcpy(table->values, data + p, (size_t)total);
    table->count   = total;
    table->present = true;
    p += (size_t)total;
  }
  return DATAMUNGE_OK;
}

/** @brief Reads SOF geometry and allocates the padded coefficient grids. */
static datamunge_status
read_frame(jpeg_frame* frame, unsigned marker, const unsigned char* data, size_t size) {
  if (frame->count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: more than one frame");
  if (size < 6)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated frame header");
  if (data[0] != 8)
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR, "JPEG: only 8-bit sample precision is supported");
  const int h = read_u16(data + 1), w = read_u16(data + 3), count = data[5];
  if (count != 1 && count != 3)
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR,
        "JPEG: only grayscale or 3-component (YCbCr) images are supported");
  if (!w || !h)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: no image size (DNL is not supported)");
  if (size < (size_t)(6 + count * 3))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated frame header");

  frame->width       = w;
  frame->height      = h;
  frame->count       = count;
  frame->progressive = marker == 0xc2;
  frame->h_max = frame->v_max = 1;
  for (int i = 0; i < count; ++i) {
    const unsigned char* entry     = data + 6 + i * 3;
    jpeg_component*      component = &frame->components[i];
    component->id                  = entry[0];
    component->h                   = entry[1] >> 4;
    component->v                   = entry[1] & 15;
    component->quant               = entry[2] & 3;
    if (component->h < 1 || component->h > 4 || component->v < 1 || component->v > 4)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid sampling factors");
    if (frame->h_max < component->h)
      frame->h_max = component->h;
    if (frame->v_max < component->v)
      frame->v_max = component->v;
  }
  frame->mcus_x = (w + 8 * frame->h_max - 1) / (8 * frame->h_max);
  frame->mcus_y = (h + 8 * frame->v_max - 1) / (8 * frame->v_max);
  for (int i = 0; i < count; ++i) {
    jpeg_component* component = &frame->components[i];
    component->blocks_w       = frame->mcus_x * component->h;
    component->blocks_h       = frame->mcus_y * component->v;
    const size_t rows         = (size_t)component->blocks_h;
    if ((size_t)component->blocks_w > SIZE_MAX / 64 / sizeof(int) / rows)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "JPEG: image is too large");
    component->coefs = datamunge_calloc((size_t)component->blocks_w * rows * 64, sizeof(int));
    if (!component->coefs)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "JPEG: out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Parses the component selectors and approximation parameters of an SOS. */
static datamunge_status
read_scan_header(jpeg_frame* frame, const unsigned char* data, size_t size, jpeg_scan* scan) {
  if (!frame->count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: SOS before SOF");
  const int count = size ? data[0] : 0;
  if (count < 1 || count > 4 || size < (size_t)(4 + count * 2))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid scan header");
  scan->count = count;
  for (int i = 0; i < count; ++i) {
    int ci = 0;
    while (ci < frame->count && frame->components[ci].id != data[1 + i * 2])
      ++ci;
    if (ci == frame->count)
      return datamunge_error(
          DATAMUNGE_RUNTIME_ERROR, "JPEG: SOS references an undeclared component");
    frame->components[ci].dc = (data[2 + i * 2] >> 4) & 3;
    frame->components[ci].ac = data[2 + i * 2] & 3;
    scan->components[i]      = ci;
  }
  scan->first = data[1 + count * 2];
  scan->last  = data[2 + count * 2];
  scan->high  = data[3 + count * 2] >> 4;
  scan->low   = data[3 + count * 2] & 15;
  if (frame->progressive &&
      (scan->first > scan->last || scan->last > 63 || (!scan->first && scan->last != 0) ||
       (scan->first && count != 1) || scan->low > 13))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: invalid progressive scan parameters");
  for (int i = 0; i < count; ++i) {
    const jpeg_component* c       = &frame->components[scan->components[i]];
    const bool            need_dc = !frame->progressive || (!scan->first && !scan->high);
    const bool            need_ac = !frame->progressive || scan->first != 0;
    if ((need_dc && !frame->dc[c->dc].present) || (need_ac && !frame->ac[c->ac].present))
      return datamunge_error(
          DATAMUNGE_RUNTIME_ERROR, "JPEG: scan references an undefined Huffman table");
  }
  return DATAMUNGE_OK;
}

/** @brief Reads one block of the current scan into its component's coefficient grid. */
static bool decode_scan_block(jpeg_frame* frame, jpeg_scan* scan, int ci, int bx, int by) {
  jpeg_component*     c    = &frame->components[ci];
  int*                coef = c->coefs + ((size_t)by * (size_t)c->blocks_w + (size_t)bx) * 64;
  const jpeg_huffman *dc = &frame->dc[c->dc], *ac = &frame->ac[c->ac];
  if (!frame->progressive)
    return sequential_block(&scan->bits, dc, ac, &c->predictor, coef);
  if (!scan->first) {
    if (scan->high)
      return dc_refine(&scan->bits, scan->low, coef);
    return dc_first(&scan->bits, dc, &c->predictor, scan->low, coef);
  }
  if (scan->high)
    return ac_refine(&scan->bits, ac, scan->first, scan->last, scan->low, &scan->eobrun, coef);
  return ac_first(&scan->bits, ac, scan->first, scan->last, scan->low, &scan->eobrun, coef);
}

/** @brief Resets byte alignment and predictors at a nonfinal restart boundary. */
static void after_unit(jpeg_frame* frame, jpeg_scan* scan, bool last) {
  if (!frame->restart || ++scan->units < frame->restart || last)
    return;
  jpeg_reader* bits = &scan->bits;
  bits->bits        = 0;
  if (bits->len - bits->pos >= 2 && bits->data[bits->pos] == 0xff &&
      bits->data[bits->pos + 1] >= 0xd0 && bits->data[bits->pos + 1] <= 0xd7)
    bits->pos += 2;
  for (int i = 0; i < frame->count; ++i)
    frame->components[i].predictor = 0;
  scan->eobrun = 0;
  scan->units  = 0;
}

/** @brief Decodes scan units in single-component or interleaved MCU order. */
static bool decode_scan(jpeg_frame* frame, jpeg_scan* scan) {
  for (int i = 0; i < frame->count; ++i)
    frame->components[i].predictor = 0;
  if (scan->count == 1) {
    const int             ci       = scan->components[0];
    const jpeg_component* c        = &frame->components[ci];
    const int             width    = (frame->width * c->h + frame->h_max - 1) / frame->h_max;
    const int             height   = (frame->height * c->v + frame->v_max - 1) / frame->v_max;
    const int             blocks_x = (width + 7) / 8, blocks_y = (height + 7) / 8;
    for (int y = 0; y < blocks_y; ++y) {
      for (int x = 0; x < blocks_x; ++x) {
        if (!decode_scan_block(frame, scan, ci, x, y))
          return false;
        after_unit(frame, scan, x == blocks_x - 1 && y == blocks_y - 1);
      }
    }
    return true;
  }
  for (int y = 0; y < frame->mcus_y; ++y) {
    for (int x = 0; x < frame->mcus_x; ++x) {
      for (int i = 0; i < scan->count; ++i) {
        const int             ci = scan->components[i];
        const jpeg_component* c  = &frame->components[ci];
        for (int by = 0; by < c->v; ++by)
          for (int bx = 0; bx < c->h; ++bx)
            if (!decode_scan_block(frame, scan, ci, x * c->h + bx, y * c->v + by))
              return false;
      }
      after_unit(frame, scan, x == frame->mcus_x - 1 && y == frame->mcus_y - 1);
    }
  }
  return true;
}

/** @brief Reads markers and decodes all scans before reconstructing pixels. */
static datamunge_status parse_jpeg(const unsigned char* data, size_t size, jpeg_frame* frame) {
  bool scanned = false;
  for (size_t pos = 2; size - pos >= 4;) {
    if (data[pos] != 0xff)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: malformed marker segment");
    while (size - pos > 2 && data[pos + 1] == 0xff)
      ++pos;
    const unsigned marker = data[pos + 1];
    pos += 2;
    if (marker == 0xd9)
      break;
    if (marker == 1 || (marker >= 0xd0 && marker <= 0xd7))
      continue;
    if (size - pos < 2)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated marker");
    const size_t length = read_u16(data + pos);
    if (length < 2 || length > size - pos)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated marker segment");
    const unsigned char* segment = data + pos + 2;
    const size_t         payload = length - 2;
    pos += length;

    if (marker == 0xdb) {
      DATAMUNGE_TRY(read_quant(frame, segment, payload));
    } else if (marker >= 0xc0 && marker <= 0xc2) {
      DATAMUNGE_TRY(read_frame(frame, marker, segment, payload));
    } else if (marker == 0xc4) {
      DATAMUNGE_TRY(read_huffman(frame, segment, payload));
    } else if (marker >= 0xc3 && marker <= 0xcf && marker != 0xc8 && marker != 0xcc) {
      return datamunge_error(
          DATAMUNGE_RUNTIME_ERROR,
          "JPEG: only baseline, extended and progressive Huffman DCT are supported, not "
          "arithmetic/lossless");
    } else if (marker == 0xdd) {
      if (payload < 2)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: truncated restart interval");
      frame->restart = read_u16(segment);
    } else if (marker == 0xda) {
      jpeg_scan scan = {0};
      scan.bits      = (jpeg_reader){.data = data + pos, .len = size - pos};
      DATAMUNGE_TRY(read_scan_header(frame, segment, payload, &scan));
      if (!decode_scan(frame, &scan))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: corrupt entropy-coded data");
      scanned = true;
      while (size - pos >= 2) {
        const unsigned next = data[pos + 1];
        if (data[pos] == 0xff && next != 0 && !(next >= 0xd0 && next <= 0xd7))
          break;
        ++pos;
      }
    }
  }
  if (!scanned)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "JPEG: no scan data found (missing SOS)");
  return DATAMUNGE_OK;
}

/** @brief Rounds and clamps a spatial or color sample. */
static unsigned char sample_byte(float value) {
  if (value <= 0.0f)
    return 0;
  if (value >= 255.0f)
    return 255;
  return (unsigned char)lroundf(value);
}

/** @brief Dequantizes coefficients and fills each component's padded sample plane. */
static datamunge_status reconstruct(jpeg_frame* frame) {
  float cosine[8][8];
  init_cosine(cosine);
  for (int i = 0; i < frame->count; ++i) {
    jpeg_component* c      = &frame->components[i];
    const size_t    stride = (size_t)c->blocks_w * 8;
    c->samples             = datamunge_alloc(stride * (size_t)c->blocks_h * 8);
    if (!c->samples)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "JPEG: out of memory");
    const uint16_t* q = frame->quant[c->quant];
    for (int by = 0; by < c->blocks_h; ++by) {
      for (int bx = 0; bx < c->blocks_w; ++bx) {
        const int* coef = c->coefs + ((size_t)by * (size_t)c->blocks_w + (size_t)bx) * 64;
        float      block[64];
        for (int k = 0; k < 64; ++k)
          block[k] = (float)((int64_t)coef[k] * q[k]);
        idct(block, cosine);
        unsigned char* dest = c->samples + (size_t)by * 8 * stride + (size_t)bx * 8;
        for (size_t y = 0; y < 8; ++y)
          for (size_t x = 0; x < 8; ++x)
            dest[y * stride + x] = sample_byte(block[y * 8 + x] + 128.0f);
      }
    }
    datamunge_free(c->coefs);
    c->coefs = NULL;
  }
  return DATAMUNGE_OK;
}

/** @brief Samples a component with the legacy nearest-neighbor upsampling rule. */
static float component_sample(const jpeg_frame* frame, int component, int x, int y) {
  const jpeg_component* c  = &frame->components[component];
  const int             sx = x * c->h / frame->h_max, sy = y * c->v / frame->v_max;
  return c->samples[(size_t)sy * (size_t)c->blocks_w * 8 + (size_t)sx];
}

/** @brief Converts the reconstructed frame to opaque row-major RGBA8. */
static void render(const jpeg_frame* frame, unsigned char* output) {
  for (int y = 0; y < frame->height; ++y) {
    for (int x = 0; x < frame->width; ++x, output += 4) {
      const float luma = component_sample(frame, 0, x, y);
      if (frame->count == 1) {
        output[0] = output[1] = output[2] = (unsigned char)luma;
      } else {
        const float cb = component_sample(frame, 1, x, y) - 128.0f;
        const float cr = component_sample(frame, 2, x, y) - 128.0f;
        output[0]      = sample_byte(luma + 1.402f * cr);
        output[1]      = sample_byte(luma - 0.344136f * cb - 0.714136f * cr);
        output[2]      = sample_byte(luma + 1.772f * cb);
      }
      output[3] = 255;
    }
  }
}

datamunge_status datamunge_cad_jpeg_decode(
    const unsigned char* data,
    size_t               size,
    int*                 width,
    int*                 height,
    unsigned char**      pixels,
    void* (*allocate)(size_t)) {
  if (!width || !height || !pixels || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "JPEG: missing input or output storage");
  if (size < 4 || data[0] != 0xff || data[1] != 0xd8)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a JPEG file");

  jpeg_frame       frame  = {0};
  datamunge_status status = parse_jpeg(data, size, &frame);
  if (status == DATAMUNGE_OK) {
    if ((size_t)frame.width > SIZE_MAX / 4 / (size_t)frame.height)
      status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "JPEG: image is too large");
    else
      status = reconstruct(&frame);
  }
  if (status == DATAMUNGE_OK) {
    if (!allocate)
      allocate = datamunge_alloc;
    unsigned char* output = allocate((size_t)frame.width * (size_t)frame.height * 4);
    if (!output) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "JPEG: out of memory");
    } else {
      render(&frame, output);
      *pixels = output;
      *width  = frame.width;
      *height = frame.height;
    }
  }
  for (int i = 0; i < frame.count; ++i) {
    datamunge_free(frame.components[i].coefs);
    datamunge_free(frame.components[i].samples);
  }
  return status;
}

/** @brief Standard JPEG luminance quantization values. */
static const int base_quant_luma[64] = {
    16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
/** @brief Standard JPEG chrominance quantization values. */
static const int base_quant_chroma[64] = {
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
    99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};

// Standard Annex-K Huffman tables: bits[1..16] = how many codes of each
// length (bits[0] unused, kept for 1-indexing symmetry with the spec's
// own numbering); vals = symbols in code order, length-major. DC symbols
// are literal size categories (0-11); AC symbols pack (run<<4|size), 0x00
// = EOB, 0xF0 = ZRL (16 zero run).
/** @brief Canonical code counts for the standard JPEG DC luminance table. */
static const uint8_t dc_luma_bits[17] = {0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
/** @brief Symbols for the standard JPEG DC luminance table. */
static const uint8_t dc_luma_vals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
/** @brief Canonical code counts for the standard JPEG DC chrominance table. */
static const uint8_t dc_chroma_bits[17] = {0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0};
/** @brief Symbols for the standard JPEG DC chrominance table. */
static const uint8_t dc_chroma_vals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
/** @brief Canonical code counts for the standard JPEG AC luminance table. */
static const uint8_t ac_luma_bits[17] = {0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
/** @brief Symbols for the standard JPEG AC luminance table. */
static const uint8_t ac_luma_vals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
    0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
    0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
    0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};
/** @brief Canonical code counts for the standard JPEG AC chrominance table. */
static const uint8_t ac_chroma_bits[17] = {0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77};
/** @brief Symbols for the standard JPEG AC chrominance table. */
static const uint8_t ac_chroma_vals[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
    0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33,
    0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
    0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63,
    0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
    0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
    0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

/** @brief Canonical Huffman code and width for one encoded symbol. */
typedef struct jpeg_code {
  uint16_t code;   /**< Code bits. */
  uint8_t  length; /**< Number of bits. */
} jpeg_code;

/** @brief Builds the encoder's inverse map from symbols to canonical codes. */
static void encode_codes(jpeg_code* table, const uint8_t counts[17], const uint8_t* symbols) {
  unsigned code = 0;
  for (unsigned length = 1; length <= 16; ++length) {
    for (unsigned i = 0; i < counts[length]; ++i)
      table[*symbols++] = (jpeg_code){(uint16_t)code++, (uint8_t)length};
    code <<= 1;
  }
}

/** @brief Clamps a signed value to an inclusive interval. */
static int clamp(int value, int lo, int hi) {
  return value < lo ? lo : value > hi ? hi : value;
}

/** @brief Scales an Annex-K quantization table with the legacy IJG quality rule. */
static void encode_quant(const int base[64], int quality, uint16_t out[64]) {
  quality         = clamp(quality, 1, 100);
  const int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
  for (int i = 0; i < 64; ++i)
    out[i] = (uint16_t)clamp((base[i] * scale + 50) / 100, 1, 255);
}

/** @brief Appends a borrowed sequence of bytes to the encoded stream. */
static void append(datamunge_text_buffer* output, const unsigned char* bytes, size_t size) {
  datamunge_text_append(output, datamunge_text_n((const char*)bytes, size));
}

/** @brief Emits a big-endian 16-bit JPEG field. */
static void write_u16(datamunge_text_buffer* output, unsigned value) {
  const unsigned char bytes[] = {(unsigned char)(value >> 8), (unsigned char)value};
  append(output, bytes, sizeof(bytes));
}

/** @brief Emits a quantization table in zigzag order. */
static void write_dqt(datamunge_text_buffer* output, unsigned id, const uint16_t quant[64]) {
  unsigned char segment[69] = {0xff, 0xdb, 0, 67, (unsigned char)id};
  for (int i = 0; i < 64; ++i)
    segment[5 + i] = (unsigned char)quant[zigzag[i]];
  append(output, segment, sizeof(segment));
}

/** @brief Emits an Annex-K Huffman table. */
static void write_dht(
    datamunge_text_buffer* output,
    unsigned               id,
    const uint8_t          counts[17],
    const uint8_t*         symbols,
    size_t                 count) {
  const unsigned char header[] = {0xff, 0xc4, 0, (unsigned char)(19 + count), (unsigned char)id};
  append(output, header, sizeof(header));
  append(output, counts + 1, 16);
  append(output, symbols, count);
}

/** @brief Buffers stuffed entropy bytes and MSB-first unaligned bits. */
typedef struct jpeg_writer {
  datamunge_text_buffer* output;     /**< Destination stream. */
  uint32_t               value;      /**< Low part of the entropy accumulator. */
  int                    bits;       /**< Number of bits pending. */
  unsigned char          bytes[256]; /**< Buffered stuffed output bytes. */
  size_t                 size;       /**< Bytes buffered. */
} jpeg_writer;

/** @brief Appends one complete entropy byte and its stuffing byte if needed. */
static void write_entropy_byte(jpeg_writer* writer, unsigned char byte) {
  writer->bytes[writer->size++] = byte;
  if (byte == 0xff)
    writer->bytes[writer->size++] = 0;
  if (writer->size >= sizeof(writer->bytes) - 1) {
    append(writer->output, writer->bytes, writer->size);
    writer->size = 0;
  }
}

/** @brief Writes up to 16 bits without changing their canonical order. */
static void write_bits(jpeg_writer* writer, unsigned value, int count) {
  writer->value = (writer->value << count) | (value & ((1u << count) - 1u));
  writer->bits += count;
  while (writer->bits >= 8) {
    writer->bits -= 8;
    write_entropy_byte(writer, (unsigned char)(writer->value >> writer->bits));
  }
}

/** @brief Emits the Huffman code for one symbol. */
static void write_symbol(jpeg_writer* writer, const jpeg_code* table, int symbol) {
  write_bits(writer, table[symbol].code, table[symbol].length);
}

/** @brief Writes JPEG fill bits to the next byte boundary and hands off buffered bytes. */
static void flush_entropy(jpeg_writer* writer) {
  if (writer->bits) {
    const int fill = 8 - writer->bits;
    write_bits(writer, (1u << fill) - 1u, fill);
  }
  if (writer->size)
    append(writer->output, writer->bytes, writer->size);
}

/** @brief Counts magnitude bits for a quantized coefficient. */
static int category(int value) {
  unsigned magnitude = (unsigned)(value < 0 ? -value : value);
  int      bits      = 0;
  for (; magnitude; magnitude >>= 1)
    ++bits;
  return bits;
}

/** @brief Encodes the signed amplitude bits following a Huffman symbol. */
static unsigned amplitude(int value, int bits) {
  return (unsigned)(value < 0 ? value + (1 << bits) - 1 : value);
}

/** @brief Emits a quantized block using standard baseline magnitude limits. */
static void write_block(
    jpeg_writer*     writer,
    const jpeg_code* dc,
    const jpeg_code* ac,
    const int        coefficients[64],
    int*             predictor) {
  const int diff = clamp(coefficients[0] - *predictor, -2047, 2047);
  *predictor += diff;
  const int dc_bits = category(diff);
  write_symbol(writer, dc, dc_bits);
  if (dc_bits)
    write_bits(writer, amplitude(diff, dc_bits), dc_bits);

  int run = 0;
  for (int k = 1; k < 64; ++k) {
    const int value = clamp(coefficients[k], -1023, 1023);
    if (!value) {
      ++run;
      continue;
    }
    while (run > 15) {
      write_symbol(writer, ac, 0xf0);
      run -= 16;
    }
    const int bits = category(value);
    write_symbol(writer, ac, (run << 4) | bits);
    write_bits(writer, amplitude(value, bits), bits);
    run = 0;
  }
  if (run)
    write_symbol(writer, ac, 0);
}

/** @brief Computes the legacy separable floating-point forward DCT. */
static void fdct(float block[64], float cosine[8][8]) {
  float tmp[64];
  for (int y = 0; y < 8; ++y) {
    for (int u = 0; u < 8; ++u) {
      float sum = 0.0f;
      for (int x = 0; x < 8; ++x)
        sum += block[y * 8 + x] * cosine[x][u];
      tmp[y * 8 + u] = sum * dc_scale(u) * 0.5f;
    }
  }
  for (int u = 0; u < 8; ++u) {
    for (int v = 0; v < 8; ++v) {
      float sum = 0.0f;
      for (int y = 0; y < 8; ++y)
        sum += tmp[y * 8 + u] * cosine[y][v];
      block[v * 8 + u] = sum * dc_scale(v) * 0.5f;
    }
  }
}

/** @brief Extracts level-shifted planes for one MCU, extending partial block edges. */
static void load_mcu(
    const unsigned char* pixels,
    int                  width,
    int                  height,
    int                  channels,
    size_t               stride,
    int                  x0,
    int                  y0,
    float                block[3][64]) {
  for (int y = 0; y < 8; ++y) {
    const unsigned char* row = pixels + (size_t)clamp(y0 + y, 0, height - 1) * stride;
    for (int x = 0; x < 8; ++x) {
      const unsigned char* value = row + (size_t)clamp(x0 + x, 0, width - 1) * (size_t)channels;
      const int            i     = y * 8 + x;
      if (channels == 1) {
        block[0][i] = (float)value[0] - 128.0f;
      } else {
        const float r = value[0], g = value[1], b = value[2];
        const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
        const float cb   = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
        const float cr   = 0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
        block[0][i]      = luma - 128.0f;
        block[1][i]      = cb - 128.0f;
        block[2][i]      = cr - 128.0f;
      }
    }
  }
}

/** @brief Emits the JFIF, frame, quantization, Huffman and scan headers. */
static void write_headers(
    datamunge_text_buffer* output,
    int                    width,
    int                    height,
    int                    count,
    uint16_t               quant[2][64]) {
  const unsigned char jfif[] = {0xff, 0xd8, 0xff, 0xe0, 0, 16, 'J', 'F', 'I', 'F',
                                0,    1,    1,    0,    0, 1,  0,   1,   0,   0};
  append(output, jfif, sizeof(jfif));
  write_dqt(output, 0, quant[0]);
  if (count == 3)
    write_dqt(output, 1, quant[1]);
  const unsigned char sof[] = {0xff, 0xc0, 0, (unsigned char)(8 + 3 * count), 8};
  append(output, sof, sizeof(sof));
  write_u16(output, (unsigned)height);
  write_u16(output, (unsigned)width);
  const unsigned char components[] = {(unsigned char)count, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1};
  append(output, components, 1 + (size_t)count * 3);

  write_dht(output, 0, dc_luma_bits, dc_luma_vals, sizeof(dc_luma_vals));
  write_dht(output, 0x10, ac_luma_bits, ac_luma_vals, sizeof(ac_luma_vals));
  if (count == 3) {
    write_dht(output, 1, dc_chroma_bits, dc_chroma_vals, sizeof(dc_chroma_vals));
    write_dht(output, 0x11, ac_chroma_bits, ac_chroma_vals, sizeof(ac_chroma_vals));
  }
  const unsigned char sos[] = {
      0xff, 0xda, 0, (unsigned char)(6 + 2 * count), (unsigned char)count, 1, 0, 2, 0x11, 3, 0x11};
  const unsigned char band[] = {0, 63, 0};
  append(output, sos, 5 + 2 * (size_t)count);
  append(output, band, sizeof(band));
}

datamunge_status datamunge_cad_jpeg_encode(
    int                  width,
    int                  height,
    int                  channels,
    const unsigned char* pixels,
    int                  stride,
    int                  quality,
    char**               out,
    size_t*              size) {
  if (!out || !size || !pixels || width <= 0 || height <= 0 || stride < 0 ||
      (channels != 1 && channels != 3 && channels != 4))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "JPEG: invalid image for encoding");
  if (width > UINT16_MAX || height > UINT16_MAX ||
      (height > 1 &&
       (size_t)stride > (SIZE_MAX - (size_t)width * (size_t)channels) / (size_t)(height - 1)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "JPEG: image is too large");

  const int count = channels == 1 ? 1 : 3;
  uint16_t  quant[2][64];
  jpeg_code dc[2][256] = {0}, ac[2][256] = {0};
  encode_quant(base_quant_luma, quality, quant[0]);
  encode_codes(dc[0], dc_luma_bits, dc_luma_vals);
  encode_codes(ac[0], ac_luma_bits, ac_luma_vals);
  if (count == 3) {
    encode_quant(base_quant_chroma, quality, quant[1]);
    encode_codes(dc[1], dc_chroma_bits, dc_chroma_vals);
    encode_codes(ac[1], ac_chroma_bits, ac_chroma_vals);
  }

  datamunge_text_buffer output = {0};
  write_headers(&output, width, height, count, quant);
  jpeg_writer writer        = {.output = &output};
  int         predictors[3] = {0};
  float       cosine[8][8];
  init_cosine(cosine);
  for (int y = 0; y < height && !output.failed; y += 8) {
    for (int x = 0; x < width && !output.failed; x += 8) {
      float block[3][64];
      load_mcu(pixels, width, height, channels, (size_t)stride, x, y, block);
      for (int ci = 0; ci < count; ++ci) {
        const int table = ci != 0;
        int       coefficients[64];
        fdct(block[ci], cosine);
        for (int k = 0; k < 64; ++k) {
          const int index = zigzag[k];
          coefficients[k] = (int)lroundf(block[ci][index] / (float)quant[table][index]);
        }
        write_block(&writer, dc[table], ac[table], coefficients, &predictors[ci]);
      }
    }
  }
  flush_entropy(&writer);
  const unsigned char eoi[] = {0xff, 0xd9};
  append(&output, eoi, sizeof(eoi));
  const size_t length = output.size;
  DATAMUNGE_TRY(datamunge_text_take(&output, out));
  *size = length;
  return DATAMUNGE_OK;
}
