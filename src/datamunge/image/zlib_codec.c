/** @file zlib_codec.c
 *  @brief DEFLATE / zlib codec (zlib_codec.h), written from RFC 1950 and RFC 1951.
 *
 *  Decoder: an LSB-first bit reader and canonical Huffman decoding one bit at a time (counts
 *  per code length plus symbols ordered by (length, symbol), RFC 1951 3.2.2). Encoder: a
 *  hash-chain match finder, greedy (levels 1-3) or lazy (4-9) parsing, blocks of at most
 *  16383 symbols, and per block the cheapest of stored / fixed / dynamic Huffman with
 *  length-limited codes built by package-merge. Port of the former C++ zlib_codec.cpp; the
 *  output is byte-identical to it. */
#include <datamunge/algorithms/checksums.h>
#include <datamunge/base/alloc.h>
#include <datamunge/image/zlib_codec.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { ZC_MAX_BITS = 15 };

static const int zc_length_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                       31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const int zc_length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const int zc_dist_base[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                     193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const int zc_dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                      6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
static const int zc_code_length_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

static const char zc_msg_eof[]        = "zlib_decompress: unexpected end of compressed data";
static const char zc_msg_bad_code[]   = "zlib_decompress: invalid Huffman code";
static const char zc_msg_size_mismatch[] = "deflate_decompress: decompressed size does not match the expected size";
static const char zc_msg_too_large[]  = "deflate_decompress: decompressed output exceeds max_output";

/** @brief Sets a runtime error with a fixed message. */
static datamunge_status zc_fail(const char* message) { return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", message); }

/* ===================================================================================== */
/* Decoder                                                                               */
/* ===================================================================================== */

/** @brief LSB-first bit reader over a raw DEFLATE stream (at most one byte buffered). */
typedef struct zc_reader {
  const unsigned char* data;  /**< Stream bytes. */
  size_t               size;  /**< Their count. */
  size_t               pos;   /**< Next unread byte. */
  uint32_t             buf;   /**< Unconsumed bits of the current byte. */
  int                  count; /**< How many. */
} zc_reader;

/** @brief Next bit, or -1 at the end of the data. */
static inline int zc_get_bit(zc_reader* r) {
  int bit;
  if (r->count == 0) {
    if (r->pos >= r->size) return -1;
    r->buf   = r->data[r->pos++];
    r->count = 8;
  }
  bit = (int)(r->buf & 1u);
  r->buf >>= 1;
  --r->count;
  return bit;
}

/** @brief Next @p n (<= 13) bits as an LSB-first value, or -1 at the end of the data. */
static inline int zc_get_bits(zc_reader* r, int n) {
  int value = 0, i;
  for (i = 0; i < n; ++i) {
    const int bit = zc_get_bit(r);
    if (bit < 0) return -1;
    value |= bit << i;
  }
  return value;
}

/** @brief Next whole byte, or -1 at the end of the data. */
static inline int zc_get_byte(zc_reader* r) {
  if (r->pos >= r->size) return -1;
  return r->data[r->pos++];
}

/** @brief Canonical Huffman decode table: code counts per length and the symbols ordered by
 *         (length, symbol). 320 symbols cover the largest table (HLIT + HDIST lengths). */
typedef struct zc_huffman {
  int counts[ZC_MAX_BITS + 1]; /**< Codes per length. */
  int symbols[320];            /**< Symbols by (length, symbol). */
} zc_huffman;

/** @brief Builds @p table from @p n code lengths (n <= 320). */
static datamunge_status zc_build_huffman(zc_huffman* table, const int* lengths, size_t n) {
  int    offsets[ZC_MAX_BITS + 2];
  int    len;
  size_t symbol;
  memset(table->counts, 0, sizeof table->counts);
  for (symbol = 0; symbol < n; ++symbol) {
    len = lengths[symbol];
    if (len < 0 || len > ZC_MAX_BITS) return zc_fail("zlib_decompress: invalid Huffman code length");
    if (len > 0) ++table->counts[len];
  }
  offsets[0] = 0;
  offsets[1] = 0;
  for (len = 1; len <= ZC_MAX_BITS; ++len) offsets[len + 1] = offsets[len] + table->counts[len];
  for (symbol = 0; symbol < n; ++symbol) {
    len = lengths[symbol];
    if (len > 0) table->symbols[offsets[len]++] = (int)symbol;
  }
  return DATAMUNGE_OK;
}

/** @brief Decodes one symbol bit by bit: the symbol, -1 at the end of the data, or -2 for a
 *         bit pattern that is no code. */
static inline int zc_decode_symbol(zc_reader* r, const zc_huffman* table) {
  int code = 0, first = 0, index = 0, len;
  for (len = 1; len <= ZC_MAX_BITS; ++len) {
    const int bit = zc_get_bit(r);
    int       count;
    if (bit < 0) return -1;
    code |= bit;
    count = table->counts[len];
    if (code - first < count) return table->symbols[index + (code - first)];
    index += count;
    first += count;
    first <<= 1;
    code <<= 1;
  }
  return -2;
}

/** @brief The error of a failed zc_decode_symbol() result. */
static datamunge_status zc_symbol_error(int symbol) { return zc_fail(symbol == -1 ? zc_msg_eof : zc_msg_bad_code); }

/** @brief Output sink with a size limit: a caller buffer (cap == limit) or a growable one. */
typedef struct zc_out {
  unsigned char* bytes;    /**< Buffer. */
  size_t         size;     /**< Bytes written. */
  size_t         cap;      /**< Buffer capacity. */
  size_t         limit;    /**< Maximum size. */
  const char*    overflow; /**< Message when @c limit would be passed. */
  int            growable; /**< Whether @c bytes is library-owned and may grow. */
} zc_out;

/** @brief Grows a growable buffer so that @p n more bytes fit (geometric, capped at limit). */
static datamunge_status zc_out_grow(zc_out* o, size_t n) {
  size_t         want = o->cap < o->limit / 2 ? 2 * o->cap : o->limit;
  unsigned char* p;
  if (want < o->size + n) want = o->size + n;
  if (want < 64 && 64 <= o->limit) want = 64;
  p = (unsigned char*)datamunge_realloc(o->bytes, want);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "zlib_decompress: out of memory");
  o->bytes = p;
  o->cap   = want;
  return DATAMUNGE_OK;
}

/** @brief Checks that @p n more bytes stay within the limit and makes room for them. */
static inline datamunge_status zc_out_room(zc_out* o, size_t n) {
  if (n > o->limit - o->size) return zc_fail(o->overflow);
  if (n > o->cap - o->size) return zc_out_grow(o, n);
  return DATAMUNGE_OK;
}

/** @brief Decodes the symbols of one Huffman block up to its end-of-block code. */
static datamunge_status zc_inflate_block(zc_reader* r, const zc_huffman* lit, const zc_huffman* dist, zc_out* out) {
  for (;;) {
    const int symbol = zc_decode_symbol(r, lit);
    if (symbol < 0) return zc_symbol_error(symbol);
    if (symbol < 256) {
      DATAMUNGE_TRY(zc_out_room(out, 1));
      out->bytes[out->size++] = (unsigned char)symbol;
    } else if (symbol == 256) {
      return DATAMUNGE_OK;
    } else {
      const size_t length_index = (size_t)(symbol - 257);
      int          extra, length, dist_symbol, distance, i;
      size_t       from;
      if (length_index >= 29) return zc_fail("zlib_decompress: invalid length symbol");
      extra = zc_get_bits(r, zc_length_extra[length_index]);
      if (extra < 0) return zc_fail(zc_msg_eof);
      length      = zc_length_base[length_index] + extra;
      dist_symbol = zc_decode_symbol(r, dist);
      if (dist_symbol < 0) return zc_symbol_error(dist_symbol);
      if (dist_symbol >= 30) return zc_fail("zlib_decompress: invalid distance symbol");
      extra = zc_get_bits(r, zc_dist_extra[dist_symbol]);
      if (extra < 0) return zc_fail(zc_msg_eof);
      distance = zc_dist_base[dist_symbol] + extra;
      if ((size_t)distance > out->size) {
        return zc_fail("zlib_decompress: back-reference points before the start of the output");
      }
      DATAMUNGE_TRY(zc_out_room(out, (size_t)length));
      from = out->size - (size_t)distance;
      /* Byte by byte: the source may overlap the destination. */
      for (i = 0; i < length; ++i) out->bytes[out->size++] = out->bytes[from++];
    }
  }
}

/** @brief Copies one stored block (LEN, NLEN, raw bytes) after dropping the partial byte. */
static datamunge_status zc_inflate_stored(zc_reader* r, zc_out* out) {
  int          b[4], k;
  unsigned int len, nlen, i;
  r->buf   = 0;
  r->count = 0;
  for (k = 0; k < 4; ++k) {
    b[k] = zc_get_byte(r);
    if (b[k] < 0) return zc_fail(zc_msg_eof);
  }
  len  = (unsigned int)b[0] | ((unsigned int)b[1] << 8);
  nlen = (unsigned int)b[2] | ((unsigned int)b[3] << 8);
  if ((len ^ 0xFFFFu) != nlen) return zc_fail("zlib_decompress: corrupt stored block (LEN/NLEN mismatch)");
  DATAMUNGE_TRY(zc_out_room(out, len));
  /* The C++ original appended byte by byte, so a truncated block keeps its available prefix
   * before failing; the output is discarded on error either way. */
  for (i = 0; i < len; ++i) {
    const int c = zc_get_byte(r);
    if (c < 0) return zc_fail(zc_msg_eof);
    out->bytes[out->size++] = (unsigned char)c;
  }
  return DATAMUNGE_OK;
}

/** @brief Reads the code-length code and the literal/length and distance tables of a dynamic
 *         block, then decodes the block. */
static datamunge_status zc_inflate_dynamic(zc_reader* r, zc_out* out) {
  int        code_length_lengths[19];
  int        lengths[320 + 138];
  int        hlit, hdist, hclen, i, n = 0, v;
  zc_huffman code_length_table, lit_table, dist_table;

  if ((hlit = zc_get_bits(r, 5)) < 0) return zc_fail(zc_msg_eof);
  if ((hdist = zc_get_bits(r, 5)) < 0) return zc_fail(zc_msg_eof);
  if ((hclen = zc_get_bits(r, 4)) < 0) return zc_fail(zc_msg_eof);
  hlit += 257;
  hdist += 1;
  hclen += 4;

  memset(code_length_lengths, 0, sizeof code_length_lengths);
  for (i = 0; i < hclen; ++i) {
    if ((v = zc_get_bits(r, 3)) < 0) return zc_fail(zc_msg_eof);
    code_length_lengths[zc_code_length_order[i]] = v;
  }
  DATAMUNGE_TRY(zc_build_huffman(&code_length_table, code_length_lengths, 19));

  while (n < hlit + hdist) {
    const int symbol = zc_decode_symbol(r, &code_length_table);
    int       repeat, value;
    if (symbol < 0) return zc_symbol_error(symbol);
    if (symbol < 16) {
      lengths[n++] = symbol;
      continue;
    }
    if (symbol == 16) {
      if (n == 0) return zc_fail("zlib_decompress: repeat code with no previous length");
      if ((repeat = zc_get_bits(r, 2)) < 0) return zc_fail(zc_msg_eof);
      repeat += 3;
      value = lengths[n - 1];
    } else if (symbol == 17) {
      if ((repeat = zc_get_bits(r, 3)) < 0) return zc_fail(zc_msg_eof);
      repeat += 3;
      value = 0;
    } else if (symbol == 18) {
      if ((repeat = zc_get_bits(r, 7)) < 0) return zc_fail(zc_msg_eof);
      repeat += 11;
      value = 0;
    } else {
      return zc_fail("zlib_decompress: invalid code-length symbol");
    }
    for (i = 0; i < repeat; ++i) lengths[n++] = value;
  }
  if (n != hlit + hdist) return zc_fail("zlib_decompress: code-length sequence overran the declared table sizes");

  DATAMUNGE_TRY(zc_build_huffman(&lit_table, lengths, (size_t)hlit));
  DATAMUNGE_TRY(zc_build_huffman(&dist_table, lengths + hlit, (size_t)hdist));
  return zc_inflate_block(r, &lit_table, &dist_table, out);
}

/** @brief The fixed literal/length code lengths (RFC 1951 3.2.6). */
static void zc_fixed_literal_lengths(int* lengths) {
  int i;
  for (i = 0; i < 144; ++i) lengths[i] = 8;
  for (i = 144; i < 256; ++i) lengths[i] = 9;
  for (i = 256; i < 280; ++i) lengths[i] = 7;
  for (i = 280; i < 288; ++i) lengths[i] = 8;
}

/** @brief Inflates a raw DEFLATE stream into @p out, block by block up to the final one. */
static datamunge_status zc_inflate(const unsigned char* data, size_t size, zc_out* out) {
  zc_reader  r;
  int        final_block = 0, have_fixed = 0, bit, type;
  zc_huffman fixed_lit, fixed_dist;
  r.data  = data;
  r.size  = size;
  r.pos   = 0;
  r.buf   = 0;
  r.count = 0;
  while (!final_block) {
    if ((bit = zc_get_bit(&r)) < 0) return zc_fail(zc_msg_eof);
    final_block = bit != 0;
    if ((type = zc_get_bits(&r, 2)) < 0) return zc_fail(zc_msg_eof);
    switch (type) {
      case 0:
        DATAMUNGE_TRY(zc_inflate_stored(&r, out));
        break;
      case 1:
        if (!have_fixed) {
          int lengths[288], i;
          zc_fixed_literal_lengths(lengths);
          zc_build_huffman(&fixed_lit, lengths, 288);
          for (i = 0; i < 30; ++i) lengths[i] = 5;
          zc_build_huffman(&fixed_dist, lengths, 30);
          have_fixed = 1;
        }
        DATAMUNGE_TRY(zc_inflate_block(&r, &fixed_lit, &fixed_dist, out));
        break;
      case 2:
        DATAMUNGE_TRY(zc_inflate_dynamic(&r, out));
        break;
      default:
        return zc_fail("deflate_decompress: reserved (invalid) block type");
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Checks the zlib header, inflates the payload and checks the Adler-32 trailer. */
static datamunge_status zc_zlib_unwrap(const unsigned char* data, size_t size, zc_out* out) {
  unsigned int cmf, flg;
  uint32_t     expected_adler;
  size_t       t;
  if (size < 6) return zc_fail("zlib_decompress: input too short to be a valid zlib stream");
  cmf = data[0];
  flg = data[1];
  if ((cmf & 0x0Fu) != 8 || (cmf >> 4) > 7) {
    return zc_fail("zlib_decompress: unsupported compression method (only DEFLATE/method 8 is supported)");
  }
  if (((cmf << 8) | flg) % 31 != 0) return zc_fail("zlib_decompress: invalid zlib header checksum");
  if (flg & 0x20u) return zc_fail("zlib_decompress: preset dictionaries are not supported");

  DATAMUNGE_TRY(zc_inflate(data + 2, size - 2 - 4, out));

  t = size - 4;
  expected_adler = ((uint32_t)data[t] << 24) | ((uint32_t)data[t + 1] << 16) | ((uint32_t)data[t + 2] << 8) |
                   (uint32_t)data[t + 3];
  if (expected_adler != datamunge_algorithms_adler32(out->bytes, out->size)) {
    return zc_fail("zlib_decompress: Adler-32 checksum mismatch (corrupt data)");
  }
  return DATAMUNGE_OK;
}

/** @brief A sink over the caller buffer of a sized decompressor. */
static zc_out zc_sized_out(unsigned char* out, size_t expected_size) {
  zc_out o;
  o.bytes    = out;
  o.size     = 0;
  o.cap      = expected_size;
  o.limit    = expected_size;
  o.overflow = zc_msg_size_mismatch;
  o.growable = 0;
  return o;
}

/** @brief A growable sink of a limited decompressor with initial capacity
 *         min(max_output, 4 * size) (at least one byte). */
static datamunge_status zc_limited_out(zc_out* o, size_t size, size_t max_output) {
  const size_t guess = size <= SIZE_MAX / 4 ? 4 * size : SIZE_MAX;
  o->cap      = guess < max_output ? guess : max_output;
  o->size     = 0;
  o->limit    = max_output;
  o->overflow = zc_msg_too_large;
  o->growable = 1;
  o->bytes    = (unsigned char*)datamunge_alloc(o->cap ? o->cap : 1);
  if (!o->bytes) return datamunge_error(DATAMUNGE_NO_MEMORY, "zlib_decompress: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Hands a limited sink's buffer to the caller, or frees it after an error. */
static datamunge_status zc_finish_limited(zc_out* o, datamunge_status status, unsigned char** out, size_t* out_size) {
  if (status != DATAMUNGE_OK) {
    datamunge_free(o->bytes);
    return status;
  }
  *out      = o->bytes;
  *out_size = o->size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_deflate_decompress(const unsigned char* data, size_t size, unsigned char* out,
                                                    size_t expected_size) {
  zc_out o = zc_sized_out(out, expected_size);
  DATAMUNGE_TRY(zc_inflate(data, size, &o));
  if (o.size != expected_size) return zc_fail(zc_msg_size_mismatch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_deflate_decompress_limited(const unsigned char* data, size_t size, size_t max_output,
                                                            unsigned char** out, size_t* out_size) {
  zc_out o;
  *out      = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(zc_limited_out(&o, size, max_output));
  return zc_finish_limited(&o, zc_inflate(data, size, &o), out, out_size);
}

datamunge_status datamunge_image_zlib_decompress(const unsigned char* data, size_t size, unsigned char* out,
                                                 size_t expected_size) {
  zc_out o = zc_sized_out(out, expected_size);
  DATAMUNGE_TRY(zc_zlib_unwrap(data, size, &o));
  if (o.size != expected_size) return zc_fail(zc_msg_size_mismatch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_zlib_decompress_limited(const unsigned char* data, size_t size, size_t max_output,
                                                         unsigned char** out, size_t* out_size) {
  zc_out o;
  *out      = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(zc_limited_out(&o, size, max_output));
  return zc_finish_limited(&o, zc_zlib_unwrap(data, size, &o), out, out_size);
}

/* ===================================================================================== */
/* Encoder                                                                               */
/* ===================================================================================== */

enum {
  ZC_NUM_LITLEN        = 286,
  ZC_NUM_DIST          = 30,
  ZC_WINDOW_SIZE       = 32768,
  ZC_WINDOW_MASK       = ZC_WINDOW_SIZE - 1,
  ZC_MIN_MATCH         = 3,
  ZC_MAX_MATCH         = 258,
  ZC_TOO_FAR           = 4096, /* length-3 matches farther than this aren't worth it */
  ZC_MAX_BLOCK_SYMBOLS = 16383,
  ZC_MAX_STORED_BLOCK  = 65535,
  ZC_HASH_BITS         = 15
};

/** @brief LSB-first bit writer into a growing buffer; Huffman codes are stored pre-reversed. A
 *         failed allocation sets @c oom and drops further output. */
typedef struct zc_writer {
  unsigned char* bytes;  /**< Output. */
  size_t         size;   /**< Bytes written. */
  size_t         cap;    /**< Capacity. */
  uint64_t       buffer; /**< Pending bits. */
  int            count;  /**< How many. */
  int            oom;    /**< Whether an allocation failed. */
} zc_writer;

/** @brief Makes room for @p n more bytes (sets @c oom on failure). */
static int zc_writer_reserve(zc_writer* w, size_t n) {
  size_t         want;
  unsigned char* p;
  if (w->oom) return 0;
  if (n <= w->cap - w->size) return 1;
  want = w->cap <= SIZE_MAX / 2 ? 2 * w->cap : SIZE_MAX;
  if (want - w->size < n) want = w->size + n;
  p = (unsigned char*)datamunge_realloc(w->bytes, want);
  if (!p) {
    w->oom = 1;
    return 0;
  }
  w->bytes = p;
  w->cap   = want;
  return 1;
}

/** @brief Appends the low @p n (<= 16) bits of @p value. */
static inline void zc_put(zc_writer* w, uint32_t value, int n) {
  w->buffer |= (uint64_t)value << w->count;
  w->count += n;
  if (w->count >= 8) {
    if (w->cap - w->size < 8 && !zc_writer_reserve(w, 8)) return;
    while (w->count >= 8) {
      w->bytes[w->size++] = (unsigned char)(w->buffer & 0xFFu);
      w->buffer >>= 8;
      w->count -= 8;
    }
  }
}

/** @brief Pads to a byte boundary with zero bits. */
static void zc_align(zc_writer* w) {
  if (w->count > 0) zc_put(w, 0, 8 - w->count);
}

/** @brief Appends raw bytes (only on a byte boundary). */
static void zc_put_bytes(zc_writer* w, const unsigned char* data, size_t n) {
  if (!zc_writer_reserve(w, n)) return;
  memcpy(w->bytes + w->size, data, n);
  w->size += n;
}

/** @brief Emits @p size bytes as stored blocks of at most 65535 bytes (one empty block for
 *         size 0); the last is final when @p final_block. */
static void zc_emit_stored(const unsigned char* data, size_t size, int final_block, zc_writer* w) {
  size_t offset = 0;
  do {
    const size_t n    = size - offset < ZC_MAX_STORED_BLOCK ? size - offset : ZC_MAX_STORED_BLOCK;
    const int    last = offset + n >= size;
    zc_put(w, final_block && last ? 1u : 0u, 1);
    zc_put(w, 0, 2);
    zc_align(w);
    zc_put(w, (uint32_t)n, 16);
    zc_put(w, (uint32_t)(~n & 0xFFFFu), 16);
    if (n > 0) zc_put_bytes(w, data + offset, n);
    offset += n;
  } while (offset < size);
}

/** @brief Canonical codes (RFC 1951 3.2.2) of @p n lengths, bit-reversed for LSB-first output. */
static void zc_canonical_codes(const uint8_t* lengths, size_t n, uint16_t* codes) {
  uint16_t bl_count[ZC_MAX_BITS + 2], next_code[ZC_MAX_BITS + 2];
  uint16_t code = 0;
  size_t   s;
  int      bits;
  memset(bl_count, 0, sizeof bl_count);
  memset(next_code, 0, sizeof next_code);
  for (s = 0; s < n; ++s)
    if (lengths[s] > 0) ++bl_count[lengths[s]];
  for (bits = 1; bits <= ZC_MAX_BITS; ++bits) {
    code            = (uint16_t)((code + bl_count[bits - 1]) << 1);
    next_code[bits] = code;
  }
  for (s = 0; s < n; ++s) {
    const int len = lengths[s];
    uint16_t  c, rev = 0;
    int       i;
    codes[s] = 0;
    if (len == 0) continue;
    c = next_code[len]++;
    for (i = 0; i < len; ++i) {
      rev = (uint16_t)(((unsigned)rev << 1) | (c & 1u));
      c   = (uint16_t)(c >> 1);
    }
    codes[s] = rev;
  }
}

/** @brief A package-merge item: a leaf (symbol >= 0) or a package (-1). */
typedef struct zc_item {
  uint64_t weight; /**< Total frequency. */
  int      symbol; /**< Leaf symbol, or -1. */
} zc_item;

/** @brief Items per package-merge level: a level holds n leaves plus at most n - 1 packages. */
enum { ZC_LEVEL_CAP = 2 * ZC_NUM_LITLEN };

/** @brief Scratch space of zc_limited_code_lengths(). */
typedef struct zc_lengths_work {
  zc_item leaves[ZC_NUM_LITLEN];                 /**< Used symbols by (weight, symbol). */
  zc_item levels[ZC_MAX_BITS][ZC_LEVEL_CAP];     /**< Package-merge lists. */
  size_t  level_size[ZC_MAX_BITS];               /**< Their sizes. */
} zc_lengths_work;

/** @brief qsort order: weight, then symbol (= a stable sort of leaves in symbol order). */
static int zc_item_less(const void* a, const void* b) {
  const zc_item* x = (const zc_item*)a;
  const zc_item* y = (const zc_item*)b;
  if (x->weight != y->weight) return x->weight < y->weight ? -1 : 1;
  return (x->symbol > y->symbol) - (x->symbol < y->symbol);
}

/** @brief Length-limited Huffman code lengths of @p nf (<= 286) frequencies via package-merge
 *         (optimal for the limit); unused symbols get 0. */
static void zc_limited_code_lengths(const uint32_t* freqs, size_t nf, int max_bits, uint8_t* lengths,
                                    zc_lengths_work* ws) {
  size_t n = 0, s, k, count;
  for (s = 0; s < nf; ++s) {
    lengths[s] = 0;
    if (freqs[s] > 0) {
      ws->leaves[n].weight = freqs[s];
      ws->leaves[n].symbol = (int)s;
      ++n;
    }
  }
  if (n == 0) return;
  qsort(ws->leaves, n, sizeof(zc_item), zc_item_less);
  if (n == 1) {
    lengths[ws->leaves[0].symbol] = 1;
    return;
  }

  memcpy(ws->levels[0], ws->leaves, n * sizeof(zc_item));
  ws->level_size[0] = n;
  for (k = 1; k < (size_t)max_bits; ++k) {
    const zc_item* prev  = ws->levels[k - 1];
    const size_t   psize = ws->level_size[k - 1];
    zc_item*       cur   = ws->levels[k];
    size_t         li = 0, pi = 0, m = 0;
    while (li < n || pi + 1 < psize) {
      const int take_leaf = pi + 1 >= psize || (li < n && ws->leaves[li].weight <= prev[pi].weight + prev[pi + 1].weight);
      if (take_leaf) {
        cur[m++] = ws->leaves[li++];
      } else {
        cur[m].weight = prev[pi].weight + prev[pi + 1].weight;
        cur[m].symbol = -1;
        ++m;
        pi += 2;
      }
    }
    ws->level_size[k] = m;
  }

  /* Each appearance of a leaf among the first 2n-2 top-level items (recursively) adds one bit;
   * the packages among the first `count` items of a level consume the first 2 * packages
   * items of the level below. */
  k     = (size_t)max_bits - 1;
  count = 2 * n - 2;
  for (;;) {
    size_t packages = 0, i;
    for (i = 0; i < count; ++i) {
      const zc_item* it = &ws->levels[k][i];
      if (it->symbol >= 0) ++lengths[it->symbol];
      else ++packages;
    }
    if (packages == 0 || k == 0) break;
    --k;
    count = 2 * packages;
  }
}

/** @brief Gives unused symbols frequency 1 until two are used (every decoder then sees a
 *         complete code). */
static void zc_ensure_two_symbols(uint32_t* freqs, size_t n) {
  int    used = 0;
  size_t s;
  for (s = 0; s < n; ++s) used += freqs[s] > 0 ? 1 : 0;
  for (s = 0; s < n && used < 2; ++s) {
    if (freqs[s] == 0) {
      freqs[s] = 1;
      ++used;
    }
  }
}

/** @brief An LZ77 symbol: a literal (dist 0) or a (length, distance) match. */
typedef struct zc_symbol {
  uint16_t litlen; /**< Literal byte or match length. */
  uint16_t dist;   /**< 0 for a literal. */
} zc_symbol;

/** @brief A run-length coded code length (symbols 0-18 with extra bits). */
typedef struct zc_rle_item {
  uint8_t symbol; /**< Code-length symbol. */
  uint8_t extra;  /**< Its extra-bits value. */
} zc_rle_item;

/** @brief Run-length codes @p n code lengths (RFC 1951 3.2.7); returns the item count. */
static size_t zc_rle_code_lengths(const uint8_t* lengths, size_t n, zc_rle_item* items) {
  size_t m = 0, i = 0;
  while (i < n) {
    const uint8_t v   = lengths[i];
    size_t        run = 1;
    while (i + run < n && lengths[i + run] == v) ++run;
    i += run;
    if (v == 0) {
      while (run >= 11) {
        const size_t r = run < 138 ? run : 138;
        items[m].symbol = 18;
        items[m].extra  = (uint8_t)(r - 11);
        ++m;
        run -= r;
      }
      if (run >= 3) {
        items[m].symbol = 17;
        items[m].extra  = (uint8_t)(run - 3);
        ++m;
        run = 0;
      }
    } else {
      items[m].symbol = v;
      items[m].extra  = 0;
      ++m;
      --run;
      while (run >= 3) {
        const size_t r = run < 6 ? run : 6;
        items[m].symbol = 16;
        items[m].extra  = (uint8_t)(r - 3);
        ++m;
        run -= r;
      }
    }
    for (; run > 0; --run) {
      items[m].symbol = v;
      items[m].extra  = 0;
      ++m;
    }
  }
  return m;
}

/** @brief Block encoder state: buffered symbols, code tables and Huffman scratch space. */
typedef struct zc_encoder {
  const unsigned char* data;                         /**< Input. */
  zc_writer*           writer;                       /**< Output. */
  zc_symbol*           symbols;                      /**< Buffered symbols of the block. */
  size_t               nsymbols;                     /**< Their count. */
  size_t               raw_start;                    /**< First input byte of the block. */
  size_t               raw_end;                      /**< One past its last. */
  uint8_t              length_code[ZC_MAX_MATCH + 1]; /**< Match length -> length code. */
  uint8_t              dist_code[512];               /**< dist-1 < 256 -> [dist-1]; else 256 + ((dist-1) >> 7). */
  uint8_t              fixed_lit_len[288];           /**< Fixed literal/length code lengths. */
  uint16_t             fixed_lit_codes[288];         /**< Their codes. */
  uint8_t              fixed_dist_len[30];           /**< Fixed distance code lengths. */
  uint16_t             fixed_dist_codes[30];         /**< Their codes. */
  zc_lengths_work      work;                         /**< Package-merge scratch. */
} zc_encoder;

/** @brief Distance code of distance @p d (1..32768). */
static inline int zc_dist_code_of(const zc_encoder* e, size_t d) {
  const size_t v = d - 1;
  return v < 256 ? e->dist_code[v] : e->dist_code[256 + (v >> 7)];
}

/** @brief Fills the length/distance code tables and the fixed codes. */
static void zc_encoder_tables(zc_encoder* e) {
  int c, len, d, lengths[288], i;
  memset(e->length_code, 0, sizeof e->length_code);
  memset(e->dist_code, 0, sizeof e->dist_code);
  for (c = 0; c < 29; ++c)
    for (len = zc_length_base[c]; len < zc_length_base[c] + (1 << zc_length_extra[c]) && len <= ZC_MAX_MATCH; ++len)
      e->length_code[len] = (uint8_t)c;
  for (c = 0; c < 30; ++c) {
    for (d = zc_dist_base[c]; d < zc_dist_base[c] + (1 << zc_dist_extra[c]); ++d) {
      const int v = d - 1;
      if (v < 256) e->dist_code[v] = (uint8_t)c;
      else e->dist_code[256 + (v >> 7)] = (uint8_t)c;
    }
  }
  zc_fixed_literal_lengths(lengths);
  for (i = 0; i < 288; ++i) e->fixed_lit_len[i] = (uint8_t)lengths[i];
  for (i = 0; i < 30; ++i) e->fixed_dist_len[i] = 5;
  zc_canonical_codes(e->fixed_lit_len, 288, e->fixed_lit_codes);
  zc_canonical_codes(e->fixed_dist_len, 30, e->fixed_dist_codes);
}

/** @brief Writes the buffered symbols with the given codes, then end-of-block. */
static void zc_emit_symbols(zc_encoder* e, const uint8_t* lit_len, const uint16_t* lit_codes, const uint8_t* dist_len,
                            const uint16_t* dist_codes) {
  zc_writer* w = e->writer;
  size_t     k;
  for (k = 0; k < e->nsymbols; ++k) {
    const zc_symbol s = e->symbols[k];
    size_t          lc, dc;
    if (s.dist == 0) {
      zc_put(w, lit_codes[s.litlen], lit_len[s.litlen]);
      continue;
    }
    lc = e->length_code[s.litlen];
    zc_put(w, lit_codes[257 + lc], lit_len[257 + lc]);
    if (zc_length_extra[lc] > 0) zc_put(w, (uint32_t)(s.litlen - zc_length_base[lc]), zc_length_extra[lc]);
    dc = (size_t)zc_dist_code_of(e, s.dist);
    zc_put(w, dist_codes[dc], dist_len[dc]);
    if (zc_dist_extra[dc] > 0) zc_put(w, (uint32_t)(s.dist - zc_dist_base[dc]), zc_dist_extra[dc]);
  }
  zc_put(w, lit_codes[256], lit_len[256]);
}

/** @brief Emits the buffered block as the cheapest of stored / fixed / dynamic Huffman. */
static void zc_flush(zc_encoder* e, int final_block) {
  uint32_t    lit_freq[ZC_NUM_LITLEN], dist_freq[ZC_NUM_DIST];
  uint32_t    lit_tree_freq[ZC_NUM_LITLEN], dist_tree_freq[ZC_NUM_DIST], cl_freq[19];
  uint8_t     lit_len[ZC_NUM_LITLEN], dist_len[ZC_NUM_DIST], cl_len[19];
  uint8_t     all_lengths[ZC_NUM_LITLEN + ZC_NUM_DIST];
  zc_rle_item rle[ZC_NUM_LITLEN + ZC_NUM_DIST];
  uint64_t    extra_bits = 0, fixed_cost, dynamic_cost, stored_cost;
  size_t      k, nrle, raw_size, chunks;
  int         s, hlit, hdist, hclen, first_pad, i;
  zc_writer*  w = e->writer;

  memset(lit_freq, 0, sizeof lit_freq);
  memset(dist_freq, 0, sizeof dist_freq);
  lit_freq[256] = 1;
  for (k = 0; k < e->nsymbols; ++k) {
    const zc_symbol sym = e->symbols[k];
    if (sym.dist == 0) {
      ++lit_freq[sym.litlen];
    } else {
      const int lc = e->length_code[sym.litlen];
      const int dc = zc_dist_code_of(e, sym.dist);
      ++lit_freq[257 + lc];
      ++dist_freq[dc];
      extra_bits += (uint64_t)(zc_length_extra[lc] + zc_dist_extra[dc]);
    }
  }

  /* Fixed-Huffman cost. */
  fixed_cost = 3 + extra_bits;
  for (s = 0; s < ZC_NUM_LITLEN; ++s) fixed_cost += (uint64_t)lit_freq[s] * e->fixed_lit_len[s];
  for (s = 0; s < ZC_NUM_DIST; ++s) fixed_cost += (uint64_t)dist_freq[s] * 5u;

  /* Dynamic-Huffman trees, header and cost. */
  memcpy(lit_tree_freq, lit_freq, sizeof lit_freq);
  memcpy(dist_tree_freq, dist_freq, sizeof dist_freq);
  zc_ensure_two_symbols(lit_tree_freq, ZC_NUM_LITLEN);
  zc_ensure_two_symbols(dist_tree_freq, ZC_NUM_DIST);
  zc_limited_code_lengths(lit_tree_freq, ZC_NUM_LITLEN, 15, lit_len, &e->work);
  zc_limited_code_lengths(dist_tree_freq, ZC_NUM_DIST, 15, dist_len, &e->work);
  hlit = ZC_NUM_LITLEN;
  while (hlit > 257 && lit_len[hlit - 1] == 0) --hlit;
  hdist = ZC_NUM_DIST;
  while (hdist > 1 && dist_len[hdist - 1] == 0) --hdist;
  memcpy(all_lengths, lit_len, (size_t)hlit);
  memcpy(all_lengths + hlit, dist_len, (size_t)hdist);
  nrle = zc_rle_code_lengths(all_lengths, (size_t)(hlit + hdist), rle);
  memset(cl_freq, 0, sizeof cl_freq);
  for (k = 0; k < nrle; ++k) ++cl_freq[rle[k].symbol];
  zc_ensure_two_symbols(cl_freq, 19);
  zc_limited_code_lengths(cl_freq, 19, 7, cl_len, &e->work);
  hclen = 19;
  while (hclen > 4 && cl_len[zc_code_length_order[hclen - 1]] == 0) --hclen;

  dynamic_cost = 3 + 14 + 3 * (uint64_t)hclen + extra_bits;
  for (k = 0; k < nrle; ++k) {
    const uint8_t sym = rle[k].symbol;
    dynamic_cost += cl_len[sym] + (sym == 16 ? 2u : sym == 17 ? 3u : sym == 18 ? 7u : 0u);
  }
  for (s = 0; s < ZC_NUM_LITLEN; ++s) dynamic_cost += (uint64_t)lit_freq[s] * lit_len[s];
  for (s = 0; s < ZC_NUM_DIST; ++s) dynamic_cost += (uint64_t)dist_freq[s] * dist_len[s];

  /* Stored cost: every chunk is header + pad to byte + LEN/NLEN + raw bytes. */
  raw_size  = e->raw_end - e->raw_start;
  chunks    = raw_size == 0 ? 1 : (raw_size + ZC_MAX_STORED_BLOCK - 1) / ZC_MAX_STORED_BLOCK;
  first_pad = (8 - (w->count + 3) % 8) % 8;
  stored_cost = (uint64_t)first_pad + 3 + 8 * ((uint64_t)chunks - 1) + 32 * (uint64_t)chunks + 8 * (uint64_t)raw_size;

  if (stored_cost <= fixed_cost && stored_cost <= dynamic_cost) {
    zc_emit_stored(e->data + e->raw_start, raw_size, final_block, w);
  } else if (fixed_cost <= dynamic_cost) {
    zc_put(w, final_block ? 1u : 0u, 1);
    zc_put(w, 1, 2);
    zc_emit_symbols(e, e->fixed_lit_len, e->fixed_lit_codes, e->fixed_dist_len, e->fixed_dist_codes);
  } else {
    uint16_t cl_codes[19], lit_codes[ZC_NUM_LITLEN], dist_codes[ZC_NUM_DIST];
    zc_put(w, final_block ? 1u : 0u, 1);
    zc_put(w, 2, 2);
    zc_put(w, (uint32_t)(hlit - 257), 5);
    zc_put(w, (uint32_t)(hdist - 1), 5);
    zc_put(w, (uint32_t)(hclen - 4), 4);
    for (i = 0; i < hclen; ++i) zc_put(w, cl_len[zc_code_length_order[i]], 3);
    zc_canonical_codes(cl_len, 19, cl_codes);
    for (k = 0; k < nrle; ++k) {
      const zc_rle_item it = rle[k];
      zc_put(w, cl_codes[it.symbol], cl_len[it.symbol]);
      if (it.symbol == 16) zc_put(w, it.extra, 2);
      else if (it.symbol == 17) zc_put(w, it.extra, 3);
      else if (it.symbol == 18) zc_put(w, it.extra, 7);
    }
    zc_canonical_codes(lit_len, ZC_NUM_LITLEN, lit_codes);
    zc_canonical_codes(dist_len, ZC_NUM_DIST, dist_codes);
    zc_emit_symbols(e, lit_len, lit_codes, dist_len, dist_codes);
  }

  e->nsymbols  = 0;
  e->raw_start = e->raw_end;
}

/** @brief Buffers a literal (flushing a full block). */
static inline void zc_literal(zc_encoder* e, unsigned char c) {
  e->symbols[e->nsymbols].litlen = c;
  e->symbols[e->nsymbols].dist   = 0;
  ++e->nsymbols;
  ++e->raw_end;
  if (e->nsymbols >= ZC_MAX_BLOCK_SYMBOLS) zc_flush(e, 0);
}

/** @brief Buffers a match (flushing a full block). */
static inline void zc_match(zc_encoder* e, int length, size_t distance) {
  e->symbols[e->nsymbols].litlen = (uint16_t)length;
  e->symbols[e->nsymbols].dist   = (uint16_t)distance;
  ++e->nsymbols;
  e->raw_end += (size_t)length;
  if (e->nsymbols >= ZC_MAX_BLOCK_SYMBOLS) zc_flush(e, 0);
}

/** @brief zlib's per-level tuning: good_length, max_lazy, nice_length, max_chain; levels 1-3
 *         are greedy. */
typedef struct zc_level {
  int good;  /**< Shorten the chain search once a match this long is known. */
  int lazy;  /**< Lazy matching stops above this length (greedy: insert limit). */
  int nice;  /**< Stop searching at this length. */
  int chain; /**< Maximum chain steps. */
} zc_level;

static const zc_level zc_levels[10] = {{0, 0, 0, 0},     {4, 4, 8, 4},      {4, 5, 16, 8},      {4, 6, 32, 32},
                                       {4, 4, 16, 16},   {8, 16, 32, 32},   {8, 16, 128, 128},  {8, 32, 128, 256},
                                       {32, 128, 258, 1024}, {32, 258, 258, 4096}};

/** @brief Hash-chain match finder over the whole input. Chain entries are (pos + 1) mod 2^32;
 *         0 means empty. Positions are searched before being inserted. */
typedef struct zc_finder {
  const unsigned char* data; /**< Input. */
  size_t               size; /**< Its size. */
  uint32_t*            head; /**< 2^15 hash heads. */
  uint32_t*            prev; /**< 32 KiB chain links. */
} zc_finder;

static inline uint32_t zc_tag(size_t pos) { return (uint32_t)(pos + 1); }

static inline uint64_t zc_load64(const unsigned char* p) {
  uint64_t v;
  memcpy(&v, p, sizeof v);
  return v;
}

static inline uint32_t zc_hash(const zc_finder* f, size_t pos) {
  const uint32_t v = (uint32_t)f->data[pos] | ((uint32_t)f->data[pos + 1] << 8) | ((uint32_t)f->data[pos + 2] << 16);
  return (uint32_t)(v * 2654435761u) >> (32 - ZC_HASH_BITS);
}

static inline void zc_insert(zc_finder* f, size_t pos) {
  uint32_t h;
  if (pos + 2 >= f->size) return;
  h                              = zc_hash(f, pos);
  f->prev[pos & ZC_WINDOW_MASK]  = f->head[h];
  f->head[h]                     = zc_tag(pos);
}

/** @brief Longest match at @p pos strictly longer than @p best_so_far (>= 2); 0 if none. */
static int zc_longest(const zc_finder* f, size_t pos, int best_so_far, int chain, const zc_level* cfg, size_t* distance) {
  const unsigned char* q;
  int                  max_len, best, nice, found = 0;
  uint32_t             t;
  if (pos + 2 >= f->size) return 0;
  max_len = (int)(f->size - pos < ZC_MAX_MATCH ? f->size - pos : (size_t)ZC_MAX_MATCH);
  best    = best_so_far < ZC_MIN_MATCH - 1 ? ZC_MIN_MATCH - 1 : best_so_far;
  if (best >= max_len) return 0;
  if (best_so_far >= cfg->good) chain >>= 2;
  nice = max_len < cfg->nice ? max_len : cfg->nice;
  q    = f->data + pos;
  t    = f->head[zc_hash(f, pos)];
  while (t != 0 && chain-- > 0) {
    const uint32_t       dist = zc_tag(pos) - t; /* mod 2^32; candidates are byte-verified anyway */
    size_t               cand;
    const unsigned char* p;
    if (dist == 0 || dist > ZC_WINDOW_SIZE || dist > pos) break;
    cand = pos - dist;
    p    = f->data + cand;
    if (p[best] == q[best] && p[best - 1] == q[best - 1] && p[0] == q[0] && p[1] == q[1]) {
      int len = 2;
      while (len + 8 <= max_len && zc_load64(p + len) == zc_load64(q + len)) len += 8;
      while (len < max_len && p[len] == q[len]) ++len;
      if (len > best) {
        best      = len;
        found     = len;
        *distance = pos - cand;
        if (len >= nice) break;
      }
    }
    t = f->prev[cand & ZC_WINDOW_MASK];
  }
  return found;
}

/** @brief Whether a match is a length-3 match too far away to pay off. */
static inline int zc_too_far(int len, size_t dist) { return len == ZC_MIN_MATCH && dist > ZC_TOO_FAR; }

/** @brief Appends the raw DEFLATE stream of @p data at @p level (0..9) to @p w. */
static datamunge_status zc_deflate_into(const unsigned char* d, size_t n, int level, zc_writer* w) {
  const zc_level*  cfg = &zc_levels[level];
  zc_finder        finder;
  zc_encoder*      e;
  datamunge_status status = DATAMUNGE_OK;

  if (level == 0) {
    zc_emit_stored(d, n, 1, w);
    zc_align(w);
    return DATAMUNGE_OK;
  }

  finder.data = d;
  finder.size = n;
  finder.head = (uint32_t*)datamunge_calloc((size_t)1 << ZC_HASH_BITS, sizeof(uint32_t));
  finder.prev = (uint32_t*)datamunge_calloc(ZC_WINDOW_SIZE, sizeof(uint32_t));
  e           = (zc_encoder*)datamunge_alloc(sizeof(zc_encoder));
  if (e) e->symbols = (zc_symbol*)datamunge_alloc(ZC_MAX_BLOCK_SYMBOLS * sizeof(zc_symbol));
  if (!finder.head || !finder.prev || !e || !e->symbols) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "zlib_compress: out of memory");
    goto done;
  }
  e->data      = d;
  e->writer    = w;
  e->nsymbols  = 0;
  e->raw_start = 0;
  e->raw_end   = 0;
  zc_encoder_tables(e);

  if (level <= 3) { /* greedy */
    size_t i = 0;
    while (i < n) {
      size_t dist = 0;
      int    len  = zc_longest(&finder, i, 0, cfg->chain, cfg, &dist);
      if (zc_too_far(len, dist)) len = 0;
      if (len >= ZC_MIN_MATCH) {
        zc_match(e, len, dist);
        if (len <= cfg->lazy) {
          size_t j;
          for (j = i; j < i + (size_t)len; ++j) zc_insert(&finder, j);
        } else {
          zc_insert(&finder, i);
        }
        i += (size_t)len;
      } else {
        zc_insert(&finder, i);
        zc_literal(e, d[i]);
        ++i;
      }
    }
  } else { /* lazy: defer a match by one byte if the next position has a longer one */
    size_t i = 0, prev_dist = 0;
    int    prev_len = 0, pending = 0; /* pending: d[i-1] not yet emitted */
    while (i < n) {
      int    cur_len  = 0;
      size_t cur_dist = 0;
      if (prev_len < cfg->lazy) {
        cur_len = zc_longest(&finder, i, prev_len, cfg->chain, cfg, &cur_dist);
        if (zc_too_far(cur_len, cur_dist)) cur_len = 0;
      }
      zc_insert(&finder, i);
      if (prev_len >= ZC_MIN_MATCH && cur_len <= prev_len) {
        const size_t end = i - 1 + (size_t)prev_len;
        size_t       j;
        zc_match(e, prev_len, prev_dist);
        for (j = i + 1; j < end; ++j) zc_insert(&finder, j);
        i        = end;
        prev_len = 0;
        pending  = 0;
      } else {
        if (pending) zc_literal(e, d[i - 1]);
        pending   = 1;
        prev_len  = cur_len;
        prev_dist = cur_dist;
        ++i;
      }
    }
    if (pending) zc_literal(e, d[n - 1]);
  }
  zc_flush(e, 1);
  zc_align(w);

done:
  if (e) datamunge_free(e->symbols);
  datamunge_free(e);
  datamunge_free(finder.head);
  datamunge_free(finder.prev);
  return status;
}

/** @brief Maps -1 to 6 and rejects levels outside 0..9. */
static datamunge_status zc_checked_level(int* level) {
  if (*level == -1) *level = 6;
  if (*level < 0 || *level > 9) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zlib_compress: level must be in -1..9");
  }
  return DATAMUNGE_OK;
}

/** @brief Starts a writer with capacity @p cap. */
static datamunge_status zc_writer_init(zc_writer* w, size_t cap) {
  w->bytes  = (unsigned char*)datamunge_alloc(cap ? cap : 1);
  w->size   = 0;
  w->cap    = cap ? cap : 1;
  w->buffer = 0;
  w->count  = 0;
  w->oom    = 0;
  if (!w->bytes) return datamunge_error(DATAMUNGE_NO_MEMORY, "zlib_compress: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Hands the writer's buffer to the caller, or frees it after an error. */
static datamunge_status zc_writer_finish(zc_writer* w, datamunge_status status, unsigned char** out, size_t* out_size) {
  if (status == DATAMUNGE_OK && w->oom) status = datamunge_error(DATAMUNGE_NO_MEMORY, "zlib_compress: out of memory");
  if (status != DATAMUNGE_OK) {
    datamunge_free(w->bytes);
    return status;
  }
  *out      = w->bytes;
  *out_size = w->size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_image_deflate_compress(const unsigned char* data, size_t size, int level, unsigned char** out,
                                                  size_t* out_size) {
  zc_writer w;
  *out      = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(zc_checked_level(&level));
  DATAMUNGE_TRY(zc_writer_init(&w, size / 2 + 64));
  return zc_writer_finish(&w, zc_deflate_into(data, size, level, &w), out, out_size);
}

datamunge_status datamunge_image_zlib_compress(const unsigned char* data, size_t size, int level, unsigned char** out,
                                               size_t* out_size) {
  zc_writer        w;
  datamunge_status status;
  uint32_t         checksum;
  int              shift;
  unsigned char    header[2];
  *out      = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(zc_checked_level(&level));
  DATAMUNGE_TRY(zc_writer_init(&w, level == 0 ? size + size / 65535 * 5 + 11 : size / 2 + 64));
  /* CMF 0x78 (deflate, 32K window); FLG carries zlib's FLEVEL hint and a valid FCHECK. */
  header[0] = 0x78;
  header[1] = (unsigned char)(level <= 1 ? 0x01 : level <= 5 ? 0x5E : level == 6 ? 0x9C : 0xDA);
  zc_put_bytes(&w, header, 2);
  status = zc_deflate_into(data, size, level, &w);
  if (status == DATAMUNGE_OK) {
    unsigned char trailer[4];
    checksum = datamunge_algorithms_adler32(data, size);
    for (shift = 24; shift >= 0; shift -= 8) trailer[(24 - shift) / 8] = (unsigned char)((checksum >> shift) & 0xFFu);
    zc_put_bytes(&w, trailer, 4);
  }
  return zc_writer_finish(&w, status, out, out_size);
}
