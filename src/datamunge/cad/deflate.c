/** @file deflate.c
 *  @brief Fixed-Huffman encoding and legacy CAD DEFLATE decoding.
 *
 *  Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
 */
#include "detail/deflate.h"

#include <datamunge/algorithms/checksums.h>
#include <datamunge/base/alloc.h>

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Codec dimensions from RFC 1951 and the fixed encoder's match search. */
enum {
  max_bits = 15,                 /**< Longest DEFLATE Huffman code. */
  fast_bits = 9,                 /**< Direct decoder lookup width. */
  literals = 288,                /**< Literal and length alphabet size. */
  distances = 32,               /**< Distance lengths allowed in a dynamic header. */
  min_match = 3,                 /**< Shortest back-reference. */
  max_match = 258,               /**< Longest back-reference. */
  window_size = 32768,           /**< Maximum backward distance. */
  hash_bits = 15,                /**< Number of retained hash bits. */
  hash_size = 1 << hash_bits,     /**< Number of three-byte hash buckets. */
  max_chain = 64                 /**< Maximum candidates per position. */
};

/** @brief Base run lengths for length symbols 257 through 285. */
static const uint16_t length_base[] = {
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
/** @brief Number of extra bits for each length symbol. */
static const uint8_t length_extra[] = {
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
};
/** @brief Base distances for non-reserved distance symbols. */
static const uint16_t distance_base[] = {
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
/** @brief Number of extra bits for each non-reserved distance symbol. */
static const uint8_t distance_extra[] = {
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
};
/** @brief Order of code-length alphabet entries in a dynamic header. */
static const uint8_t code_length_order[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

/** @brief Growable storage used by the byte writer and inflater. */
typedef struct Output {
  datamunge_cad_DeflateBuffer buffer; /**< Bytes owned by this operation. */
  size_t capacity;                  /**< Allocated bytes. */
  size_t limit;                     /**< Maximum permitted byte count. */
} Output;

/** @brief Reserves room after the current output without changing its size. */
static datamunge_status reserve(Output* out, size_t extra) {
  if (extra > out->limit - out->buffer.size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD DEFLATE output exceeds its byte limit");
  const size_t required = out->buffer.size + extra;
  if (required <= out->capacity) return DATAMUNGE_OK;
  size_t capacity = out->capacity ? out->capacity : 256;
  if (capacity > out->limit) capacity = out->limit;
  while (capacity < required) {
    if (capacity > out->limit / 2) {
      capacity = out->limit;
      break;
    }
    capacity *= 2;
  }
  unsigned char* next = datamunge_realloc(out->buffer.data, capacity);
  if (!next) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate CAD DEFLATE output");
  out->buffer.data = next;
  out->capacity = capacity;
  return DATAMUNGE_OK;
}

/** @brief Reports a malformed compressed stream. */
static datamunge_status invalid_stream(void) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid or incomplete CAD DEFLATE stream");
}

/** @brief Reads packed bits with the original byte-position and bit-offset convention. */
typedef struct Reader {
  const unsigned char* data; /**< Compressed bytes. */
  size_t size;              /**< Available bytes. */
  size_t pos;               /**< Current byte offset. */
  unsigned bit;             /**< Consumed bits in the current byte. */
} Reader;

/** @brief Looks ahead at up to three bytes without consuming any bits. */
static inline uint32_t peek_bits(const Reader* r, unsigned* available) {
  const size_t left = r->size - r->pos;
  uint32_t value = 0;
  if (left) value = r->data[r->pos];
  if (left > 1) value |= (uint32_t)r->data[r->pos + 1] << 8;
  if (left > 2) value |= (uint32_t)r->data[r->pos + 2] << 16;
  *available = (unsigned)(left < 3 ? left : 3) * 8 - r->bit;
  return value >> r->bit;
}

/** @brief Advances by a number of bits already known to exist. */
static inline void skip_bits(Reader* r, unsigned count) {
  const unsigned position = r->bit + count;
  r->pos += position / 8;
  r->bit = position % 8;
}

/** @brief Reads a little-endian bit value or returns -1 on exhaustion. */
static inline int get_bits(Reader* r, unsigned count) {
  unsigned available;
  const uint32_t bits = peek_bits(r, &available);
  if (count > available) return -1;
  skip_bits(r, count);
  return (int)(bits & ((1u << count) - 1));
}

/** @brief Reads the next bit for the slow Huffman walk, or -1 on exhaustion. */
static inline int get_bit(Reader* r) {
  if (r->pos == r->size) return -1;
  const int bit = (r->data[r->pos] >> r->bit) & 1;
  skip_bits(r, 1);
  return bit;
}

/** @brief Reverses the low count bits of a canonical Huffman code. */
static inline unsigned reverse_code(unsigned code, unsigned count) {
  uint32_t bits = code;
  bits = ((bits & 0x5555u) << 1) | ((bits >> 1) & 0x5555u);
  bits = ((bits & 0x3333u) << 2) | ((bits >> 2) & 0x3333u);
  bits = ((bits & 0x0f0fu) << 4) | ((bits >> 4) & 0x0f0fu);
  return (unsigned)(((bits << 8) | (bits >> 8)) & 0xffffu) >> (16 - count);
}

/** @brief Canonical decoding table with a fast path for short codes. */
typedef struct Huffman {
  int count[max_bits + 1];     /**< Number of symbols of each length. */
  uint16_t symbols[literals];  /**< Symbols ordered by code length, then by symbol number. */
  uint16_t fast[1 << fast_bits]; /**< Short codes in LSB-first input order, packed with their lengths. */
} Huffman;

/** @brief Builds the lookup tables after checking for oversubscribed code lengths. */
static bool build_huffman(Huffman* table, const uint8_t* lengths, unsigned n) {
  int offsets[max_bits + 1] = {0};
  unsigned next[max_bits + 1] = {0};
  unsigned code = 0;
  memset(table->count, 0, sizeof(table->count));
  memset(table->fast, 0, sizeof(table->fast));
  for (unsigned i = 0; i < n; ++i)
    if (lengths[i]) ++table->count[lengths[i]];
  for (unsigned bits = 1; bits <= max_bits; ++bits) {
    offsets[bits] = offsets[bits - 1] + table->count[bits - 1];
    code = (code + (unsigned)table->count[bits - 1]) << 1;
    next[bits] = code;
    if (code + (unsigned)table->count[bits] > (1u << bits)) return false;
  }
  for (unsigned i = 0; i < n; ++i) {
    const unsigned len = lengths[i];
    if (!len) continue;
    table->symbols[offsets[len]++] = (uint16_t)i;
    const unsigned canonical = next[len]++;
    if (len > fast_bits) continue;
    for (unsigned j = reverse_code(canonical, len); j < (1u << fast_bits); j += 1u << len)
      table->fast[j] = (uint16_t)(i | (len << 12));
  }
  return true;
}

/** @brief Decodes a symbol using either the short-code lookup or a canonical walk. */
static int symbol(Reader* reader, const Huffman* table) {
  unsigned available;
  const uint32_t peek = peek_bits(reader, &available);
  const unsigned entry = table->fast[peek & ((1u << fast_bits) - 1)];
  if (entry && (entry >> 12) <= available) {
    skip_bits(reader, entry >> 12);
    return (int)(entry & 0x1ff);
  }
  int code = 0, first = 0, index = 0;
  for (int len = 1; len <= max_bits; ++len) {
    const int bit = get_bit(reader);
    if (bit < 0) return -1;
    code |= bit;
    const int count = table->count[len];
    if (code >= first && code - first < count) return table->symbols[index + code - first];
    index += count;
    first = (first + count) << 1;
    code <<= 1;
  }
  return -1;
}

/** @brief Standard fixed literal/length code width. */
static unsigned fixed_length(unsigned value) {
  if (value < 144) return 8;
  if (value < 256) return 9;
  return value < 280 ? 7 : 8;
}

/** @brief Reads and inflates one Huffman-coded block. */
static datamunge_status inflate_codes(Reader* r, const Huffman* lit, const Huffman* dist, Output* out) {
  for (;;) {
    const int value = symbol(r, lit);
    if (value < 0 || value > 285) return invalid_stream();
    if (value == 256) return DATAMUNGE_OK;
    if (value < 256) {
      DATAMUNGE_TRY(reserve(out, 1));
      out->buffer.data[out->buffer.size++] = (unsigned char)value;
      continue;
    }
    const int length_symbol = value - 257;
    const int le = get_bits(r, length_extra[length_symbol]);
    if (le < 0) return invalid_stream();
    const int ds = symbol(r, dist);
    if (ds < 0 || ds >= 30) return invalid_stream();
    const int de = get_bits(r, distance_extra[ds]);
    if (de < 0) return invalid_stream();
    const size_t distance = distance_base[ds] + (size_t)de;
    if (distance > out->buffer.size) return invalid_stream();
    const size_t length = length_base[length_symbol] + (size_t)le;
    DATAMUNGE_TRY(reserve(out, length));
    unsigned char* next = out->buffer.data + out->buffer.size;
    const size_t initial = length < distance ? length : distance;
    memcpy(next, next - distance, initial);
    /* A repeated phrase may be its own source. Copy the filled prefix in
       non-overlapping chunks. */
    size_t written = initial;
    while (written < length) {
      const size_t chunk = written < length - written ? written : length - written;
      memcpy(next + written, next, chunk);
      written += chunk;
    }
    out->buffer.size += length;
  }
}

/** @brief Reads the dynamic header and builds the two block alphabets. */
static datamunge_status inflate_dynamic(Reader* r, Output* out) {
  const int hlit = get_bits(r, 5);
  const int hdist = get_bits(r, 5);
  const int hclen = get_bits(r, 4);
  if (hlit < 0 || hdist < 0 || hclen < 0) return invalid_stream();
  const unsigned lit_count = (unsigned)hlit + 257, dist_count = (unsigned)hdist + 1;
  const unsigned total = lit_count + dist_count;
  uint8_t order[19] = {0}, lengths[literals + distances];
  Huffman code_lengths, lit, dist;
  for (int i = 0; i < hclen + 4; ++i) {
    const int len = get_bits(r, 3);
    if (len < 0) return invalid_stream();
    order[code_length_order[i]] = (uint8_t)len;
  }
  if (!build_huffman(&code_lengths, order, 19)) return invalid_stream();
  for (unsigned i = 0; i < total;) {
    const int next = symbol(r, &code_lengths);
    if (next < 0) return invalid_stream();
    if (next < 16) {
      lengths[i++] = (uint8_t)next;
      continue;
    }
    if (next == 16 && !i) return invalid_stream();
    const int additional = get_bits(r, next == 16 ? 2 : (next == 17 ? 3 : 7));
    if (additional < 0) return invalid_stream();
    unsigned count = (unsigned)additional + (next == 18 ? 11 : 3);
    /* Legacy CAD accepts repeats clipped to the declared alphabet sizes. */
    if (count > total - i) count = total - i;
    memset(lengths + i, next == 16 ? lengths[i - 1] : 0, count);
    i += count;
  }
  if (!build_huffman(&lit, lengths, lit_count) || !build_huffman(&dist, lengths + lit_count, dist_count))
    return invalid_stream();
  return inflate_codes(r, &lit, &dist, out);
}

/** @brief Inflates a stored block, preserving the legacy zero-padded output on truncation. */
static datamunge_status inflate_stored(Reader* r, Output* out) {
  if (r->bit) skip_bits(r, 8 - r->bit);
  if (r->size - r->pos < 4) return invalid_stream();
  const unsigned char* header = r->data + r->pos;
  const unsigned len = header[0] | ((unsigned)header[1] << 8);
  const unsigned complement = header[2] | ((unsigned)header[3] << 8);
  r->pos += 4;
  if ((len ^ complement) != 0xffffu) return invalid_stream();
  DATAMUNGE_TRY(reserve(out, len));
  if (!len) return DATAMUNGE_OK;
  unsigned char* dest = out->buffer.data + out->buffer.size;
  out->buffer.size += len;
  if (len > r->size - r->pos) {
    memset(dest, 0, len);
    return invalid_stream();
  }
  memcpy(dest, r->data + r->pos, len);
  r->pos += len;
  return DATAMUNGE_OK;
}

/** @brief Decodes successive blocks until the final-block flag or an error. */
static datamunge_status inflate(Reader* r, Output* out) {
  Huffman fixed_lit, fixed_dist;
  bool fixed_ready = false;
  for (;;) {
    const int final = get_bit(r);
    const int type = get_bits(r, 2);
    switch (type) {
      case 0: DATAMUNGE_TRY(inflate_stored(r, out)); break;
      case 1:
        if (!fixed_ready) {
          uint8_t lit[literals], dist[30];
          for (unsigned i = 0; i < literals; ++i) lit[i] = (uint8_t)fixed_length(i);
          memset(dist, 5, sizeof(dist));
          if (!build_huffman(&fixed_lit, lit, literals) || !build_huffman(&fixed_dist, dist, 30))
            return invalid_stream();
          fixed_ready = true;
        }
        DATAMUNGE_TRY(inflate_codes(r, &fixed_lit, &fixed_dist, out));
        break;
      case 2: DATAMUNGE_TRY(inflate_dynamic(r, out)); break;
      default: return invalid_stream();
    }
    if (final == 1) return DATAMUNGE_OK;
  }
}

/** @brief Resets a caller's output before starting an encoding or decoding operation. */
static datamunge_status check_input(const unsigned char* data, size_t size, datamunge_cad_DeflateBuffer* out) {
  if (out) *out = (datamunge_cad_DeflateBuffer){0};
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD DEFLATE input or output");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_inflate_raw(const unsigned char* data, size_t size,
    size_t max_output, datamunge_cad_DeflateBuffer* out, size_t* consumed) {
  if (consumed) *consumed = 0;
  DATAMUNGE_TRY(check_input(data, size, out));
  Reader reader = {.data = data, .size = size};
  Output output = {.limit = max_output};
  const datamunge_status status = inflate(&reader, &output);
  *out = output.buffer;
  if (status == DATAMUNGE_OK && consumed) *consumed = reader.pos + (reader.bit != 0);
  return status;
}

datamunge_status datamunge_cad_inflate_zlib(const unsigned char* data, size_t size,
    size_t max_output, datamunge_cad_DeflateBuffer* out) {
  DATAMUNGE_TRY(check_input(data, size, out));
  if (size < 6 || (data[0] & 15) != 8 || (data[1] & 0x20))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD zlib header");
  size_t consumed = 0;
  DATAMUNGE_TRY(datamunge_cad_inflate_raw(data + 2, size - 2, max_output, out, &consumed));
  if (size - 2 - consumed < 4) return DATAMUNGE_OK;
  const unsigned char* tail = data + 2 + consumed;
  const uint32_t checksum =
      ((uint32_t)tail[0] << 24) | ((uint32_t)tail[1] << 16) | ((uint32_t)tail[2] << 8) | tail[3];
  if (checksum != datamunge_algorithms_adler32(out->data, out->size))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CAD zlib Adler-32 checksum mismatch");
  return DATAMUNGE_OK;
}

/** @brief Writer with at most seven pending bits between calls. */
typedef struct Writer {
  Output* out;     /**< Destination byte buffer. */
  uint32_t bits;   /**< Pending low-order bits. */
  unsigned count; /**< Number of pending bits. */
} Writer;

/** @brief Appends count low-order bits in DEFLATE stream order. */
static inline datamunge_status put_bits(Writer* w, unsigned value, unsigned count) {
  w->bits |= (uint32_t)value << w->count;
  const unsigned total = w->count + count;
  const unsigned bytes = total / 8;
  if (bytes) {
    Output* out = w->out;
    if (bytes > out->capacity - out->buffer.size) DATAMUNGE_TRY(reserve(out, bytes));
    unsigned char* dest = out->buffer.data + out->buffer.size;
    dest[0] = (unsigned char)w->bits;
    if (bytes == 2) dest[1] = (unsigned char)(w->bits >> 8);
    out->buffer.size += bytes;
    w->bits >>= 8 * bytes;
  }
  w->count = total % 8;
  return DATAMUNGE_OK;
}

/** @brief Emits a fixed literal or length code, MSB first in canonical order. */
static inline datamunge_status put_fixed(Writer* w, unsigned sym) {
  const unsigned length = fixed_length(sym);
  unsigned code;
  if (sym < 144) code = sym + 0x30;
  else if (sym < 256) code = sym - 144 + 0x190;
  else if (sym < 280) code = sym - 256;
  else code = sym - 280 + 0xc0;
  return put_bits(w, reverse_code(code, length), length);
}

/** @brief Emits one fixed-block length/distance back-reference. */
static datamunge_status put_match(Writer* w, size_t length, size_t distance) {
  unsigned ls = 28, ds = 29;
  while (length < length_base[ls]) --ls;
  while (distance < distance_base[ds]) --ds;
  DATAMUNGE_TRY(put_fixed(w, 257 + ls));
  DATAMUNGE_TRY(put_bits(w, (unsigned)(length - length_base[ls]), length_extra[ls]));
  DATAMUNGE_TRY(put_bits(w, reverse_code(ds, 5), 5));
  return put_bits(w, (unsigned)(distance - distance_base[ds]), distance_extra[ds]);
}

/** @brief Three-byte hash used by the legacy match finder. */
static inline unsigned hash3(const unsigned char* p) {
  uint32_t word = ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2];
  return (word * UINT32_C(2654435761)) >> (32 - hash_bits);
}

/** @brief Counts equal bytes in two potentially overlapping sequences. */
static inline size_t match_length(const unsigned char* a, const unsigned char* b, size_t limit) {
  size_t len = 0;
  while (limit - len >= sizeof(uint64_t)) {
    uint64_t left, right;
    memcpy(&left, a + len, sizeof(left));
    memcpy(&right, b + len, sizeof(right));
    if (left != right) break;
    len += sizeof(left);
  }
  while (len < limit && a[len] == b[len]) ++len;
  return len;
}

/** @brief Emits greedy LZ77 matches with the original newest-first tie break and search depth. */
static datamunge_status encode_matches(Writer* w, const unsigned char* data, size_t n, size_t* head, size_t* previous) {
  size_t i = 0;
  while (i < n) {
    size_t best = 0, distance = 0;
    if (n - i >= min_match) {
      size_t candidate = head[hash3(data + i)];
      const size_t remaining = n - i;
      const size_t max_len = remaining < max_match ? remaining : max_match;
      for (unsigned tries = 0; tries < max_chain && candidate != SIZE_MAX && i - candidate <= window_size; ++tries) {
        /* At this position a match must agree past the current best to win. */
        if (data[candidate] == data[i] && data[candidate + best] == data[i + best]) {
          const size_t len = match_length(data + candidate, data + i, max_len);
          if (len > best) {
            best = len;
            distance = i - candidate;
            if (best == max_len) break;
          }
        }
        candidate = previous[candidate & (window_size - 1)];
      }
    }
    const bool matched = best >= min_match;
    DATAMUNGE_TRY(matched ? put_match(w, best, distance) : put_fixed(w, data[i]));
    const size_t end = i + (matched ? best : 1);
    for (; i < end && n - i >= min_match; ++i) {
      const unsigned hash = hash3(data + i);
      previous[i & (window_size - 1)] = head[hash];
      head[hash] = i;
    }
    i = end;
  }
  return DATAMUNGE_OK;
}

/** @brief Appends the legacy single fixed block, including end-of-block and padding. */
static datamunge_status encode(Output* out, const unsigned char* data, size_t size) {
  Writer writer = {.out = out};
  DATAMUNGE_TRY(put_bits(&writer, 3, 3)); /* BFINAL=1, BTYPE=01. */
  if (size < min_match) {
    for (size_t i = 0; i < size; ++i) DATAMUNGE_TRY(put_fixed(&writer, data[i]));
  } else {
    const size_t chain_slots = size < window_size ? size : window_size;
    size_t* scratch = datamunge_alloc((hash_size + chain_slots) * sizeof(*scratch));
    if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate CAD DEFLATE match tables");
    for (size_t i = 0; i < hash_size; ++i) scratch[i] = SIZE_MAX;
    const datamunge_status status = encode_matches(&writer, data, size, scratch, scratch + hash_size);
    datamunge_free(scratch);
    DATAMUNGE_TRY(status);
  }
  DATAMUNGE_TRY(put_fixed(&writer, 256));
  if (writer.count) DATAMUNGE_TRY(put_bits(&writer, 0, 8 - writer.count));
  return DATAMUNGE_OK;
}

/** @brief Encodes the block with optional zlib framing and transfers successful output. */
static datamunge_status compress(const unsigned char* data, size_t size, bool wrapped, datamunge_cad_DeflateBuffer* out) {
  DATAMUNGE_TRY(check_input(data, size, out));
  Output output = {.limit = SIZE_MAX};
  if (wrapped) {
    DATAMUNGE_TRY(reserve(&output, 2));
    output.buffer.data[0] = 0x78;
    output.buffer.data[1] = 0x9c;
    output.buffer.size = 2;
  }
  datamunge_status status = encode(&output, data, size);
  if (status == DATAMUNGE_OK && wrapped) {
    status = reserve(&output, 4);
    if (status == DATAMUNGE_OK) {
      const uint32_t checksum = datamunge_algorithms_adler32(data, size);
      for (unsigned i = 0; i < 4; ++i)
        output.buffer.data[output.buffer.size++] = (unsigned char)(checksum >> (24 - 8 * i));
    }
  }
  if (status == DATAMUNGE_OK) *out = output.buffer;
  else datamunge_free(output.buffer.data);
  return status;
}

datamunge_status datamunge_cad_deflate_raw(const unsigned char* data, size_t size, datamunge_cad_DeflateBuffer* out) {
  return compress(data, size, false, out);
}

datamunge_status datamunge_cad_deflate_zlib(const unsigned char* data, size_t size, datamunge_cad_DeflateBuffer* out) {
  return compress(data, size, true, out);
}
