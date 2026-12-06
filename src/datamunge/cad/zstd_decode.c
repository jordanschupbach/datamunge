// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file zstd_decode.c
 *  @brief Native Zstandard frame, entropy, and checksum decoder for CAD assets.
 *  @see https://www.rfc-editor.org/rfc/rfc8878.html
 */
#include "detail/zstd_decode.h"

#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <limits.h>
#include <string.h>

#include "detail/model_read_util.h"

/** @brief Magic for a standard Zstandard frame. */
#define FRAME_MAGIC UINT32_C(0xfd2fb528)
/** @brief Mask shared by all sixteen skippable frame magics. */
#define SKIP_MASK UINT32_C(0xfffffff0)
/** @brief First skippable frame magic. */
#define SKIP_MAGIC UINT32_C(0x184d2a50)
/** @brief Maximum size of one decoded literal section. */
#define MAX_BLOCK_SIZE ((size_t)128 * 1024)
/** @brief Largest sequence-table accuracy log. */
#define MAX_FSE_LOG 9
/** @brief Largest Huffman code width. */
#define MAX_HUF_BITS 11
/** @brief Number of possible literal and Huffman weight symbols. */
#define MAX_SYMBOLS 256

/** @brief Reads four little-endian bytes. */
static inline uint32_t read32(const unsigned char* data) {
  return datamunge_cad_model_u32(data);
}

/** @brief Reads eight little-endian bytes. */
static inline uint64_t read64(const unsigned char* data) {
  return (uint64_t)read32(data) | ((uint64_t)read32(data + 4) << 32);
}

/** @brief Finds the most significant bit, returning -1 for zero. */
static inline int high_bit(uint32_t value) {
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__TINYC__) && UINT32_MAX == UINT_MAX
  return value ? 31 - __builtin_clz(value) : -1;
#else
  int bit = -1;
  while (value) {
    ++bit;
    value >>= 1;
  }
  return bit;
#endif
}

/** @brief Forward little-endian reader for the FSE table descriptions. */
typedef struct ForwardBits {
  const unsigned char* data; /**< Raw stream bytes. */
  size_t size;               /**< Number of readable bytes. */
  size_t pos;                /**< Position of the next bit. */
} ForwardBits;

/** @brief Reads upcoming bits, using zero past the end of the input. */
static uint32_t forward_peek(const ForwardBits* bits, int n) {
  uint64_t value = 0;
  const size_t byte = bits->pos >> 3;
  for (size_t i = 0; i < 5 && byte + i < bits->size; ++i) {
    value |= (uint64_t)bits->data[byte + i] << (8 * i);
  }
  return (uint32_t)((value >> (bits->pos & 7)) & ((UINT64_C(1) << n) - 1));
}

/** @brief Reads and advances past one field. */
static uint32_t forward_read(ForwardBits* bits, int n) {
  const uint32_t value = forward_peek(bits, n);
  bits->pos += (size_t)n;
  return value;
}

/** @brief Reverse reader for entropy payloads. */
typedef struct BackwardBits {
  const unsigned char* data; /**< Raw stream bytes. */
  size_t size;               /**< Number of readable bytes. */
  int64_t pos;               /**< Signed position immediately above the next bit. */
} BackwardBits;

/** @brief Initializes the reverse stream at the last byte's end marker. */
static bool backward_init(BackwardBits* bits, const unsigned char* data, size_t size) {
  if (!size || !data[size - 1]) return false;
  *bits = (BackwardBits){data, size, (int64_t)((size - 1) * 8) + high_bit(data[size - 1])};
  return true;
}

/** @brief Borrows at most 56 bits, filling positions before the stream with zeros. */
static inline uint64_t backward_extract(const BackwardBits* bits, int64_t start, int n) {
  if (n <= 0 || start + n <= 0) return 0;
  const int shift = start < 0 ? (int)-start : 0;
  if (shift) {
    start = 0;
    n -= shift;
  }
  const size_t byte = (size_t)(start >> 3);
  uint64_t value = 0;
  if (byte <= bits->size && bits->size - byte >= 8) {
    value = read64(bits->data + byte);
  } else {
    for (size_t i = 0; i < 8 && byte + i < bits->size; ++i) value |= (uint64_t)bits->data[byte + i] << (8 * i);
  }
  value >>= start & 7;
  return (value & ((UINT64_C(1) << n) - 1)) << shift;
}

/** @brief Reads and consumes one reverse bit field. */
static inline uint64_t backward_read(BackwardBits* bits, int n) {
  bits->pos -= n;
  return backward_extract(bits, bits->pos, n);
}

/** @brief One finite-state entropy transition. */
typedef struct FseEntry {
  uint16_t symbol;   /**< Decoded code. */
  uint8_t nb_bits;   /**< Number of bits for the next transition. */
  uint16_t baseline; /**< Base of the next-state range. */
} FseEntry;

/** @brief Bounded entropy decode table. */
typedef struct FseTable {
  FseEntry entries[1 << MAX_FSE_LOG]; /**< Indexed transitions. */
  size_t size;                        /**< Number of valid entries, zero before initialization. */
  int accuracy;                       /**< Probability accuracy log. */
} FseTable;

/** @brief Expands normalized symbol counts into a decode table. */
static bool build_fse(const int16_t* norm, size_t count, int accuracy, FseTable* out) {
  const size_t size = (size_t)1 << accuracy;
  size_t frequency = 0;
  for (size_t s = 0; s < count; ++s) {
    frequency += norm[s] < 0 ? 1 : (size_t)norm[s];
  }
  if (frequency != size) return false;
  size_t high = size - 1;
  uint32_t next[MAX_SYMBOLS];
  for (size_t s = 0; s < count; ++s) {
    if (norm[s] == -1) {
      if (!high) return false;
      out->entries[high--].symbol = (uint16_t)s;
      next[s] = 1;
    } else {
      next[s] = (uint32_t)norm[s];
    }
  }

  const size_t step = (size >> 1) + (size >> 3) + 3;
  const size_t mask = size - 1;
  size_t pos = 0;
  for (size_t s = 0; s < count; ++s) {
    for (int i = 0; i < norm[s]; ++i) {
      out->entries[pos].symbol = (uint16_t)s;
      do {
        pos = (pos + step) & mask;
      } while (pos > high);
    }
  }
  if (pos) return false;
  for (size_t i = 0; i < size; ++i) {
    FseEntry* entry = &out->entries[i];
    const uint32_t state = next[entry->symbol]++;
    if (!state) return false;
    const int bits = accuracy - high_bit(state);
    if (bits < 0) return false;
    entry->nb_bits = (uint8_t)bits;
    entry->baseline = (uint16_t)((state << bits) - size);
  }
  out->accuracy = accuracy;
  out->size = size;
  return true;
}

/** @brief Reads one FSE table description and returns the bytes it consumed. */
static bool read_fse(const unsigned char* data, size_t size, int max_symbol, int max_accuracy,
                     FseTable* out, size_t* consumed) {
  if (!size) return false;
  ForwardBits bits = {data, size, 0};
  const int accuracy = (int)forward_read(&bits, 4) + 5;
  if (accuracy > max_accuracy) return false;
  int32_t threshold = (int32_t)1 << accuracy;
  int32_t remaining = threshold + 1;
  int nb_bits = accuracy + 1;
  int16_t norm[MAX_SYMBOLS] = {0};
  int s = 0;
  while (remaining > 1 && s <= max_symbol) {
    const int32_t max = (2 * threshold - 1) - remaining;
    const int32_t low = (int32_t)forward_peek(&bits, nb_bits - 1);
    int32_t count;
    if (low < max) {
      count = low;
      bits.pos += (size_t)(nb_bits - 1);
    } else {
      count = (int32_t)forward_read(&bits, nb_bits);
      if (count >= threshold) count -= max;
    }
    --count;
    remaining -= count < 0 ? -count : count;
    norm[s++] = (int16_t)count;
    if (!count) {
      for (;;) {
        const int run = (int)forward_read(&bits, 2);
        s += run;
        if (s > max_symbol + 1) return false;
        if (run != 3) break;
      }
    }
    if (remaining < 1) return false;
    while (remaining < threshold) {
      --nb_bits;
      threshold >>= 1;
    }
    if (bits.pos > size * 8) return false;
  }
  if (remaining != 1) return false;
  *consumed = (bits.pos + 7) / 8;
  return *consumed <= size && build_fse(norm, (size_t)s, accuracy, out);
}

/** @brief Bounded canonical Huffman table. */
typedef struct HufTable {
  uint16_t entries[1 << MAX_HUF_BITS]; /**< Symbol in the low byte and code width in the high byte. */
  int max_bits;                        /**< Lookup width, zero before initialization. */
} HufTable;

/** @brief Builds a canonical table from explicit and implied Huffman weights. */
static bool build_huffman(const uint8_t* weights, size_t count, HufTable* out) {
  uint32_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint8_t weight = weights[i];
    if (weight > MAX_HUF_BITS) return false;
    if (weight) total += UINT32_C(1) << (weight - 1);
  }
  if (!total || count >= MAX_SYMBOLS) return false;
  const int max_bits = high_bit(total) + 1;
  if (max_bits > MAX_HUF_BITS) return false;
  const uint32_t rest = (UINT32_C(1) << max_bits) - total;
  if (!rest || (rest & (rest - 1))) return false;
  const int implied = high_bit(rest) + 1;
  const size_t size = (size_t)1 << max_bits;
  size_t pos = 0;
  for (int weight = 1; weight <= max_bits; ++weight) {
    const size_t span = (size_t)1 << (weight - 1);
    const unsigned bits = (unsigned)(max_bits + 1 - weight);
    for (size_t s = 0; s <= count; ++s) {
      if ((s < count ? weights[s] : implied) != weight) continue;
      if (span > size - pos) return false;
      const uint16_t entry = (uint16_t)(s | ((size_t)bits << 8));
      for (size_t i = 0; i < span; ++i) out->entries[pos++] = entry;
    }
  }
  if (pos != size) return false;
  out->max_bits = max_bits;
  return true;
}

/** @brief Reads the direct or FSE-compressed list of Huffman weights. */
static bool read_huffman(const unsigned char* data, size_t size, HufTable* out, size_t* consumed) {
  if (!size) return false;
  const unsigned header = data[0];
  uint8_t weights[MAX_SYMBOLS];
  size_t count = 0;
  if (header >= 128) {
    count = header - 127;
    const size_t bytes = (count + 1) / 2;
    if (1 + bytes > size) return false;
    for (size_t i = 0; i < count; ++i) {
      const unsigned byte = data[1 + i / 2];
      weights[i] = (uint8_t)((i & 1) ? byte & 15 : byte >> 4);
    }
    *consumed = 1 + bytes;
  } else {
    const size_t compressed = header;
    if (!compressed || 1 + compressed > size) return false;
    const unsigned char* content = data + 1;
    FseTable table;
    size_t desc = 0;
    if (!read_fse(content, compressed, 255, 6, &table, &desc) || desc >= compressed) return false;
    BackwardBits bits;
    if (!backward_init(&bits, content + desc, compressed - desc)) return false;
    size_t state[] = {(size_t)backward_read(&bits, table.accuracy), (size_t)backward_read(&bits, table.accuracy)};
    for (unsigned index = 0;; index ^= 1) {
      if (count >= MAX_SYMBOLS - 1 || state[index] >= table.size) return false;
      const FseEntry entry = table.entries[state[index]];
      weights[count++] = (uint8_t)entry.symbol;
      state[index] = entry.baseline + (size_t)backward_read(&bits, entry.nb_bits);
      if (bits.pos < 0) {
        if (state[index ^ 1] >= table.size) return false;
        weights[count++] = (uint8_t)table.entries[state[index ^ 1]].symbol;
        break;
      }
    }
    *consumed = 1 + compressed;
  }
  return build_huffman(weights, count, out);
}

/** @brief Expands exactly the requested number of Huffman-coded literal bytes. */
static bool decode_huffman(const HufTable* table, const unsigned char* data, size_t size,
                          unsigned char* out, size_t count) {
  BackwardBits bits;
  if (!backward_init(&bits, data, size)) return false;
  const int width = table->max_bits;
  for (size_t i = 0; i < count; ++i) {
    const uint16_t entry = table->entries[backward_extract(&bits, bits.pos - width, width)];
    out[i] = (unsigned char)entry;
    bits.pos -= entry >> 8;
  }
  return bits.pos == 0;
}

/** @brief Base lengths for literal-length codes. */
static const uint32_t kLLBase[36] = {0,  1,  2,  3,  4,  5,   6,   7,   8,   9,    10,   11,
                                              12, 13, 14, 15, 16, 18,  20,  22,  24,  28,   32,   40,
                                              48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
/** @brief Extra bits for literal-length codes. */
static const uint8_t kLLBits[36] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  1,  1,
                                             1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
/** @brief Base lengths for match-length codes. */
static const uint32_t kMLBase[53] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,  17,  18,  19,  20,   21,   22,   23,   24,    25,    26,   27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
/** @brief Extra bits for match-length codes. */
static const uint8_t kMLBits[53] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0, 0,
                                             0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

/** @brief Predefined literal length probabilities. */
static const int16_t kLLDefault[36] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2,  2,  2,
                                                2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
/** @brief Predefined match length probabilities. */
static const int16_t kMLDefault[53] = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,  1,  1,  1,
                                                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  1,  1,
                                                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
/** @brief Predefined offset probabilities. */
static const int16_t kOFDefault[29] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1,
                                                1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

/** @brief Entropy tables and repeat offsets shared by the blocks of one frame. */
typedef struct FrameState {
  HufTable huf;       /**< Last Huffman literal table. */
  FseTable ll;        /**< Last literal-length sequence table. */
  FseTable of;        /**< Last offset sequence table. */
  FseTable ml;        /**< Last match-length sequence table. */
  uint64_t rep[3];    /**< Three most recent match offsets. */
  size_t frame_start; /**< Offset of the first output byte of this frame. */
} FrameState;

/** @brief State owned by one decompression call. */
typedef struct Decoder {
  datamunge_cad_ZstdBuffer* out; /**< Growable destination, including any caller prefix. */
  datamunge_cad_ZstdGrow grow;   /**< Optional storage provider. */
  void* context;                 /**< Storage provider context. */
  size_t max_output;             /**< Total output limit or zero. */
  const unsigned char* literals; /**< Current input or temporary literal bytes. */
  size_t literal_count;          /**< Number of current literals. */
  unsigned char* scratch;        /**< Temporary storage for synthesized literals. */
  size_t scratch_capacity;       /**< Bytes available in the temporary storage. */
  datamunge_status status;       /**< Last decode failure, or DATAMUNGE_OK. */
} Decoder;

/** @brief Records the decoder's diagnostic and returns false for local error propagation. */
static bool fail(Decoder* dec, datamunge_status status, const char* message) {
  dec->status = datamunge_error(status, "zstd: %s", message);
  return false;
}

/** @brief Reports malformed framing or entropy data. */
static bool bad(Decoder* dec, const char* message) {
  return fail(dec, DATAMUNGE_RUNTIME_ERROR, message);
}

/** @brief Checks the total output length and reserves enough space for one write. */
static bool reserve_output(Decoder* dec, size_t extra) {
  datamunge_cad_ZstdBuffer* out = dec->out;
  if (extra > SIZE_MAX - out->size || (dec->max_output && (out->size > dec->max_output ||
      extra > dec->max_output - out->size))) {
    return fail(dec, DATAMUNGE_LENGTH_ERROR, "output exceeds size limit");
  }
  const size_t required = out->size + extra;
  if (required <= out->capacity) return true;
  size_t capacity = out->capacity < 128 ? 128 : out->capacity;
  while (capacity < required) capacity = capacity > SIZE_MAX / 2 ? required : capacity * 2;
  if (dec->max_output && capacity > dec->max_output) capacity = dec->max_output;
  unsigned char* data = out->data;
  if (dec->grow) {
    dec->status = dec->grow(dec->context, capacity, &data);
    if (dec->status != DATAMUNGE_OK) return false;
    if (!data) return fail(dec, DATAMUNGE_INVALID_ARGUMENT, "output storage callback returned no buffer");
  } else {
    data = datamunge_realloc(data, capacity);
    if (!data) return fail(dec, DATAMUNGE_NO_MEMORY, "allocating output");
  }
  out->data = data;
  out->capacity = capacity;
  return true;
}

/** @brief Copies an input span to the already-reserved output. */
static inline void append_bytes(datamunge_cad_ZstdBuffer* out, const unsigned char* data, size_t size) {
  if (size) {
    memcpy(out->data + out->size, data, size);
    out->size += size;
  }
}

/** @brief Reserves reusable temporary storage for the compressed or RLE literals. */
static bool reserve_literals(Decoder* dec, size_t count) {
  if (count > dec->scratch_capacity) {
    const size_t capacity = dec->scratch_capacity * 2 > count ? dec->scratch_capacity * 2 : count;
    void* grown = datamunge_realloc(dec->scratch, capacity);
    if (!grown) return fail(dec, DATAMUNGE_NO_MEMORY, "allocating literals");
    dec->scratch = grown;
    dec->scratch_capacity = capacity;
  }
  dec->literals = dec->scratch;
  dec->literal_count = count;
  return true;
}

/** @brief Expands one-, or four-stream Huffman literals into reusable temporary storage. */
static bool decode_huffman_literals(Decoder* dec, FrameState* frame, const unsigned char* data,
                                    size_t size, size_t count, int streams) {
  if (!reserve_literals(dec, count)) return false;
  unsigned char empty;
  unsigned char* out = count ? dec->scratch : &empty;
  if (streams == 1) {
    return decode_huffman(&frame->huf, data, size, out, count) || bad(dec, "bad Huffman stream");
  }
  if (size < 6) return bad(dec, "truncated jump table");
  const size_t s1 = datamunge_cad_model_u16(data);
  const size_t s2 = datamunge_cad_model_u16(data + 2);
  const size_t s3 = datamunge_cad_model_u16(data + 4);
  if (6 + s1 + s2 + s3 > size) return bad(dec, "bad jump table");
  const size_t s4 = size - 6 - s1 - s2 - s3;
  const size_t segment = (count + 3) / 4;
  if (segment * 3 > count) return bad(dec, "bad 4-stream literal size");
  const unsigned char* input = data + 6;
  if (!decode_huffman(&frame->huf, input, s1, out, segment) ||
      !decode_huffman(&frame->huf, input + s1, s2, out + segment, segment) ||
      !decode_huffman(&frame->huf, input + s1 + s2, s3, out + 2 * segment, segment) ||
      !decode_huffman(&frame->huf, input + s1 + s2 + s3, s4, out + 3 * segment, count - 3 * segment)) {
    return bad(dec, "bad Huffman stream");
  }
  return true;
}

/** @brief Borrows raw literals or expands RLE and Huffman literal sections. */
static bool decode_literals(Decoder* dec, const unsigned char* data, size_t size,
                           FrameState* frame, size_t* consumed) {
  if (!size) return bad(dec, "truncated literals header");
  const unsigned first = data[0];
  const unsigned type = first & 3;
  const unsigned format = (first >> 2) & 3;
  size_t count;
  size_t header;
  if (type <= 1) {
    if (format == 0 || format == 2) {
      count = first >> 3;
      header = 1;
    } else if (format == 1) {
      if (size < 2) return bad(dec, "truncated literals header");
      count = (first >> 4) | ((size_t)data[1] << 4);
      header = 2;
    } else {
      if (size < 3) return bad(dec, "truncated literals header");
      count = (first >> 4) | ((size_t)data[1] << 4) | ((size_t)data[2] << 12);
      header = 3;
    }
    if (count > MAX_BLOCK_SIZE) return bad(dec, "literals too large");
    if (type == 0) {
      if (count > size - header) return bad(dec, "truncated raw literals");
      dec->literals = data + header;
      dec->literal_count = count;
      *consumed = header + count;
    } else {
      if (header >= size) return bad(dec, "truncated RLE literals");
      if (!reserve_literals(dec, count)) return false;
      if (count) memset(dec->scratch, data[header], count);
      *consumed = header + 1;
    }
    return true;
  }

  size_t compressed;
  int streams = 4;
  if (format <= 1) {
    if (size < 3) return bad(dec, "truncated literals header");
    const uint32_t value = datamunge_cad_model_u16(data) | ((uint32_t)data[2] << 16);
    count = (value >> 4) & 0x3ff;
    compressed = (value >> 14) & 0x3ff;
    header = 3;
    streams = format == 0 ? 1 : 4;
  } else if (format == 2) {
    if (size < 4) return bad(dec, "truncated literals header");
    const uint32_t value = read32(data);
    count = (value >> 4) & 0x3fff;
    compressed = (value >> 18) & 0x3fff;
    header = 4;
  } else {
    if (size < 5) return bad(dec, "truncated literals header");
    const uint64_t value = (uint64_t)read32(data) | ((uint64_t)data[4] << 32);
    count = (size_t)((value >> 4) & 0x3ffff);
    compressed = (size_t)((value >> 22) & 0x3ffff);
    header = 5;
  }
  if (count > MAX_BLOCK_SIZE) return bad(dec, "literals too large");
  if (compressed > size - header) return bad(dec, "truncated compressed literals");
  const unsigned char* content = data + header;
  size_t tree = 0;
  if (type == 2) {
    if (!read_huffman(content, compressed, &frame->huf, &tree)) return bad(dec, "bad Huffman tree");
  } else if (!frame->huf.max_bits) {
    return bad(dec, "treeless literals without a previous Huffman table");
  }
  if (!decode_huffman_literals(dec, frame, content + tree, compressed - tree, count, streams)) return false;
  *consumed = header + compressed;
  return true;
}

/** @brief Reads a predefined, RLE, compressed, or repeated sequence table. */
static bool read_table(Decoder* dec, unsigned mode, const unsigned char* data, size_t size,
                       size_t* pos, int max_symbol, int max_accuracy,
                       const int16_t* defaults, size_t count, int accuracy, FseTable* table) {
  switch (mode) {
    case 0:
      return build_fse(defaults, count, accuracy, table) || bad(dec, "bad predefined table");
    case 1:
      if (*pos >= size) return bad(dec, "truncated RLE table");
      if (data[*pos] > max_symbol) return bad(dec, "bad RLE symbol");
      table->entries[0] = (FseEntry){data[(*pos)++], 0, 0};
      table->accuracy = 0;
      table->size = 1;
      return true;
    case 2: {
      size_t consumed = 0;
      if (!read_fse(data + *pos, size - *pos, max_symbol, max_accuracy, table, &consumed)) {
        return bad(dec, "bad FSE table");
      }
      *pos += consumed;
      return true;
    }
    default:
      return table->size || bad(dec, "repeat table mode without a previous table");
  }
}

/** @brief Updates the frame's repeat history and returns the next match distance. */
static inline uint64_t match_offset(FrameState* frame, uint64_t code, size_t literals) {
  uint64_t offset;
  if (code > 3) {
    offset = code - 3;
    frame->rep[2] = frame->rep[1];
  } else {
    const size_t index = (size_t)code - 1 + (literals == 0);
    if (!index) return frame->rep[0];
    offset = index == 3 ? frame->rep[0] - 1 : frame->rep[index];
    if (index > 1) frame->rep[2] = frame->rep[1];
  }
  frame->rep[1] = frame->rep[0];
  frame->rep[0] = offset;
  return offset;
}

/** @brief Expands an LZ match in-place, reusing the bytes it has just produced. */
static inline void copy_match(unsigned char* dst, size_t offset, size_t count) {
  if (offset == 1) {
    memset(dst, dst[-1], count);
    return;
  }
  size_t filled = offset < count ? offset : count;
  memcpy(dst, dst - offset, filled);
  while (filled < count) {
    const size_t needed = count - filled;
    const size_t span = needed < filled ? needed : filled;
    memcpy(dst + filled, dst, span);
    filled += span;
  }
}

/** @brief Decodes and executes one block's sequence stream. */
static bool execute_sequences(Decoder* dec, const unsigned char* data, size_t size, size_t pos,
                              size_t sequences, FrameState* frame, size_t* literal_pos) {
  if (pos >= size) return bad(dec, "truncated sequences header");
  const unsigned modes = data[pos++];
  if (modes & 3) return bad(dec, "reserved sequence mode bits set");
  if (!read_table(dec, (modes >> 6) & 3, data, size, &pos, 35, 9, kLLDefault, 36, 6, &frame->ll) ||
      !read_table(dec, (modes >> 4) & 3, data, size, &pos, 31, 8, kOFDefault, 29, 5, &frame->of) ||
      !read_table(dec, (modes >> 2) & 3, data, size, &pos, 52, 9, kMLDefault, 53, 6, &frame->ml)) return false;
  BackwardBits bits;
  if (pos >= size || !backward_init(&bits, data + pos, size - pos)) return bad(dec, "bad sequence bitstream");
  size_t ll_state = (size_t)backward_read(&bits, frame->ll.accuracy);
  size_t of_state = (size_t)backward_read(&bits, frame->of.accuracy);
  size_t ml_state = (size_t)backward_read(&bits, frame->ml.accuracy);
  for (size_t i = 0; i < sequences; ++i) {
    if (ll_state >= frame->ll.size || of_state >= frame->of.size || ml_state >= frame->ml.size) {
      return bad(dec, "bad sequence bitstream");
    }
    const FseEntry lle = frame->ll.entries[ll_state];
    const FseEntry ofe = frame->of.entries[of_state];
    const FseEntry mle = frame->ml.entries[ml_state];
    if (ofe.symbol > 31) return bad(dec, "bad offset code");
    if (mle.symbol >= 53 || lle.symbol >= 36) return bad(dec, "bad length code");
    const uint64_t offset_code = (UINT64_C(1) << ofe.symbol) + backward_read(&bits, ofe.symbol);
    const size_t ml = kMLBase[mle.symbol] + (size_t)backward_read(&bits, kMLBits[mle.symbol]);
    const size_t ll = kLLBase[lle.symbol] + (size_t)backward_read(&bits, kLLBits[lle.symbol]);
    const uint64_t offset = match_offset(frame, offset_code, ll);
    if (i + 1 < sequences) {
      ll_state = lle.baseline + (size_t)backward_read(&bits, lle.nb_bits);
      ml_state = mle.baseline + (size_t)backward_read(&bits, mle.nb_bits);
      of_state = ofe.baseline + (size_t)backward_read(&bits, ofe.nb_bits);
    }
    if (ll > dec->literal_count - *literal_pos) return bad(dec, "sequence literal length out of range");
    if (!reserve_output(dec, ll + ml)) return false;
    if (ll) append_bytes(dec->out, dec->literals + *literal_pos, ll);
    *literal_pos += ll;

    const size_t produced = dec->out->size - frame->frame_start;
    if (!offset || offset > produced) return bad(dec, "match offset out of range");
    copy_match(dec->out->data + dec->out->size, (size_t)offset, ml);
    dec->out->size += ml;
  }
  return bits.pos == 0 || bad(dec, "sequence bitstream not fully consumed");
}

/** @brief Expands a compressed block's literals, sequence matches, and trailing literals. */
static bool decode_block(Decoder* dec, const unsigned char* data, size_t size, FrameState* frame) {
  size_t pos = 0;
  if (!decode_literals(dec, data, size, frame, &pos)) return false;
  if (pos >= size) return bad(dec, "truncated sequences header");
  size_t sequences = data[pos++];
  if (sequences >= 128) {
    if (sequences < 255) {
      if (pos >= size) return bad(dec, "truncated sequences header");
      sequences = ((sequences - 128) << 8) + data[pos++];
    } else {
      if (size - pos < 2) return bad(dec, "truncated sequences header");
      sequences = datamunge_cad_model_u16(data + pos) + 0x7f00u;
      pos += 2;
    }
  }

  size_t literal_pos = 0;
  if (sequences) {
    if (!execute_sequences(dec, data, size, pos, sequences, frame, &literal_pos)) return false;
  } else if (pos != size) {
    return bad(dec, "trailing bytes after empty sequences section");
  }
  const size_t rest = dec->literal_count - literal_pos;
  if (!reserve_output(dec, rest)) return false;
  if (rest) append_bytes(dec->out, dec->literals + literal_pos, rest);
  return true;
}

/** @brief Decodes a standard frame, returning its length after validating size and checksum. */
static bool decode_frame(Decoder* dec, const unsigned char* data, size_t size, size_t* consumed) {
  if (size < 6) return bad(dec, "truncated frame header");
  const unsigned flags = data[4];
  const unsigned fcs_flag = flags >> 6;
  const bool single = (flags & 0x20) != 0;
  const bool checksum = (flags & 4) != 0;
  if (flags & 8) return bad(dec, "reserved frame header bit set");
  size_t pos = single ? 5 : 6;
  /** @brief Dictionary ID field lengths for the four descriptor modes. */
  static const unsigned char id_sizes[] = {0, 1, 2, 4};
  const size_t id_size = id_sizes[flags & 3];
  if (id_size > size - pos) return bad(dec, "truncated frame header");
  for (size_t i = 0; i < id_size; ++i) {
    if (data[pos + i]) return bad(dec, "frames that need a dictionary are not supported");
  }
  pos += id_size;
  const size_t fcs_size = fcs_flag ? (size_t)1 << fcs_flag : (size_t)single;
  if (fcs_size > size - pos) return bad(dec, "truncated frame header");
  uint64_t fcs = 0;
  for (size_t i = 0; i < fcs_size; ++i) fcs |= (uint64_t)data[pos + i] << (8 * i);
  if (fcs_size == 2) fcs += 256;
  pos += fcs_size;

  FrameState frame;
  frame.huf.max_bits = 0;
  frame.ll.size = frame.of.size = frame.ml.size = 0;
  frame.rep[0] = 1;
  frame.rep[1] = 4;
  frame.rep[2] = 8;
  frame.frame_start = dec->out->size;
  bool last;
  do {
    if (size - pos < 3) return bad(dec, "truncated block header");
    const uint32_t header = datamunge_cad_model_u16(data + pos) | ((uint32_t)data[pos + 2] << 16);
    pos += 3;
    last = (header & 1) != 0;
    const unsigned type = (header >> 1) & 3;
    const size_t count = header >> 3;
    if (type == 0) {
      if (count > size - pos) return bad(dec, "truncated raw block");
      if (!reserve_output(dec, count)) return false;
      append_bytes(dec->out, data + pos, count);
      pos += count;
    } else if (type == 1) {
      if (pos >= size) return bad(dec, "truncated RLE block");
      if (count > MAX_BLOCK_SIZE) return bad(dec, "RLE block too large");
      if (!reserve_output(dec, count)) return false;
      if (count) memset(dec->out->data + dec->out->size, data[pos], count);
      dec->out->size += count;
      ++pos;
    } else if (type == 2) {
      if (count > size - pos) return bad(dec, "truncated compressed block");
      if (count > MAX_BLOCK_SIZE) return bad(dec, "compressed block too large");
      if (!decode_block(dec, data + pos, count, &frame)) return false;
      pos += count;
    } else {
      return bad(dec, "reserved block type");
    }
  } while (!last);

  const size_t produced = dec->out->size - frame.frame_start;
  if (fcs_size && produced != fcs) return bad(dec, "frame content size mismatch");
  if (checksum) {
    if (size - pos < 4) return bad(dec, "truncated checksum");
    const unsigned char* start = produced ? dec->out->data + frame.frame_start : NULL;
    const uint32_t actual = (uint32_t)datamunge_cad_zstd_xxh64(start, produced, 0);
    if (read32(data + pos) != actual) return bad(dec, "content checksum mismatch");
    pos += 4;
  }
  *consumed = pos;
  return true;
}

/** @brief Walks the concatenated frame sequence, skipping application metadata frames. */
static bool decode_frames(Decoder* dec, const unsigned char* data, size_t size) {
  if (!size) return bad(dec, "empty input");
  size_t pos = 0;
  while (pos < size) {
    const size_t remaining = size - pos;
    if (remaining < 4) return bad(dec, "trailing garbage");
    const uint32_t magic = read32(data + pos);
    if ((magic & SKIP_MASK) == SKIP_MAGIC) {
      if (remaining < 8) return bad(dec, "truncated skippable frame");
      const uint32_t count = read32(data + pos + 4);
      if (count > remaining - 8) return bad(dec, "truncated skippable frame");
      pos += 8 + (size_t)count;
    } else {
      if (magic != FRAME_MAGIC) return bad(dec, "bad frame magic");
      size_t consumed = 0;
      if (!decode_frame(dec, data + pos, remaining, &consumed)) return false;
      pos += consumed;
    }
  }
  return true;
}

/** @brief Decodes to either stock allocation or the caller's storage provider. */
static datamunge_status decompress(const unsigned char* data, size_t size, size_t max_output,
                                   datamunge_cad_ZstdBuffer* out, datamunge_cad_ZstdGrow grow, void* context) {
  if (!out || (size && !data) || out->size > out->capacity || (out->capacity && !out->data)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zstd: invalid input or output buffer");
  }
  Decoder dec = {0};
  dec.out = out;
  dec.grow = grow;
  dec.context = context;
  dec.max_output = max_output;
  decode_frames(&dec, data, size);
  datamunge_free(dec.scratch);
  return dec.status;
}

int datamunge_cad_zstd_matches(const unsigned char* data, size_t size) {
  if (!data || size < 4) return 0;
  const uint32_t magic = read32(data);
  return magic == FRAME_MAGIC || (magic & SKIP_MASK) == SKIP_MAGIC;
}

datamunge_status datamunge_cad_zstd_decompress(const unsigned char* data, size_t size,
                                             size_t max_output, datamunge_cad_ZstdBuffer* out) {
  return decompress(data, size, max_output, out, NULL, NULL);
}

datamunge_status datamunge_cad_zstd_decompress_into(const unsigned char* data, size_t size,
    size_t max_output, datamunge_cad_ZstdBuffer* out, datamunge_cad_ZstdGrow grow, void* context) {
  if (!grow) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "zstd: missing output storage callback");
  return decompress(data, size, max_output, out, grow, context);
}

/** @brief Rotates a 64-bit accumulator left. */
static inline uint64_t rotate_left(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

/** @brief XXH64 prime 1. */
static const uint64_t kP1 = 11400714785074694791ull;
/** @brief XXH64 prime 2. */
static const uint64_t kP2 = 14029467366897019727ull;
/** @brief XXH64 prime 3. */
static const uint64_t kP3 = 1609587929392839161ull;
/** @brief XXH64 prime 4. */
static const uint64_t kP4 = 9650029242287828579ull;
/** @brief XXH64 prime 5. */
static const uint64_t kP5 = 2870177450012600261ull;

/** @brief Mixes one word into a hash accumulator. */
static inline uint64_t hash_round(uint64_t acc, uint64_t input) {
  acc += input * kP2;
  acc = rotate_left(acc, 31);
  return acc * kP1;
}

/** @brief Merges a lane into the final hash accumulator. */
static inline uint64_t hash_merge(uint64_t acc, uint64_t val) {
  acc ^= hash_round(0, val);
  return acc * kP1 + kP4;
}

uint64_t datamunge_cad_zstd_xxh64(const unsigned char *data, size_t len, uint64_t seed) {
  if (!len) data = (const unsigned char*)"";
  const unsigned char *p = data;
  const unsigned char *end = data + len;
  uint64_t h;
  if (len >= 32) {
    uint64_t v1 = seed + kP1 + kP2, v2 = seed + kP2, v3 = seed, v4 = seed - kP1;
    while ((size_t)(end - p) >= 32) {
      v1 = hash_round(v1, read64(p));
      v2 = hash_round(v2, read64(p + 8));
      v3 = hash_round(v3, read64(p + 16));
      v4 = hash_round(v4, read64(p + 24));
      p += 32;
    }
    h = rotate_left(v1, 1) + rotate_left(v2, 7) + rotate_left(v3, 12) + rotate_left(v4, 18);
    h = hash_merge(h, v1);
    h = hash_merge(h, v2);
    h = hash_merge(h, v3);
    h = hash_merge(h, v4);
  } else {
    h = seed + kP5;
  }
  h += (uint64_t)(len);
  while ((size_t)(end - p) >= 8) {
    h ^= hash_round(0, read64(p));
    h = rotate_left(h, 27) * kP1 + kP4;
    p += 8;
  }
  if ((size_t)(end - p) >= 4) {
    h ^= (uint64_t)read32(p) * kP1;
    h = rotate_left(h, 23) * kP2 + kP3;
    p += 4;
  }
  while (p < end) {
    h ^= (uint64_t)(*p) * kP5;
    h = rotate_left(h, 11) * kP1;
    p++;
  }
  h ^= h >> 33;
  h *= kP2;
  h ^= h >> 29;
  h *= kP3;
  h ^= h >> 32;
  return h;
}

