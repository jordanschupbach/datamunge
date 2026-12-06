/** @file archive_reader.c
 *  @brief Buffered archive ranges and bounded streaming DEFLATE and gzip decoding. */
#include "archive_reader_impl.h"

#include <datamunge/algorithms/crc32.h>
#include <datamunge/base/alloc.h>
#include "../base/platform/thread.h"
#include "../image/zlib_codec_impl.h"
#include <string.h>

/** @brief Internal memory and lookup bounds. */
enum {
  INPUT_BUFFER = 65536, /**< One input refill. */
  LOOKAHEAD = 8,       /**< Bytes that can be returned to the range reader. */
  FAST_BITS = 9,       /**< Huffman direct lookup width. */
  WINDOW = 32768       /**< Maximum legal DEFLATE backward distance. */
};

/** @brief Buffered sequential input over a bounded archive range. */
typedef struct Input {
  datamunge_datasets_ArchiveReadAt read; /**< Reads from the external archive. */
  void* context;                       /**< Borrowed callback state. */
  uint64_t next;                       /**< Absolute offset of the next refill. */
  uint64_t left;                       /**< Bytes remaining beyond the buffer. */
  size_t pos;                          /**< Next byte in the buffer. */
  size_t size;                         /**< Bytes available in the buffer. */
  size_t pending;                      /**< Bytes in the push-back stack. */
  unsigned char back[LOOKAHEAD];       /**< Unused lookahead, popped in reverse order. */
  unsigned char buffer[INPUT_BUFFER];  /**< Fixed-size input buffer. */
} Input;

/** @brief Canonical Huffman tables with a short-code lookup. */
typedef struct Huffman {
  uint16_t count[16];           /**< Number of symbols per code length. */
  uint16_t symbol[320];         /**< Symbols sorted by length, then value. */
  int16_t fast[1 << FAST_BITS]; /**< Length and symbol of each short prefix, or -1. */
} Huffman;

/** @brief Current state of a DEFLATE block. */
typedef enum Block {
  HEADER, /**< Read the next block header. */
  STORED, /**< Copy uncompressed block bytes. */
  CODES   /**< Decode Huffman symbols and back-references. */
} Block;

/** @brief Raw DEFLATE state with a bounded output window. */
typedef struct Inflater {
  unsigned char window[3 * WINDOW]; /**< Recent history and pending output. */
  size_t rpos;                     /**< First decoded byte not yet handed to the caller. */
  size_t wpos;                     /**< End of decoded data. */
  uint64_t bitbuf;                  /**< Unused LSB-first lookahead. */
  int bitcnt;                       /**< Valid bits in bitbuf. */
  bool final;                       /**< Current block is the final one. */
  bool done;                        /**< Final block ended and unused bytes were returned. */
  Block state;                      /**< Current block's reader state. */
  unsigned stored_left;             /**< Bytes remaining in the stored block. */
  const Huffman* literals;           /**< Active literal/length table. */
  const Huffman* distances;          /**< Active distance table. */
  Huffman dynamic_literals;        /**< Per-block dynamic literal/length table. */
  Huffman dynamic_distances;       /**< Per-block dynamic distance table. */
} Inflater;

/** @brief One bounded archive stream and its optional compression state. */
struct datamunge_datasets_ArchiveStream {
  Input input;                         /**< Underlying buffered range. */
  Inflater* inflate;                   /**< Owned decoder for DEFLATE and gzip. */
  datamunge_datasets_ArchiveCodec codec; /**< Archive range interpretation. */
  datamunge_status failure;             /**< First stream failure, if any. */
  uint32_t gzip_crc;                   /**< Uncomplemented CRC of current gzip member. */
  uint32_t gzip_size;                  /**< Expanded gzip byte count modulo 2^32. */
  bool gzip_end;                       /**< No further gzip members remain. */
};

/** @brief Record a structural or checksum error. */
static datamunge_status fail(const char* message) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", message);
}

/** @brief Read the next fixed-size chunk, or mark the buffer empty at its boundary. */
static datamunge_status refill(Input* in) {
  const size_t want = in->left < sizeof in->buffer ? (size_t)in->left : sizeof in->buffer;
  in->pos = 0;
  in->size = 0;
  if (want) {
    DATAMUNGE_TRY(in->read(in->context, in->next, in->buffer, want));
    in->next += want;
    in->left -= want;
    in->size = want;
  }
  return DATAMUNGE_OK;
}

/** @brief Consume one byte, reporting range EOF as -1. */
static datamunge_status input_byte(Input* in, int* out) {
  if (in->pending) {
    *out = in->back[--in->pending];
    return DATAMUNGE_OK;
  }
  if (in->pos == in->size) DATAMUNGE_TRY(refill(in));
  *out = in->pos == in->size ? -1 : in->buffer[in->pos++];
  return DATAMUNGE_OK;
}

/** @brief Return unused lookahead to the input range. */
static datamunge_status input_unget(Input* in, unsigned char byte) {
  if (in->pending == sizeof in->back) return fail("archive input lookahead overflow");
  in->back[in->pending++] = byte;
  return DATAMUNGE_OK;
}

/** @brief Read sequential bytes from the input range. */
static datamunge_status input_read(Input* in, unsigned char* out, size_t size, size_t* result) {
  size_t got = 0;
  while (got < size && in->pending) out[got++] = in->back[--in->pending];
  while (got < size) {
    if (in->pos == in->size) DATAMUNGE_TRY(refill(in));
    if (in->pos == in->size) break;
    const size_t available = in->size - in->pos;
    const size_t take = available < size - got ? available : size - got;
    memcpy(out + got, in->buffer + in->pos, take);
    in->pos += take;
    got += take;
  }
  *result = got;
  return DATAMUNGE_OK;
}

/** @brief Build canonical code counts, symbol order and fast lookup from checked lengths. */
static datamunge_status build_huffman(Huffman* table, const unsigned char* lengths, int size) {
  memset(table->count, 0, sizeof table->count);
  for (int i = 0; i < size; ++i) ++table->count[lengths[i]];
  table->count[0] = 0;
  int left = 1;
  for (int len = 1; len < 16; ++len) {
    left = (left << 1) - table->count[len];
    if (left < 0) return fail("invalid DEFLATE Huffman code (oversubscribed)");
  }
  uint16_t offset[16] = {0};
  for (int len = 1; len < 15; ++len) offset[len + 1] = (uint16_t)(offset[len] + table->count[len]);
  for (int i = 0; i < size; ++i)
    if (lengths[i]) table->symbol[offset[lengths[i]]++] = (uint16_t)i;
  for (size_t i = 0; i < 1u << FAST_BITS; ++i) table->fast[i] = -1;
  unsigned code = 0, index = 0;
  for (int len = 1; len <= FAST_BITS; ++len) {
    for (unsigned k = 0; k < table->count[len]; ++k) {
      unsigned reversed = 0;
      for (int b = 0; b < len; ++b)
        reversed |= (((code + k) >> b) & 1u) << (len - 1 - b);
      const int16_t entry = (int16_t)((len << FAST_BITS) | table->symbol[index + k]);
      for (unsigned r = reversed; r < 1u << FAST_BITS; r += 1u << len) table->fast[r] = entry;
    }
    index += table->count[len];
    code = (code + table->count[len]) << 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Static literal/length table for fixed Huffman blocks. */
static Huffman fixed_literals;
/** @brief Static distance table for fixed Huffman blocks. */
static Huffman fixed_distances;
/** @brief Once flag shared by all archive streams. */
static datamunge_once fixed_once = DATAMUNGE_ONCE_INIT;

/** @brief Build both RFC-defined fixed Huffman tables once per process. */
static void init_fixed(void) {
  unsigned char lengths[288];
  memset(lengths, 8, 144);
  memset(lengths + 144, 9, 112);
  memset(lengths + 256, 7, 24);
  memset(lengths + 280, 8, 8);
  build_huffman(&fixed_literals, lengths, 288);
  memset(lengths, 5, 30);
  build_huffman(&fixed_distances, lengths, 30);
}

/** @brief Take count bits in RFC 1951 LSB-first order. */
static datamunge_status bits(Inflater* z, Input* in, int count, unsigned* value) {
  while (z->bitcnt < count) {
    int byte = -1;
    DATAMUNGE_TRY(input_byte(in, &byte));
    if (byte < 0) return fail("truncated DEFLATE stream");
    z->bitbuf |= (uint64_t)byte << z->bitcnt;
    z->bitcnt += 8;
  }
  *value = (unsigned)(z->bitbuf & ((UINT64_C(1) << count) - 1));
  z->bitbuf >>= count;
  z->bitcnt -= count;
  return DATAMUNGE_OK;
}

/** @brief Decode a canonical Huffman symbol with opportunistic lookahead. */
static datamunge_status decode(Inflater* z, Input* in, const Huffman* table, int* symbol) {
  while (z->bitcnt < FAST_BITS) {
    int byte = -1;
    DATAMUNGE_TRY(input_byte(in, &byte));
    if (byte < 0) break;
    z->bitbuf |= (uint64_t)byte << z->bitcnt;
    z->bitcnt += 8;
  }
  if (z->bitcnt >= FAST_BITS) {
    const int entry = table->fast[z->bitbuf & ((1u << FAST_BITS) - 1)];
    if (entry >= 0) {
      const int len = entry >> FAST_BITS;
      z->bitbuf >>= len;
      z->bitcnt -= len;
      *symbol = entry & ((1 << FAST_BITS) - 1);
      return DATAMUNGE_OK;
    }
  }
  int code = 0, first = 0, index = 0;
  for (int len = 1; len < 16; ++len) {
    unsigned bit = 0;
    DATAMUNGE_TRY(bits(z, in, 1, &bit));
    code |= (int)bit;
    const int count = table->count[len];
    if (code >= first && code - first < count) {
      *symbol = table->symbol[index + code - first];
      return DATAMUNGE_OK;
    }
    index += count;
    first = (first + count) << 1;
    code <<= 1;
  }
  return fail("invalid DEFLATE Huffman code");
}

/** @brief Read one dynamic header and build its two code tables. */
static datamunge_status dynamic_tables(Inflater* z, Input* in) {
  unsigned nlen = 0, ndist = 0, ncode = 0;
  DATAMUNGE_TRY(bits(z, in, 5, &nlen));
  DATAMUNGE_TRY(bits(z, in, 5, &ndist));
  DATAMUNGE_TRY(bits(z, in, 4, &ncode));
  nlen += 257;
  ndist += 1;
  ncode += 4;
  if (nlen > 286 || ndist > 30) return fail("invalid DEFLATE block header");
  unsigned char code_lengths[19] = {0};
  for (unsigned i = 0; i < ncode; ++i) {
    unsigned length = 0;
    DATAMUNGE_TRY(bits(z, in, 3, &length));
    code_lengths[datamunge_deflate_code_length_order[i]] = (unsigned char)length;
  }
  Huffman code_table;
  DATAMUNGE_TRY(build_huffman(&code_table, code_lengths, 19));
  unsigned char lengths[320];
  unsigned i = 0;
  while (i < nlen + ndist) {
    int symbol = 0;
    DATAMUNGE_TRY(decode(z, in, &code_table, &symbol));
    if (symbol < 16) {
      lengths[i++] = (unsigned char)symbol;
      continue;
    }
    if (symbol == 16 && i == 0) return fail("invalid DEFLATE length repeat");
    const unsigned char value = symbol == 16 ? lengths[i - 1] : 0;
    unsigned repeat = 0;
    DATAMUNGE_TRY(bits(z, in, symbol == 16 ? 2 : symbol == 17 ? 3 : 7, &repeat));
    repeat += symbol == 18 ? 11 : 3;
    if (repeat > nlen + ndist - i) return fail("invalid DEFLATE length repeat");
    memset(lengths + i, value, repeat);
    i += repeat;
  }
  if (!lengths[256]) return fail("DEFLATE block has no end-of-block code");
  DATAMUNGE_TRY(build_huffman(&z->dynamic_literals, lengths, (int)nlen));
  DATAMUNGE_TRY(build_huffman(&z->dynamic_distances, lengths + nlen, (int)ndist));
  z->literals = &z->dynamic_literals;
  z->distances = &z->dynamic_distances;
  return DATAMUNGE_OK;
}

/** @brief Drop padding bits without consuming any whole lookahead bytes. */
static void align_byte(Inflater* z) {
  const int partial = z->bitcnt % 8;
  z->bitbuf >>= partial;
  z->bitcnt -= partial;
}

/** @brief Advance a block or put back bytes beyond the final DEFLATE block. */
static datamunge_status end_block(Inflater* z, Input* in) {
  if (!z->final) {
    z->state = HEADER;
    return DATAMUNGE_OK;
  }
  z->done = true;
  align_byte(z);
  for (int i = z->bitcnt / 8 - 1; i >= 0; --i)
    DATAMUNGE_TRY(input_unget(in, (unsigned char)(z->bitbuf >> (8 * i))));
  z->bitbuf = 0;
  z->bitcnt = 0;
  return DATAMUNGE_OK;
}

/** @brief Keep 32 KiB of history while making space for new output. */
static datamunge_status slide(Inflater* z) {
  const size_t discardable = z->wpos >= WINDOW ? z->wpos - WINDOW : 0;
  const size_t start = z->rpos < discardable ? z->rpos : discardable;
  if (!start) return fail("DEFLATE window overflow");
  memmove(z->window, z->window + start, z->wpos - start);
  z->rpos -= start;
  z->wpos -= start;
  return DATAMUNGE_OK;
}

/** @brief Start a stored, fixed or dynamic DEFLATE block. */
static datamunge_status start_block(Inflater* z, Input* in) {
  unsigned final = 0, type = 0;
  DATAMUNGE_TRY(bits(z, in, 1, &final));
  z->final = final != 0;
  DATAMUNGE_TRY(bits(z, in, 2, &type));
  if (type == 0) {
    align_byte(z);
    unsigned length = 0, inverted = 0;
    DATAMUNGE_TRY(bits(z, in, 16, &length));
    DATAMUNGE_TRY(bits(z, in, 16, &inverted));
    if (length != (~inverted & 0xffffu)) return fail("invalid DEFLATE stored block length");
    z->stored_left = length;
    z->state = STORED;
  } else if (type == 1) {
    datamunge_call_once(&fixed_once, init_fixed);
    z->literals = &fixed_literals;
    z->distances = &fixed_distances;
    z->state = CODES;
  } else if (type == 2) {
    DATAMUNGE_TRY(dynamic_tables(z, in));
    z->state = CODES;
  } else {
    return fail("invalid DEFLATE block type");
  }
  return DATAMUNGE_OK;
}

/** @brief Decode stored bytes, including any whole bytes already in lookahead. */
static datamunge_status copy_stored(Inflater* z, Input* in) {
  if (!z->stored_left) return end_block(z, in);
  const size_t capacity = sizeof z->window - z->wpos;
  size_t take = z->stored_left < capacity ? z->stored_left : capacity;
  z->stored_left -= (unsigned)take;
  while (take && z->bitcnt >= 8) {
    z->window[z->wpos++] = (unsigned char)z->bitbuf;
    z->bitbuf >>= 8;
    z->bitcnt -= 8;
    --take;
  }
  if (take) {
    size_t got = 0;
    DATAMUNGE_TRY(input_read(in, z->window + z->wpos, take, &got));
    if (got != take) return fail("truncated DEFLATE stream");
    z->wpos += take;
  }
  return DATAMUNGE_OK;
}

/** @brief Emit one literal or overlapping length/distance match. */
static datamunge_status copy_code(Inflater* z, Input* in) {
  int symbol = 0;
  DATAMUNGE_TRY(decode(z, in, z->literals, &symbol));
  if (symbol < 256) {
    z->window[z->wpos++] = (unsigned char)symbol;
    return DATAMUNGE_OK;
  }
  if (symbol == 256) return end_block(z, in);
  symbol -= 257;
  if (symbol >= 29) return fail("invalid DEFLATE length code");
  unsigned extra = 0;
  DATAMUNGE_TRY(bits(z, in, datamunge_deflate_length_extra[symbol], &extra));
  const size_t length = (size_t)datamunge_deflate_length_base[symbol] + extra;
  int distance_symbol = 0;
  DATAMUNGE_TRY(decode(z, in, z->distances, &distance_symbol));
  if (distance_symbol >= 30) return fail("invalid DEFLATE distance code");
  DATAMUNGE_TRY(bits(z, in, datamunge_deflate_distance_extra[distance_symbol], &extra));
  const size_t distance = (size_t)datamunge_deflate_distance_base[distance_symbol] + extra;
  if (distance > z->wpos) return fail("invalid DEFLATE distance (too far back)");
  unsigned char* to = z->window + z->wpos;
  const unsigned char* from = to - distance;
  for (size_t i = 0; i < length; ++i) to[i] = from[i];
  z->wpos += length;
  return DATAMUNGE_OK;
}

/** @brief Fill the output window while preserving enough room for a maximum-length match. */
static datamunge_status fill(Inflater* z, Input* in) {
  while (!z->done && z->wpos - z->rpos < WINDOW) {
    if (z->wpos + 258 > sizeof z->window) DATAMUNGE_TRY(slide(z));
    switch (z->state) {
      case HEADER: DATAMUNGE_TRY(start_block(z, in)); break;
      case STORED: DATAMUNGE_TRY(copy_stored(z, in)); break;
      case CODES: DATAMUNGE_TRY(copy_code(z, in)); break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Decode a requested range, retaining unused output for the next call. */
static datamunge_status inflate_read(Inflater* z, Input* in, unsigned char* out, size_t size, size_t* result) {
  size_t got = 0;
  while (got < size) {
    if (z->rpos == z->wpos) {
      if (z->done) break;
      DATAMUNGE_TRY(fill(z, in));
      continue;
    }
    const size_t available = z->wpos - z->rpos;
    const size_t take = available < size - got ? available : size - got;
    memcpy(out + got, z->window + z->rpos, take);
    z->rpos += take;
    got += take;
  }
  *result = got;
  return DATAMUNGE_OK;
}

/** @brief Read one required gzip byte. */
static datamunge_status gzip_byte(Input* in, int* out) {
  DATAMUNGE_TRY(input_byte(in, out));
  return *out < 0 ? fail("truncated gzip stream") : DATAMUNGE_OK;
}

/** @brief Read a gzip header and rewind all state for a new member. */
static datamunge_status gzip_header(datamunge_datasets_ArchiveStream* stream) {
  Input* in = &stream->input;
  int byte = 0, flags = 0;
  DATAMUNGE_TRY(gzip_byte(in, &byte));
  if (byte != 0x1f) return fail("invalid gzip header");
  DATAMUNGE_TRY(gzip_byte(in, &byte));
  if (byte != 0x8b) return fail("invalid gzip header");
  DATAMUNGE_TRY(gzip_byte(in, &byte));
  if (byte != 8) return fail("invalid gzip header");
  DATAMUNGE_TRY(gzip_byte(in, &flags));
  if (flags & 0xe0) return fail("invalid gzip header flags");
  for (int i = 0; i < 6; ++i) DATAMUNGE_TRY(gzip_byte(in, &byte));
  if (flags & 4) {
    int low = 0, high = 0;
    DATAMUNGE_TRY(gzip_byte(in, &low));
    DATAMUNGE_TRY(gzip_byte(in, &high));
    for (int i = 0; i < (low | (high << 8)); ++i) DATAMUNGE_TRY(gzip_byte(in, &byte));
  }
  for (int mask = 8; mask <= 16; mask *= 2)
    if (flags & mask)
      do { DATAMUNGE_TRY(gzip_byte(in, &byte)); } while (byte);
  if (flags & 2) {
    DATAMUNGE_TRY(gzip_byte(in, &byte));
    DATAMUNGE_TRY(gzip_byte(in, &byte));
  }
  Inflater* z = stream->inflate;
  z->rpos = z->wpos = 0;
  z->bitbuf = 0;
  z->bitcnt = 0;
  z->state = HEADER;
  z->done = false;
  stream->gzip_crc = UINT32_MAX;
  stream->gzip_size = 0;
  return DATAMUNGE_OK;
}

/** @brief Read a little-endian gzip trailer word. */
static datamunge_status gzip_word(Input* in, uint32_t* word) {
  *word = 0;
  for (int i = 0; i < 4; ++i) {
    int byte = 0;
    DATAMUNGE_TRY(gzip_byte(in, &byte));
    *word |= (uint32_t)byte << (8 * i);
  }
  return DATAMUNGE_OK;
}

/** @brief Verify a member's trailer and start any following gzip member. */
static datamunge_status gzip_finish(datamunge_datasets_ArchiveStream* stream) {
  Input* in = &stream->input;
  uint32_t checksum = 0, size = 0;
  DATAMUNGE_TRY(gzip_word(in, &checksum));
  DATAMUNGE_TRY(gzip_word(in, &size));
  if (checksum != (stream->gzip_crc ^ UINT32_MAX)) return fail("gzip CRC-32 mismatch");
  if (size != stream->gzip_size) return fail("gzip size mismatch");
  int first = -1, second = -1;
  DATAMUNGE_TRY(input_byte(in, &first));
  if (first >= 0) DATAMUNGE_TRY(input_byte(in, &second));
  if (first == 0x1f && second == 0x8b) {
    DATAMUNGE_TRY(input_unget(in, (unsigned char)second));
    DATAMUNGE_TRY(input_unget(in, (unsigned char)first));
    return gzip_header(stream);
  }
  stream->gzip_end = true;
  return DATAMUNGE_OK;
}

/** @brief Read across complete gzip members and verify each trailer. */
static datamunge_status gzip_read(
    datamunge_datasets_ArchiveStream* stream, unsigned char* out, size_t size, size_t* result) {
  size_t got = 0;
  while (got < size && !stream->gzip_end) {
    size_t count = 0;
    DATAMUNGE_TRY(inflate_read(stream->inflate, &stream->input, out + got, size - got, &count));
    const datamunge_text bytes = datamunge_text_n((const char*)out + got, count);
    stream->gzip_crc = datamunge_algorithms_crc32_fold(stream->gzip_crc, bytes, NULL);
    stream->gzip_size += (uint32_t)count;
    got += count;
    if (got < size) DATAMUNGE_TRY(gzip_finish(stream));
  }
  *result = got;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ArchiveStream_open(
    datamunge_datasets_ArchiveReadAt read, void* context, uint64_t offset, uint64_t length,
    datamunge_datasets_ArchiveCodec codec, datamunge_datasets_ArchiveStream** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive stream output");
  *out = NULL;
  if (!read || (unsigned)codec > DATAMUNGE_DATASETS_ARCHIVE_GZIP || length > UINT64_MAX - offset)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid archive stream range or format");
  datamunge_datasets_ArchiveStream* stream = datamunge_calloc(1, sizeof *stream);
  if (!stream) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate archive stream");
  stream->codec = codec;
  stream->input.read = read;
  stream->input.context = context;
  stream->input.next = offset;
  stream->input.left = length;
  if (codec != DATAMUNGE_DATASETS_ARCHIVE_RAW) {
    stream->inflate = datamunge_calloc(1, sizeof *stream->inflate);
    if (!stream->inflate) {
      datamunge_free(stream);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate DEFLATE state");
    }
  }
  if (codec == DATAMUNGE_DATASETS_ARCHIVE_GZIP) {
    const datamunge_status status = gzip_header(stream);
    if (status != DATAMUNGE_OK) {
      datamunge_datasets_ArchiveStream_free(stream);
      return status;
    }
  }
  *out = stream;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ArchiveStream_read(
    datamunge_datasets_ArchiveStream* stream, unsigned char* out, size_t size, size_t* got) {
  if (!got) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive read length");
  *got = 0;
  if (!stream || (size && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive stream or read buffer");
  if (stream->failure)
    return datamunge_error(stream->failure, "archive stream is exhausted after an error");
  switch (stream->codec) {
    case DATAMUNGE_DATASETS_ARCHIVE_RAW:
      stream->failure = input_read(&stream->input, out, size, got);
      break;
    case DATAMUNGE_DATASETS_ARCHIVE_DEFLATE:
      stream->failure = inflate_read(stream->inflate, &stream->input, out, size, got);
      break;
    case DATAMUNGE_DATASETS_ARCHIVE_GZIP:
      stream->failure = gzip_read(stream, out, size, got);
      break;
  }
  return stream->failure;
}

void datamunge_datasets_ArchiveStream_free(datamunge_datasets_ArchiveStream* stream) {
  if (!stream) return;
  datamunge_free(stream->inflate);
  datamunge_free(stream);
}

/** @brief State of a tar archive between calls. */
typedef struct ArchiveTar {
  datamunge_datasets_ArchiveStream* stream; /**< Owned plain or gzip stream. */
  datamunge_text_buffer name;              /**< Owned name of the current member. */
  uint64_t left;                           /**< Unread bytes of the current member. */
  uint64_t padding;                        /**< Alignment bytes following that member. */
  bool done;                               /**< Logical end of archive. */
  datamunge_status failure;                 /**< First unreadable structure or input error. */
} ArchiveTar;

/** @brief Optional per-entry names and size from GNU and pax headers. */
typedef struct TarExtensions {
  datamunge_text_buffer long_name; /**< GNU long name up to its first NUL. */
  datamunge_text_buffer pax_name;  /**< Most recent pax path field. */
  uint64_t pax_size;              /**< Replacement byte count. */
  bool has_size;                  /**< Whether pax provided a size. */
} TarExtensions;

/** @brief Decode a bounded octal or GNU base-256 tar number. */
static datamunge_status tar_number(const unsigned char* bytes, size_t size, uint64_t* number) {
  if (bytes[0] & 0x80) {
    uint64_t value = bytes[0] & 0x7f;
    for (size_t i = 1; i < size; ++i) {
      if (value >> 56) return fail("tar size field out of range");
      value = (value << 8) | bytes[i];
    }
    *number = value;
    return DATAMUNGE_OK;
  }
  size_t i = 0;
  uint64_t value = 0;
  while (i < size && (bytes[i] == ' ' || bytes[i] == 0)) ++i;
  for (; i < size && bytes[i] >= '0' && bytes[i] <= '7'; ++i) {
    if (value >> 60) return fail("tar numeric field out of range");
    value = value * 8 + (bytes[i] - '0');
  }
  for (; i < size; ++i)
    if (bytes[i] != ' ' && bytes[i] != 0) return fail("invalid tar numeric field");
  *number = value;
  return DATAMUNGE_OK;
}

/** @brief Check the signed or unsigned tar header checksum. */
static bool tar_checksum(const unsigned char header[512]) {
  uint64_t stored = 0;
  if (tar_number(header + 148, 8, &stored) != DATAMUNGE_OK) return false;
  int unsigned_sum = 0, signed_sum = 0;
  for (size_t i = 0; i < 512; ++i) {
    const unsigned char byte = i >= 148 && i < 156 ? ' ' : header[i];
    unsigned_sum += byte;
    signed_sum += (signed char)byte;
  }
  return stored == (uint64_t)unsigned_sum || stored == (uint64_t)signed_sum;
}

/** @brief Count bytes needed to align the next tar header. */
static uint64_t tar_padding(uint64_t size) { return (512 - size % 512) % 512; }

/** @brief Read exactly a requested range of expanded tar bytes. */
static datamunge_status tar_exact(ArchiveTar* tar, unsigned char* out, size_t size) {
  size_t got = 0;
  DATAMUNGE_TRY(datamunge_datasets_ArchiveStream_read(tar->stream, out, size, &got));
  return got == size ? DATAMUNGE_OK : fail("truncated tar archive");
}

/** @brief Skip unwanted tar bytes without allocating a member-sized buffer. */
static datamunge_status tar_discard(ArchiveTar* tar, uint64_t count) {
  unsigned char scratch[32768];
  while (count) {
    const size_t take = count < sizeof scratch ? (size_t)count : sizeof scratch;
    DATAMUNGE_TRY(tar_exact(tar, scratch, take));
    count -= take;
  }
  return DATAMUNGE_OK;
}

/** @brief Verify input through EOF after tar's logical end. */
static datamunge_status tar_drain(ArchiveTar* tar) {
  unsigned char scratch[32768];
  size_t got = 0;
  do {
    DATAMUNGE_TRY(datamunge_datasets_ArchiveStream_read(tar->stream, scratch, sizeof scratch, &got));
  } while (got == sizeof scratch);
  return DATAMUNGE_OK;
}

/** @brief Borrow the bytes before the first NUL in a fixed-length tar field. */
static datamunge_text tar_string(const unsigned char* bytes, size_t size) {
  const unsigned char* end = memchr(bytes, 0, size);
  return datamunge_text_n((const char*)bytes, end ? (size_t)(end - bytes) : size);
}

/** @brief Replace the contents of a reusable metadata buffer. */
static datamunge_status set_text(datamunge_text_buffer* dest, datamunge_text value) {
  dest->size = 0;
  datamunge_text_append(dest, value);
  if (dest->failed) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tar metadata");
  return DATAMUNGE_OK;
}

/** @brief Parse local pax name and size records within their declared boundaries. */
static datamunge_status tar_pax(TarExtensions* ex, datamunge_text data) {
  for (size_t at = 0; at < data.size;) {
    const char* space = memchr(data.data + at, ' ', data.size - at);
    if (!space) return fail("invalid pax header");
    size_t length = 0;
    for (const char* p = data.data + at; p < space; ++p) {
      if (*p < '0' || *p > '9' || length > data.size) return fail("invalid pax header");
      length = length * 10 + (size_t)(*p - '0');
    }
    if (!length || length > data.size - at) return fail("invalid pax header");
    const char* end = data.data + at + length - 1;
    if (space + 1 > end || *end != '\n') return fail("invalid pax header");
    const char* eq = memchr(space + 1, '=', (size_t)(end - (space + 1)));
    if (!eq) return fail("invalid pax header");
    if (eq - (space + 1) == 4) {
      if (memcmp(space + 1, "path", 4) == 0) {
        DATAMUNGE_TRY(set_text(&ex->pax_name, datamunge_text_n(eq + 1, (size_t)(end - (eq + 1)))));
      } else if (memcmp(space + 1, "size", 4) == 0) {
        uint64_t size = 0;
        for (const char* p = eq + 1; p < end; ++p) {
          if (*p < '0' || *p > '9' || size > (UINT64_MAX - 9) / 10) return fail("invalid pax size");
          size = size * 10 + (uint64_t)(*p - '0');
        }
        ex->pax_size = size;
        ex->has_size = true;
      }
    }
    at += length;
  }
  return DATAMUNGE_OK;
}

/** @brief Read a bounded extension body and keep only metadata used by the next entry. */
static datamunge_status tar_extension(
    ArchiveTar* tar, TarExtensions* ex, unsigned char type, uint64_t size) {
  if (size > (64u << 20)) return fail("oversized tar extended header");
  unsigned char* payload = datamunge_alloc((size_t)size);
  if (!payload) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tar extended header");
  datamunge_status status = tar_exact(tar, payload, (size_t)size);
  if (status == DATAMUNGE_OK) status = tar_discard(tar, tar_padding(size));
  if (status == DATAMUNGE_OK && type == 'x')
    status = tar_pax(ex, datamunge_text_n((const char*)payload, (size_t)size));
  if (status == DATAMUNGE_OK && type == 'L')
    status = set_text(&ex->long_name, tar_string(payload, (size_t)size));
  datamunge_free(payload);
  return status;
}

/** @brief Borrow current member type, honoring the slash suffix on ordinary entries. */
static datamunge_datasets_ArchiveKind tar_kind(unsigned char flag, datamunge_text name) {
  switch (flag) {
    case '0': case 0: case '7':
      return name.size && name.data[name.size - 1] == '/' ? DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY
                                                        : DATAMUNGE_DATASETS_ARCHIVE_REGULAR;
    case '5': return DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY;
    case '1': return DATAMUNGE_DATASETS_ARCHIVE_HARDLINK;
    case '2': return DATAMUNGE_DATASETS_ARCHIVE_SYMLINK;
    default: return DATAMUNGE_DATASETS_ARCHIVE_OTHER;
  }
}

/** @brief Resolve the effective name, including POSIX ustar and extension overrides. */
static datamunge_status tar_name(
    datamunge_text_buffer* name, const unsigned char* header, const TarExtensions* ex) {
  if (ex->pax_name.size) return set_text(name, datamunge_text_n(ex->pax_name.data, ex->pax_name.size));
  if (ex->long_name.size) return set_text(name, datamunge_text_n(ex->long_name.data, ex->long_name.size));
  name->size = 0;
  if (memcmp(header + 257, "ustar\0", 6) == 0) {
    const datamunge_text prefix = tar_string(header + 345, 155);
    if (prefix.size) {
      datamunge_text_append(name, prefix);
      datamunge_text_append(name, datamunge_text_n("/", 1));
    }
  }
  datamunge_text_append(name, tar_string(header, 100));
  return name->failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tar member name") : DATAMUNGE_OK;
}

/** @brief Advance through extension headers until an ordinary member or end marker. */
static datamunge_status tar_find(ArchiveTar* tar, TarExtensions* extensions,
                                 datamunge_datasets_ArchiveEntry* entry, bool* found) {
  for (;;) {
    unsigned char header[512];
    size_t got = 0;
    DATAMUNGE_TRY(datamunge_datasets_ArchiveStream_read(tar->stream, header, sizeof header, &got));
    if (!got) {
      tar->done = true;
      return DATAMUNGE_OK;
    }
    if (got != sizeof header) return fail("truncated tar header");
    size_t i = 0;
    while (i < sizeof header && !header[i]) ++i;
    if (i == sizeof header) {
      tar->done = true;
      return tar_drain(tar);
    }
    if (!tar_checksum(header)) return fail("tar header checksum mismatch");
    uint64_t member = 0;
    DATAMUNGE_TRY(tar_number(header + 124, 12, &member));
    const unsigned char flag = header[156];
    if (flag == 'x' || flag == 'g' || flag == 'L' || flag == 'K') {
      DATAMUNGE_TRY(tar_extension(tar, extensions, flag, member));
      continue;
    }
    DATAMUNGE_TRY(tar_name(&tar->name, header, extensions));
    if (extensions->has_size) member = extensions->pax_size;
    entry->name = datamunge_text_n(tar->name.data, tar->name.size);
    entry->kind = tar_kind(flag, entry->name);
    entry->size = member;
    tar->left = member;
    tar->padding = tar_padding(member);
    *found = true;
    return DATAMUNGE_OK;
  }
}

/** @brief Release member metadata and the underlying tar stream. */
static void tar_free(ArchiveTar* tar) {
  if (!tar) return;
  datamunge_datasets_ArchiveStream_free(tar->stream);
  datamunge_text_buffer_free(&tar->name);
  datamunge_free(tar);
}

/** @brief Open a bounded plain or gzip-compressed tar. */
static datamunge_status tar_open(
    datamunge_datasets_ArchiveReadAt read, void* context, uint64_t size, bool gzip,
    ArchiveTar** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tar reader output");
  *out = NULL;
  ArchiveTar* tar = datamunge_calloc(1, sizeof *tar);
  if (!tar) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate tar reader");
  const datamunge_datasets_ArchiveCodec codec = gzip ? DATAMUNGE_DATASETS_ARCHIVE_GZIP : DATAMUNGE_DATASETS_ARCHIVE_RAW;
  const datamunge_status status = datamunge_datasets_ArchiveStream_open(read, context, 0, size, codec, &tar->stream);
  if (status == DATAMUNGE_OK) *out = tar;
  else tar_free(tar);
  return status;
}

/** @brief Skip the unread member and return the next tar header. */
static datamunge_status tar_next(
    ArchiveTar* tar, datamunge_datasets_ArchiveEntry* entry, bool* found) {
  if (!tar || !entry || !found) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tar reader or output");
  *found = false;
  if (tar->failure) return datamunge_error(tar->failure, "tar reader is exhausted after an error");
  if (tar->done) return DATAMUNGE_OK;
  datamunge_status status = tar_discard(tar, tar->left);
  if (status == DATAMUNGE_OK) status = tar_discard(tar, tar->padding);
  tar->left = tar->padding = 0;
  if (status == DATAMUNGE_OK) {
    TarExtensions extensions = {0};
    status = tar_find(tar, &extensions, entry, found);
    datamunge_text_buffer_free(&extensions.long_name);
    datamunge_text_buffer_free(&extensions.pax_name);
  }
  tar->failure = status;
  return status;
}

/** @brief Read exactly up to the remaining bytes of the current tar member. */
static datamunge_status tar_read(
    ArchiveTar* tar, unsigned char* out, size_t size, size_t* got) {
  if (!got) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive read length");
  *got = 0;
  if (!tar || (size && !out)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing tar reader or read buffer");
  if (tar->failure) return datamunge_error(tar->failure, "tar reader is exhausted after an error");
  const size_t take = tar->left < size ? (size_t)tar->left : size;
  if (!take) return DATAMUNGE_OK;
  tar->failure = tar_exact(tar, out, take);
  if (tar->failure) return tar->failure;
  tar->left -= take;
  *got = take;
  return DATAMUNGE_OK;
}

/** @brief One indexed ZIP member, with checked central directory metadata. */
typedef struct ZipItem {
  char* name;                            /**< Owned path with normalized separators. */
  size_t name_size;                      /**< Path bytes, excluding the terminator. */
  datamunge_datasets_ArchiveKind kind;     /**< Member type from external attributes. */
  uint16_t flags;                        /**< General-purpose bit flags. */
  uint16_t method;                       /**< Stored or DEFLATE compression method. */
  uint32_t checksum;                     /**< Expected CRC-32. */
  uint64_t compressed;                  /**< Compressed bytes. */
  uint64_t expanded;                    /**< Expanded bytes. */
  uint64_t offset;                      /**< Offset of the local file header. */
} ZipItem;

/** @brief Indexed ZIP state and stream for one current member. */
typedef struct ZipReader {
  datamunge_datasets_ArchiveReadAt read;    /**< Underlying exact-read callback. */
  void* context;                          /**< Borrowed callback state. */
  uint64_t size;                          /**< Whole file size. */
  ZipItem* items;                         /**< Central directory entries in archive order. */
  size_t count;                           /**< Number of indexed members. */
  size_t index;                           /**< Next central entry to expose. */
  const ZipItem* current;                 /**< Current member, if any. */
  datamunge_datasets_ArchiveStream* stream; /**< Active stored or DEFLATE member. */
  uint64_t left;                          /**< Bytes remaining in the member. */
  uint32_t crc;                           /**< Uncomplemented running CRC. */
  bool opened;                           /**< Whether local headers have been read. */
  bool checked;                          /**< Whether the member is verified. */
  datamunge_status failure;                /**< First fatal member read failure. */
} ZipReader;

/** @brief Opened container, with exactly one format reader. */
struct datamunge_datasets_ArchiveReader {
  ZipReader* zip;                    /**< ZIP or ZIP64, if present. */
  ArchiveTar* tar; /**< Plain or gzip tar, if present. */
  const char* format;                 /**< Name of the detected format. */
};

/** @brief Decode a 16-bit little-endian archive field. */
static uint16_t get16(const unsigned char* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

/** @brief Decode a 32-bit little-endian archive field. */
static uint32_t get32(const unsigned char* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/** @brief Decode a 64-bit little-endian archive field. */
static uint64_t get64(const unsigned char* p) { return (uint64_t)get32(p) | ((uint64_t)get32(p + 4) << 32); }

/** @brief Range-check a ZIP header against the physical file. */
static datamunge_status zip_bytes(ZipReader* zip, uint64_t offset, unsigned char* out, size_t size) {
  if (offset > zip->size || size > zip->size - offset) return fail("ZIP structure points outside the file");
  return size ? zip->read(zip->context, offset, out, size) : DATAMUNGE_OK;
}

/** @brief Read the count and bounds from a ZIP64 directory locator and end record. */
static datamunge_status zip64_directory(ZipReader* zip, uint64_t eocd,
                                       uint64_t* count, uint64_t* length, uint64_t* offset) {
  if (eocd < 20) return fail("missing ZIP64 end-of-central-directory locator");
  unsigned char locator[20], record[56];
  DATAMUNGE_TRY(zip_bytes(zip, eocd - sizeof locator, locator, sizeof locator));
  if (get32(locator) != 0x07064b50) return fail("missing ZIP64 end-of-central-directory locator");
  DATAMUNGE_TRY(zip_bytes(zip, get64(locator + 8), record, sizeof record));
  if (get32(record) != 0x06064b50) return fail("invalid ZIP64 end-of-central-directory record");
  *count = get64(record + 32);
  *length = get64(record + 40);
  *offset = get64(record + 48);
  return DATAMUNGE_OK;
}

/** @brief Decode a ZIP64 replacement value only for a saturated 32-bit field. */
static datamunge_status zip64_field(const unsigned char* bytes, size_t size, size_t* pos, uint64_t* field) {
  if (*field != UINT32_MAX) return DATAMUNGE_OK;
  if (size - *pos < 8) return fail("invalid ZIP64 extra field");
  *field = get64(bytes + *pos);
  *pos += 8;
  return DATAMUNGE_OK;
}

/** @brief Read ZIP64 replacement values from the entry's extras. */
static datamunge_status zip_extras(ZipItem* item, const unsigned char* field, size_t left) {
  while (left >= 4) {
    const size_t size = get16(field + 2);
    if (size > left - 4) break;
    if (get16(field) == 1) {
      size_t pos = 0;
      DATAMUNGE_TRY(zip64_field(field + 4, size, &pos, &item->expanded));
      DATAMUNGE_TRY(zip64_field(field + 4, size, &pos, &item->compressed));
      DATAMUNGE_TRY(zip64_field(field + 4, size, &pos, &item->offset));
    }
    field += 4 + size;
    left -= 4 + size;
  }
  return DATAMUNGE_OK;
}

/** @brief Identify the kind encoded by the ZIP creator's attributes and path. */
static datamunge_datasets_ArchiveKind zip_kind(const ZipItem* item, unsigned host, uint32_t attributes) {
  const unsigned mode = (attributes >> 16) & 0170000;
  if (host == 3 && mode == 0120000) return DATAMUNGE_DATASETS_ARCHIVE_SYMLINK;
  if ((host == 3 && mode == 0040000) ||
      (item->name_size && item->name[item->name_size - 1] == '/') ||
      (host != 3 && (attributes & 0x10)))
    return DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY;
  if (host == 3 && mode && mode != 0100000) return DATAMUNGE_DATASETS_ARCHIVE_OTHER;
  return DATAMUNGE_DATASETS_ARCHIVE_REGULAR;
}

/** @brief Parse one complete ZIP directory record and advance past it. */
static datamunge_status zip_index_item(ZipItem* item, const unsigned char** at, size_t* left) {
  const unsigned char* p = *at;
  if (*left < 46 || get32(p) != 0x02014b50) return fail("invalid ZIP central directory entry");
  const size_t name = get16(p + 28), extra = get16(p + 30), comment = get16(p + 32);
  const size_t used = 46 + name + extra + comment;
  if (used > *left) return fail("invalid ZIP central directory entry");
  item->flags = get16(p + 8);
  item->method = get16(p + 10);
  item->checksum = get32(p + 16);
  item->compressed = get32(p + 20);
  item->expanded = get32(p + 24);
  item->offset = get32(p + 42);
  DATAMUNGE_TRY(datamunge_text_dup(datamunge_text_n((const char*)p + 46, name), &item->name));
  item->name_size = name;
  for (size_t i = 0; i < name; ++i)
    if (item->name[i] == '\\') item->name[i] = '/';
  DATAMUNGE_TRY(zip_extras(item, p + 46 + name, extra));
  item->kind = zip_kind(item, p[5], get32(p + 38));
  *at += used;
  *left -= used;
  return DATAMUNGE_OK;
}

/** @brief Read and index the bounded ZIP central directory. */
static datamunge_status zip_index(ZipReader* zip, uint64_t offset, uint64_t length, uint64_t count) {
  if (offset > zip->size || length > zip->size - offset || length > (UINT64_C(1) << 30))
    return fail("invalid ZIP central directory");
  if (count > length / 46) return fail("invalid ZIP central directory entry");
  if (!count) return DATAMUNGE_OK;
  unsigned char* bytes = datamunge_alloc((size_t)length);
  if (!bytes) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate ZIP central directory");
  datamunge_status status = zip_bytes(zip, offset, bytes, (size_t)length);
  if (status == DATAMUNGE_OK) {
    zip->items = datamunge_calloc((size_t)count, sizeof *zip->items);
    if (!zip->items) status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate ZIP member index");
  }
  if (status == DATAMUNGE_OK) {
    const unsigned char* at = bytes;
    size_t left = (size_t)length;
    while (zip->count < (size_t)count && status == DATAMUNGE_OK)
      status = zip_index_item(&zip->items[zip->count++], &at, &left);
  }
  datamunge_free(bytes);
  return status;
}

/** @brief Locate and read the ZIP or ZIP64 end-of-central-directory structures. */
static datamunge_status zip_open(ZipReader* zip) {
  unsigned char tail[22 + 65535];
  const size_t size = zip->size < sizeof tail ? (size_t)zip->size : sizeof tail;
  const uint64_t start = zip->size - size;
  DATAMUNGE_TRY(zip_bytes(zip, start, tail, size));
  const unsigned char* end = NULL;
  for (size_t i = size >= 22 ? size - 22 + 1 : 0; i;) {
    --i;
    if (get32(tail + i) == 0x06054b50 && i + 22 + get16(tail + i + 20) <= size) {
      end = tail + i;
      break;
    }
  }
  if (!end) return fail("no ZIP end-of-central-directory record");
  const uint16_t disk = get16(end + 4), central_disk = get16(end + 6);
  if ((disk && disk != UINT16_MAX) || (central_disk && central_disk != UINT16_MAX))
    return fail("multi-volume ZIP archives are not supported");
  uint64_t count = get16(end + 10), length = get32(end + 12), offset = get32(end + 16);
  if (count == UINT16_MAX || length == UINT32_MAX || offset == UINT32_MAX)
    DATAMUNGE_TRY(zip64_directory(zip, start + (size_t)(end - tail), &count, &length, &offset));
  return zip_index(zip, offset, length, count);
}

/** @brief Open the local member range and choose its decoder. */
static datamunge_status zip_start(ZipReader* zip) {
  const ZipItem* item = zip->current;
  zip->opened = true;
  if (item->kind == DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY) {
    zip->left = 0;
    return DATAMUNGE_OK;
  }
  if (item->flags & 1)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "encrypted ZIP members are not supported: %s", item->name);
  if (item->method != 0 && item->method != 8)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported ZIP compression method %u: %s",
                           (unsigned)item->method, item->name);
  unsigned char header[30];
  DATAMUNGE_TRY(zip_bytes(zip, item->offset, header, sizeof header));
  if (get32(header) != 0x04034b50)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid ZIP local header: %s", item->name);
  const uint64_t base = item->offset + sizeof header;
  const size_t overhead = (size_t)get16(header + 26) + get16(header + 28);
  if (overhead > zip->size - base) return fail("ZIP member extends past the end of the file");
  const uint64_t offset = base + overhead;
  if (item->compressed > zip->size - offset) return fail("ZIP member extends past the end of the file");
  if (!item->method && item->compressed != item->expanded) return fail("invalid stored ZIP member size");
  zip->crc = UINT32_MAX;
  const datamunge_datasets_ArchiveCodec codec = item->method ? DATAMUNGE_DATASETS_ARCHIVE_DEFLATE
                                                           : DATAMUNGE_DATASETS_ARCHIVE_RAW;
  return datamunge_datasets_ArchiveStream_open(zip->read, zip->context, offset, item->compressed, codec, &zip->stream);
}

/** @brief Verify the exact expanded length and CRC of a ZIP member. */
static datamunge_status zip_finish(ZipReader* zip) {
  const ZipItem* item = zip->current;
  if (zip->checked || item->kind == DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY) return DATAMUNGE_OK;
  zip->checked = true;
  if (item->method) {
    unsigned char extra;
    size_t got = 0;
    DATAMUNGE_TRY(datamunge_datasets_ArchiveStream_read(zip->stream, &extra, 1, &got));
    if (got)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ZIP member is longer than recorded: %s", item->name);
  }
  if ((zip->crc ^ UINT32_MAX) != item->checksum)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "ZIP member CRC-32 mismatch: %s", item->name);
  return DATAMUNGE_OK;
}

/** @brief Close an unread member and expose the next central directory entry. */
static void zip_next(ZipReader* zip, datamunge_datasets_ArchiveEntry* entry, bool* found) {
  datamunge_datasets_ArchiveStream_free(zip->stream);
  zip->stream = NULL;
  zip->current = NULL;
  zip->failure = DATAMUNGE_OK;
  *found = zip->index < zip->count;
  if (!*found) return;
  const ZipItem* item = &zip->items[zip->index++];
  zip->current = item;
  zip->opened = zip->checked = false;
  zip->left = item->expanded;
  *entry = (datamunge_datasets_ArchiveEntry){
      datamunge_text_n(item->name, item->name_size), item->kind, item->expanded};
}

/** @brief Decode exactly the remaining requested ZIP bytes and verify at the end. */
static datamunge_status zip_read(ZipReader* zip, unsigned char* out, size_t size, size_t* result) {
  if (!zip->current) return DATAMUNGE_OK;
  if (!zip->opened) DATAMUNGE_TRY(zip_start(zip));
  if (!zip->left) return zip_finish(zip);
  const size_t want = zip->left < size ? (size_t)zip->left : size;
  size_t got = 0;
  DATAMUNGE_TRY(datamunge_datasets_ArchiveStream_read(zip->stream, out, want, &got));
  if (got != want)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated or corrupt ZIP member: %s", zip->current->name);
  zip->crc = datamunge_algorithms_crc32_fold(zip->crc, datamunge_text_n((const char*)out, got), NULL);
  zip->left -= got;
  if (!zip->left) DATAMUNGE_TRY(zip_finish(zip));
  *result = got;
  return DATAMUNGE_OK;
}

/** @brief Release an indexed ZIP and its current stream. */
static void zip_free(ZipReader* zip) {
  if (!zip) return;
  datamunge_datasets_ArchiveStream_free(zip->stream);
  for (size_t i = 0; i < zip->count; ++i) datamunge_free(zip->items[i].name);
  datamunge_free(zip->items);
  datamunge_free(zip);
}

/** @brief Test a complete prefix against a known container signature. */
static bool has_magic(const unsigned char* head, size_t size, const char* magic, size_t length) {
  return size >= length && memcmp(head, magic, length) == 0;
}

/** @brief Identify recognized but unsupported archive families for diagnostics. */
static const char* unsupported(const unsigned char* head, size_t size) {
  if (has_magic(head, size, "BZh", 3)) return "bzip2";
  if (has_magic(head, size, "\xfd" "7zXZ\0", 6)) return "xz";
  if (has_magic(head, size, "\x28\xb5\x2f\xfd", 4)) return "zstd";
  if (has_magic(head, size, "7z\xbc\xaf\x27\x1c", 6)) return "7-Zip";
  if (has_magic(head, size, "Rar!", 4)) return "RAR";
  return NULL;
}

/** @brief Detect and initialize the selected container reader. */
static datamunge_status open_container(datamunge_datasets_ArchiveReader* reader,
                                      datamunge_datasets_ArchiveReadAt read, void* context, uint64_t size,
                                      const char* name) {
  unsigned char head[512];
  const size_t count = size < sizeof head ? (size_t)size : sizeof head;
  if (count) DATAMUNGE_TRY(read(context, 0, head, count));
  if (has_magic(head, count, "PK\x03\x04", 4) || has_magic(head, count, "PK\x05\x06", 4)) {
    reader->format = "zip";
    reader->zip = datamunge_calloc(1, sizeof *reader->zip);
    if (!reader->zip) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate ZIP reader");
    reader->zip->read = read;
    reader->zip->context = context;
    reader->zip->size = size;
    return zip_open(reader->zip);
  }
  if (has_magic(head, count, "\x1f\x8b", 2)) {
    reader->format = "tar.gz";
    return tar_open(read, context, size, true, &reader->tar);
  }
  const char* kind = unsupported(head, count);
  if (kind)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "unsupported archive format (%s): %s; supported formats are ZIP, tar and gzip-compressed tar",
                           kind, name);
  if (count == sizeof head) {
    size_t i = 0;
    while (i < sizeof head && !head[i]) ++i;
    if (i == sizeof head || tar_checksum(head)) {
      reader->format = "tar";
      return tar_open(read, context, size, false, &reader->tar);
    }
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a ZIP or tar archive: %s", name);
}

datamunge_status datamunge_datasets_ArchiveReader_open(
    datamunge_datasets_ArchiveReadAt read, void* context, uint64_t size, const char* name,
    datamunge_datasets_ArchiveReader** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive reader output");
  *out = NULL;
  if (!read || !name) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive reader input");
  datamunge_datasets_ArchiveReader* reader = datamunge_calloc(1, sizeof *reader);
  if (!reader) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate archive reader");
  const datamunge_status status = open_container(reader, read, context, size, name);
  if (status == DATAMUNGE_OK) *out = reader;
  else datamunge_datasets_ArchiveReader_free(reader);
  return status;
}

datamunge_status datamunge_datasets_ArchiveReader_next(
    datamunge_datasets_ArchiveReader* reader, datamunge_datasets_ArchiveEntry* entry, bool* found) {
  if (!reader || !entry || !found)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive reader or output");
  if (reader->tar) return tar_next(reader->tar, entry, found);
  zip_next(reader->zip, entry, found);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ArchiveReader_read(
    datamunge_datasets_ArchiveReader* reader, unsigned char* out, size_t size, size_t* got) {
  if (!got) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive read length");
  *got = 0;
  if (!reader || (size && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing archive reader or read buffer");
  if (reader->tar) return tar_read(reader->tar, out, size, got);
  ZipReader* zip = reader->zip;
  if (zip->failure) return datamunge_error(zip->failure, "ZIP member is exhausted after an error");
  zip->failure = zip_read(zip, out, size, got);
  return zip->failure;
}

const char* datamunge_datasets_ArchiveReader_format(const datamunge_datasets_ArchiveReader* reader) {
  return reader ? reader->format : NULL;
}

void datamunge_datasets_ArchiveReader_free(datamunge_datasets_ArchiveReader* reader) {
  if (!reader) return;
  zip_free(reader->zip);
  tar_free(reader->tar);
  datamunge_free(reader);
}
