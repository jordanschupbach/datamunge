/** @file salsa20.c
 *  @brief Salsa20/20 ARX core and checked stream/block producers. */
#include <datamunge/algorithms/salsa20.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static uint32_t load(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void store(uint8_t* p, uint32_t word) {
  for (int i = 0; i < 4; ++i) p[i] = (uint8_t)(word >> (8 * i));
}

static uint32_t rotl32(uint32_t x, unsigned n) { return (x << n) | (x >> (32u - n)); }

static const size_t columns[4][4] = {{0, 4, 8, 12}, {5, 9, 13, 1}, {10, 14, 2, 6}, {15, 3, 7, 11}};
static const size_t rows[4][4] = {{0, 1, 2, 3}, {5, 6, 7, 4}, {10, 11, 8, 9}, {15, 12, 13, 14}};

/* One core; with trace != NULL every word and quarter is captured. */
static void core(const uint8_t in[64], uint8_t bytes[64], datamunge_algorithms_Salsa20CoreTrace* trace) {
  uint32_t initial[16], words[16];
  for (size_t i = 0; i < 16; ++i) words[i] = initial[i] = load(in + 4 * i);
  if (trace) memcpy(trace->initial, initial, sizeof initial);
  for (size_t round = 0; round < 20; ++round)
    for (size_t q = 0; q < 4; ++q) {
      const size_t* ids = (round % 2 ? rows : columns)[q];
      datamunge_algorithms_Salsa20Quarter* event = trace ? &trace->quarters[round * 4 + q] : NULL;
      if (event) {
        event->round = round;
        event->quarter = q;
        for (size_t k = 0; k < 4; ++k) {
          event->indices[k] = ids[k];
          event->before[k] = words[ids[k]];
        }
      }
      uint32_t* a = &words[ids[0]];
      uint32_t* b = &words[ids[1]];
      uint32_t* c = &words[ids[2]];
      uint32_t* d = &words[ids[3]];
      *b ^= rotl32((uint32_t)(*a + *d), 7);
      *c ^= rotl32((uint32_t)(*b + *a), 9);
      *d ^= rotl32((uint32_t)(*c + *b), 13);
      *a ^= rotl32((uint32_t)(*d + *c), 18);
      if (event)
        for (size_t k = 0; k < 4; ++k) event->after[k] = words[ids[k]];
    }
  if (trace) memcpy(trace->mixed, words, sizeof words);
  for (size_t i = 0; i < 16; ++i) {
    const uint32_t result = words[i] + initial[i];
    if (trace) trace->output_words[i] = result;
    store(bytes + 4 * i, result);
  }
}

static void layout(const uint8_t key[32], uint64_t counter, const uint8_t nonce[8], uint8_t bytes[64]) {
  uint32_t words[16] = {0};
  words[0] = 0x61707865u;
  words[5] = 0x3320646eu;
  words[10] = 0x79622d32u;
  words[15] = 0x6b206574u;
  for (size_t i = 0; i < 4; ++i) {
    words[1 + i] = load(key + 4 * i);
    words[11 + i] = load(key + 16 + 4 * i);
  }
  words[6] = load(nonce);
  words[7] = load(nonce + 4);
  words[8] = (uint32_t)counter;
  words[9] = (uint32_t)(counter >> 32);
  for (size_t i = 0; i < 16; ++i) store(bytes + 4 * i, words[i]);
}

static datamunge_status counters(uint64_t counter, size_t blocks) {
  if (blocks && blocks - 1 > UINT64_MAX - counter) return datamunge_error(DATAMUNGE_OVERFLOW, "Salsa20: counter range");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_salsa20_core(const uint8_t in[64], uint8_t out[64]) { core(in, out, NULL); }

datamunge_status datamunge_algorithms_salsa20_core_trace(const uint8_t in[64], size_t cap,
                                                         datamunge_algorithms_Salsa20CoreTrace* out) {
  if (cap && cap < 768) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Salsa20: core capture policy");
  memset(out, 0, sizeof *out);
  core(in, out->bytes, out);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_salsa20_block(const uint8_t key[32], uint64_t counter, const uint8_t nonce[8], uint8_t out[64]) {
  uint8_t in[64];
  layout(key, counter, nonce, in);
  core(in, out, NULL);
}

datamunge_status datamunge_algorithms_salsa20_stream(const uint8_t key[32], uint64_t counter, const uint8_t nonce[8],
                                                     datamunge_text data, datamunge_algorithms_Salsa20Options o,
                                                     int capture, datamunge_algorithms_Salsa20StreamRun* out) {
  const size_t blocks = data.size / 64 + (data.size % 64 != 0);
  if ((o.max_bytes && data.size > o.max_bytes) || blocks > SIZE_MAX / 65 ||
      (capture && o.max_trace_entries && blocks * 65 > o.max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Salsa20: complete stream policy");
  DATAMUNGE_TRY(counters(counter, blocks));
  memset(out, 0, sizeof *out);
  out->output = (char*)datamunge_alloc(data.size + 1);
  if (!out->output) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if (data.size) memcpy(out->output, data.data, data.size);
  out->output[data.size] = '\0';
  out->output_size = data.size;
  if (capture && blocks) {
    out->blocks = (datamunge_algorithms_Salsa20BlockRecord*)datamunge_alloc(blocks * sizeof *out->blocks);
    if (!out->blocks) {
      datamunge_algorithms_Salsa20StreamRun_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  size_t offset = 0;
  while (offset < data.size) {
    const size_t rest = data.size - offset;
    const size_t count = rest < 64 ? rest : 64;
    const uint64_t id = counter + out->block_calls;
    uint8_t bytes[64];
    datamunge_algorithms_salsa20_block(key, id, nonce, bytes);
    ++out->block_calls;
    for (size_t j = 0; j < count; ++j) {
      out->output[offset + j] = (char)((uint8_t)out->output[offset + j] ^ bytes[j]);
      ++out->byte_xors;
    }
    if (capture) {
      datamunge_algorithms_Salsa20BlockRecord* r = &out->blocks[out->blocks_size++];
      r->counter = id;
      r->offset = offset;
      r->used = count;
      memcpy(r->keystream, bytes, 64);
    }
    offset += count;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_Salsa20StreamRun_free(datamunge_algorithms_Salsa20StreamRun* run) {
  if (!run) return;
  datamunge_free(run->output);
  datamunge_free(run->blocks);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_salsa20_byte_study(const uint8_t key[32], const uint8_t nonce[8], uint64_t counter,
                                                         size_t blocks, size_t max_bytes,
                                                         datamunge_algorithms_Salsa20ByteStudy* out) {
  if (blocks > SIZE_MAX / 64 || (max_bytes && blocks * 64 > max_bytes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Salsa20: complete study bytes");
  DATAMUNGE_TRY(counters(counter, blocks));
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i < blocks; ++i) {
    uint8_t bytes[64];
    datamunge_algorithms_salsa20_block(key, counter + i, nonce, bytes);
    ++out->blocks;
    for (size_t k = 0; k < 64; ++k) {
      ++out->counts[bytes[k]];
      ++out->groups[bytes[k] >> 4];
      ++out->bytes;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_salsa20_example_core(uint8_t input[64], uint8_t expected[64]) {
  static const uint8_t in[64] = {211, 159, 13,  115, 76, 55,  82,  183, 3,   117, 222, 37,  191, 187, 234, 136,
                                 49,  237, 179, 48,  1,  106, 178, 219, 175, 199, 166, 48,  86,  16,  179, 207,
                                 31,  240, 32,  63,  15, 83,  93,  161, 116, 147, 48,  113, 238, 55,  204, 36,
                                 79,  201, 235, 79,  3,  81,  156, 47,  203, 26,  244, 243, 88,  118, 104, 54};
  static const uint8_t ex[64] = {109, 42,  178, 168, 156, 240, 248, 238, 168, 196, 190, 203, 26,  110, 170, 154,
                                 29,  29,  150, 26,  150, 30,  235, 249, 190, 163, 251, 48,  69,  144, 51,  57,
                                 118, 40,  152, 157, 180, 57,  27,  94,  107, 42,  236, 35,  27,  111, 114, 114,
                                 219, 236, 232, 135, 111, 155, 110, 18,  24,  232, 95,  158, 179, 19,  48,  202};
  memcpy(input, in, 64);
  memcpy(expected, ex, 64);
}
