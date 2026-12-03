/** @file chacha20.c
 *  @brief RFC 8439 ChaCha20 quarter round, block function and counter-mode XOR. */
#include <datamunge/algorithms/chacha20.h>
#include <datamunge/base/alloc.h>

#include <string.h>

uint64_t datamunge_algorithms_chacha20_capacity_bytes(uint32_t counter) {
  return (((uint64_t)1 << 32) - counter) * 64;
}

datamunge_status datamunge_algorithms_chacha20_blocks_required(uint32_t counter, uint64_t bytes, uint64_t* out) {
  if (bytes > datamunge_algorithms_chacha20_capacity_bytes(counter))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: counter range exhausted");
  *out = bytes / 64 + (uint64_t)(bytes % 64 != 0);
  return DATAMUNGE_OK;
}

uint32_t datamunge_algorithms_chacha20_rotl(uint32_t x, int c) {
  const unsigned shift = (unsigned)c & 31U;
  return shift ? (uint32_t)((x << shift) | (x >> (32 - shift))) : x;
}

static void set4(uint32_t dst[4], uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  dst[0] = a;
  dst[1] = b;
  dst[2] = c;
  dst[3] = d;
}

static void quarter(uint32_t* a, uint32_t* b, uint32_t* c, uint32_t* d, datamunge_algorithms_ChaChaQuarterTrace* trace) {
  if (trace) set4(trace->input, *a, *b, *c, *d);
  *a += *b;
  *d = datamunge_algorithms_chacha20_rotl(*d ^ *a, 16);
  if (trace) set4(trace->stages[0], *a, *b, *c, *d);
  *c += *d;
  *b = datamunge_algorithms_chacha20_rotl(*b ^ *c, 12);
  if (trace) set4(trace->stages[1], *a, *b, *c, *d);
  *a += *b;
  *d = datamunge_algorithms_chacha20_rotl(*d ^ *a, 8);
  if (trace) set4(trace->stages[2], *a, *b, *c, *d);
  *c += *d;
  *b = datamunge_algorithms_chacha20_rotl(*b ^ *c, 7);
  if (trace) {
    set4(trace->stages[3], *a, *b, *c, *d);
    set4(trace->output, *a, *b, *c, *d);
  }
}

void datamunge_algorithms_chacha20_quarter_round(const uint32_t words[4], uint32_t out[4]) {
  uint32_t w[4] = {words[0], words[1], words[2], words[3]};
  quarter(&w[0], &w[1], &w[2], &w[3], NULL);
  memcpy(out, w, sizeof w);
}

void datamunge_algorithms_chacha20_quarter_trace(const uint32_t words[4], datamunge_algorithms_ChaChaQuarterTrace* out) {
  uint32_t w[4] = {words[0], words[1], words[2], words[3]};
  memset(out, 0, sizeof *out);
  quarter(&w[0], &w[1], &w[2], &w[3], out);
}

static uint32_t load32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void permute(uint32_t x[16], datamunge_algorithms_ChaChaBlockTrace* trace) {
  static const size_t schedule[8][4] = {{0, 4, 8, 12}, {1, 5, 9, 13}, {2, 6, 10, 14}, {3, 7, 11, 15},
                                        {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13}, {3, 4, 9, 14}};
  for (size_t round = 0; round < 20; ++round) {
    for (size_t q = 0; q < 4; ++q) {
      const size_t* indices = schedule[(round % 2) * 4 + q];
      datamunge_algorithms_ChaChaQuarterStep* step = trace ? &trace->quarter_rounds[round * 4 + q] : NULL;
      if (step) {
        step->round = round;
        for (size_t j = 0; j < 4; ++j) {
          step->indices[j] = indices[j];
          step->before[j] = x[indices[j]];
        }
      }
      quarter(&x[indices[0]], &x[indices[1]], &x[indices[2]], &x[indices[3]], NULL);
      if (step)
        for (size_t j = 0; j < 4; ++j) step->after[j] = x[indices[j]];
    }
    if (trace) memcpy(trace->round_states[round], x, 16 * sizeof(uint32_t));
  }
}

static void block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t output[64],
                  datamunge_algorithms_ChaChaBlockTrace* trace) {
  uint32_t initial[16];
  initial[0] = 0x61707865U;
  initial[1] = 0x3320646eU;
  initial[2] = 0x79622d32U;
  initial[3] = 0x6b206574U;
  for (size_t i = 0; i < 8; ++i) initial[4 + i] = load32(key + 4 * i);
  initial[12] = counter;
  for (size_t i = 0; i < 3; ++i) initial[13 + i] = load32(nonce + 4 * i);
  if (trace) memcpy(trace->initial, initial, sizeof initial);
  uint32_t mixed[16];
  memcpy(mixed, initial, sizeof initial);
  permute(mixed, trace);
  for (size_t i = 0; i < 16; ++i) {
    const uint32_t value = mixed[i] + initial[i];
    if (trace) trace->feed_forward[i] = value;
    for (size_t byte = 0; byte < 4; ++byte) output[4 * i + byte] = (uint8_t)(value >> (8 * byte));
  }
  if (trace) memcpy(trace->output, output, 64);
}

void datamunge_algorithms_chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
  block(key, counter, nonce, out, NULL);
}

void datamunge_algorithms_chacha20_block_trace(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                                               datamunge_algorithms_ChaChaBlockTrace* out) {
  uint8_t output[64];
  memset(out, 0, sizeof *out);
  block(key, counter, nonce, output, out);
}

static datamunge_status encrypt(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], datamunge_text data,
                                char* out, size_t max_blocks, datamunge_algorithms_ChaChaXorBlock** blocks_out,
                                size_t* block_count) {
  const size_t size = data.size;
  if ((uint64_t)size > datamunge_algorithms_chacha20_capacity_bytes(counter))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: counter range exhausted");
  uint64_t blocks;
  DATAMUNGE_TRY(datamunge_algorithms_chacha20_blocks_required(counter, (uint64_t)size, &blocks));
  if (max_blocks && blocks > max_blocks) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: block budget exceeded");
  datamunge_algorithms_ChaChaXorBlock* record = NULL;
  if (blocks_out) {
    if (blocks > SIZE_MAX / sizeof *record)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ChaCha20: out of memory");
    record = (datamunge_algorithms_ChaChaXorBlock*)datamunge_alloc(blocks ? (size_t)blocks * sizeof *record : 1);
    if (!record) return datamunge_error(DATAMUNGE_NO_MEMORY, "ChaCha20: out of memory");
  }
  if (size && out != data.data) memmove(out, data.data, size);
  uint64_t next_counter = counter;
  size_t count = 0;
  for (size_t offset = 0; offset < size;) {
    const size_t used = size - offset < 64 ? size - offset : 64;
    uint8_t keystream[64];
    block(key, (uint32_t)next_counter, nonce, keystream, NULL);
    for (size_t j = 0; j < used; ++j) out[offset + j] = (char)((uint8_t)out[offset + j] ^ keystream[j]);
    if (record) {
      record[count].counter = (uint32_t)next_counter;
      record[count].offset = offset;
      record[count].bytes = used;
      memcpy(record[count].keystream, keystream, 64);
    }
    ++count;
    offset += used;
    ++next_counter;
  }
  if (blocks_out) {
    *blocks_out = record;
    *block_count = count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chacha20_encrypt(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                                                       datamunge_text data, char* out) {
  return encrypt(key, counter, nonce, data, out, 0, NULL, NULL);
}

void datamunge_algorithms_ChaChaEncryptTrace_free(datamunge_algorithms_ChaChaEncryptTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->output);
  datamunge_free(trace->blocks);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_chacha20_encrypt_trace(const uint8_t key[32], uint32_t counter,
                                                             const uint8_t nonce[12], datamunge_text data, size_t max_blocks,
                                                             datamunge_algorithms_ChaChaEncryptTrace* out) {
  memset(out, 0, sizeof *out);
  /* Validate before allocating the output so errors keep their original order. */
  uint64_t blocks;
  if ((uint64_t)data.size > datamunge_algorithms_chacha20_capacity_bytes(counter))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: counter range exhausted");
  DATAMUNGE_TRY(datamunge_algorithms_chacha20_blocks_required(counter, (uint64_t)data.size, &blocks));
  if (max_blocks && blocks > max_blocks) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ChaCha20: block budget exceeded");
  out->output = (char*)datamunge_alloc(data.size ? data.size : 1);
  if (!out->output) return datamunge_error(DATAMUNGE_NO_MEMORY, "ChaCha20: out of memory");
  out->output_size = data.size;
  const datamunge_status status = encrypt(key, counter, nonce, data, out->output, max_blocks, &out->blocks, &out->block_count);
  if (status != DATAMUNGE_OK) datamunge_algorithms_ChaChaEncryptTrace_free(out);
  return status;
}
