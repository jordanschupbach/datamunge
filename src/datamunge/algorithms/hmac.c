/** @file hmac.c
 *  @brief HMAC-SHA-256 over the C SHA-256 API.
 */
#include <datamunge/algorithms/hmac.h>
#include <datamunge/algorithms/sha256.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/** @brief std::string::max_size() of libstdc++ on LP64 (PTRDIFF_MAX - 1 bytes). */
#define HMAC_STRING_MAX_SIZE ((size_t)PTRDIFF_MAX - 1)

datamunge_status datamunge_algorithms_hmac_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmac_blocks(size_t bytes, size_t* out) {
  if ((uint64_t)bytes > UINT64_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC SHA bit length");
  size_t b8, padded;
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(bytes, 8, &b8));
  const size_t extra = 64 - (b8 % 64);
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(b8, extra, &padded));
  if (padded > HMAC_STRING_MAX_SIZE) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC padded string size");
  *out = padded / 64;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmac_validate(size_t key_bytes, size_t message_bytes, size_t max_input_bytes) {
  size_t total, tmp, ignored;
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(key_bytes, message_bytes, &total));
  if (max_input_bytes && total > max_input_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC input cap");
  if (key_bytes > 64) DATAMUNGE_TRY(datamunge_algorithms_hmac_blocks(key_bytes, &ignored));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(64, message_bytes, &tmp));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_blocks(tmp, &ignored));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_blocks(96, &ignored));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(160, message_bytes, &tmp));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(tmp, key_bytes > 64 ? key_bytes : 0, &ignored));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmac_hash(const char* input, size_t size, datamunge_algorithms_HmacWork* work,
                                                uint8_t out[32]) {
  size_t blocks;
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(work->sha_calls, 1, &work->sha_calls));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(work->bytes_hashed, size, &work->bytes_hashed));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_blocks(size, &blocks));
  DATAMUNGE_TRY(datamunge_algorithms_hmac_add(work->padded_blocks, blocks, &work->padded_blocks));
  return datamunge_algorithms_sha256(input, size, out);
}

datamunge_status datamunge_algorithms_hmac_sha256_run(const char* key, size_t key_size, const char* message,
                                                      size_t message_size, size_t max_input_bytes,
                                                      datamunge_algorithms_HmacRun* out,
                                                      datamunge_algorithms_HmacTrace* trace) {
  DATAMUNGE_TRY(datamunge_algorithms_hmac_validate(key_size, message_size, max_input_bytes));
  datamunge_algorithms_HmacRun run;
  memset(&run, 0, sizeof run);
  run.key_bytes = key_size;
  run.message_bytes = message_size;
  run.key_hashed = key_size > 64;
  uint8_t normalized[64];
  memset(normalized, 0, sizeof normalized);
  if (trace) {
    memset(trace->key_digest, 0, 32);
    memset(trace->inner_digest, 0, 32);
  }
  if (run.key_hashed) {
    uint8_t digest[32];
    DATAMUNGE_TRY(datamunge_algorithms_hmac_hash(key, key_size, &run.work, digest));
    memcpy(normalized, digest, 32);
    if (trace) memcpy(trace->key_digest, digest, 32);
  } else if (key_size) {
    memcpy(normalized, key, key_size);
  }
  uint8_t inner_pad[64], outer_pad[64];
  for (size_t i = 0; i < 64; ++i) {
    inner_pad[i] = (uint8_t)(normalized[i] ^ 0x36);
    outer_pad[i] = (uint8_t)(normalized[i] ^ 0x5c);
  }
  if (trace) {
    memcpy(trace->key_block, normalized, 64);
    memcpy(trace->inner_pad, inner_pad, 64);
    memcpy(trace->outer_pad, outer_pad, 64);
  }
  char* buffer = (char*)datamunge_alloc(64 + message_size);
  if (!buffer) return datamunge_error(DATAMUNGE_NO_MEMORY, "HMAC: out of memory");
  memcpy(buffer, inner_pad, 64);
  if (message_size) memcpy(buffer + 64, message, message_size);
  uint8_t inner[32];
  datamunge_status s = datamunge_algorithms_hmac_hash(buffer, 64 + message_size, &run.work, inner);
  datamunge_free(buffer);
  if (s != DATAMUNGE_OK) return s;
  if (trace) memcpy(trace->inner_digest, inner, 32);
  char outer[96];
  memcpy(outer, outer_pad, 64);
  memcpy(outer + 64, inner, 32);
  DATAMUNGE_TRY(datamunge_algorithms_hmac_hash(outer, 96, &run.work, run.tag));
  *out = run;
  return DATAMUNGE_OK;
}
