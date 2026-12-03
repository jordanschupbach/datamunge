/** @file hmac_test.c
 *  @brief C tests for datamunge/algorithms/hmac.h (RFC 4231 vectors).
 */
#include "../check.h"

#include <datamunge/algorithms/hmac.h>

#include <stdint.h>

static void to_hex(const uint8_t* b, size_t n, char* out) {
  static const char* d = "0123456789abcdef";
  for (size_t i = 0; i < n; ++i) {
    out[2 * i] = d[b[i] >> 4];
    out[2 * i + 1] = d[b[i] & 15];
  }
  out[2 * n] = '\0';
}

int main(void) {
  char hex[65];
  datamunge_algorithms_HmacRun run;
  /* RFC 4231 test case 2. */
  CHECK_OK(datamunge_algorithms_hmac_sha256_run("Jefe", 4, "what do ya want for nothing?", 28, 0, &run, NULL));
  to_hex(run.tag, 32, hex);
  CHECK_STR(hex, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
  CHECK(!run.key_hashed && run.key_bytes == 4 && run.message_bytes == 28);
  CHECK(run.work.sha_calls == 2 && run.work.bytes_hashed == 64 + 28 + 96 && run.work.padded_blocks == 2 + 2);

  /* RFC 4231 test case 6: 131-byte key of 0xaa is prehashed. */
  char key[131];
  memset(key, 0xaa, sizeof key);
  const char* msg = "Test Using Larger Than Block-Size Key - Hash Key First";
  datamunge_algorithms_HmacTrace trace;
  CHECK_OK(datamunge_algorithms_hmac_sha256_run(key, 131, msg, strlen(msg), 1000000, &run, &trace));
  to_hex(run.tag, 32, hex);
  CHECK_STR(hex, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
  CHECK(run.key_hashed && run.work.sha_calls == 3);
  CHECK(memcmp(trace.key_block, trace.key_digest, 32) == 0 && trace.key_block[40] == 0);
  CHECK(trace.inner_pad[0] == (uint8_t)(trace.key_block[0] ^ 0x36) && trace.outer_pad[63] == 0x5c);

  CHECK_OK(datamunge_algorithms_hmac_sha256_run("Jefe", 4, "x", 1, 0, &run, &trace));
  for (size_t i = 0; i < 32; ++i) CHECK(trace.key_digest[i] == 0);
  CHECK(trace.key_block[0] == 'J' && trace.key_block[4] == 0);
  CHECK_OK(datamunge_algorithms_hmac_sha256_run(NULL, 0, NULL, 0, 0, &run, NULL));
  to_hex(run.tag, 32, hex);
  CHECK_STR(hex, "b613679a0814d9ec772f95d778c35fc5ff1697c493715653c6c712144292c5ad");

  CHECK_STATUS(datamunge_algorithms_hmac_sha256_run("Jefe", 4, "abc", 3, 5, &run, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "HMAC input cap");
  size_t v = 0;
  CHECK_STATUS(datamunge_algorithms_hmac_add(SIZE_MAX, 1, &v), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "HMAC count overflow");
  CHECK_OK(datamunge_algorithms_hmac_blocks(55, &v));
  CHECK(v == 1);
  CHECK_OK(datamunge_algorithms_hmac_blocks(56, &v));
  CHECK(v == 2);
  CHECK_STATUS(datamunge_algorithms_hmac_blocks(SIZE_MAX, &v), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "HMAC SHA bit length");
  CHECK_OK(datamunge_algorithms_hmac_validate(10, 10, 20));
  CHECK_STATUS(datamunge_algorithms_hmac_validate(10, 11, 20), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_HmacWork w = {0, 0, 0};
  uint8_t tag[32];
  CHECK_OK(datamunge_algorithms_hmac_hash("abc", 3, &w, tag));
  CHECK(w.sha_calls == 1 && w.bytes_hashed == 3 && w.padded_blocks == 1 && tag[0] == 0xba);
  return check_finish();
}
