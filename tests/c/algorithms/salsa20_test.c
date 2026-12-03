/** @file salsa20_test.c
 *  @brief The C Salsa20 API: Bernstein's core example, stream round trips, traces and errors. */
#include <datamunge/algorithms/salsa20.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* The documented core example. */
  uint8_t in[64], expected[64], out[64];
  datamunge_algorithms_salsa20_example_core(in, expected);
  datamunge_algorithms_salsa20_core(in, out);
  CHECK(memcmp(out, expected, 64) == 0);
  /* The all-zero input is a fixed point of the core. */
  uint8_t zero[64] = {0};
  datamunge_algorithms_salsa20_core(zero, out);
  CHECK(memcmp(out, zero, 64) == 0);

  datamunge_algorithms_Salsa20CoreTrace t;
  CHECK_OK(datamunge_algorithms_salsa20_core_trace(in, 1000000, &t));
  CHECK(memcmp(t.bytes, expected, 64) == 0);
  CHECK(t.quarters[0].round == 0 && t.quarters[79].round == 19 && t.quarters[79].quarter == 3);
  CHECK(t.quarters[1].indices[0] == 5 && t.quarters[4].indices[1] == 1);
  CHECK(t.output_words[3] == t.mixed[3] + t.initial[3]);
  CHECK(memcmp(t.quarters[79].after, t.quarters[79].before, sizeof t.quarters[79].after) != 0);
  CHECK_STATUS(datamunge_algorithms_salsa20_core_trace(in, 767, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Salsa20: core capture policy");
  CHECK_OK(datamunge_algorithms_salsa20_core_trace(in, 0, &t));

  /* Streams: round trip, block accounting and consistency with salsa20_block. */
  uint8_t key[32], nonce[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 0; i < 32; ++i) key[i] = (uint8_t)(i * 7 + 1);
  const char* msg = "Salsa20 stream cipher round-trip over multiple 64-byte blocks!!";
  datamunge_algorithms_Salsa20StreamRun r1, r2;
  CHECK_OK(datamunge_algorithms_salsa20_stream(key, 5, nonce, datamunge_text_of(msg),
                                               datamunge_algorithms_Salsa20Options_default(), 1, &r1));
  CHECK(r1.output_size == strlen(msg) && r1.block_calls == 1 && r1.byte_xors == 63 && r1.blocks_size == 1);
  CHECK(r1.blocks[0].counter == 5 && r1.blocks[0].used == 63);
  uint8_t blk[64];
  datamunge_algorithms_salsa20_block(key, 5, nonce, blk);
  CHECK(memcmp(blk, r1.blocks[0].keystream, 64) == 0);
  CHECK((uint8_t)r1.output[0] == ((uint8_t)msg[0] ^ blk[0]));
  CHECK_OK(datamunge_algorithms_salsa20_stream(key, 5, nonce, datamunge_text_n(r1.output, r1.output_size),
                                               datamunge_algorithms_Salsa20Options_default(), 0, &r2));
  CHECK_STR(r2.output, msg);
  CHECK(r2.blocks == NULL && r2.blocks_size == 0);
  datamunge_algorithms_Salsa20StreamRun_free(&r1);
  datamunge_algorithms_Salsa20StreamRun_free(&r2);
  datamunge_algorithms_Salsa20StreamRun_free(NULL);
  char big[130];
  memset(big, 'x', sizeof big);
  CHECK_OK(datamunge_algorithms_salsa20_stream(key, 0, nonce, datamunge_text_n(big, 130),
                                               datamunge_algorithms_Salsa20Options_default(), 1, &r1));
  CHECK(r1.block_calls == 3 && r1.blocks[2].used == 2 && r1.blocks[2].offset == 128);
  datamunge_algorithms_Salsa20StreamRun_free(&r1);

  /* Errors. */
  datamunge_algorithms_Salsa20Options o = {10, 0};
  CHECK_STATUS(datamunge_algorithms_salsa20_stream(key, 0, nonce, datamunge_text_n(big, 11), o, 0, &r1),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Salsa20: complete stream policy");
  CHECK_STATUS(datamunge_algorithms_salsa20_stream(key, UINT64_MAX, nonce, datamunge_text_n(big, 65),
                                                   datamunge_algorithms_Salsa20Options_default(), 0, &r1),
               DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Salsa20: counter range");
  CHECK_OK(datamunge_algorithms_salsa20_stream(key, UINT64_MAX, nonce, datamunge_text_n(big, 64),
                                               datamunge_algorithms_Salsa20Options_default(), 0, &r1));
  datamunge_algorithms_Salsa20StreamRun_free(&r1);

  /* Byte study. */
  datamunge_algorithms_Salsa20ByteStudy s;
  CHECK_OK(datamunge_algorithms_salsa20_byte_study(key, nonce, 0, 64, 1000000, &s));
  size_t total = 0;
  for (int i = 0; i < 256; ++i) total += s.counts[i];
  CHECK(total == 4096 && s.bytes == 4096 && s.blocks == 64);
  CHECK_STATUS(datamunge_algorithms_salsa20_byte_study(key, nonce, 0, 2, 100, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Salsa20: complete study bytes");
  CHECK_STATUS(datamunge_algorithms_salsa20_byte_study(key, nonce, UINT64_MAX, 2, 0, &s), DATAMUNGE_OVERFLOW);
  return check_finish();
}
