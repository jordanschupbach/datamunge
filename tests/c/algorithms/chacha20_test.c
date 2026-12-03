/* C tests for datamunge/algorithms/chacha20.h (RFC 8439 test vectors). */
#include "../check.h"

#include <datamunge/algorithms/chacha20.h>
#include <string.h>

int main(void) {
  /* RFC 8439 section 2.1.1. */
  const uint32_t w[4] = {0x11111111u, 0x01020304u, 0x9b8d6f43u, 0x01234567u};
  uint32_t q[4];
  datamunge_algorithms_chacha20_quarter_round(w, q);
  CHECK(q[0] == 0xea2a92f4u && q[1] == 0xcb1cf8ceu && q[2] == 0x4581472eu && q[3] == 0x5881c4bbu);
  datamunge_algorithms_ChaChaQuarterTrace qt;
  datamunge_algorithms_chacha20_quarter_trace(w, &qt);
  CHECK(qt.input[2] == w[2] && qt.output[3] == q[3] && qt.stages[3][0] == q[0]);
  CHECK(datamunge_algorithms_chacha20_rotl(0x12345678u, 0) == 0x12345678u);
  CHECK(datamunge_algorithms_chacha20_rotl(0x12345678u, -1) == 0x091a2b3cu);

  uint8_t key[32];
  for (int i = 0; i < 32; ++i) key[i] = (uint8_t)i;
  /* Section 2.3.2. */
  const uint8_t nonce1[12] = {0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0};
  uint8_t block[64];
  datamunge_algorithms_chacha20_block(key, 1, nonce1, block);
  const uint8_t expect1[8] = {0x10, 0xf1, 0xe7, 0xe4, 0xd1, 0x3b, 0x59, 0x15};
  CHECK(memcmp(block, expect1, 8) == 0);
  static datamunge_algorithms_ChaChaBlockTrace bt;
  datamunge_algorithms_chacha20_block_trace(key, 1, nonce1, &bt);
  CHECK(memcmp(bt.output, block, 64) == 0 && bt.initial[0] == 0x61707865u && bt.initial[12] == 1);
  CHECK(bt.quarter_rounds[79].round == 19 && bt.quarter_rounds[4].indices[1] == 5);

  /* Section 2.4.2. */
  const uint8_t nonce2[12] = {0, 0, 0, 0, 0, 0, 0, 0x4a, 0, 0, 0, 0};
  const char* plain = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
                      "sunscreen would be it.";
  const size_t n = strlen(plain);
  char cipher[128], back[128];
  CHECK_OK(datamunge_algorithms_chacha20_encrypt(key, 1, nonce2, datamunge_text_n(plain, n), cipher));
  const uint8_t expect2[8] = {0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80};
  CHECK(memcmp(cipher, expect2, 8) == 0);
  CHECK_OK(datamunge_algorithms_chacha20_encrypt(key, 1, nonce2, datamunge_text_n(cipher, n), back));
  CHECK(memcmp(back, plain, n) == 0);

  datamunge_algorithms_ChaChaEncryptTrace et;
  CHECK_OK(datamunge_algorithms_chacha20_encrypt_trace(key, 1, nonce2, datamunge_text_n(plain, n), 0, &et));
  CHECK(et.output_size == n && memcmp(et.output, cipher, n) == 0 && et.block_count == 2);
  CHECK(et.blocks[1].counter == 2 && et.blocks[1].offset == 64 && et.blocks[1].bytes == n - 64);
  datamunge_algorithms_ChaChaEncryptTrace_free(&et);
  CHECK_STATUS(datamunge_algorithms_chacha20_encrypt_trace(key, 1, nonce2, datamunge_text_n(plain, n), 1, &et),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ChaCha20: block budget exceeded");
  CHECK(et.output == NULL);
  CHECK_STATUS(datamunge_algorithms_chacha20_encrypt(key, 0xffffffffu, nonce2, datamunge_text_n(plain, n), cipher),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ChaCha20: counter range exhausted");

  uint64_t blocks = 0;
  CHECK_OK(datamunge_algorithms_chacha20_blocks_required(0, 65, &blocks));
  CHECK(blocks == 2);
  CHECK(datamunge_algorithms_chacha20_capacity_bytes(0xffffffffu) == 64);
  return check_finish();
}
