/** @file md5_test.c
 *  @brief The C MD5 API: RFC vectors, incremental hashing, traces, avalanche and error codes. */
#include <datamunge/algorithms/md5.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <stdlib.h>

#include "../check.h"

int main(void) {
  /* RFC 1321 reference vectors, one-shot and through hex. */
  CHECK(datamunge_algorithms_md5_reference_vector_count() == 7);
  for (size_t i = 0; i < datamunge_algorithms_md5_reference_vector_count(); ++i) {
    const char *message = NULL, *expected = NULL;
    CHECK_OK(datamunge_algorithms_md5_reference_vector(i, &message, &expected));
    char hex[DATAMUNGE_MD5_HEX_SIZE + 1];
    CHECK_OK(datamunge_algorithms_md5_hex(datamunge_text_of(message), hex));
    CHECK_STR(hex, expected);
  }
  const char *m = NULL, *d = NULL;
  CHECK_STATUS(datamunge_algorithms_md5_reference_vector(7, &m, &d), DATAMUNGE_OUT_OF_RANGE);

  /* An empty view with a NULL pointer is the empty message. */
  char hex[DATAMUNGE_MD5_HEX_SIZE + 1];
  CHECK_OK(datamunge_algorithms_md5_hex(datamunge_text_n(NULL, 0), hex));
  CHECK_STR(hex, "d41d8cd98f00b204e9800998ecf8427e");

  /* Embedded NUL bytes count. */
  uint8_t with_nul[16], without[16];
  CHECK_OK(datamunge_algorithms_md5(datamunge_text_n("a\0b", 3), with_nul));
  CHECK_OK(datamunge_algorithms_md5(datamunge_text_n("a", 1), without));
  CHECK(datamunge_algorithms_md5_hamming(with_nul, without) > 0);

  /* Incremental hashing matches one-shot for every split of messages around block sizes. */
  unsigned char data[300];
  for (size_t i = 0; i < sizeof data; ++i) data[i] = (unsigned char)(i * 151 + 3);
  const size_t sizes[] = {0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 300};
  for (size_t s = 0; s < sizeof sizes / sizeof *sizes; ++s) {
    const size_t n = sizes[s];
    uint8_t whole[16];
    CHECK_OK(datamunge_algorithms_md5(datamunge_text_n((const char*)data, n), whole));
    for (size_t split = 0; split <= n; split += n < 70 ? 1 : 7) {
      datamunge_algorithms_MD5Context c;
      datamunge_algorithms_MD5Context_init(&c);
      datamunge_algorithms_MD5Context_update(&c, data, split);
      datamunge_algorithms_MD5Context_update(&c, NULL, 0);
      datamunge_algorithms_MD5Context_update(&c, data + split, n - split);
      uint8_t parts[16];
      datamunge_algorithms_MD5Context_final(&c, parts);
      CHECK(datamunge_algorithms_md5_hamming(whole, parts) == 0);
    }
  }

  /* Analysis and trace agree with each other and with the digest. */
  datamunge_algorithms_MD5Analysis analysis;
  CHECK_OK(datamunge_algorithms_md5_analyze(datamunge_text_of("abc"), &analysis));
  CHECK(analysis.blocks == 1 && analysis.steps == 64 && analysis.padded_bytes == 64);
  CHECK(analysis.encoded_bit_length == 24);
  datamunge_algorithms_MD5Trace trace;
  CHECK_OK(datamunge_algorithms_md5_trace(datamunge_text_of("abc"), 0, &trace));
  CHECK(trace.captured_entries == 148 && trace.step_count == 64 && trace.block_count == 1);
  CHECK(trace.blocks[0].words[0] == 0x80636261u);
  CHECK(trace.steps[0].word_index == 0 && trace.steps[63].index == 63);
  CHECK(memcmp(trace.steps[63].after, trace.blocks[0].working_after, sizeof trace.blocks[0].working_after) == 0);
  CHECK(memcmp(trace.analysis.digest, analysis.digest, 16) == 0);
  CHECK(trace.input_size == 3 && strcmp(trace.input, "abc") == 0);
  CHECK((unsigned char)trace.padded[3] == 0x80);
  datamunge_algorithms_MD5Trace_free(&trace);
  CHECK(trace.steps == NULL);
  datamunge_algorithms_MD5Trace_free(NULL);

  /* The quota is checked before any work; failures leave the output zeroed. */
  CHECK_STATUS(datamunge_algorithms_md5_trace(datamunge_text_of("abc"), 147, &trace), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MD5 complete capture quota");
  CHECK(trace.steps == NULL && trace.step_count == 0);
  CHECK_OK(datamunge_algorithms_md5_trace(datamunge_text_of("abc"), 148, &trace));
  datamunge_algorithms_MD5Trace_free(&trace);

  /* Avalanche: one flip per bit, mean within bounds. */
  datamunge_algorithms_MD5Avalanche av;
  CHECK_OK(datamunge_algorithms_md5_avalanche(datamunge_text_of(datamunge_algorithms_md5_demo_message()), 0, &av));
  CHECK(av.flip_count == 72);
  CHECK(av.flips[71].bit == 71);
  CHECK(av.minimum_changed <= av.maximum_changed && av.maximum_changed <= 128);
  CHECK(av.mean_changed >= av.minimum_changed && av.mean_changed <= av.maximum_changed);
  datamunge_algorithms_MD5Avalanche_free(&av);
  CHECK_STATUS(datamunge_algorithms_md5_avalanche(datamunge_text_of("abc"), 23, &av), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MD5 complete flip cap");
  CHECK_OK(datamunge_algorithms_md5_avalanche(datamunge_text_of(""), 0, &av));
  CHECK(av.flip_count == 0 && av.mean_changed == 0 && av.minimum_changed == 0);
  datamunge_algorithms_MD5Avalanche_free(&av);

  const uint32_t s0[4] = {0, 0, 0, 0}, s1[4] = {1, 0, 0, 3};
  CHECK(datamunge_algorithms_md5_state_hamming(s0, s1) == 3);
  return check_finish();
}
