/** @file siphash_test.c
 *  @brief The C SipHash-2-4 API: reference vectors, traces, fixtures, buckets and errors. */
#include <datamunge/algorithms/siphash.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  uint8_t key[16];
  datamunge_algorithms_siphash_example_key(key);
  CHECK(key[0] == 0 && key[15] == 15);
  char msg[64];
  CHECK_OK(datamunge_algorithms_siphash_example_message(15, msg));
  CHECK(msg[14] == 14);
  /* Reference vectors from the SipHash paper (Appendix A) and the reference implementation. */
  CHECK(datamunge_algorithms_siphash24(key, datamunge_text_n(msg, 15)) == 0xa129ca6149be45e5ULL);
  CHECK(datamunge_algorithms_siphash24(key, datamunge_text_n(NULL, 0)) == 0x726fdb47dd0e0e31ULL);

  datamunge_algorithms_SipHashRun r;
  CHECK_OK(datamunge_algorithms_siphash24_run(key, datamunge_text_n(msg, 15), datamunge_algorithms_SipHashOptions_default(), 1, &r));
  CHECK(r.hash == 0xa129ca6149be45e5ULL && r.blocks == 2 && r.rounds == 8 && r.history_size == 8);
  CHECK(r.history[0].block == 0 && !r.history[0].finalization && r.history[1].round == 1);
  CHECK(r.history[7].finalization && r.history[7].round == 3 && r.history[7].block == 1);
  CHECK(r.hash == (r.history[7].after[0] ^ r.history[7].after[1] ^ r.history[7].after[2] ^ r.history[7].after[3]));
  datamunge_algorithms_SipHashRun_free(&r);
  datamunge_algorithms_SipHashRun_free(NULL);
  CHECK_OK(datamunge_algorithms_siphash24_run(key, datamunge_text_n(msg, 15), datamunge_algorithms_SipHashOptions_default(), 0, &r));
  CHECK(r.history == NULL && r.rounds == 8);

  datamunge_algorithms_SipHashOptions o = {10, 0};
  CHECK_STATUS(datamunge_algorithms_siphash24_run(key, datamunge_text_n(msg, 15), o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "siphash: bytes");
  o.max_bytes = 0;
  o.max_round_records = 7;
  CHECK_STATUS(datamunge_algorithms_siphash24_run(key, datamunge_text_n(msg, 15), o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "siphash: history");
  CHECK_OK(datamunge_algorithms_siphash24_run(key, datamunge_text_n(msg, 15), o, 0, &r));
  CHECK_STATUS(datamunge_algorithms_siphash_example_message(1000001, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "siphash: fixture bytes");

  CHECK(datamunge_algorithms_siphash_example_word_count() == 32);
  CHECK_STR(datamunge_algorithms_siphash_example_word(0), "the");
  CHECK_STR(datamunge_algorithms_siphash_example_word(31), "eight");
  CHECK(datamunge_algorithms_siphash_example_word(32) == NULL);

  datamunge_text words[32];
  for (size_t i = 0; i < 32; ++i) words[i] = datamunge_text_of(datamunge_algorithms_siphash_example_word(i));
  size_t counts[8];
  CHECK_OK(datamunge_algorithms_siphash_bucket_counts(key, words, 32, 8, counts));
  size_t total = 0;
  for (int i = 0; i < 8; ++i) total += counts[i];
  CHECK(total == 32);
  CHECK_OK(datamunge_algorithms_siphash_bucket_counts(key, words, 32, 1, counts));
  CHECK(counts[0] == 32);
  CHECK_STATUS(datamunge_algorithms_siphash_bucket_counts(key, words, 32, 0, counts), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "siphash: buckets");
  CHECK_STATUS(datamunge_algorithms_siphash_bucket_counts(key, NULL, 1000001, 4, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "siphash: bucket fixture count");
  return check_finish();
}
