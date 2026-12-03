/** @file sha1_test.c
 *  @brief C tests for sha1.h (FIPS 180-4 example vectors). */
#include "../check.h"
#include <datamunge/algorithms/sha1.h>

int main(void) {
  char hex[41];
  uint8_t d[20];
  datamunge_algorithms_SHA1Run r;
  datamunge_algorithms_HashAvalanche a;
  datamunge_algorithms_SHAOptions o = datamunge_algorithms_SHAOptions_default();
  const char* two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  size_t i, total = 0;
  CHECK_OK(datamunge_algorithms_sha1_hex("abc", 3, hex));
  CHECK_STR(hex, "a9993e364706816aba3e25717850c26c9cd0d89d");
  CHECK_OK(datamunge_algorithms_sha1_hex("", 0, hex));
  CHECK_STR(hex, "da39a3ee5e6b4b0d3255bfef95601890afd80709");
  CHECK_OK(datamunge_algorithms_sha1_hex(two, 56, hex));
  CHECK_STR(hex, "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
  CHECK_OK(datamunge_algorithms_sha1("abc", 3, d));
  CHECK(d[0] == 0xa9 && d[19] == 0x9d);

  CHECK_OK(datamunge_algorithms_sha1_run(two, 56, NULL, &r));
  CHECK(r.compression_blocks == 2 && r.padded_bytes == 128 && r.rounds == 160 && r.schedule_expansions == 128);
  CHECK(r.blocks == NULL && r.block_count == 0);
  CHECK_OK(datamunge_algorithms_sha1_trace("abc", 3, NULL, &r));
  CHECK(r.block_count == 1 && r.blocks[0].before[0] == 0x67452301u && r.blocks[0].schedule[0] == 0x61626380u);
  CHECK(r.blocks[0].rounds[79].index == 79 && r.blocks[0].after[0] == 0xa9993e36u);
  datamunge_algorithms_SHA1Run_free(&r);

  o.max_bytes = 2;
  CHECK_STATUS(datamunge_algorithms_sha1_run("abc", 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sha1: complete input capacity/policy");
  o = datamunge_algorithms_SHAOptions_default();
  o.max_trace_entries = 1050;
  CHECK_STATUS(datamunge_algorithms_sha1_trace("abc", 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sha1: complete padding/capture policy");

  CHECK_OK(datamunge_algorithms_sha1_avalanche("ab", 2, 4096, NULL, &a));
  CHECK(a.changed_bits_size == 16 && a.histogram_size == 161 && a.hash_calls == 17 && a.compression_blocks == 17);
  CHECK_STR(a.baseline_hex, "da23614e02469a0d7c7bd1bdab5c9c474b1904dc");
  for (i = 0; i < a.histogram_size; ++i) total += a.histogram[i];
  CHECK(total == 16 && a.mean > 50 && a.mean < 110);
  datamunge_algorithms_HashAvalanche_free(&a);
  CHECK_STATUS(datamunge_algorithms_sha1_avalanche("ab", 2, 15, NULL, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "avalanche: complete flip policy");
  return check_finish();
}
