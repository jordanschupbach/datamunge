/** @file crc32_test.c
 *  @brief The C CRC-32: check value, table, traces, bit flips and corruption scans. */
#include <datamunge/algorithms/crc32.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_crc32(datamunge_text_of("123456789")) == 0xCBF43926u);
  CHECK(datamunge_algorithms_crc32(datamunge_text_n(NULL, 0)) == 0);
  CHECK(datamunge_algorithms_crc32(datamunge_text_of("The quick brown fox jumps over the lazy dog")) == 0x414FA339u);
  const uint32_t* table = datamunge_algorithms_crc32_table();
  CHECK(table[0] == 0 && table[1] == 0x77073096u && table[255] == 0x2D02EF8Du);

  /* Folding in two pieces equals folding at once. */
  const uint32_t mid = datamunge_algorithms_crc32_fold(0xFFFFFFFFu, datamunge_text_n("1234", 4), NULL);
  CHECK((datamunge_algorithms_crc32_fold(mid, datamunge_text_n("56789", 5), NULL) ^ 0xFFFFFFFFu) == 0xCBF43926u);

  datamunge_algorithms_Crc32Trace t;
  CHECK_OK(datamunge_algorithms_crc32_trace(datamunge_text_n("a\0b", 3), 0, &t));
  CHECK(t.step_count == 3 && t.steps[1].byte == 0 && t.steps[2].raw_after == t.raw);
  CHECK(t.steps[1].raw_before == t.steps[0].raw_after && t.checksum == (t.raw ^ 0xFFFFFFFFu));
  CHECK(t.steps[0].table_value == table[t.steps[0].lookup_index]);
  datamunge_algorithms_Crc32Trace_free(&t);
  CHECK_STATUS(datamunge_algorithms_crc32_trace(datamunge_text_of("abcd"), 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CRC-32: complete byte trace cap exceeded");

  char out[2];
  const size_t bits[] = {0, 9, 9, 15};
  CHECK_OK(datamunge_algorithms_crc32_flip_bits(datamunge_text_n("\x00\x00", 2), bits, 4, out));
  CHECK((unsigned char)out[0] == 1 && (unsigned char)out[1] == 0x80);
  const size_t bad[] = {16};
  CHECK_STATUS(datamunge_algorithms_crc32_flip_bits(datamunge_text_n("ab", 2), bad, 1, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CRC-32: bit outside message");

  /* CRC-32 detects every single-bit error. */
  datamunge_algorithms_Crc32FlipScan s;
  CHECK_OK(datamunge_algorithms_crc32_flip_scan(datamunge_text_of("hello"), 0, &s));
  CHECK(s.flip_count == 40 && s.detected == 40 && s.has_flips);
  CHECK(s.minimum_changed_bits >= 1 && s.maximum_changed_bits <= 32 && s.mean_changed_bits > 0);
  CHECK(s.flips[3].bit == 3 && (s.flips[3].checksum ^ s.checksum) == s.flips[3].syndrome);
  datamunge_algorithms_Crc32FlipScan_free(&s);
  CHECK_OK(datamunge_algorithms_crc32_flip_scan(datamunge_text_n(NULL, 0), 0, &s));
  CHECK(!s.has_flips && s.flip_count == 0 && s.checksum == 0 && s.minimum_changed_bits == 0);
  CHECK_STATUS(datamunge_algorithms_crc32_flip_scan(datamunge_text_of("hello"), 204, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CRC-32: complete byte-fold budget exceeded");
  CHECK_OK(datamunge_algorithms_crc32_flip_scan(datamunge_text_of("hello"), 205, &s));
  datamunge_algorithms_Crc32FlipScan_free(&s);
  return check_finish();
}
