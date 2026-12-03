/** @file fletcher16_test.c
 *  @brief C tests for datamunge/algorithms/fletcher16.h. */
#include <datamunge/algorithms/fletcher16.h>
#include <string.h>

#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  /* Published values for "abcde", "abcdef", "abcdefgh". */
  CHECK(datamunge_algorithms_fletcher16(T("abcde")) == 0xC8F0);
  CHECK(datamunge_algorithms_fletcher16(T("abcdef")) == 0x2057);
  CHECK(datamunge_algorithms_fletcher16(T("abcdefgh")) == 0x0627);
  CHECK(datamunge_algorithms_fletcher16(T("")) == 0);

  uint16_t c = 0;
  CHECK_OK(datamunge_algorithms_fletcher16_update(datamunge_algorithms_fletcher16(T("abc")), T("def"), &c));
  CHECK(c == 0x2057);
  CHECK_STATUS(datamunge_algorithms_fletcher16_update(0x00FF, T("x"), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fletcher state lanes must be below255");
  CHECK_OK(datamunge_algorithms_fletcher16_combine(datamunge_algorithms_fletcher16(T("abcd")),
                                                   datamunge_algorithms_fletcher16(T("efgh")), 4, &c));
  CHECK(c == 0x0627);

  datamunge_algorithms_Fletcher16Trace t;
  CHECK_OK(datamunge_algorithms_fletcher16_trace(T("abcde"), 0, &t));
  CHECK(t.step_count == 5 && t.checksum == 0xC8F0 && t.sum1 == 0xF0 && t.sum2 == 0xC8);
  CHECK(t.steps[0].byte == 'a' && t.steps[0].after_a == 97 && t.steps[0].after_b == 97);
  datamunge_algorithms_Fletcher16Trace_free(&t);
  CHECK_STATUS(datamunge_algorithms_fletcher16_trace(T("abcde"), 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fletcher complete trace capacity");

  datamunge_algorithms_Fletcher16FlipScan f;
  CHECK_OK(datamunge_algorithms_fletcher16_flip_scan(T("ab"), 0, &f));
  CHECK(f.flip_count == 16 && f.bytes_processed == 2 * 17 && f.detected == 16);
  datamunge_algorithms_Fletcher16FlipScan_free(&f);
  CHECK_STATUS(datamunge_algorithms_fletcher16_flip_scan(T("ab"), 10, &f), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fletcher complete work cap");

  datamunge_algorithms_Fletcher16ReplacementScan r;
  CHECK_OK(datamunge_algorithms_fletcher16_replacement_scan(T("abc"), 1, 0, &r));
  CHECK(r.original == 'b' && r.changed == 255 && r.bytes_processed == 257 * 3);
  CHECK(r.missed == r.changed - r.detected && r.replacements[98].checksum == r.checksum);
  CHECK(r.missed == 0);
  /* 0x00 and 0xFF are congruent modulo 255, so replacing a zero byte misses exactly 0xFF. */
  const char zero[3] = {'a', 0, 'c'};
  datamunge_text z = {zero, 3};
  CHECK_OK(datamunge_algorithms_fletcher16_replacement_scan(z, 1, 0, &r));
  CHECK(r.missed == 1 && !r.replacements[255].detected);
  CHECK_STATUS(datamunge_algorithms_fletcher16_replacement_scan(T("abc"), 3, 0, &r), DATAMUNGE_INVALID_ARGUMENT);

  CHECK(datamunge_algorithms_fletcher16_transposition_delta(1, 1, 2) == 1);
  CHECK(datamunge_algorithms_byte_sum32(T("ab")) == 195);
  char out[3];
  CHECK_OK(datamunge_algorithms_checksum_swap_bytes(T("abc"), 0, 2, out));
  CHECK(out[0] == 'c' && out[1] == 'b' && out[2] == 'a');
  CHECK_STATUS(datamunge_algorithms_checksum_swap_bytes(T("abc"), 0, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "checksum swap index outside message");
  return check_finish();
}
