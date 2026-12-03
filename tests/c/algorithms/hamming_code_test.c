/* C tests for datamunge/algorithms/hamming_code.h */
#include "../check.h"
#include <datamunge/algorithms/hamming_code.h>

int main(void) {
  int d[4], c[7], v, i, s = -1;
  int bad[7] = {0, 0, 2, 0, 0, 0, 0};
  datamunge_algorithms_Hamming74Decoded r;
  datamunge_algorithms_Hamming74Trace t;
  /* every data word encodes to a codeword, and every single-bit error is corrected */
  for (v = 0; v < 16; ++v) {
    for (i = 0; i < 4; ++i) d[i] = (v >> i) & 1;
    CHECK_OK(datamunge_algorithms_hamming74_encode(d, c));
    CHECK_OK(datamunge_algorithms_hamming74_syndrome(c, &s));
    CHECK(s == 0);
    for (i = 0; i < 7; ++i) {
      c[i] ^= 1;
      CHECK_OK(datamunge_algorithms_hamming74_decode(c, &r));
      CHECK(r.corrected && r.error_position == i + 1);
      CHECK(r.data[0] == d[0] && r.data[1] == d[1] && r.data[2] == d[2] && r.data[3] == d[3]);
      c[i] ^= 1;
    }
  }
  {
    const int one[4] = {1, 0, 1, 1};
    CHECK_OK(datamunge_algorithms_hamming74_encode(one, c));
    CHECK(c[0] == 0 && c[1] == 1 && c[2] == 1 && c[3] == 0 && c[4] == 0 && c[5] == 1 && c[6] == 1);
  }
  c[4] ^= 1;
  CHECK_OK(datamunge_algorithms_hamming74_decode_trace(c, &t));
  CHECK(t.syndrome == 5 && t.decoded.error_position == 5 && t.work.flips == 1 && t.work.parity_bit_visits == 12);
  CHECK(t.work.parity_xors == 9 && t.work.data_reads == 4 && t.received[4] == 1 && t.corrected_word[4] == 0);
  CHECK(t.checks[2].positions[0] == 4 && t.checks[0].prefix[3] == 1);
  CHECK(datamunge_algorithms_hamming74_raw_syndrome(bad, NULL) == 6);
  CHECK_STATUS(datamunge_algorithms_hamming74_decode(bad, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hamming(7,4) requires binary components");
  CHECK_STATUS(datamunge_algorithms_hamming74_syndrome(bad, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_hamming74_encode(bad, c), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
