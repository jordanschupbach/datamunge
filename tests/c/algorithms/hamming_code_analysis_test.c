/** @file hamming_code_analysis_test.c
 *  @brief C tests for the Hamming(7,4) audit (datamunge/algorithms/hamming_code_analysis.h). */
#include <datamunge/algorithms/hamming_code_analysis.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_Hamming74Audit a;
  CHECK_OK(datamunge_algorithms_hamming74_audit(&a));
  CHECK(a.minimum_distance == 3);
  /* Weight enumerator of Hamming(7,4): 1 + 7x^3 + 7x^4 + x^7. */
  CHECK(a.codeword_weights[0] == 1 && a.codeword_weights[3] == 7 && a.codeword_weights[4] == 7 &&
        a.codeword_weights[7] == 1);
  size_t total = 0;
  for (int w = 0; w < 8; ++w) total += a.patterns[w];
  CHECK(total == 2048);
  CHECK(a.patterns[1] == 112 && a.patterns[2] == 336);
  CHECK(a.recovered[0] == 16 && a.recovered[1] == 112 && a.recovered[2] == 0);
  CHECK(a.nonzero_syndromes[0] == 0 && a.nonzero_syndromes[1] == 112);
  for (int k = 0; k < 7; ++k) CHECK(a.codewords[0][k] == 0 && a.codewords[15][k] == 1);

  double p = 0.0;
  CHECK_OK(datamunge_algorithms_hamming74_bsc_recovery(0.1, &p));
  CHECK_NEAR(p, 0.8503056, 1e-7);
  CHECK_OK(datamunge_algorithms_hamming74_bsc_recovery(0.0, &p));
  CHECK(p == 1.0);
  CHECK_OK(datamunge_algorithms_hamming74_bsc_recovery(1.0, &p));
  CHECK(p == 0.0);
  CHECK_STATUS(datamunge_algorithms_hamming74_bsc_recovery(1.5, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSC probability outside [0,1]");
  CHECK_STATUS(datamunge_algorithms_hamming74_bsc_recovery(NAN, &p), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
