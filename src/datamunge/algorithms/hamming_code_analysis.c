/** @file hamming_code_analysis.c
 *  @brief Exhaustive Hamming(7,4) audit and the BSC recovery model.
 */
#include <datamunge/algorithms/hamming_code.h>
#include <datamunge/algorithms/hamming_code_analysis.h>

#include <math.h>
#include <string.h>

/** @brief Number of set bits of a 7-bit mask.
 *  @param mask The mask.
 *  @return The population count. */
static int popcount7(unsigned mask) {
  int w = 0;
  for (; mask; mask &= mask - 1) ++w;
  return w;
}

datamunge_status datamunge_algorithms_hamming74_audit(datamunge_algorithms_Hamming74Audit* out) {
  datamunge_algorithms_Hamming74Audit a;
  memset(&a, 0, sizeof a);
  a.minimum_distance = 7;
  for (int id = 0; id < 16; ++id) {
    const int data[4] = {(id >> 3) & 1, (id >> 2) & 1, (id >> 1) & 1, id & 1};
    DATAMUNGE_TRY(datamunge_algorithms_hamming74_encode(data, a.codewords[id]));
    int w = 0;
    for (int k = 0; k < 7; ++k) w += a.codewords[id][k];
    ++a.codeword_weights[w];
  }
  for (int i = 0; i < 16; ++i)
    for (int j = i + 1; j < 16; ++j) {
      int d = 0;
      for (int k = 0; k < 7; ++k) d += a.codewords[i][k] != a.codewords[j][k];
      if (d < a.minimum_distance) a.minimum_distance = d;
    }
  for (int id = 0; id < 16; ++id)
    for (unsigned mask = 0; mask < 128; ++mask) {
      int c[7];
      for (int k = 0; k < 7; ++k) c[k] = a.codewords[id][k] ^ (int)((mask >> k) & 1);
      datamunge_algorithms_Hamming74Trace t;
      DATAMUNGE_TRY(datamunge_algorithms_hamming74_decode_trace(c, &t));
      const int w = popcount7(mask);
      ++a.patterns[w];
      a.nonzero_syndromes[w] += t.syndrome != 0;
      a.recovered[w] += t.decoded.data[0] == ((id >> 3) & 1) && t.decoded.data[1] == ((id >> 2) & 1) &&
                        t.decoded.data[2] == ((id >> 1) & 1) && t.decoded.data[3] == (id & 1);
    }
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hamming74_bsc_recovery(double p, double* out) {
  if (!isfinite(p) || p < 0 || p > 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BSC probability outside [0,1]");
  *out = pow(1 - p, 7) + 7 * p * pow(1 - p, 6);
  return DATAMUNGE_OK;
}
