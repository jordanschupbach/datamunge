/** @file hamming_code.c
 *  @brief Hamming(7,4) encode/syndrome/decode (hamming_code.h). */
#include <datamunge/algorithms/hamming_code.h>

static datamunge_status validate(const int* bits, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (bits[i] != 0 && bits[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hamming(7,4) requires binary components");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hamming74_encode(const int data[4], int out[7]) {
  int c[7] = {0, 0, 0, 0, 0, 0, 0};
  int i;
  DATAMUNGE_TRY(validate(data, 4));
  c[2] = data[0];
  c[4] = data[1];
  c[5] = data[2];
  c[6] = data[3];
  c[0] = c[2] ^ c[4] ^ c[6];
  c[1] = c[2] ^ c[5] ^ c[6];
  c[3] = c[4] ^ c[5] ^ c[6];
  for (i = 0; i < 7; ++i) out[i] = c[i];
  return DATAMUNGE_OK;
}

int datamunge_algorithms_hamming74_raw_syndrome(const int word[7], datamunge_algorithms_Hamming74Trace* trace) {
  static const int rows[3][4] = {{1, 3, 5, 7}, {2, 3, 6, 7}, {4, 5, 6, 7}};
  int s = 0, r, j;
  for (r = 0; r < 3; ++r) {
    int parity = 0;
    for (j = 0; j < 4; ++j) {
      const int bit = word[rows[r][j] - 1];
      if (j)
        parity ^= bit;
      else
        parity = bit;
      if (trace) {
        trace->checks[r].positions[j] = rows[r][j];
        trace->checks[r].bits[j] = bit;
        trace->checks[r].prefix[j] = parity;
      }
    }
    s += parity * (1 << r);
  }
  if (trace) {
    trace->work.parity_bit_visits = 12;
    trace->work.parity_xors = 9;
    trace->syndrome = s;
  }
  return s;
}

datamunge_status datamunge_algorithms_hamming74_syndrome(const int word[7], int* out) {
  DATAMUNGE_TRY(validate(word, 7));
  *out = datamunge_algorithms_hamming74_raw_syndrome(word, NULL);
  return DATAMUNGE_OK;
}

static datamunge_status decode(const int word[7], datamunge_algorithms_Hamming74Decoded* out,
                               datamunge_algorithms_Hamming74Trace* trace) {
  int c[7], s, i;
  DATAMUNGE_TRY(validate(word, 7));
  for (i = 0; i < 7; ++i) c[i] = word[i];
  if (trace)
    for (i = 0; i < 7; ++i) trace->received[i] = c[i];
  s = datamunge_algorithms_hamming74_raw_syndrome(c, trace);
  if (s) c[s - 1] ^= 1;
  out->data[0] = c[2];
  out->data[1] = c[4];
  out->data[2] = c[5];
  out->data[3] = c[6];
  out->error_position = s;
  out->corrected = s != 0;
  if (trace) {
    for (i = 0; i < 7; ++i) trace->corrected_word[i] = c[i];
    trace->decoded = *out;
    trace->work.flips = s != 0;
    trace->work.data_reads = 4;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hamming74_decode(const int word[7], datamunge_algorithms_Hamming74Decoded* out) {
  return decode(word, out, NULL);
}

datamunge_status datamunge_algorithms_hamming74_decode_trace(const int word[7],
                                                             datamunge_algorithms_Hamming74Trace* out) {
  datamunge_algorithms_Hamming74Trace t = {{0}, {{{0}, {0}, {0}}}, 0, {0}, {{0}, 0, 0}, {0, 0, 0, 0}};
  datamunge_algorithms_Hamming74Decoded d;
  DATAMUNGE_TRY(decode(word, &d, &t));
  *out = t;
  return DATAMUNGE_OK;
}
