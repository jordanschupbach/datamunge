/* C tests for datamunge/algorithms/arithmetic_coding.h. */
#include <datamunge/algorithms/arithmetic_coding.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status prev_symbol(const int* history, size_t size, void* user, int* out) {
  (void)user;
  *out = size ? history[size - 1] % 2 : 0;
  return DATAMUNGE_OK;
}

int main(void) {
  const uint32_t freq[] = {6, 2, 1, 1};
  const int msg[] = {0, 0, 1, 0, 2, 0, 3, 0, 0, 1, 0, 0};
  const size_t n = sizeof msg / sizeof msg[0];
  uint8_t* bits = NULL;
  size_t nbits = 0;
  CHECK_OK(datamunge_algorithms_arithmetic_encode(msg, n, freq, 4, &bits, &nbits));
  double ideal = 0.0;
  CHECK_OK(datamunge_algorithms_ideal_code_length(msg, n, freq, 4, &ideal));
  CHECK(nbits >= (size_t)ideal && nbits <= (size_t)ideal + 2);
  int decoded[12];
  CHECK_OK(datamunge_algorithms_arithmetic_decode(bits, nbits, freq, 4, (int)n, decoded));
  for (size_t i = 0; i < n; ++i) CHECK(decoded[i] == msg[i]);
  datamunge_free(bits);

  /* Intervals: first symbol 0 covers [0, 0.6). */
  double lo[12], hi[12];
  CHECK_OK(datamunge_algorithms_arithmetic_intervals(msg, n, freq, 4, lo, hi));
  CHECK(lo[0] == 0.0 && hi[0] == 0.6);
  size_t trace[12];
  CHECK_OK(datamunge_algorithms_arithmetic_bits_trace(msg, n, freq, 4, trace));
  for (size_t i = 1; i < n; ++i) CHECK(trace[i] >= trace[i - 1]);

  /* Adaptive with a context: round trip. */
  CHECK_OK(datamunge_algorithms_arithmetic_encode_adaptive(msg, n, 4, prev_symbol, NULL, 2, &bits, &nbits));
  CHECK_OK(datamunge_algorithms_arithmetic_decode_adaptive(bits, nbits, 4, (int)n, prev_symbol, NULL, 2, decoded));
  for (size_t i = 0; i < n; ++i) CHECK(decoded[i] == msg[i]);
  datamunge_free(bits);
  CHECK_OK(datamunge_algorithms_arithmetic_encode_adaptive(msg, n, 4, NULL, NULL, 1, &bits, &nbits));
  CHECK_OK(datamunge_algorithms_arithmetic_decode_adaptive(bits, nbits, 4, (int)n, NULL, NULL, 1, decoded));
  for (size_t i = 0; i < n; ++i) CHECK(decoded[i] == msg[i]);
  datamunge_free(bits);

  /* Incremental coder: one slice [0, 1) of 2 emits "0" settled bits. */
  datamunge_algorithms_ArithmeticEncoder enc;
  datamunge_algorithms_ArithmeticEncoder_init(&enc);
  uint8_t out[128];
  size_t w = 0;
  CHECK_OK(datamunge_algorithms_ArithmeticEncoder_encode(&enc, 0, 1, 2, out, &w));
  CHECK(w == 1 && out[0] == 0);
  CHECK_STATUS(datamunge_algorithms_ArithmeticEncoder_encode(&enc, 1, 1, 2, out, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ArithmeticEncoder::encode: empty or invalid slice");
  w = datamunge_algorithms_ArithmeticEncoder_finish(&enc, out);
  CHECK(w == 2);
  datamunge_algorithms_ArithmeticDecoder dec;
  const uint8_t one_zero[] = {0, 0, 1};
  datamunge_algorithms_ArithmeticDecoder_init(&dec, one_zero, 3);
  CHECK(datamunge_algorithms_ArithmeticDecoder_target(&dec, 2) == 0);
  CHECK_STATUS(datamunge_algorithms_ArithmeticDecoder_consume(&dec, one_zero, 3, 0, 1, 0), DATAMUNGE_INVALID_ARGUMENT);

  /* Adaptive model. */
  uint64_t counts[3] = {1, 1, 1};
  datamunge_algorithms_AdaptiveFrequencyModel m = {counts, 3, 3, 6};
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_check(3, 6));
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_update(&m, 1));
  CHECK(counts[1] == 2 && m.total == 4);
  uint64_t ch = 0;
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_cum_high(&m, 1, &ch));
  CHECK(ch == 3 && datamunge_algorithms_AdaptiveFrequencyModel_cum_low(&m, 2) == 3);
  CHECK(datamunge_algorithms_AdaptiveFrequencyModel_find(&m, 2) == 1);
  double p = 0.0;
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_probability(&m, 1, &p));
  CHECK(p == 0.5);
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_update(&m, 1));
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_update(&m, 1)); /* total 6 */
  CHECK_OK(datamunge_algorithms_AdaptiveFrequencyModel_update(&m, 1)); /* total 7 > 6: halve */
  CHECK(counts[0] == 1 && counts[1] == 3 && counts[2] == 1 && m.total == 5);
  CHECK_STATUS(datamunge_algorithms_AdaptiveFrequencyModel_update(&m, 3), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_algorithms_AdaptiveFrequencyModel_check(0, 6), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AdaptiveFrequencyModel: empty alphabet");
  CHECK_STATUS(datamunge_algorithms_AdaptiveFrequencyModel_check(4, 7), DATAMUNGE_INVALID_ARGUMENT);

  /* Code-length helpers. */
  const uint64_t c2[] = {1, 1};
  CHECK(datamunge_algorithms_shannon_entropy_bits(c2, 2) == 1.0);
  double acl = 0.0;
  CHECK_OK(datamunge_algorithms_adaptive_code_length(c2, 2, &acl)); /* -log2(1!1!1!/3!) = log2 6 */
  CHECK_NEAR(acl, log2(6.0), 1e-12);
  double ra = 0.0;
  CHECK_OK(datamunge_algorithms_adaptive_redundancy_approx(c2, 2, &ra));
  const uint64_t c0[] = {0, 1};
  CHECK_STATUS(datamunge_algorithms_adaptive_redundancy_approx(c0, 2, &ra), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive_redundancy_approx: counts must be positive");
  uint64_t sc[4];
  CHECK_OK(datamunge_algorithms_symbol_counts(msg, n, 4, sc));
  CHECK(sc[0] == 8 && sc[1] == 2 && sc[2] == 1 && sc[3] == 1);
  uint64_t cc[8];
  CHECK_OK(datamunge_algorithms_context_counts(msg, n, 4, prev_symbol, NULL, 2, cc));
  CHECK(cc[0] + cc[1] + cc[2] + cc[3] + cc[4] + cc[5] + cc[6] + cc[7] == n);

  /* Errors. */
  const uint32_t zero[] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_arithmetic_encode(msg, n, zero, 2, &bits, &nbits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arithmetic coding: frequency total must be in [1, 2^30]");
  const int bad[] = {5};
  CHECK_STATUS(datamunge_algorithms_arithmetic_encode(bad, 1, freq, 4, &bits, &nbits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arithmetic coding: symbol 5 is out of range or has zero frequency");
  CHECK(bits == NULL);
  CHECK_STATUS(datamunge_algorithms_arithmetic_encode_adaptive(msg, n, 4, NULL, NULL, 0, &bits, &nbits),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arithmetic coding: need at least one context");
  CHECK_STATUS(datamunge_algorithms_arithmetic_encode_adaptive(msg, n, 4, prev_symbol, NULL, 1, &bits, &nbits),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arithmetic coding: context 1 out of range");
  return check_finish();
}
