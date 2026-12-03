/** @file srt_division.c
 *  @brief Radix-two SRT recurrence (C port of srt_division.cpp). */
#include <datamunge/algorithms/srt_division.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_SRTOptions datamunge_algorithms_SRTOptions_default(void) {
  datamunge_algorithms_SRTOptions o = {4096, 1000000};
  return o;
}

static void append(int digit, double* weight, double* value) {
  *weight *= .5;
  *value += digit * *weight;
}

static datamunge_status run(double N, double D, int bits, const datamunge_algorithms_SRTOptions* options,
                            int capture, datamunge_algorithms_SRTRun* out) {
  datamunge_algorithms_SRTOptions o = options ? *options : datamunge_algorithms_SRTOptions_default();
  datamunge_algorithms_SRTRun r;
  memset(&r, 0, sizeof r);
  if (out) memset(out, 0, sizeof *out);
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SRT: null output");
  if (!isfinite(N) || !isfinite(D) || D <= 0 || N < 0 || N >= D || bits < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SRT: proper fraction/count");
  size_t count = (size_t)bits;
  if ((o.max_bits && count > o.max_bits) || count > ((size_t)-1) / sizeof(int) / 2 ||
      (capture && ((o.max_records && count > o.max_records) ||
                   count > ((size_t)-1) / sizeof(datamunge_algorithms_SRTStep) / 2)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SRT: complete digit/history geometry");
  int exponent = 0;
  r.normalized_divisor = frexp(D, &exponent);
  r.normalization_exponent = -exponent;
  r.normalized_numerator = ldexp(N, r.normalization_exponent);
  r.remainder = r.normalized_numerator;
  r.nominal_tail_bound = ldexp(1., -bits);
  if (count) {
    r.digits = (int*)datamunge_alloc(count * sizeof(int));
    if (!r.digits) return datamunge_error(DATAMUNGE_NO_MEMORY, "SRT: out of memory");
    if (capture) {
      r.steps = (datamunge_algorithms_SRTStep*)datamunge_alloc(count * sizeof(datamunge_algorithms_SRTStep));
      if (!r.steps) {
        datamunge_free(r.digits);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "SRT: out of memory");
      }
    }
  }
  double weight = 1;
  for (size_t j = 0; j < count; ++j) {
    const double before = r.remainder, shifted = 2 * before;
    const int digit = shifted >= .5 ? 1 : shifted <= -.5 ? -1 : 0;
    r.remainder = shifted - digit * r.normalized_divisor;
    append(digit, &weight, &r.value);
    r.digits[r.digit_count++] = digit;
    ++r.counts[digit + 1];
    if (capture) {
      datamunge_algorithms_SRTStep s = {j, before, shifted, digit, r.remainder, weight, r.value};
      r.steps[r.step_count++] = s;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_srt_division_run(double N, double D, int bits,
                                                       const datamunge_algorithms_SRTOptions* options,
                                                       datamunge_algorithms_SRTRun* out) {
  return run(N, D, bits, options, 0, out);
}

datamunge_status datamunge_algorithms_srt_division_trace(double N, double D, int bits,
                                                         const datamunge_algorithms_SRTOptions* options,
                                                         datamunge_algorithms_SRTRun* out) {
  return run(N, D, bits, options, 1, out);
}

void datamunge_algorithms_SRTRun_free(datamunge_algorithms_SRTRun* run_) {
  if (!run_) return;
  datamunge_free(run_->digits);
  datamunge_free(run_->steps);
  memset(run_, 0, sizeof *run_);
}

datamunge_status datamunge_algorithms_srt_digits_to_value(const int* digits, size_t n, double* out) {
  if (n > 4096) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SRT: digit policy");
  double weight = 1, value = 0;
  for (size_t i = 0; i < n; ++i) {
    int digit = digits[i];
    if (digit < -1 || digit > 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SRT: redundant digit");
    append(digit, &weight, &value);
  }
  *out = value;
  return DATAMUNGE_OK;
}
