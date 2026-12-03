/* Checked fixed 64-bit quotient/remainder producer and step capture. */
#include <datamunge/algorithms/long_division.h>

static datamunge_algorithms_DivResult divide(uint64_t dividend, uint64_t divisor,
                                             datamunge_algorithms_LongDivisionStep* steps) {
  uint64_t q = 0, r = 0;
  size_t k = 0;
  for (int bit = 63; bit >= 0; --bit) {
    const uint64_t before = r;
    /* The processed prefix has at most 63 bits, so the shift cannot overflow. */
    const uint64_t trial = (r << 1) | ((dividend >> bit) & (uint64_t)1);
    const bool subtract = trial >= divisor;
    r = subtract ? trial - divisor : trial;
    if (subtract) q |= (uint64_t)1 << bit;
    if (steps) {
      datamunge_algorithms_LongDivisionStep s = {bit, before, trial, subtract, q, r};
      steps[k++] = s;
    }
  }
  datamunge_algorithms_DivResult res = {q, r, 64};
  return res;
}

datamunge_status datamunge_algorithms_long_division(uint64_t dividend, uint64_t divisor,
                                                    datamunge_algorithms_DivResult* out) {
  if (!divisor) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "long division: zero divisor");
  *out = divide(dividend, divisor, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_long_division_trace(uint64_t dividend, uint64_t divisor, size_t max_entries,
                                                          datamunge_algorithms_DivResult* out,
                                                          datamunge_algorithms_LongDivisionStep steps[64]) {
  if (!divisor) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "long division: zero divisor");
  if (max_entries && max_entries < 66) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "long division: trace quota");
  *out = divide(dividend, divisor, steps);
  return DATAMUNGE_OK;
}
