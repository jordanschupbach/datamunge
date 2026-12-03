/** @file booth_multiplication.c
 *  @brief Widened radix-2 Booth recoding with optional step recording. */
#include <datamunge/algorithms/booth_multiplication.h>

#include <stddef.h>

static datamunge_algorithms_BoothResult recode(int32_t multiplicand, int32_t multiplier, datamunge_algorithms_BoothStep* steps) {
  datamunge_algorithms_BoothResult result = {0, 0, 0};
  unsigned previous = 0;
  const uint32_t bits = (uint32_t)multiplier;
  for (unsigned i = 0; i < 32; ++i) {
    const unsigned current = (bits >> i) & 1u;
    const int digit = (int)previous - (int)current;
    const int64_t scaled = (int64_t)multiplicand * ((int64_t)1 << i);
    const int64_t contribution = scaled * digit;
    result.product += contribution;
    result.additions += digit == 1;
    result.subtractions += digit == -1;
    if (steps) {
      datamunge_algorithms_BoothStep* s = &steps[i];
      s->bit_index = i;
      s->current = current;
      s->previous = previous;
      s->digit = digit;
      s->scaled_multiplicand = scaled;
      s->contribution = contribution;
      s->accumulator = result.product;
    }
    previous = current;
  }
  return result;
}

datamunge_algorithms_BoothResult datamunge_algorithms_booth_multiply(int32_t multiplicand, int32_t multiplier) {
  return recode(multiplicand, multiplier, NULL);
}

void datamunge_algorithms_booth_multiply_trace(int32_t multiplicand, int32_t multiplier, datamunge_algorithms_BoothTrace* out) {
  out->multiplicand = multiplicand;
  out->multiplier = multiplier;
  out->result = recode(multiplicand, multiplier, out->steps);
}
