/** @file modular_exponentiation.c
 *  @brief Exact full-product arithmetic and right-to-left powering states.
 */
#include <datamunge/algorithms/modular_exponentiation.h>

#include <string.h>

#include "../base/platform/int128.h"

static uint64_t mp_power(uint64_t base, uint64_t exponent, uint64_t modulus, datamunge_algorithms_ModPowTrace* trace) {
  if (modulus == 1) return 0;
  uint64_t accumulator = 1, running = base % modulus;
  size_t bit = 0;
  while (exponent > 0) {
    datamunge_algorithms_ModPowStep step;
    step.bit_index = bit++;
    step.remaining_before = exponent;
    step.running_before = running;
    step.accumulator_before = accumulator;
    step.multiply = (exponent & 1) != 0;
    if (step.multiply) accumulator = datamunge_mulmod64(accumulator, running, modulus);
    step.accumulator_after = accumulator;
    running = datamunge_mulmod64(running, running, modulus);
    step.squared_base = running;
    exponent >>= 1;
    if (trace) {
      trace->steps[trace->step_count++] = step;
      ++trace->work.bits;
      ++trace->work.squarings;
      ++trace->work.products;
      if (step.multiply) {
        ++trace->work.accumulator_products;
        ++trace->work.products;
      }
    }
  }
  return accumulator;
}

datamunge_status datamunge_algorithms_mul_mod(uint64_t a, uint64_t b, uint64_t m, uint64_t* out) {
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mul_mod: modulus must be nonzero");
  *out = datamunge_mulmod64(a, b, m);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mod_pow(uint64_t base, uint64_t exponent, uint64_t modulus, uint64_t* out) {
  if (modulus == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mod_pow: modulus must be nonzero");
  *out = mp_power(base, exponent, modulus, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mod_pow_trace(uint64_t base, uint64_t exponent, uint64_t modulus,
                                                    size_t max_steps, datamunge_algorithms_ModPowTrace* out) {
  if (modulus == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mod_pow_trace: modulus must be nonzero");
  size_t width = 0;
  for (uint64_t e = exponent; e; e >>= 1) ++width;
  const size_t size = modulus == 1 ? 0 : width;
  if (max_steps && size > max_steps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "mod_pow_trace: complete bit count exceeds cap");
  memset(out, 0, sizeof *out);
  out->base = base;
  out->exponent = exponent;
  out->modulus = modulus;
  out->initial_base = base % modulus;
  out->result = mp_power(base, exponent, modulus, out);
  return DATAMUNGE_OK;
}
