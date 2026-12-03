/** @file montgomery.c
 *  @brief Carry-safe canonical REDC and context-based powering.
 */
#include <datamunge/algorithms/montgomery.h>

#include <string.h>

#include "../base/platform/int128.h"

typedef datamunge_algorithms_MontgomeryContext mg_ctx;

datamunge_status datamunge_algorithms_MontgomeryContext_init(mg_ctx* c, uint64_t n) {
  if (!n || !(n & 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MontgomeryContext: modulus must be odd and nonzero");
  c->n = n;
  uint64_t inv = n;
  c->inverse[0] = inv;
  for (unsigned i = 0; i < 5; ++i) {
    inv *= 2 - n * inv;
    c->inverse[i + 1] = inv;
  }
  c->nprime = 0 - inv;
  c->r = datamunge_mod128(1, 0, n);
  c->r2 = datamunge_mulmod64(c->r, c->r, n);
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_MontgomeryContext_redc(const mg_ctx* c, uint64_t a, uint64_t b,
                                                     datamunge_algorithms_MontgomeryReduction* out) {
  uint64_t t_low;
  const uint64_t t_high = datamunge_mul64(a, b, &t_low);
  const uint64_t q = t_low * c->nprime;
  uint64_t c_low;
  const uint64_t c_high = datamunge_mul64(q, c->n, &c_low);
  const uint64_t s_low = t_low + c_low;
  const uint64_t carry_low = s_low < t_low;
  const uint64_t h1 = t_high + c_high;
  const uint64_t high = h1 + carry_low;
  const bool carry = h1 < t_high || high < h1;
  const bool sub = carry || high >= c->n;
  const uint64_t result = sub ? high - c->n : high;
  if (out) {
    out->left = a;
    out->right = b;
    out->product_low = t_low;
    out->product_high = t_high;
    out->correction = q;
    out->sum_carry = carry;
    out->quotient_low = high;
    out->subtracted = sub;
    out->result = result;
  }
  return result;
}

datamunge_status datamunge_algorithms_MontgomeryContext_reduce(const mg_ctx* c, uint64_t a, uint64_t b,
                                                               uint64_t* out) {
  if (a >= c->n || b >= c->n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MontgomeryContext::reduce: operands must be reduced");
  *out = datamunge_algorithms_MontgomeryContext_redc(c, a, b, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_MontgomeryContext_reduce_trace(const mg_ctx* c, uint64_t a, uint64_t b,
                                                                     datamunge_algorithms_MontgomeryReduction* out) {
  if (a >= c->n || b >= c->n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MontgomeryContext::reduce_trace: operands must be reduced");
  datamunge_algorithms_MontgomeryContext_redc(c, a, b, out);
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_MontgomeryContext_multiply(const mg_ctx* c, uint64_t a, uint64_t b) {
  return datamunge_algorithms_MontgomeryContext_redc(
      c, datamunge_algorithms_MontgomeryContext_redc(c, a % c->n, c->r2, NULL), b % c->n, NULL);
}

uint64_t datamunge_algorithms_MontgomeryContext_run_power(const mg_ctx* c, uint64_t base, uint64_t exponent,
                                                          datamunge_algorithms_MontgomeryPowerTrace* out) {
  if (c->n == 1) return 0;
  uint64_t running = datamunge_algorithms_MontgomeryContext_redc(c, base % c->n, c->r2, NULL), acc = c->r;
  if (out) {
    out->initial_running = running;
    out->initial_accumulator = acc;
    out->reductions = 1;
  }
  while (exponent) {
    const uint64_t before = acc;
    const bool fold = exponent & 1;
    if (fold) acc = datamunge_algorithms_MontgomeryContext_redc(c, acc, running, NULL);
    const uint64_t squared = datamunge_algorithms_MontgomeryContext_redc(c, running, running, NULL);
    if (out) {
      datamunge_algorithms_MontgomeryPowerStep* s = &out->steps[out->step_count++];
      s->remaining = exponent;
      s->running = running;
      s->accumulator_before = before;
      s->multiplied = fold;
      s->accumulator_after = acc;
      s->squared = squared;
      out->reductions += 1 + (size_t)fold;
    }
    running = squared;
    exponent >>= 1;
  }
  if (out) ++out->reductions;
  return datamunge_algorithms_MontgomeryContext_redc(c, acc, 1, NULL);
}

uint64_t datamunge_algorithms_MontgomeryContext_power(const mg_ctx* c, uint64_t base, uint64_t exponent) {
  return datamunge_algorithms_MontgomeryContext_run_power(c, base, exponent, NULL);
}

datamunge_status datamunge_algorithms_MontgomeryContext_power_trace(const mg_ctx* c, uint64_t base,
                                                                    uint64_t exponent, size_t cap,
                                                                    datamunge_algorithms_MontgomeryPowerTrace* out) {
  size_t width = 0;
  for (uint64_t e = exponent; e; e >>= 1) ++width;
  const size_t bits = c->n == 1 ? 0 : width;
  if (cap && bits > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MontgomeryContext::power_trace: bit cap exceeded");
  memset(out, 0, sizeof *out);
  out->base = base;
  out->exponent = exponent;
  out->modulus = c->n;
  out->result = datamunge_algorithms_MontgomeryContext_run_power(c, base, exponent, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_montgomery_multiply(uint64_t a, uint64_t b, uint64_t n, uint64_t* out) {
  mg_ctx c;
  DATAMUNGE_TRY(datamunge_algorithms_MontgomeryContext_init(&c, n));
  *out = datamunge_algorithms_MontgomeryContext_multiply(&c, a, b);
  return DATAMUNGE_OK;
}
