/** @file binary_gcd.c
 *  @brief Shared unsigned binary-GCD loop, with optional recording (see binary_gcd.h).
 */
#include <datamunge/algorithms/binary_gcd.h>

#include <string.h>

/* Trailing zeros of a nonzero word. */
static unsigned ctz64(uint64_t x) {
  unsigned n = 0;
  while (!(x & 1u)) x >>= 1, ++n;
  return n;
}

static uint64_t gcd_loop(uint64_t a, uint64_t b, datamunge_algorithms_BinaryGcdTrace* trace) {
  if (a == 0) return b;
  if (b == 0) return a;
  const unsigned common = ctz64(a | b);
  a >>= ctz64(a);
  if (trace) {
    trace->common_twos = common;
    trace->initial_odd_a = a;
  }
  do {
    const unsigned removed = ctz64(b);
    b >>= removed;
    if (a > b) {
      const uint64_t t = a;
      a = b;
      b = t;
    }
    if (trace && trace->step_count < DATAMUNGE_ALGORITHMS_BINARY_GCD_MAX_STEPS) {
      datamunge_algorithms_BinaryGcdStep* s = &trace->steps[trace->step_count++];
      s->smaller_odd = a;
      s->larger_odd = b;
      s->difference = b - a;
      s->removed_twos = removed;
    }
    b -= a;
  } while (b != 0);
  return a << common;
}

uint64_t datamunge_algorithms_binary_gcd(uint64_t a, uint64_t b) { return gcd_loop(a, b, NULL); }

void datamunge_algorithms_binary_gcd_trace(uint64_t a, uint64_t b, datamunge_algorithms_BinaryGcdTrace* out) {
  memset(out, 0, sizeof *out);
  out->gcd = gcd_loop(a, b, out);
}
