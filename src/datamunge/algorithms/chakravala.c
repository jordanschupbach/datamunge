/** @file chakravala.c
 *  @brief Checked cyclic composition using quotient/remainder arithmetic and actual provenance.
 */
#include <datamunge/algorithms/chakravala.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/wide_integer.h"

#include <string.h>

typedef datamunge_algorithms_uint128 ck_wide;
typedef datamunge_algorithms_int128 ck_int;
typedef datamunge_algorithms_ChakravalaState ck_state;
typedef datamunge_algorithms_ChakravalaChoice ck_choice;

#define CK_COORDINATE_MAX datamunge_algorithms_uint128_from_words(UINT64_MAX >> 1, UINT64_MAX)
#define CK_RANGE "chakravala: reduced coordinate exceeds signed 128-bit range"

void datamunge_algorithms_ChakravalaTrace_free(datamunge_algorithms_ChakravalaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  trace->steps = NULL;
  trace->step_count = 0;
}

static ck_wide ck_gcd(ck_wide a, ck_wide b) {
  while (dm_u128_cmp(b, dm_u128_word(0)) != 0) {
    const ck_wide remainder = dm_u128_mod(a, b);
    a = b;
    b = remainder;
  }
  return a;
}

static datamunge_status ck_inverse(uint64_t value, uint64_t modulus, uint64_t* out) {
  uint64_t left = modulus, right = value;
  ck_int first = dm_i128_word(0), second = dm_i128_word(1);
  while (right) {
    const uint64_t quotient = left / right, remainder = left % right;
    const ck_int wide_quotient = datamunge_algorithms_int128_from_bits(dm_u128_word(quotient));
    const ck_int next = dm_i128_sub(first, dm_i128_mul(wide_quotient, second));
    left = right;
    right = remainder;
    first = second;
    second = next;
  }
  if (left != 1) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: nonprimitive congruence");
  const ck_int wide_modulus = datamunge_algorithms_int128_from_bits(dm_u128_word(modulus));
  first = dm_i128_mod(first, wide_modulus);
  if (dm_i128_negative(first)) first = dm_i128_add(first, wide_modulus);
  *out = datamunge_algorithms_uint128_low(datamunge_algorithms_int128_bits(first));
  return DATAMUNGE_OK;
}

static datamunge_status ck_divided_product(ck_wide x, uint64_t multiplier, uint64_t divisor, ck_wide* quotient,
                                           uint64_t* rem) {
  const ck_wide d = dm_u128_word(divisor), m = dm_u128_word(multiplier);
  ck_wide part, remainder;
  const ck_wide whole = dm_u128_divrem(x, d, &part);
  if (multiplier && dm_u128_cmp(whole, dm_u128_div(CK_COORDINATE_MAX, m)) > 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  const ck_wide large = dm_u128_mul(whole, m);
  const ck_wide small = dm_u128_product(datamunge_algorithms_uint128_low(part), multiplier);
  const ck_wide extra = dm_u128_divrem(small, d, &remainder);
  if (dm_u128_cmp(extra, dm_u128_sub(CK_COORDINATE_MAX, large)) > 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  *quotient = dm_u128_add(large, extra);
  *rem = datamunge_algorithms_uint128_low(remainder);
  return DATAMUNGE_OK;
}

static datamunge_status ck_scaled_sum(ck_int a, uint64_t u, ck_int b, uint64_t v, uint64_t divisor, ck_int* out) {
  ck_wide q1 = dm_u128_word(0), q2 = dm_u128_word(0);
  uint64_t r1 = 0, r2 = 0;
  DATAMUNGE_TRY(ck_divided_product(datamunge_algorithms_int128_bits(a), u, divisor, &q1, &r1));
  DATAMUNGE_TRY(ck_divided_product(datamunge_algorithms_int128_bits(b), v, divisor, &q2, &r2));
  const ck_wide remainders = dm_u128_add(dm_u128_word(r1), dm_u128_word(r2));
  ck_wide remainder;
  const ck_wide carry = dm_u128_divrem(remainders, dm_u128_word(divisor), &remainder);
  if (dm_u128_cmp(remainder, dm_u128_word(0)) != 0)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: inexact composition");
  if (dm_u128_cmp(q2, dm_u128_sub(CK_COORDINATE_MAX, q1)) > 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  const ck_wide result = dm_u128_add(q1, q2);
  if (dm_u128_cmp(carry, dm_u128_sub(CK_COORDINATE_MAX, result)) > 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  *out = datamunge_algorithms_int128_from_bits(dm_u128_add(result, carry));
  return DATAMUNGE_OK;
}

static datamunge_status ck_choose(uint64_t N, uint64_t root, const ck_state* state, ck_choice* out) {
  const ck_wide magnitude = dm_i128_abs(state->k);
  const uint64_t modulus = datamunge_algorithms_uint128_low(magnitude);
  if (!modulus || datamunge_algorithms_uint128_high(magnitude))
    return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary modulus outside uint64");
  ck_choice result;
  memset(&result, 0, sizeof result);
  result.modulus = modulus;
  const uint64_t h = result.modulus;
  if (h > 1) {
    const uint64_t a = datamunge_algorithms_uint128_low(dm_u128_mod(
        datamunge_algorithms_int128_bits(state->a), dm_u128_word(h)));
    const uint64_t b = datamunge_algorithms_uint128_low(dm_u128_mod(
        datamunge_algorithms_int128_bits(state->b), dm_u128_word(h)));
    uint64_t inv = 0;
    DATAMUNGE_TRY(ck_inverse(b, h, &inv));
    result.residue = datamunge_mulmod64((h - a) % h, inv, h);
  }
  if (result.residue <= root) {
    result.below = result.residue + ((root - result.residue) / h) * h;
    if (h > UINT64_MAX - result.below)
      return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary candidate outside uint64");
    result.above = result.below + h;
  } else {
    result.above = result.residue;
  }
  if (result.below) result.below_error = dm_u128_word(N - result.below * result.below);
  result.above_error = dm_u128_sub(dm_u128_product(result.above, result.above), dm_u128_word(N));
  result.chosen = result.below && dm_u128_cmp(result.below_error, result.above_error) <= 0 ? result.below : result.above;
  *out = result;
  return DATAMUNGE_OK;
}

typedef struct ck_sink {
  datamunge_algorithms_ChakravalaTrace* t;
  size_t cap;
} ck_sink;

static datamunge_status ck_solve(uint64_t N, size_t max_steps, ck_sink* trace, datamunge_algorithms_PellSolution* res) {
  const uint64_t root = datamunge_algorithms_integer_sqrt_u64(N);
  ck_state state;
  const ck_int zero = dm_i128_word(0), one = dm_i128_word(1);
  state.a = datamunge_algorithms_int128_from_bits(dm_u128_word(root));
  state.b = one;
  state.k = dm_i128_neg(datamunge_algorithms_int128_from_bits(dm_u128_word(N - root * root)));
  if (trace) {
    trace->t->N = N;
    trace->t->initial = state;
  }
  datamunge_algorithms_PellSolution sol;
  memset(&sol, 0, sizeof sol);
  if (dm_i128_cmp(state.k, zero) == 0) {
    *res = sol;
    return DATAMUNGE_OK;
  }
  size_t count = 0;
  while (dm_i128_cmp(state.k, one) != 0) {
    if (count == max_steps) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "chakravala: cyclic update budget exhausted");
    ck_choice choice = {0};
    DATAMUNGE_TRY(ck_choose(N, root, &state, &choice));
    ck_int a = zero, b = zero;
    DATAMUNGE_TRY(ck_scaled_sum(state.a, choice.chosen, state.b, N, choice.modulus, &a));
    DATAMUNGE_TRY(ck_scaled_sum(state.a, 1, state.b, choice.chosen, choice.modulus, &b));
    const ck_wide square = dm_u128_product(choice.chosen, choice.chosen);
    const ck_wide wide_n = dm_u128_word(N);
    const bool below = dm_u128_cmp(square, wide_n) < 0;
    const ck_wide difference = below ? dm_u128_sub(wide_n, square) : dm_u128_sub(square, wide_n);
    ck_wide remainder;
    const ck_wide norm = dm_u128_divrem(difference, dm_u128_word(choice.modulus), &remainder);
    if (dm_u128_cmp(remainder, dm_u128_word(0)) != 0)
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: inexact norm reduction");
    if (datamunge_algorithms_uint128_high(norm))
      return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary norm outside uint64");
    const bool negative = below != dm_i128_negative(state.k);
    ck_state next;
    next.a = a;
    next.b = b;
    next.k = negative ? dm_i128_neg(datamunge_algorithms_int128_from_bits(norm)) : datamunge_algorithms_int128_from_bits(norm);
    if (trace) {
      datamunge_algorithms_ChakravalaTrace* t = trace->t;
      if (t->step_count == trace->cap) {
        const size_t grow = trace->cap ? trace->cap * 2 : 16;
        datamunge_algorithms_ChakravalaStep* p =
            (datamunge_algorithms_ChakravalaStep*)datamunge_realloc(t->steps, grow * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "chakravala_trace: out of memory");
        t->steps = p;
        trace->cap = grow;
      }
      t->steps[t->step_count].before = state;
      t->steps[t->step_count].choice = choice;
      t->steps[t->step_count].after = next;
      ++t->step_count;
    }
    state = next;
    ++count;
  }
  sol.x = state.a;
  sol.y = state.b;
  sol.found = true;
  *res = sol;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chakravala(uint64_t N, datamunge_algorithms_PellSolution* out) {
  return ck_solve(N, 100000, NULL, out);
}

datamunge_status datamunge_algorithms_chakravala_trace(uint64_t N, size_t max_steps,
                                                       datamunge_algorithms_ChakravalaTrace* out) {
  datamunge_algorithms_ChakravalaTrace t;
  memset(&t, 0, sizeof t);
  ck_sink sink = {&t, 0};
  const datamunge_status st = ck_solve(N, max_steps, &sink, &t.solution);
  if (st != DATAMUNGE_OK) {
    datamunge_free(t.steps);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

bool datamunge_algorithms_pell_is_solution(uint64_t N, const datamunge_algorithms_PellSolution* solution) {
  if (!solution || !solution->found || N < 2 || dm_i128_cmp(solution->x, dm_i128_word(1)) <= 0 ||
      dm_i128_cmp(solution->y, dm_i128_word(0)) <= 0) return false;
  const ck_wide x = datamunge_algorithms_int128_bits(solution->x);
  const ck_wide y = datamunge_algorithms_int128_bits(solution->y);
  const ck_wide one = dm_u128_word(1);
  ck_wide left[2] = {dm_u128_sub(x, one), dm_u128_add(x, one)};
  ck_wide right[3] = {dm_u128_word(N), y, y};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) {
      const ck_wide factor = ck_gcd(left[i], right[j]);
      left[i] = dm_u128_div(left[i], factor);
      right[j] = dm_u128_div(right[j], factor);
    }
  for (int i = 0; i < 2; ++i)
    if (dm_u128_cmp(left[i], one) != 0) return false;
  for (int j = 0; j < 3; ++j)
    if (dm_u128_cmp(right[j], one) != 0) return false;
  return true;
}
