/** @file chakravala.c
 *  @brief Checked cyclic composition using quotient/remainder arithmetic and actual provenance.
 */
#include <datamunge/algorithms/chakravala.h>
#include <datamunge/base/alloc.h>

#include <string.h>

typedef datamunge_algorithms_uint128 ck_wide;
typedef datamunge_algorithms_int128 ck_int;
typedef datamunge_algorithms_ChakravalaState ck_state;
typedef datamunge_algorithms_ChakravalaChoice ck_choice;

#define CK_COORDINATE_MAX ((((ck_wide)1) << 127) - 1)
#define CK_RANGE "chakravala: reduced coordinate exceeds signed 128-bit range"

void datamunge_algorithms_ChakravalaTrace_free(datamunge_algorithms_ChakravalaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  trace->steps = NULL;
  trace->step_count = 0;
}

static ck_wide ck_gcd(ck_wide a, ck_wide b) {
  while (b) {
    const ck_wide remainder = a % b;
    a = b;
    b = remainder;
  }
  return a;
}

static datamunge_status ck_inverse(uint64_t value, uint64_t modulus, uint64_t* out) {
  uint64_t left = modulus, right = value;
  ck_int first = 0, second = 1;
  while (right) {
    const uint64_t quotient = left / right, remainder = left % right;
    const ck_int next = first - (ck_int)quotient * second;
    left = right;
    right = remainder;
    first = second;
    second = next;
  }
  if (left != 1) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: nonprimitive congruence");
  first %= modulus;
  if (first < 0) first += modulus;
  *out = (uint64_t)first;
  return DATAMUNGE_OK;
}

static datamunge_status ck_divided_product(ck_wide x, uint64_t multiplier, uint64_t divisor, ck_wide* quotient,
                                           uint64_t* rem) {
  const ck_wide whole = x / divisor, part = x % divisor;
  if (multiplier && whole > CK_COORDINATE_MAX / multiplier) return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  const ck_wide large = whole * multiplier, small = part * multiplier;
  const ck_wide extra = small / divisor;
  if (extra > CK_COORDINATE_MAX - large) return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  *quotient = large + extra;
  *rem = (uint64_t)(small % divisor);
  return DATAMUNGE_OK;
}

static datamunge_status ck_scaled_sum(ck_int a, uint64_t u, ck_int b, uint64_t v, uint64_t divisor, ck_int* out) {
  ck_wide q1 = 0, q2 = 0;
  uint64_t r1 = 0, r2 = 0;
  DATAMUNGE_TRY(ck_divided_product((ck_wide)a, u, divisor, &q1, &r1));
  DATAMUNGE_TRY(ck_divided_product((ck_wide)b, v, divisor, &q2, &r2));
  const ck_wide remainders = (ck_wide)r1 + r2;
  if (remainders % divisor) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: inexact composition");
  if (q2 > CK_COORDINATE_MAX - q1) return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  const ck_wide result = q1 + q2;
  const ck_wide carry = remainders / divisor;
  if (carry > CK_COORDINATE_MAX - result) return datamunge_error(DATAMUNGE_OVERFLOW, CK_RANGE);
  *out = (ck_int)(result + carry);
  return DATAMUNGE_OK;
}

static datamunge_status ck_choose(uint64_t N, uint64_t root, const ck_state* state, ck_choice* out) {
  const ck_wide magnitude = state->k < 0 ? (ck_wide)(-(state->k + 1)) + 1 : (ck_wide)state->k;
  if (!magnitude || magnitude > UINT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary modulus outside uint64");
  ck_choice result;
  memset(&result, 0, sizeof result);
  result.modulus = (uint64_t)magnitude;
  const uint64_t h = result.modulus;
  if (h > 1) {
    const uint64_t a = (uint64_t)((ck_wide)state->a % h);
    const uint64_t b = (uint64_t)((ck_wide)state->b % h);
    uint64_t inv = 0;
    DATAMUNGE_TRY(ck_inverse(b, h, &inv));
    result.residue = (uint64_t)(((ck_wide)((h - a) % h) * inv) % h);
  }
  if (result.residue <= root) {
    result.below = result.residue + ((root - result.residue) / h) * h;
    const ck_wide upper = (ck_wide)result.below + h;
    if (upper > UINT64_MAX)
      return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary candidate outside uint64");
    result.above = (uint64_t)upper;
  } else {
    result.above = result.residue;
  }
  if (result.below) result.below_error = (ck_wide)N - (ck_wide)result.below * result.below;
  result.above_error = (ck_wide)result.above * result.above - N;
  result.chosen = result.below && result.below_error <= result.above_error ? result.below : result.above;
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
  state.a = (ck_int)root;
  state.b = 1;
  state.k = (ck_int)((ck_wide)root * root) - N;
  if (trace) {
    trace->t->N = N;
    trace->t->initial = state;
  }
  datamunge_algorithms_PellSolution sol;
  memset(&sol, 0, sizeof sol);
  if (!state.k) {
    *res = sol;
    return DATAMUNGE_OK;
  }
  size_t count = 0;
  while (state.k != 1) {
    if (count == max_steps) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "chakravala: cyclic update budget exhausted");
    ck_choice choice;
    DATAMUNGE_TRY(ck_choose(N, root, &state, &choice));
    ck_int a = 0, b = 0;
    DATAMUNGE_TRY(ck_scaled_sum(state.a, choice.chosen, state.b, N, choice.modulus, &a));
    DATAMUNGE_TRY(ck_scaled_sum(state.a, 1, state.b, choice.chosen, choice.modulus, &b));
    const ck_wide square = (ck_wide)choice.chosen * choice.chosen;
    const ck_wide difference = square < N ? (ck_wide)N - square : square - N;
    if (difference % choice.modulus) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "chakravala: inexact norm reduction");
    const ck_wide norm = difference / choice.modulus;
    if (norm > UINT64_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "chakravala: auxiliary norm outside uint64");
    const bool negative = (square < N) != (state.k < 0);
    ck_state next;
    next.a = a;
    next.b = b;
    next.k = negative ? -(ck_int)norm : (ck_int)norm;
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
  if (!solution || !solution->found || N < 2 || solution->x <= 1 || solution->y <= 0) return false;
  const ck_wide x = (ck_wide)solution->x, y = (ck_wide)solution->y;
  ck_wide left[2] = {x - 1, x + 1};
  ck_wide right[3] = {N, y, y};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) {
      const ck_wide factor = ck_gcd(left[i], right[j]);
      left[i] /= factor;
      right[j] /= factor;
    }
  for (int i = 0; i < 2; ++i)
    if (left[i] != 1) return false;
  for (int j = 0; j < 3; ++j)
    if (right[j] != 1) return false;
  return true;
}
