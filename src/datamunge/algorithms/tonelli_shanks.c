/** @file tonelli_shanks.c
 *  @brief Prime-validated Tonelli-Shanks with counted products (see tonelli_shanks.h). */
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/tonelli_shanks.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../base/platform/int128.h"

/** @brief Kernel state. */
typedef struct State {
  uint64_t p;                                       /**< Validated prime. */
  const datamunge_algorithms_TonelliOptions* options; /**< Limits. */
  datamunge_algorithms_TonelliRun* run;             /**< Output under construction. */
  size_t retained;                                  /**< Retained history units. */
  size_t candidate_cap, step_cap, square_cap;       /**< Allocated capacities. */
} State;

static datamunge_status mul(State* s, uint64_t a, uint64_t b, uint64_t* out) {
  if (s->run->products == SIZE_MAX || (s->options->max_products && s->run->products >= s->options->max_products))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tonelli products");
  ++s->run->products;
  *out = datamunge_mulmod64(a, b, s->p);
  return DATAMUNGE_OK;
}

static datamunge_status power(State* s, uint64_t a, uint64_t e, uint64_t* out) {
  uint64_t r = 1 % s->p;
  a %= s->p;
  while (e) {
    if (e & 1) DATAMUNGE_TRY(mul(s, r, a, &r));
    DATAMUNGE_TRY(mul(s, a, a, &a));
    e >>= 1;
  }
  *out = r;
  return DATAMUNGE_OK;
}

static datamunge_status retain(State* s, size_t n) {
  const size_t cap = s->options->max_history_values;
  if (s->retained > SIZE_MAX - n || (cap && (s->retained > cap || n > cap - s->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tonelli history");
  s->retained += n;
  return DATAMUNGE_OK;
}

/** @brief Ensures room for one more element of size @p elem. */
static datamunge_status reserve(void** data, size_t count, size_t* cap, size_t elem) {
  if (count < *cap) return DATAMUNGE_OK;
  const size_t grown = *cap ? *cap * 2 : 8;
  if (grown > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* q = datamunge_realloc(*data, grown * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = q;
  *cap = grown;
  return DATAMUNGE_OK;
}

static datamunge_status push_square(State* s, uint64_t v) {
  datamunge_algorithms_TonelliRun* r = s->run;
  DATAMUNGE_TRY(reserve((void**)&r->squares, r->square_count, &s->square_cap, sizeof(uint64_t)));
  r->squares[r->square_count++] = v;
  return DATAMUNGE_OK;
}

static void finish(datamunge_algorithms_TonelliRun* r, uint64_t p, uint64_t root) {
  const uint64_t other = p - root;
  r->result.exists = true;
  r->result.root = other < root ? other : root;
}

static datamunge_status execute(uint64_t n, uint64_t p, const datamunge_algorithms_TonelliOptions* o, bool capture,
                                datamunge_algorithms_TonelliRun* r) {
  if (!datamunge_algorithms_is_probable_prime(p)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tonelli prime modulus required");
  r->reduced = n % p;
  n = r->reduced;
  State s;
  memset(&s, 0, sizeof s);
  s.p = p;
  s.options = o;
  s.run = r;
  if (!n) {
    r->result.exists = true;
    r->result.root = 0;
    return DATAMUNGE_OK;
  }
  if (p == 2) {
    r->result.exists = true;
    r->result.root = n;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(power(&s, n, (p - 1) / 2, &r->euler));
  if (r->euler != 1) return DATAMUNGE_OK;
  if (p % 4 == 3) {
    uint64_t root;
    DATAMUNGE_TRY(power(&s, n, (p + 1) / 4, &root));
    finish(r, p, root);
    return DATAMUNGE_OK;
  }
  uint64_t Q = p - 1, S = 0;
  while (!(Q & 1)) {
    Q >>= 1;
    ++S;
  }
  r->odd_part = Q;
  r->twos = S;
  uint64_t z = 2;
  for (;; ++z) {
    if (r->nonresidue_tests == SIZE_MAX || (o->max_nonresidue_tests && r->nonresidue_tests >= o->max_nonresidue_tests))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tonelli auxiliary search");
    ++r->nonresidue_tests;
    uint64_t e;
    DATAMUNGE_TRY(power(&s, z, (p - 1) / 2, &e));
    if (capture) {
      DATAMUNGE_TRY(retain(&s, 1));
      DATAMUNGE_TRY(reserve((void**)&r->candidates, r->candidate_count, &s.candidate_cap,
                            sizeof(datamunge_algorithms_TonelliCandidate)));
      r->candidates[r->candidate_count].candidate = z;
      r->candidates[r->candidate_count].euler = e;
      ++r->candidate_count;
    }
    if (e == p - 1) break;
  }
  r->nonresidue = z;
  uint64_t M = S, c, t, R;
  DATAMUNGE_TRY(power(&s, z, Q, &c));
  DATAMUNGE_TRY(power(&s, n, Q, &t));
  DATAMUNGE_TRY(power(&s, n, (Q + 1) / 2, &R));
  while (t != 1) {
    uint64_t i = 0, tt = t;
    const size_t square_begin = r->square_count;
    if (capture) DATAMUNGE_TRY(push_square(&s, tt));
    while (tt != 1) {
      DATAMUNGE_TRY(mul(&s, tt, tt, &tt));
      ++i;
      if (capture) DATAMUNGE_TRY(push_square(&s, tt));
      if (i >= M) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tonelli refinement invariant");
    }
    uint64_t b = c;
    for (uint64_t j = 0; j + 1 < M - i; ++j) DATAMUNGE_TRY(mul(&s, b, b, &b));
    const uint64_t oldM = M;
    M = i;
    DATAMUNGE_TRY(mul(&s, b, b, &c));
    DATAMUNGE_TRY(mul(&s, t, c, &t));
    DATAMUNGE_TRY(mul(&s, R, b, &R));
    ++r->refinements;
    if (capture) {
      const size_t squares = r->square_count - square_begin;
      DATAMUNGE_TRY(retain(&s, 1 + squares));
      DATAMUNGE_TRY(reserve((void**)&r->steps, r->step_count, &s.step_cap, sizeof(datamunge_algorithms_TonelliStep)));
      datamunge_algorithms_TonelliStep* step = &r->steps[r->step_count++];
      step->M_before = oldM;
      step->i = i;
      step->square_begin = square_begin;
      step->square_count = squares;
      step->b = b;
      step->c_after = c;
      step->t_after = t;
      step->root_after = R;
    }
  }
  finish(r, p, R);
  return DATAMUNGE_OK;
}

datamunge_algorithms_TonelliOptions datamunge_algorithms_TonelliOptions_default(void) {
  datamunge_algorithms_TonelliOptions o;
  o.max_nonresidue_tests = 1000000;
  o.max_products = 100000000;
  o.max_history_values = 1000000;
  return o;
}

void datamunge_algorithms_TonelliRun_free(datamunge_algorithms_TonelliRun* run) {
  if (!run) return;
  datamunge_free(run->candidates);
  datamunge_free(run->steps);
  datamunge_free(run->squares);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_tonelli_shanks_run(uint64_t n, uint64_t p,
                                                         const datamunge_algorithms_TonelliOptions* options,
                                                         bool capture, datamunge_algorithms_TonelliRun* out) {
  const datamunge_algorithms_TonelliOptions defaults = datamunge_algorithms_TonelliOptions_default();
  datamunge_algorithms_TonelliRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = execute(n, p, options ? options : &defaults, capture, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_TonelliRun_free(&r);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
