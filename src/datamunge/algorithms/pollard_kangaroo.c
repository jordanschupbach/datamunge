/** @file pollard_kangaroo.c
 *  @brief Seeded kangaroos with exact two-word distances (pollard_kangaroo.h). */
#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/pollard_kangaroo.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../base/u64map.h"

typedef datamunge_algorithms_KangarooU128 U128;
typedef datamunge_algorithms_KangarooOptions Options;
typedef datamunge_algorithms_KangarooTrace Trace;

static U128 u128(uint64_t v) {
  U128 r;
  r.high = 0;
  r.low = v;
  return r;
}
static U128 add64(U128 x, uint64_t v) {
  x.low += v;
  if (x.low < v) ++x.high;
  return x;
}
static int ge(U128 x, U128 y) { return x.high != y.high ? x.high > y.high : x.low >= y.low; }
static U128 sub(U128 x, U128 y) {
  U128 r;
  r.low = x.low - y.low;
  r.high = x.high - y.high - (x.low < y.low);
  return r;
}

static uint64_t gcd64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static datamunge_status grow(void** data, size_t* cap, size_t count, size_t size) {
  if (count == *cap) {
    const size_t next = *cap ? *cap * 2 : 32;
    void* p = datamunge_realloc(*data, next * size);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "kangaroo: out of memory");
    *data = p;
    *cap = next;
  }
  return DATAMUNGE_OK;
}

static datamunge_status increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "kangaroo counter range");
  ++*n;
  return DATAMUNGE_OK;
}

typedef struct Ctx {
  uint64_t P;
  Options options;
  int capture;
  size_t records;
  size_t table_cap, jump_cap, collision_cap;
  Trace* t;
} Ctx;

static datamunge_status record(Ctx* c) {
  if (c->records == SIZE_MAX || (c->options.max_trace_records && c->records >= c->options.max_trace_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kangaroo history policy");
  ++c->records;
  return DATAMUNGE_OK;
}

static datamunge_status power(Ctx* c, uint64_t base, uint64_t exponent, uint64_t* out) {
  DATAMUNGE_TRY(increment(&c->t->run.power_calls));
  return datamunge_algorithms_mod_pow(base, exponent, c->P, out);
}

static datamunge_status jump(Ctx* c) {
  datamunge_algorithms_KangarooResult* r = &c->t->run.result;
  if (r->jumps == UINT64_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "kangaroo jump count range");
  if (c->options.max_jumps && r->jumps >= c->options.max_jumps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kangaroo jump policy");
  ++r->jumps;
  return DATAMUNGE_OK;
}

static datamunge_status push_jump(Ctx* c, size_t attempt, bool wild, uint64_t before, uint64_t after, unsigned slot,
                                  uint64_t step, U128 distance, U128 trail) {
  datamunge_algorithms_KangarooJump* j;
  DATAMUNGE_TRY(grow((void**)&c->t->jumps, &c->jump_cap, c->t->jump_count, sizeof(*j)));
  j = &c->t->jumps[c->t->jump_count++];
  j->attempt = attempt;
  j->wild = wild;
  j->before = before;
  j->after = after;
  j->slot = slot;
  j->step = step;
  j->distance_after = distance;
  j->trail_exponent_after = trail;
  return DATAMUNGE_OK;
}

/* One attempt; the trail map and value array are owned by the caller. */
static datamunge_status attempt_walk(Ctx* c, size_t attempt, uint64_t g, uint64_t h, uint64_t a, uint64_t b,
                                     uint64_t seed, uint64_t m, uint64_t N, uint64_t wbound,
                                     datamunge_u64map* trail, U128* vals, size_t* nvals) {
  datamunge_algorithms_KangarooRun* w = &c->t->run;
  uint64_t steps[32], powers[32], state, y, wild, i;
  U128 distance = u128(0), dw = u128(0);
  unsigned j;
  size_t idx;
  int inserted;
  DATAMUNGE_TRY(increment(&w->attempts));
  state = seed + 0x9E3779B97F4A7C15ULL * (uint64_t)(attempt + 1);
  if (!state) state = 0x9E3779B97F4A7C15ULL;
  for (j = 0; j < 32; ++j) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    steps[j] = 1 + state % (2 * m);
    DATAMUNGE_TRY(power(c, g, steps[j], &powers[j]));
    if (c->capture) {
      datamunge_algorithms_KangarooJumpSize* e;
      DATAMUNGE_TRY(record(c));
      DATAMUNGE_TRY(grow((void**)&c->t->table, &c->table_cap, c->t->table_count, sizeof(*e)));
      e = &c->t->table[c->t->table_count++];
      e->attempt = attempt;
      e->index = j;
      e->step = steps[j];
      e->power = powers[j];
    }
  }
  DATAMUNGE_TRY(power(c, g, b, &y));
  DATAMUNGE_TRY(datamunge_u64map_emplace(trail, y, *nvals, &idx, &inserted));
  if (inserted) ++*nvals;
  vals[idx] = u128(b);
  DATAMUNGE_TRY(increment(&w->tame_assignments));
  for (i = 0; i < N; ++i) {
    const uint64_t before = y;
    const unsigned slot = (unsigned)(y % 32);
    U128 value;
    if (c->capture) DATAMUNGE_TRY(record(c));
    DATAMUNGE_TRY(jump(c));
    DATAMUNGE_TRY(datamunge_algorithms_mul_mod(y, powers[slot], c->P, &y));
    distance = add64(distance, steps[slot]);
    DATAMUNGE_TRY(datamunge_u64map_emplace(trail, y, *nvals, &idx, &inserted));
    if (inserted)
      ++*nvals;
    else
      DATAMUNGE_TRY(increment(&w->trail_overwrites));
    value = add64(distance, b);
    vals[idx] = value;
    DATAMUNGE_TRY(increment(&w->tame_assignments));
    if (c->capture) DATAMUNGE_TRY(push_jump(c, attempt, false, before, y, slot, steps[slot], distance, value));
  }
  wild = h;
  for (i = 0; i < wbound; ++i) {
    uint64_t before;
    unsigned slot;
    DATAMUNGE_TRY(increment(&w->wild_lookups));
    if (datamunge_u64map_find(trail, wild, &idx)) {
      bool in = false, verified = false;
      uint64_t candidate = 0;
      const U128 te = vals[idx];
      if (ge(te, dw)) {
        const U128 difference = sub(te, dw);
        if (difference.high == 0 && difference.low >= a && difference.low <= b) {
          uint64_t pw = 0;
          in = true;
          candidate = difference.low;
          DATAMUNGE_TRY(power(c, g, candidate, &pw));
          verified = pw == h;
        }
      }
      if (c->capture) {
        datamunge_algorithms_KangarooCollision* k;
        DATAMUNGE_TRY(record(c));
        DATAMUNGE_TRY(grow((void**)&c->t->collisions, &c->collision_cap, c->t->collision_count, sizeof(*k)));
        k = &c->t->collisions[c->t->collision_count++];
        k->attempt = attempt;
        k->point = wild;
        k->tame_exponent = te;
        k->wild_distance = dw;
        k->in_interval = in;
        k->candidate = candidate;
        k->verified = verified;
      }
      if (verified) {
        w->result.x = candidate;
        w->result.found = true;
        return DATAMUNGE_OK;
      }
    }
    before = wild;
    slot = (unsigned)(wild % 32);
    if (c->capture) DATAMUNGE_TRY(record(c));
    DATAMUNGE_TRY(jump(c));
    DATAMUNGE_TRY(datamunge_algorithms_mul_mod(wild, powers[slot], c->P, &wild));
    dw = add64(dw, steps[slot]);
    if (c->capture) DATAMUNGE_TRY(push_jump(c, attempt, true, before, wild, slot, steps[slot], dw, u128(0)));
  }
  return DATAMUNGE_OK;
}

/* libstdc++ unordered_map<uint64_t, unsigned __int128>::max_size() (48-byte nodes). */
#define TRAIL_MAX ((uint64_t)PTRDIFF_MAX / 48)

static datamunge_status run(uint64_t g, uint64_t h, uint64_t P, uint64_t a, uint64_t b, uint64_t seed,
                            Options options, int capture, Trace* t) {
  Ctx c;
  uint64_t m, N, wbound, pw = 0;
  size_t attempt;
  memset(t, 0, sizeof(*t));
  if (P < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kangaroo modulus must be >=2");
  g %= P;
  h %= P;
  if (gcd64(g, P) != 1 || gcd64(h, P) != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kangaroo requires unit base and target");
  memset(&c, 0, sizeof c);
  c.P = P;
  c.options = options;
  c.capture = capture;
  c.t = t;
  if (b < a) return DATAMUNGE_OK;
  DATAMUNGE_TRY(power(&c, g, a, &pw));
  if (pw == h) {
    t->run.result.x = a;
    t->run.result.found = true;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(power(&c, g, b, &pw));
  if (pw == h) {
    t->run.result.x = b;
    t->run.result.found = true;
    return DATAMUNGE_OK;
  }
  m = datamunge_algorithms_integer_sqrt_u64(b - a);
  if (m < 2) m = 2;
  N = 8 * m + 64;
  wbound = 20 * m + 256;
  for (attempt = 0; attempt < options.max_attempts; ++attempt) {
    datamunge_u64map trail;
    U128* vals;
    size_t nvals = 0;
    datamunge_status st;
    if (options.max_jumps &&
        (t->run.result.jumps > options.max_jumps || N > options.max_jumps - t->run.result.jumps))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kangaroo planned tame phase exceeds remaining jump policy");
    if (N > SIZE_MAX / 2 || 2 * N > TRAIL_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kangaroo trail capacity");
    datamunge_u64map_init(&trail);
    vals = (U128*)datamunge_alloc((size_t)(N + 1) * sizeof(U128));
    if (!vals) return datamunge_error(DATAMUNGE_NO_MEMORY, "kangaroo: out of memory");
    st = attempt_walk(&c, attempt, g, h, a, b, seed, m, N, wbound, &trail, vals, &nvals);
    datamunge_u64map_free(&trail);
    datamunge_free(vals);
    DATAMUNGE_TRY(st);
    if (t->run.result.found) return DATAMUNGE_OK;
  }
  return DATAMUNGE_OK;
}

datamunge_algorithms_KangarooOptions datamunge_algorithms_kangaroo_default_options(void) {
  Options o;
  o.max_jumps = 1000000;
  o.max_trace_records = 1000000;
  o.max_attempts = 8;
  return o;
}

datamunge_status datamunge_algorithms_pollard_kangaroo(uint64_t g, uint64_t h, uint64_t P, uint64_t a, uint64_t b,
                                                       uint64_t seed, datamunge_algorithms_KangarooResult* out) {
  Trace t;
  DATAMUNGE_TRY(run(g, h, P, a, b, seed, datamunge_algorithms_kangaroo_default_options(), 0, &t));
  *out = t.run.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_kangaroo_run(uint64_t g, uint64_t h, uint64_t P, uint64_t a,
                                                           uint64_t b, uint64_t seed, Options options,
                                                           datamunge_algorithms_KangarooRun* out) {
  Trace t;
  DATAMUNGE_TRY(run(g, h, P, a, b, seed, options, 0, &t));
  *out = t.run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_kangaroo_trace(uint64_t g, uint64_t h, uint64_t P, uint64_t a,
                                                             uint64_t b, uint64_t seed, Options options, Trace* out) {
  const datamunge_status st = run(g, h, P, a, b, seed, options, 1, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_KangarooTrace_free(out);
  return st;
}

void datamunge_algorithms_KangarooTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->table);
  datamunge_free(trace->jumps);
  datamunge_free(trace->collisions);
  trace->table = NULL;
  trace->jumps = NULL;
  trace->collisions = NULL;
  trace->table_count = trace->jump_count = trace->collision_count = 0;
}
