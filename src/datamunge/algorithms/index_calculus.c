/** @file index_calculus.c
 *  @brief Bounded index-calculus relation collection, prime-power linear algebra and target
 *         search (C port of index_calculus.cpp).
 */
#include <datamunge/algorithms/index_calculus.h>
#include <datamunge/algorithms/miller_rabin.h>
#include <datamunge/algorithms/pollard_rho.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>
#include "../base/platform/int128.h"

typedef uint64_t u64;
typedef datamunge_algorithms_IndexCalculusTable ic_table;
typedef datamunge_algorithms_IndexCalculusPreparationTrace ic_trace;
typedef datamunge_algorithms_IndexCalculusWork ic_work;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus count");
  ++*value;
  return DATAMUNGE_OK;
}

static u64 multiply(u64 a, u64 b, u64 m) { return datamunge_mulmod64(a, b, m); }

static u64 add(u64 a, u64 b, u64 m) {
  a %= m;
  b %= m;
  return a >= m - b ? a - (m - b) : a + b;
}

static u64 subtract(u64 a, u64 b, u64 m) { return a >= b ? a - b : m - (b - a); }

static u64 power(u64 a, u64 e, u64 m) {
  u64 r = 1 % m;
  a %= m;
  while (e) {
    if (e & 1) r = multiply(r, a, m);
    a = multiply(a, a, m);
    e >>= 1;
  }
  return r;
}

static u64 xorshift(u64* state) {
  u64 s = *state;
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  *state = s;
  return s;
}

datamunge_algorithms_IndexCalculusOptions datamunge_algorithms_IndexCalculusOptions_default(void) {
  const datamunge_algorithms_IndexCalculusOptions o = {0, 4000000, 20, 1000000, 1000000, 1000000};
  return o;
}

void datamunge_algorithms_IndexCalculusTable_free(ic_table* t) {
  if (!t) return;
  datamunge_free(t->order_factors);
  datamunge_free(t->factor_base);
  datamunge_free(t->logarithms);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_IndexCalculusPreparationTrace_free(ic_trace* t) {
  if (!t) return;
  datamunge_algorithms_IndexCalculusTable_free(&t->table);
  for (size_t i = 0; i < t->relation_count; ++i) datamunge_free(t->relations[i].powers);
  for (size_t i = 0; i < t->stage_count; ++i) datamunge_free(t->stages[i].solution);
  datamunge_free(t->relations);
  datamunge_free(t->stages);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_IndexCalculusQuery_free(datamunge_algorithms_IndexCalculusQuery* q) {
  if (!q) return;
  datamunge_free(q->powers);
  memset(q, 0, sizeof *q);
}

static datamunge_status generator(u64 g, u64 p, const u64* factors, size_t n) {
  u64 previous = 0;
  for (size_t i = 0; i < n; ++i) {
    const u64 q = factors[i];
    if (q == previous) continue;
    previous = q;
    if (power(g, (p - 1) / q, p) == 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index calculus requires a primitive generator");
  }
  return DATAMUNGE_OK;
}

/* Validates p and g (normalized in place); *factors receives the factors of p - 1. */
static datamunge_status group(u64* g, u64 p, u64** factors, size_t* count) {
  *factors = NULL;
  *count = 0;
  if (!datamunge_algorithms_is_probable_prime(p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index calculus prime modulus required");
  *g %= p;
  if (!*g) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index calculus nonzero generator required");
  const datamunge_algorithms_RhoFactorOptions o = datamunge_algorithms_RhoFactorOptions_default();
  datamunge_algorithms_FactorizationTrace f;
  memset(&f, 0, sizeof f);
  DATAMUNGE_TRY(datamunge_algorithms_factorize_trace(p - 1, &o, false, &f));
  const datamunge_status st = generator(*g, p, f.factors, f.factor_count);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FactorizationTrace_free(&f);
    return st;
  }
  *factors = f.factors;
  *count = f.factor_count;
  f.factors = NULL;
  f.factor_count = 0;
  datamunge_algorithms_FactorizationTrace_free(&f);
  return DATAMUNGE_OK;
}

static datamunge_status smooth(u64 value, const u64* base, size_t k, u64* exponents, size_t* tests, int* out) {
  for (size_t i = 0; i < k; ++i) {
    exponents[i] = 0;
    for (;;) {
      DATAMUNGE_TRY(increment(tests));
      if (value % base[i]) break;
      value /= base[i];
      ++exponents[i];
    }
  }
  *out = value == 1;
  return DATAMUNGE_OK;
}

/* Reusable working storage of a prime-field solve over rows x k. */
typedef struct field_ws {
  u64* cells;
  u64** rows;
  u64* b;
  size_t* where;
  u64* solution;
} field_ws;

typedef struct field_result {
  size_t rank;
  int consistent;
  int unique; /* solution holds k values */
} field_result;

static datamunge_status field_solve(const u64* a0, const u64* rhs, size_t rows, u64 q, size_t k, ic_work* w,
                                    field_ws* ws, field_result* out) {
  for (size_t r = 0; r < rows; ++r) {
    ws->rows[r] = ws->cells + r * k;
    for (size_t c = 0; c < k; ++c) ws->rows[r][c] = a0[r * k + c] % q;
    ws->b[r] = rhs[r] % q;
  }
  u64** a = ws->rows;
  u64* b = ws->b;
  out->rank = 0;
  out->consistent = 1;
  out->unique = 0;
  for (size_t c = 0; c < k; ++c) ws->where[c] = rows;
  for (size_t col = 0; col < k && out->rank < rows; ++col) {
    size_t selected = out->rank;
    while (selected < rows && !a[selected][col]) ++selected;
    if (selected == rows) continue;
    const size_t R = out->rank;
    u64* tr = a[R];
    a[R] = a[selected];
    a[selected] = tr;
    const u64 tb = b[R];
    b[R] = b[selected];
    b[selected] = tb;
    ws->where[col] = R;
    DATAMUNGE_TRY(increment(&w->field_pivots));
    const u64 inverse = power(a[R][col], q - 2, q);
    for (size_t c = 0; c < k; ++c) a[R][c] = multiply(a[R][c], inverse, q);
    b[R] = multiply(b[R], inverse, q);
    for (size_t r = 0; r < rows; ++r) {
      if (r == R || !a[r][col]) continue;
      DATAMUNGE_TRY(increment(&w->row_eliminations));
      const u64 f = a[r][col];
      for (size_t c = 0; c < k; ++c) a[r][c] = subtract(a[r][c], multiply(f, a[R][c], q), q);
      b[r] = subtract(b[r], multiply(f, b[R], q), q);
    }
    ++out->rank;
  }
  for (size_t r = out->rank; r < rows; ++r) {
    if (!b[r]) continue;
    int zero = 1;
    for (size_t c = 0; c < k && zero; ++c) zero = a[r][c] == 0;
    if (zero) {
      out->consistent = 0;
      return DATAMUNGE_OK;
    }
  }
  if (out->rank == k) {
    for (size_t c = 0; c < k; ++c) ws->solution[c] = b[ws->where[c]];
    out->unique = 1;
  }
  return DATAMUNGE_OK;
}

static datamunge_status admit(const ic_trace* trace, size_t* entries, size_t columns,
                              const datamunge_algorithms_IndexCalculusOptions* o) {
  if (!trace) return DATAMUNGE_OK;
  if (columns == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus history dimension");
  const size_t cost = 1 + columns;
  if (*entries > SIZE_MAX - cost || (o->max_history_entries && cost > o->max_history_entries - *entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus complete history cap");
  *entries += cost;
  return DATAMUNGE_OK;
}

static u64* copy_u64(const u64* v, size_t n) {
  u64* c = (u64*)datamunge_alloc((n ? n : 1) * sizeof(u64));
  if (c && n) memcpy(c, v, n * sizeof(u64));
  return c;
}

typedef struct prep {
  u64* a; /* rows x k */
  u64* b;
  size_t rows, row_cap;
  u64* exponents;
  field_ws ws;
  u64* assembled;
  u64* x;
  u64* residual;
  size_t relation_cap, stage_cap;
} prep;

static void prep_free(prep* s) {
  datamunge_free(s->a);
  datamunge_free(s->b);
  datamunge_free(s->exponents);
  datamunge_free(s->ws.cells);
  datamunge_free(s->ws.rows);
  datamunge_free(s->ws.b);
  datamunge_free(s->ws.where);
  datamunge_free(s->ws.solution);
  datamunge_free(s->assembled);
  datamunge_free(s->x);
  datamunge_free(s->residual);
}

static datamunge_status push_stage(prep* s, ic_trace* trace, u64 q, u64 modulus, size_t rank, const u64* solution,
                                   size_t count) {
  if (!trace) return DATAMUNGE_OK;
  if (trace->stage_count == s->stage_cap) {
    const size_t c = s->stage_cap ? 2 * s->stage_cap : 8;
    datamunge_algorithms_IndexCalculusStage* d =
        (datamunge_algorithms_IndexCalculusStage*)datamunge_realloc(trace->stages, c * sizeof *d);
    if (!d) return oom();
    trace->stages = d;
    s->stage_cap = c;
  }
  u64* sol = NULL;
  if (count && !(sol = copy_u64(solution, count))) return oom();
  datamunge_algorithms_IndexCalculusStage* st = &trace->stages[trace->stage_count++];
  st->prime = q;
  st->modulus = modulus;
  st->rank = rank;
  st->solution = sol;
  st->solution_count = count;
  return DATAMUNGE_OK;
}

static datamunge_status push_relation(prep* s, ic_trace* trace, size_t attempt, u64 exponent, u64 value, size_t k) {
  if (trace->relation_count == s->relation_cap) {
    const size_t c = s->relation_cap ? 2 * s->relation_cap : 16;
    datamunge_algorithms_IndexCalculusRelation* d =
        (datamunge_algorithms_IndexCalculusRelation*)datamunge_realloc(trace->relations, c * sizeof *d);
    if (!d) return oom();
    trace->relations = d;
    s->relation_cap = c;
  }
  u64* powers = copy_u64(s->exponents, k);
  if (!powers) return oom();
  datamunge_algorithms_IndexCalculusRelation* r = &trace->relations[trace->relation_count++];
  r->attempt = attempt;
  r->exponent = exponent;
  r->residue = value;
  r->powers = powers;
  return DATAMUNGE_OK;
}

static datamunge_status sieve(ic_table* t, u64 bound) {
  unsigned char* composite = (unsigned char*)datamunge_calloc((size_t)bound + 1, 1);
  if (!composite) return oom();
  size_t cap = 0;
  for (u64 q = 2; q <= bound; ++q) {
    if (composite[q]) continue;
    if (t->factor_base_count == cap) {
      const size_t c = cap ? 2 * cap : 64;
      u64* d = (u64*)datamunge_realloc(t->factor_base, c * sizeof(u64));
      if (!d) {
        datamunge_free(composite);
        return oom();
      }
      t->factor_base = d;
      cap = c;
    }
    t->factor_base[t->factor_base_count++] = q;
    if (q <= bound / q)
      for (u64 m = q * q;;) {
        composite[m] = 1;
        if (m > bound - q) break;
        m += q;
      }
  }
  datamunge_free(composite);
  return DATAMUNGE_OK;
}

static datamunge_status solve_stages(prep* s, ic_table* t, ic_trace* trace, size_t* history,
                                     const datamunge_algorithms_IndexCalculusOptions* o) {
  const size_t k = t->factor_base_count, rows = s->rows;
  if (!(s->ws.cells = (u64*)datamunge_alloc(rows * k * sizeof(u64))) ||
      !(s->ws.rows = (u64**)datamunge_alloc(rows * sizeof(u64*))) ||
      !(s->ws.b = (u64*)datamunge_alloc(rows * sizeof(u64))) ||
      !(s->ws.where = (size_t*)datamunge_alloc(k * sizeof(size_t))) ||
      !(s->ws.solution = (u64*)datamunge_alloc(k * sizeof(u64))) ||
      !(s->assembled = (u64*)datamunge_calloc(k, sizeof(u64))) || !(s->x = (u64*)datamunge_alloc(k * sizeof(u64))) ||
      !(s->residual = (u64*)datamunge_alloc(rows * sizeof(u64))))
    return oom();
  u64* assembled = s->assembled;
  u64* x = s->x;
  u64 combined = 1;
  const u64* factors = t->order_factors;
  const size_t nf = t->order_factor_count;
  for (size_t first = 0; first < nf;) {
    const u64 q = factors[first];
    size_t last = first;
    while (last < nf && factors[last] == q) ++last;
    u64 modulus = q;
    field_result solved;
    DATAMUNGE_TRY(field_solve(s->a, s->b, rows, q, k, &t->work, &s->ws, &solved));
    DATAMUNGE_TRY(admit(trace, history, k, o));
    DATAMUNGE_TRY(push_stage(s, trace, q, modulus, solved.rank, s->ws.solution, solved.unique ? k : 0));
    if (!solved.consistent) {
      t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED;
      return DATAMUNGE_OK;
    }
    if (solved.rank < k) {
      t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RANK_DEFICIENT;
      return DATAMUNGE_OK;
    }
    memcpy(x, s->ws.solution, k * sizeof(u64));
    for (size_t level = first + 1; level < last; ++level) {
      const u64 next = modulus * q; /* wraps like the original 128-bit product narrowed to 64 bits */
      for (size_t r = 0; r < rows; ++r) {
        u64 lhs = 0;
        for (size_t c = 0; c < k; ++c) lhs = add(lhs, multiply(s->a[r * k + c], x[c], next), next);
        const u64 difference = subtract(s->b[r] % next, lhs, next);
        if (difference % modulus) {
          t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED;
          return DATAMUNGE_OK;
        }
        s->residual[r] = difference / modulus;
      }
      field_result correction;
      DATAMUNGE_TRY(field_solve(s->a, s->residual, rows, q, k, &t->work, &s->ws, &correction));
      if (!correction.consistent || correction.rank < k) {
        t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED;
        return DATAMUNGE_OK;
      }
      for (size_t c = 0; c < k; ++c) x[c] = modulus * s->ws.solution[c] + x[c];
      modulus = next;
      DATAMUNGE_TRY(admit(trace, history, k, o));
      DATAMUNGE_TRY(push_stage(s, trace, q, modulus, correction.rank, x, k));
    }
    const u64 phi = modulus - modulus / q, inverse = power(combined % modulus, phi - 1, modulus);
    for (size_t c = 0; c < k; ++c) {
      const u64 offset = multiply(subtract(x[c], assembled[c] % modulus, modulus), inverse, modulus);
      assembled[c] = combined * offset + assembled[c];
    }
    combined = combined * modulus;
    first = last;
  }
  for (size_t c = 0; c < k; ++c)
    if (power(t->g, assembled[c], t->p) != t->factor_base[c]) {
      t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED;
      return DATAMUNGE_OK;
    }
  t->logarithms = s->assembled;
  t->logarithm_count = k;
  s->assembled = NULL;
  t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY;
  return DATAMUNGE_OK;
}

static datamunge_status prepare_body(prep* s, ic_table* t, u64 seed, const datamunge_algorithms_IndexCalculusOptions* o,
                                     ic_trace* trace) {
  const u64 p = t->p, g = t->g;
  u64 rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
  t->query_state = rng;
  u64 bound = o->factor_base_bound;
  if (!bound) {
    if (p <= 3) bound = 2;
    else {
      const double ln = log((double)p);
      double estimate = 3. * exp(.5 * sqrt(ln * log(ln)));
      estimate = estimate < 30. ? 30. : (4000. < estimate ? 4000. : estimate); /* std::clamp */
      bound = (u64)estimate;
    }
  }
  bound = p - 1 < bound ? p - 1 : bound;
  if (p > 2 && bound < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index calculus factor base bound below two");
  t->bound = bound;
  if (bound >= SIZE_MAX || (o->max_sieve_entries && bound + 1 > o->max_sieve_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus complete sieve cap");
  DATAMUNGE_TRY(sieve(t, bound));
  const size_t k = t->factor_base_count;
  if (!k) {
    t->status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY;
    return DATAMUNGE_OK;
  }
  if (o->relation_surplus > SIZE_MAX - k) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus row count");
  const size_t want = k + o->relation_surplus;
  if (want > SIZE_MAX / k || (o->max_matrix_cells && want * k > o->max_matrix_cells))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index calculus complete matrix cap");
  if (!(s->exponents = (u64*)datamunge_alloc(k * sizeof(u64)))) return oom();
  size_t history = 0;
  for (size_t attempt = 0; attempt < o->relation_attempts && s->rows < want; ++attempt) {
    DATAMUNGE_TRY(increment(&t->work.relation_attempts));
    const u64 exponent = 1 + xorshift(&rng) % (p - 2), value = power(g, exponent, p);
    int ok = 0;
    DATAMUNGE_TRY(smooth(value, t->factor_base, k, s->exponents, &t->work.divisibility_tests, &ok));
    if (!ok) continue;
    DATAMUNGE_TRY(admit(trace, &history, k, o));
    if (trace) DATAMUNGE_TRY(push_relation(s, trace, t->work.relation_attempts, exponent, value, k));
    if (s->rows == s->row_cap) {
      const size_t c = s->row_cap ? 2 * s->row_cap : 32;
      if (c > SIZE_MAX / k / sizeof(u64)) return oom();
      u64* na = (u64*)datamunge_realloc(s->a, c * k * sizeof(u64));
      if (!na) return oom();
      s->a = na;
      u64* nb = (u64*)datamunge_realloc(s->b, c * sizeof(u64));
      if (!nb) return oom();
      s->b = nb;
      s->row_cap = c;
    }
    memcpy(s->a + s->rows * k, s->exponents, k * sizeof(u64));
    s->b[s->rows++] = exponent;
    DATAMUNGE_TRY(increment(&t->work.accepted_relations));
  }
  t->query_state = rng;
  if (s->rows < k) return DATAMUNGE_OK;
  return solve_stages(s, t, trace, &history, o);
}

static datamunge_status prepare(u64 g, u64 p, u64 seed, const datamunge_algorithms_IndexCalculusOptions* options,
                                ic_trace* trace, ic_table* out) {
  memset(out, 0, sizeof *out);
  const datamunge_algorithms_IndexCalculusOptions o =
      options ? *options : datamunge_algorithms_IndexCalculusOptions_default();
  ic_table t;
  memset(&t, 0, sizeof t);
  DATAMUNGE_TRY(group(&g, p, &t.order_factors, &t.order_factor_count));
  t.g = g;
  t.p = p;
  t.status = DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RELATION_LIMIT;
  prep s;
  memset(&s, 0, sizeof s);
  const datamunge_status st = prepare_body(&s, &t, seed, &o, trace);
  prep_free(&s);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_IndexCalculusTable_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_index_calculus_prepare(u64 g, u64 p, u64 seed,
                                                             const datamunge_algorithms_IndexCalculusOptions* options,
                                                             ic_table* out) {
  return prepare(g, p, seed, options, NULL, out);
}

datamunge_status datamunge_algorithms_index_calculus_prepare_trace(
    u64 g, u64 p, u64 seed, const datamunge_algorithms_IndexCalculusOptions* options, ic_trace* out) {
  ic_trace t;
  memset(&t, 0, sizeof t);
  memset(out, 0, sizeof *out);
  const datamunge_status st = prepare(g, p, seed, options, &t, &t.table);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_IndexCalculusPreparationTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status invalid(const char* m) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", m); }

static datamunge_status validate_table(const ic_table* t) {
  const u64 p = t->p, g = t->g;
  if (!datamunge_algorithms_is_probable_prime(p) || !g || g >= p || !t->bound || t->bound >= p ||
      (p > 2 && t->bound < 2))
    return invalid("index calculus malformed table group");
  u64 remaining = p - 1, previous = 0;
  for (size_t i = 0; i < t->order_factor_count; ++i) {
    const u64 q = t->order_factors[i];
    if (q < previous || !datamunge_algorithms_is_probable_prime(q) || remaining % q)
      return invalid("index calculus malformed order factors");
    remaining /= q;
    previous = q;
  }
  if (remaining != 1) return invalid("index calculus incomplete order factors");
  DATAMUNGE_TRY(generator(g, p, t->order_factors, t->order_factor_count));
  previous = 0;
  for (size_t i = 0; i < t->factor_base_count; ++i) {
    const u64 q = t->factor_base[i];
    if (q <= previous || q > t->bound || q >= p || !datamunge_algorithms_is_probable_prime(q))
      return invalid("index calculus malformed factor base");
    previous = q;
  }
  switch (t->status) {
    case DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY:
      if (t->logarithm_count != t->factor_base_count) return invalid("index calculus table log dimensions");
      for (size_t i = 0; i < t->logarithm_count; ++i)
        if (t->logarithms[i] >= p - 1 || power(g, t->logarithms[i], p) != t->factor_base[i])
          return invalid("index calculus unverified table logarithm");
      break;
    case DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RELATION_LIMIT:
    case DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RANK_DEFICIENT:
    case DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_VERIFICATION_FAILED:
      if (t->logarithm_count) return invalid("index calculus failed table has logs");
      break;
    default:
      return invalid("index calculus invalid table status");
  }
  return DATAMUNGE_OK;
}

static datamunge_status query(const ic_table* t, u64 h, size_t attempts, datamunge_algorithms_IndexCalculusQuery* out) {
  if (h == 1) {
    out->result.x = 0;
    out->result.found = true;
    return DATAMUNGE_OK;
  }
  if (h == t->g) {
    out->result.x = 1;
    out->result.found = true;
    return DATAMUNGE_OK;
  }
  if (t->status != DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY) return DATAMUNGE_OK;
  const size_t k = t->factor_base_count;
  u64 rng = t->query_state ? t->query_state : 0x9E3779B97F4A7C15ULL;
  u64* exponents = (u64*)datamunge_alloc((k ? k : 1) * sizeof(u64));
  if (!exponents) return oom();
  const u64 order = t->p - 1;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < attempts; ++i) {
    if ((st = increment(&out->attempts)) != DATAMUNGE_OK) break;
    const u64 shift = xorshift(&rng) % order, value = multiply(h, power(t->g, shift, t->p), t->p);
    int ok = 0;
    if ((st = smooth(value, t->factor_base, k, exponents, &out->divisibility_tests, &ok)) != DATAMUNGE_OK) break;
    if (!ok) continue;
    u64 x = 0;
    for (size_t j = 0; j < k; ++j) x = add(x, multiply(exponents[j], t->logarithms[j], order), order);
    x = subtract(x, shift, order);
    if (power(t->g, x, t->p) == h) {
      out->result.x = x;
      out->result.found = true;
      out->shift = shift;
      out->residue = value;
      if (k) {
        out->powers = exponents;
        out->power_count = k;
        exponents = NULL;
      }
      break;
    }
  }
  datamunge_free(exponents);
  return st;
}

datamunge_status datamunge_algorithms_index_calculus_query(const ic_table* table, u64 h, size_t max_attempts,
                                                           datamunge_algorithms_IndexCalculusQuery* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate_table(table));
  h %= table->p;
  if (!h) return invalid("index calculus nonzero target required");
  datamunge_algorithms_IndexCalculusQuery q;
  memset(&q, 0, sizeof q);
  const datamunge_status st = query(table, h, max_attempts, &q);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_IndexCalculusQuery_free(&q);
    return st;
  }
  *out = q;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_index_calculus(u64 g, u64 h, u64 p, u64 seed,
                                                     datamunge_algorithms_DiscreteLogResult* out) {
  u64* factors = NULL;
  size_t count = 0;
  DATAMUNGE_TRY(group(&g, p, &factors, &count));
  datamunge_free(factors);
  h %= p;
  if (!h) return invalid("index calculus nonzero target required");
  out->x = 0;
  out->found = false;
  if (h == 1) {
    out->found = true;
    return DATAMUNGE_OK;
  }
  if (h == g) {
    out->x = 1;
    out->found = true;
    return DATAMUNGE_OK;
  }
  ic_table t;
  DATAMUNGE_TRY(prepare(g, p, seed, NULL, NULL, &t));
  datamunge_algorithms_IndexCalculusQuery q;
  memset(&q, 0, sizeof q);
  const datamunge_status st = query(&t, h, 4000000, &q);
  datamunge_algorithms_IndexCalculusTable_free(&t);
  if (st == DATAMUNGE_OK) *out = q.result;
  datamunge_algorithms_IndexCalculusQuery_free(&q);
  return st;
}
