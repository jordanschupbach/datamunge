/* Bounded floating-decision LLL with checked exact integer row operations. */
#include <datamunge/algorithms/lll.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_LLLAnalysis Analysis;
typedef datamunge_algorithms_LLLTrace Trace;
typedef datamunge_algorithms_LLLWork Work;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL count geometry"), DATAMUNGE_LENGTH_ERROR;
  *count += amount;
  return DATAMUNGE_OK;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL complete matrix geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status check_finite(double x, double* out) {
  if (!isfinite(x))
    return (void)datamunge_error(DATAMUNGE_OVERFLOW, "LLL floating arithmetic range"), DATAMUNGE_OVERFLOW;
  *out = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lll_validate(size_t n, size_t d, double delta, size_t max_steps) {
  if (!isfinite(delta) || delta <= .25 || delta >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLL delta strictly in(.25,1)");
  if (max_steps == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL outer-step geometry");
  if (!n) return DATAMUNGE_OK;
  if (!d || n > d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LLL nonempty independent-row shape required");
  size_t nd = 0, nn = 0;
  DATAMUNGE_TRY(product(n, d, &nd));
  DATAMUNGE_TRY(product(n, n, &nn));
  if (nd > (size_t)PTRDIFF_MAX / sizeof(double) || nn > (size_t)PTRDIFF_MAX / sizeof(long long))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL complete matrix container geometry");
  return DATAMUNGE_OK;
}

typedef struct gs_state {
  double* original;   /* n x d */
  double* orthogonal; /* n x d */
  double* mu;         /* n x n */
  double* norms;      /* n */
} gs_state;

static datamunge_status dot(const double* a, const double* b, size_t d, Work* work, double* out) {
  double sum = 0;
  for (size_t i = 0; i < d; ++i) {
    double term = 0;
    DATAMUNGE_TRY(check_finite(a[i] * b[i], &term));
    DATAMUNGE_TRY(check_finite(sum + term, &sum));
    DATAMUNGE_TRY(add(&work->dot_terms, 1));
  }
  *out = sum;
  return DATAMUNGE_OK;
}

static datamunge_status gram_schmidt(const long long* basis, size_t n, size_t d, Work* work, gs_state* gs) {
  DATAMUNGE_TRY(add(&work->gram_schmidt_runs, 1));
  for (size_t k = 0; k < n * d; ++k) gs->original[k] = gs->orthogonal[k] = (double)basis[k];
  memset(gs->mu, 0, n * n * sizeof(double));
  for (size_t i = 0; i < n; ++i) {
    double* oi = gs->orthogonal + i * d;
    for (size_t j = 0; j < i; ++j) {
      const double* oj = gs->orthogonal + j * d;
      double dp = 0;
      DATAMUNGE_TRY(dot(gs->original + i * d, oj, d, work, &dp));
      double m = 0;
      DATAMUNGE_TRY(check_finite(dp / gs->norms[j], &m));
      gs->mu[i * n + j] = m;
      for (size_t k = 0; k < d; ++k) {
        double t = 0;
        DATAMUNGE_TRY(check_finite(m * oj[k], &t));
        DATAMUNGE_TRY(check_finite(oi[k] - t, &oi[k]));
        DATAMUNGE_TRY(add(&work->orthogonal_updates, 1));
      }
    }
    DATAMUNGE_TRY(dot(oi, oi, d, work, &gs->norms[i]));
    if (gs->norms[i] == 0)
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LLL zero computed GS norm; possible dependence/numerical breakdown");
  }
  return DATAMUNGE_OK;
}

static datamunge_status multiplier(double mu, long long* out) {
  double m = 0;
  DATAMUNGE_TRY(check_finite(mu, &m));
  const double rounded = round(m);
  if (rounded < -0x1p63 || rounded >= 0x1p63)
    return datamunge_error(DATAMUNGE_OVERFLOW, "LLL rounded integer multiplier range");
  *out = (long long)rounded;
  return DATAMUNGE_OK;
}

/* Exact target - q * source in 128-bit two's complement; fails unless it fits in 64 bits. */
static datamunge_status exact_subtract(long long target, long long source, long long q, long long* out) {
  uint64_t lo = 0;
  uint64_t hi = datamunge_mul64((uint64_t)q, (uint64_t)source, &lo);
  if (q < 0) hi -= (uint64_t)source;
  if (source < 0) hi -= (uint64_t)q;
  const uint64_t tl = (uint64_t)target, th = target < 0 ? UINT64_MAX : 0;
  const uint64_t rl = tl - lo, rh = th - hi - (tl < lo);
  if (rh != ((rl >> 63) ? UINT64_MAX : 0))
    return datamunge_error(DATAMUNGE_OVERFLOW, "LLL exact basis/transform coordinate range");
  *out = (long long)rl; /* two's complement */
  return DATAMUNGE_OK;
}

static datamunge_status subtract(const long long* target, const long long* source, size_t len, long long q,
                                 long long* out) {
  for (size_t i = 0; i < len; ++i) DATAMUNGE_TRY(exact_subtract(target[i], source[i], q, &out[i]));
  return DATAMUNGE_OK;
}

typedef struct capture {
  Trace* trace;
  size_t cap;
  size_t state_cap, event_cap;
} capture;

static datamunge_status admit(capture* c, size_t amount) {
  Trace* t = c->trace;
  if (!t) return DATAMUNGE_OK;
  if (c->cap && (t->captured_entries > c->cap || amount > c->cap - t->captured_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL actual capture quota");
  return add(&t->captured_entries, amount);
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static void* dup_bytes(const void* p, size_t bytes) {
  void* out = datamunge_alloc(bytes ? bytes : 1);
  if (out && bytes) memcpy(out, p, bytes);
  return out;
}

static datamunge_status record_state(capture* c, const Analysis* a, const gs_state* gs) {
  if (!c->trace) return DATAMUNGE_OK;
  const size_t n = a->rows, d = a->cols;
  size_t records = 1, nd = 0, nn = 0, t2 = 0;
  DATAMUNGE_TRY(product(n, d, &nd));
  DATAMUNGE_TRY(product(2, nd, &t2));
  DATAMUNGE_TRY(add(&records, t2));
  DATAMUNGE_TRY(product(n, n, &nn));
  DATAMUNGE_TRY(product(2, nn, &t2));
  DATAMUNGE_TRY(add(&records, t2));
  DATAMUNGE_TRY(add(&records, n));
  DATAMUNGE_TRY(admit(c, records));
  Trace* t = c->trace;
  DATAMUNGE_TRY(reserve((void**)&t->states, &c->state_cap, t->state_count + 1, sizeof *t->states));
  datamunge_algorithms_LLLState* s = &t->states[t->state_count++];
  s->basis = (long long*)dup_bytes(a->basis, nd * sizeof(long long));
  s->transform = (long long*)dup_bytes(a->transform, nn * sizeof(long long));
  s->orthogonal = (double*)dup_bytes(gs->orthogonal, nd * sizeof(double));
  s->mu = (double*)dup_bytes(gs->mu, nn * sizeof(double));
  s->squared_norms = (double*)dup_bytes(gs->norms, n * sizeof(double));
  if (!s->basis || !s->transform || !s->orthogonal || !s->mu || !s->squared_norms) return no_memory();
  return DATAMUNGE_OK;
}

static datamunge_status record_event(capture* c, datamunge_algorithms_LLLEvent e) {
  Trace* t = c->trace;
  if (!t) return DATAMUNGE_OK;
  DATAMUNGE_TRY(admit(c, 1));
  e.state = t->state_count - 1;
  DATAMUNGE_TRY(reserve((void**)&t->events, &c->event_cap, t->event_count + 1, sizeof *t->events));
  t->events[t->event_count++] = e;
  return DATAMUNGE_OK;
}

static datamunge_status row_norms(const long long* basis, size_t n, size_t d, Work* work, long double* out) {
  for (size_t i = 0; i < n; ++i) {
    long double sum = 0;
    for (size_t k = 0; k < d; ++k) {
      const long long x = basis[i * d + k];
      sum += (long double)x * x;
      DATAMUNGE_TRY(add(&work->row_norm_terms, 1));
    }
    out[i] = sum;
  }
  return DATAMUNGE_OK;
}

static datamunge_status lovasz_right(const gs_state* gs, size_t n, size_t k, double delta, double* out) {
  const double m = gs->mu[k * n + k - 1];
  double sq = 0, diff = 0;
  DATAMUNGE_TRY(check_finite(m * m, &sq));
  DATAMUNGE_TRY(check_finite(delta - sq, &diff));
  return check_finite(diff * gs->norms[k - 1], out);
}

static void swap_rows(long long* m, size_t width, size_t a, size_t b) {
  for (size_t k = 0; k < width; ++k) {
    const long long t = m[a * width + k];
    m[a * width + k] = m[b * width + k];
    m[b * width + k] = t;
  }
}

static datamunge_status run(const long long* original, size_t n, size_t d, double delta, size_t max_steps, capture* c,
                            Analysis* out, gs_state* gs, long long* scratch) {
  Work* work = &out->work;
  for (size_t i = 0; i < n; ++i) out->transform[i * n + i] = 1;
  if (n) memcpy(out->basis, original, n * d * sizeof(long long));
  DATAMUNGE_TRY(row_norms(original, n, d, work, out->initial_squared_norms));
  if (!n) return DATAMUNGE_OK;
  DATAMUNGE_TRY(gram_schmidt(out->basis, n, d, work, gs));
  DATAMUNGE_TRY(record_state(c, out, gs));
  size_t k = 1;
  while (k < n && work->outer_steps < max_steps) {
    for (size_t j = k; j-- > 0;) {
      const double projection = gs->mu[k * n + j];
      if (fabs(projection) > .5) {
        long long q = 0;
        DATAMUNGE_TRY(multiplier(projection, &q));
        DATAMUNGE_TRY(subtract(out->basis + k * d, out->basis + j * d, d, q, scratch));
        DATAMUNGE_TRY(subtract(out->transform + k * n, out->transform + j * n, n, q, scratch + d));
        memcpy(out->basis + k * d, scratch, d * sizeof(long long));
        memcpy(out->transform + k * n, scratch + d, n * sizeof(long long));
        DATAMUNGE_TRY(add(&work->size_reductions, 1));
        DATAMUNGE_TRY(add(&work->basis_updates, d));
        DATAMUNGE_TRY(add(&work->transform_updates, n));
        DATAMUNGE_TRY(gram_schmidt(out->basis, n, d, work, gs));
        DATAMUNGE_TRY(record_state(c, out, gs));
        datamunge_algorithms_LLLEvent e = {DATAMUNGE_ALGORITHMS_LLL_SIZE_REDUCE, k, j, q, projection, 0, 0, false, 0};
        DATAMUNGE_TRY(record_event(c, e));
      }
      if (j == 0) break;
    }
    const double lhs = gs->norms[k];
    double rhs = 0;
    DATAMUNGE_TRY(lovasz_right(gs, n, k, delta, &rhs));
    const bool passed = lhs >= rhs;
    DATAMUNGE_TRY(add(&work->lovasz_tests, 1));
    datamunge_algorithms_LLLEvent e = {DATAMUNGE_ALGORITHMS_LLL_LOVASZ, k, k - 1, 0, gs->mu[k * n + k - 1], lhs, rhs,
                                       passed, 0};
    DATAMUNGE_TRY(record_event(c, e));
    if (passed) {
      ++k;
    } else {
      swap_rows(out->basis, d, k, k - 1);
      swap_rows(out->transform, n, k, k - 1);
      DATAMUNGE_TRY(add(&work->swaps, 1));
      DATAMUNGE_TRY(gram_schmidt(out->basis, n, d, work, gs));
      DATAMUNGE_TRY(record_state(c, out, gs));
      datamunge_algorithms_LLLEvent sw = {DATAMUNGE_ALGORITHMS_LLL_SWAP, k, k - 1, 0, 0, 0, 0, false, 0};
      DATAMUNGE_TRY(record_event(c, sw));
      k = k > 1 ? k - 1 : 1;
    }
    DATAMUNGE_TRY(add(&work->outer_steps, 1));
  }
  out->stop = k < n ? DATAMUNGE_ALGORITHMS_LLL_STEP_LIMIT : DATAMUNGE_ALGORITHMS_LLL_COMPLETED;
  memcpy(out->mu, gs->mu, n * n * sizeof(double));
  memcpy(out->orthogonal_squared_norms, gs->norms, n * sizeof(double));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < i; ++j)
      if (fabs(gs->mu[i * n + j]) > .5) out->observed_size_reduced = false;
    if (i) {
      double r = 0;
      DATAMUNGE_TRY(lovasz_right(gs, n, i, delta, &r));
      if (gs->norms[i] < r) out->observed_lovasz = false;
    }
  }
  return row_norms(out->basis, n, d, work, out->final_squared_norms);
}

static datamunge_status produce(const long long* basis, size_t n, size_t d, double delta, size_t max_steps,
                                Trace* trace, size_t cap, Analysis* out) {
  DATAMUNGE_TRY(datamunge_algorithms_lll_validate(n, d, delta, max_steps));
  if (!n) d = 0;
  capture c = {trace, cap, 0, 0};
  if (trace) {
    trace->delta = delta;
    DATAMUNGE_TRY(admit(&c, n * d));
    trace->original = (long long*)dup_bytes(basis, n * d * sizeof(long long));
    if (!trace->original) return no_memory();
  }
  out->rows = n;
  out->cols = d;
  out->stop = DATAMUNGE_ALGORITHMS_LLL_COMPLETED;
  out->observed_size_reduced = true;
  out->observed_lovasz = true;
  const size_t nd = n * d, nn = n * n;
  out->basis = (long long*)datamunge_alloc(nd ? nd * sizeof(long long) : 1);
  out->transform = (long long*)datamunge_calloc(nn ? nn : 1, sizeof(long long));
  out->initial_squared_norms = (long double*)datamunge_alloc(n ? n * sizeof(long double) : 1);
  out->final_squared_norms = (long double*)datamunge_alloc(n ? n * sizeof(long double) : 1);
  if (!out->basis || !out->transform || !out->initial_squared_norms || !out->final_squared_norms) return no_memory();
  if (n) {
    out->mu = (double*)datamunge_alloc(nn * sizeof(double));
    out->orthogonal_squared_norms = (double*)datamunge_alloc(n * sizeof(double));
    if (!out->mu || !out->orthogonal_squared_norms) return no_memory();
  }
  gs_state gs;
  gs.original = (double*)datamunge_alloc((2 * nd + nn + n + 1) * sizeof(double));
  long long* scratch = (long long*)datamunge_alloc((d + n + 1) * sizeof(long long));
  datamunge_status st = DATAMUNGE_OK;
  if (!gs.original || !scratch) {
    st = no_memory();
  } else {
    gs.orthogonal = gs.original + nd;
    gs.mu = gs.orthogonal + nd;
    gs.norms = gs.mu + nn;
    st = run(basis, n, d, delta, max_steps, &c, out, &gs, scratch);
  }
  datamunge_free(gs.original);
  datamunge_free(scratch);
  return st;
}

void datamunge_algorithms_LLLAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_free(p->basis);
  datamunge_free(p->transform);
  datamunge_free(p->mu);
  datamunge_free(p->orthogonal_squared_norms);
  datamunge_free(p->initial_squared_norms);
  datamunge_free(p->final_squared_norms);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LLLTrace_free(Trace* p) {
  if (!p) return;
  datamunge_free(p->original);
  for (size_t k = 0; k < p->state_count; ++k) {
    datamunge_free(p->states[k].basis);
    datamunge_free(p->states[k].transform);
    datamunge_free(p->states[k].orthogonal);
    datamunge_free(p->states[k].mu);
    datamunge_free(p->states[k].squared_norms);
  }
  datamunge_free(p->states);
  datamunge_free(p->events);
  datamunge_algorithms_LLLAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_lll_analyze(const long long* basis, size_t rows, size_t cols, double delta,
                                                  size_t max_steps, Analysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(basis, rows, cols, delta, max_steps, NULL, 0, out);
  if (st) datamunge_algorithms_LLLAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lll_trace(const long long* basis, size_t rows, size_t cols, double delta,
                                                size_t max_steps, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(basis, rows, cols, delta, max_steps, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LLLTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lll_reduce(const long long* basis, size_t rows, size_t cols, double delta,
                                                 long long* out) {
  Analysis a;
  DATAMUNGE_TRY(datamunge_algorithms_lll_analyze(basis, rows, cols, delta, 100000, &a));
  datamunge_status st = DATAMUNGE_OK;
  if (a.stop == DATAMUNGE_ALGORITHMS_LLL_STEP_LIMIT)
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "LLL default outer-step budget exhausted");
  else if (a.rows)
    memcpy(out, a.basis, a.rows * a.cols * sizeof(long long));
  datamunge_algorithms_LLLAnalysis_free(&a);
  return st;
}
