/** @file pollard_p_minus_one.c
 *  @brief Factorial powering with checked stage policies (pollard_p_minus_one.h). */
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/pollard_p_minus_one.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_PMinusOneOptions Options;
typedef datamunge_algorithms_PMinusOneTrace Trace;

static uint64_t gcd64(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

datamunge_algorithms_PMinusOneOptions datamunge_algorithms_p_minus_one_default_options(void) {
  Options o;
  o.max_stages = 1000000;
  o.max_trace_records = 1000000;
  return o;
}

static datamunge_status run(uint64_t n, uint64_t bound, Options options, Trace* t, int capture) {
  size_t cap = 0;
  uint64_t a = 2, j;
  datamunge_algorithms_PMinusOneRun* r = &t->run;
  memset(t, 0, sizeof(*t));
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "p-minus-one requires n>=2");
  r->stop = DATAMUNGE_ALGORITHMS_PMINUSONE_BOUND_EXHAUSTED;
  if (n == 2) {
    r->stop = DATAMUNGE_ALGORITHMS_PMINUSONE_SMALL_PRIME;
    return DATAMUNGE_OK;
  }
  if (n % 2 == 0) {
    r->divisor = 2;
    r->stop = DATAMUNGE_ALGORITHMS_PMINUSONE_EVEN_FACTOR;
    return DATAMUNGE_OK;
  }
  for (j = 2; j <= bound; ++j) {
    uint64_t before, g;
    if (r->stages == SIZE_MAX || (options.max_stages && r->stages >= options.max_stages) ||
        (capture && options.max_trace_records && t->stage_count >= options.max_trace_records))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "p-minus-one stage/history policy");
    before = a;
    (void)datamunge_algorithms_mod_pow(a, j, n, &a);
    g = gcd64(a == 0 ? n : a - 1, n);
    ++r->stages;
    if (capture) {
      datamunge_algorithms_PMinusOneStage* s;
      if (t->stage_count == cap) {
        const size_t next = cap ? cap * 2 : 16;
        void* p = datamunge_realloc(t->stages, next * sizeof(*s));
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "p-minus-one: out of memory");
        t->stages = (datamunge_algorithms_PMinusOneStage*)p;
        cap = next;
      }
      s = &t->stages[t->stage_count++];
      s->j = j;
      s->before = before;
      s->after = a;
      s->gcd = g;
    }
    if (g > 1 && g < n) {
      r->divisor = g;
      r->stop = DATAMUNGE_ALGORITHMS_PMINUSONE_PROPER_FACTOR;
      return DATAMUNGE_OK;
    }
    if (g == n) {
      r->stop = DATAMUNGE_ALGORITHMS_PMINUSONE_COLLAPSED;
      return DATAMUNGE_OK;
    }
    if (j == bound) break;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_p_minus_1(uint64_t n, uint64_t bound, uint64_t* out) {
  Trace t;
  DATAMUNGE_TRY(run(n, bound, datamunge_algorithms_p_minus_one_default_options(), &t, 0));
  *out = t.run.divisor;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_p_minus_one_run(uint64_t n, uint64_t bound, Options options,
                                                              datamunge_algorithms_PMinusOneRun* out) {
  Trace t;
  DATAMUNGE_TRY(run(n, bound, options, &t, 0));
  *out = t.run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pollard_p_minus_one_trace(uint64_t n, uint64_t bound, Options options,
                                                                Trace* out) {
  datamunge_status st = run(n, bound, options, out, 1);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PMinusOneTrace_free(out);
  return st;
}

void datamunge_algorithms_PMinusOneTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->stages);
  trace->stages = NULL;
  trace->stage_count = 0;
}
