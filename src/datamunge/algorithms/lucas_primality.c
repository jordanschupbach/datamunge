/** @file lucas_primality.c
 *  @brief Shared bounded Lucas factor/order producer (lucas_primality.h). */
#include <datamunge/algorithms/lucas_primality.h>
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_LucasPrimalityAnalysis Analysis;
typedef datamunge_algorithms_LucasPrimalityTrace Trace;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Lucas: out of memory"); }

static datamunge_status grow(void** data, size_t* cap, size_t count, size_t size) {
  if (count == *cap) {
    const size_t next = *cap ? *cap * 2 : 8;
    void* p = datamunge_realloc(*data, next * size);
    if (!p) return no_memory();
    *data = p;
    *cap = next;
  }
  return DATAMUNGE_OK;
}

typedef struct Ctx {
  Trace* trace;
  size_t quota;
  size_t factor_cap, power_cap, base_cap;
} Ctx;

static datamunge_status admit(Ctx* c) {
  if (!c->trace) return DATAMUNGE_OK;
  if (c->trace->captured_entries == SIZE_MAX || (c->quota && c->trace->captured_entries >= c->quota))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lucas: trace quota");
  ++c->trace->captured_entries;
  return DATAMUNGE_OK;
}

static datamunge_status power(Ctx* c, Analysis* out, uint64_t n, uint64_t base, uint64_t q, bool* passed) {
  const uint64_t exponent = q ? (n - 1) / q : n - 1;
  uint64_t residue = 0;
  DATAMUNGE_TRY(datamunge_algorithms_mod_pow(base, exponent, n, &residue));
  ++out->work.powers;
  *passed = q ? residue != 1 : residue == 1;
  if (c->trace) {
    datamunge_algorithms_LucasPowerCheck* p;
    DATAMUNGE_TRY(admit(c));
    DATAMUNGE_TRY(grow((void**)&c->trace->powers, &c->power_cap, c->trace->power_count, sizeof(*p)));
    p = &c->trace->powers[c->trace->power_count++];
    p->base = base;
    p->factor = q;
    p->exponent = exponent;
    p->residue = residue;
    p->passed = *passed;
  }
  return DATAMUNGE_OK;
}

static datamunge_status produce(uint64_t n, size_t trials, size_t bases, Ctx* c, Analysis* out) {
  uint64_t d, a;
  memset(out, 0, sizeof(*out));
  out->n = n;
  out->stop = DATAMUNGE_ALGORITHMS_LUCAS_SMALL_COMPOSITE;
  DATAMUNGE_TRY(admit(c));
  if (n < 2) {
    out->stop = DATAMUNGE_ALGORITHMS_LUCAS_SMALL_COMPOSITE;
    out->conclusive = true;
    return DATAMUNGE_OK;
  }
  if (n == 2) {
    out->stop = DATAMUNGE_ALGORITHMS_LUCAS_SMALL_PRIME;
    out->conclusive = out->prime = out->factorization_complete = true;
    out->remaining = 1;
    out->witness = 1;
    return DATAMUNGE_OK;
  }
  if (n % 2 == 0) {
    out->stop = DATAMUNGE_ALGORITHMS_LUCAS_EVEN_COMPOSITE;
    out->conclusive = true;
    return DATAMUNGE_OK;
  }
  out->remaining = n - 1;
  for (d = 2; d <= out->remaining / d; ++d) {
    uint64_t before;
    unsigned exponent = 0;
    if (out->work.trial_divisors == trials) {
      out->stop = DATAMUNGE_ALGORITHMS_LUCAS_FACTOR_BUDGET;
      return DATAMUNGE_OK;
    }
    ++out->work.trial_divisors;
    before = out->remaining;
    while (out->remaining % d == 0) {
      out->remaining /= d;
      ++exponent;
      ++out->work.successful_divisions;
    }
    if (exponent) {
      out->factors[out->factor_count].prime = d;
      out->factors[out->factor_count++].exponent = exponent;
    }
    if (c->trace) {
      datamunge_algorithms_LucasFactorStep* s;
      DATAMUNGE_TRY(admit(c));
      DATAMUNGE_TRY(grow((void**)&c->trace->factor_steps, &c->factor_cap, c->trace->factor_step_count, sizeof(*s)));
      s = &c->trace->factor_steps[c->trace->factor_step_count++];
      s->divisor = d;
      s->before = before;
      s->after = out->remaining;
      s->multiplicity = exponent;
    }
  }
  if (out->remaining > 1) {
    out->factors[out->factor_count].prime = out->remaining;
    out->factors[out->factor_count++].exponent = 1;
  }
  out->remaining = 1;
  out->factorization_complete = true;
  for (a = 2; a < n; ++a) {
    bool fermat = false, accepted;
    uint64_t rejected = 0;
    if (out->work.bases == bases) {
      out->stop = DATAMUNGE_ALGORITHMS_LUCAS_BASE_BUDGET;
      return DATAMUNGE_OK;
    }
    ++out->work.bases;
    DATAMUNGE_TRY(power(c, out, n, a, 0, &fermat));
    accepted = fermat;
    if (fermat) {
      size_t i;
      for (i = 0; i < out->factor_count; ++i) {
        bool ok = false;
        DATAMUNGE_TRY(power(c, out, n, a, out->factors[i].prime, &ok));
        if (!ok) {
          rejected = out->factors[i].prime;
          accepted = false;
          break;
        }
      }
    }
    if (c->trace) {
      datamunge_algorithms_LucasBaseStep* s;
      DATAMUNGE_TRY(admit(c));
      DATAMUNGE_TRY(grow((void**)&c->trace->bases, &c->base_cap, c->trace->base_count, sizeof(*s)));
      s = &c->trace->bases[c->trace->base_count++];
      s->base = a;
      s->fermat_passed = fermat;
      s->rejected_factor = rejected;
      s->accepted = accepted;
    }
    if (!fermat) {
      out->stop = DATAMUNGE_ALGORITHMS_LUCAS_COMPOSITE_FERMAT;
      out->composite_base = a;
      out->conclusive = true;
      return DATAMUNGE_OK;
    }
    if (accepted) {
      out->stop = DATAMUNGE_ALGORITHMS_LUCAS_PRIME_CERTIFICATE;
      out->witness = a;
      out->prime = out->conclusive = true;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Lucas: exhaustive base search contradicted exact order criterion");
}

datamunge_status datamunge_algorithms_lucas_primality_analyze(uint64_t n, size_t max_trial_divisors,
                                                              size_t max_bases, Analysis* out) {
  Ctx c;
  memset(&c, 0, sizeof c);
  return produce(n, max_trial_divisors, max_bases, &c, out);
}

datamunge_status datamunge_algorithms_lucas_primality_trace(uint64_t n, size_t max_trial_divisors, size_t max_bases,
                                                            size_t max_entries, Trace* out) {
  Ctx c;
  datamunge_status st;
  memset(&c, 0, sizeof c);
  memset(out, 0, sizeof(*out));
  c.trace = out;
  c.quota = max_entries;
  st = produce(n, max_trial_divisors, max_bases, &c, &out->analysis);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LucasPrimalityTrace_free(out);
  return st;
}

void datamunge_algorithms_LucasPrimalityTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->factor_steps);
  datamunge_free(trace->powers);
  datamunge_free(trace->bases);
  trace->factor_steps = NULL;
  trace->powers = NULL;
  trace->bases = NULL;
  trace->factor_step_count = trace->power_count = trace->base_count = 0;
}

datamunge_status datamunge_algorithms_lucas_primality_test(uint64_t n, bool* out) {
  Analysis a;
  DATAMUNGE_TRY(datamunge_algorithms_lucas_primality_analyze(n, 1000000, 100000, &a));
  if (!a.conclusive)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lucas: work budget exhausted, no primality decision");
  *out = a.prime;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lucas_primality_census(uint64_t first, uint64_t last, Analysis** out,
                                                             size_t* count) {
  Analysis* rows;
  uint64_t n;
  size_t i = 0;
  *out = NULL;
  *count = 0;
  if (first > last || last - first >= 10000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lucas: interval must contain1..10000 candidates");
  rows = (Analysis*)datamunge_alloc((size_t)(last - first + 1) * sizeof(Analysis));
  if (!rows) return no_memory();
  for (n = first;; ++n) {
    datamunge_status st = datamunge_algorithms_lucas_primality_analyze(n, 1000000, 100000, &rows[i]);
    if (st != DATAMUNGE_OK) {
      datamunge_free(rows);
      return st;
    }
    ++i;
    if (n == last) break;
  }
  *out = rows;
  *count = i;
  return DATAMUNGE_OK;
}
