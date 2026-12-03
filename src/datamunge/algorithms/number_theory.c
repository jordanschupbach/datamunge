/** @file number_theory.c
 *  @brief Baby-step giant-step, element order and primitive roots (C port of number_theory.cpp).
 */
#include <datamunge/algorithms/number_theory.h>
#include <datamunge/algorithms/pollard_rho.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#include "../base/platform/int128.h"
#include "../base/u64map.h"

static uint64_t nt_powmod(uint64_t base, uint64_t exp, uint64_t m) {
  uint64_t r = 1 % m;
  base %= m;
  while (exp > 0) {
    if (exp & 1ULL) r = datamunge_mulmod64(r, base, m);
    base = datamunge_mulmod64(base, base, m);
    exp >>= 1;
  }
  return r;
}

/** Grows a u64 array by one (doubling). */
static datamunge_status nt_push(uint64_t** data, size_t* size, size_t* cap, uint64_t v) {
  if (*size == *cap) {
    const size_t c = *cap ? 2 * *cap : 16;
    uint64_t* d = (uint64_t*)datamunge_realloc(*data, c * sizeof *d);
    if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    *data = d;
    *cap = c;
  }
  (*data)[(*size)++] = v;
  return DATAMUNGE_OK;
}

/** Fills the baby-step table base^j, j < m, keeping the first j per value. */
static datamunge_status nt_baby(datamunge_u64map* table, uint64_t base, uint64_t p, uint64_t m,
                                datamunge_algorithms_BsgsTrace* trace, bool record, size_t* baby_cap) {
  uint64_t e = 1 % p;
  for (uint64_t j = 0; j < m; ++j) {
    size_t existing = 0;
    int inserted = 0;
    DATAMUNGE_TRY(datamunge_u64map_emplace(table, e, (size_t)j, &existing, &inserted));
    if (record) DATAMUNGE_TRY(nt_push(&trace->baby, &trace->baby_count, baby_cap, e));
    e = datamunge_mulmod64(e, base, p);
    if (trace) ++trace->baby_steps;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_baby_step_giant_step(uint64_t base, uint64_t target, uint64_t p,
                                                           datamunge_algorithms_DiscreteLog* out) {
  out->exists = false;
  out->exponent = 0;
  if (p < 2) return DATAMUNGE_OK;
  base %= p;
  target %= p;
  const uint64_t n = p - 1;
  const uint64_t m = (uint64_t)ceil(sqrt((double)n));
  datamunge_u64map table;
  datamunge_u64map_init(&table);
  datamunge_status st = nt_baby(&table, base, p, m, NULL, false, NULL);
  if (st != DATAMUNGE_OK) {
    datamunge_u64map_free(&table);
    return st;
  }
  const uint64_t factor = nt_powmod(base, n - (m % n), p);
  uint64_t gamma = target;
  for (uint64_t i = 0; i <= m; ++i) {
    size_t j = 0;
    if (datamunge_u64map_find(&table, gamma, &j)) {
      const uint64_t x = i * m + (uint64_t)j;
      if (nt_powmod(base, x, p) == target) {
        out->exists = true;
        out->exponent = x;
        break;
      }
    }
    gamma = datamunge_mulmod64(gamma, factor, p);
  }
  datamunge_u64map_free(&table);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BsgsTrace_free(datamunge_algorithms_BsgsTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->baby);
  datamunge_free(trace->giant);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_baby_step_giant_step_trace(uint64_t base, uint64_t target, uint64_t p,
                                                                 uint64_t order, uint64_t table_size, bool record,
                                                                 datamunge_algorithms_BsgsTrace* out) {
  memset(out, 0, sizeof *out);
  if (p < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "baby_step_giant_step_trace: p must be at least 2");
  base %= p;
  target %= p;
  if (base == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "baby_step_giant_step_trace: base must be a unit mod p");
  const uint64_t n = order == 0 ? p - 1 : order;
  uint64_t m = table_size;
  if (m == 0) {
    m = (uint64_t)sqrt((double)n);
    while (m * m < n) ++m;
  }
  {
    const uint64_t lo = n < m ? n : m;
    m = lo < 1 ? 1 : lo;
  }
  out->order = n;
  out->table_size = m;
  datamunge_u64map table;
  datamunge_u64map_init(&table);
  size_t baby_cap = 0, giant_cap = 0;
  datamunge_status st = nt_baby(&table, base, p, m, out, record, &baby_cap);
  if (st == DATAMUNGE_OK) {
    const uint64_t factor = nt_powmod(base, (p - 1) - (m % (p - 1)), p);
    const uint64_t giants = (n + m - 1) / m;
    uint64_t gamma = target;
    for (uint64_t i = 0; i < giants; ++i) {
      ++out->giant_steps;
      if (record && (st = nt_push(&out->giant, &out->giant_count, &giant_cap, gamma)) != DATAMUNGE_OK) break;
      size_t j = 0;
      if (datamunge_u64map_find(&table, gamma, &j)) {
        out->exists = true;
        out->giant_index = i;
        out->baby_index = (uint64_t)j;
        out->exponent = i * m + (uint64_t)j;
        break;
      }
      gamma = datamunge_mulmod64(gamma, factor, p);
    }
  }
  datamunge_u64map_free(&table);
  if (st != DATAMUNGE_OK) datamunge_algorithms_BsgsTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_element_order(uint64_t g, uint64_t p, uint64_t* out) {
  if (p < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "element_order: p must be at least 2");
  g %= p;
  if (g == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "element_order: g must be a unit mod p");
  if (p == 2) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  uint64_t order = p - 1;
  const datamunge_algorithms_RhoFactorOptions o = datamunge_algorithms_RhoFactorOptions_default();
  datamunge_algorithms_FactorizationTrace f;
  memset(&f, 0, sizeof f);
  DATAMUNGE_TRY(datamunge_algorithms_factorize_trace(p - 1, &o, false, &f));
  /* factors are ascending: skipping repeats matches std::unique */
  for (size_t k = 0; k < f.factor_count; ++k) {
    if (k > 0 && f.factors[k] == f.factors[k - 1]) continue;
    const uint64_t q = f.factors[k];
    while (order % q == 0 && nt_powmod(g, order / q, p) == 1) order /= q;
  }
  datamunge_algorithms_FactorizationTrace_free(&f);
  *out = order;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_primitive_root(uint64_t p, uint64_t* out) {
  if (p < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "primitive_root: p must be at least 2");
  if (p == 2) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  for (uint64_t g = 2; g < p; ++g) {
    uint64_t order = 0;
    DATAMUNGE_TRY(datamunge_algorithms_element_order(g, p, &order));
    if (order == p - 1) {
      *out = g;
      return DATAMUNGE_OK;
    }
  }
  *out = 0;
  return DATAMUNGE_OK;
}
