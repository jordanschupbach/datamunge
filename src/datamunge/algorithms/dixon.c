/** @file dixon.c
 *  @brief Exact modular square scan and GF(2) parity elimination (see dixon.h). */
#include <datamunge/algorithms/dixon.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "../base/platform/int128.h"

/** @brief Checked count sum. */
static datamunge_status dx_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dixon count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief used + extra against an optional cap. */
static datamunge_status dx_capture(size_t used, size_t extra, size_t cap, size_t* out) {
  size_t next = 0;
  DATAMUNGE_TRY(dx_add(used, extra, &next));
  if (cap && next > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dixon capture cap exceeded");
  *out = next;
  return DATAMUNGE_OK;
}

/** @brief floor(sqrt(n)) by binary search. */
static uint64_t dx_root(uint64_t n) {
  uint64_t low = 0, high = (uint64_t)1 << 32;
  while (high - low > 1) {
    const uint64_t mid = low + (high - low) / 2;
    uint64_t lo = 0;
    const uint64_t hi = datamunge_mul64(mid, mid, &lo);
    if (hi == 0 && lo <= n) low = mid;
    else high = mid;
  }
  return low;
}

/** @brief Domain checks; returns the first candidate. */
static datamunge_status dx_validate(uint64_t n, int k, size_t candidates, uint64_t* start) {
  if (n < 2 || k < 1 || k > 4096)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dixon needs n>=2 and 1<=base_size<=4096");
  *start = dx_root(n) + 1;
  if (candidates && (uint64_t)(candidates - 1) > UINT64_MAX - *start)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Dixon candidate endpoint overflow");
  return DATAMUNGE_OK;
}

/** @brief a^e mod n. */
static uint64_t dx_power(uint64_t a, uint64_t e, uint64_t n) {
  uint64_t r = 1;
  while (e) {
    if (e & 1) r = datamunge_mulmod64(r, a, n);
    a = datamunge_mulmod64(a, a, n);
    e >>= 1;
  }
  return r;
}

/** @brief Euclid's gcd. */
static uint64_t dx_gcd(uint64_t a, uint64_t b) {
  while (b) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

void datamunge_algorithms_DixonCollection_free(datamunge_algorithms_DixonCollection* c) {
  if (!c) return;
  datamunge_free(c->base);
  datamunge_free(c->relations);
  datamunge_free(c->exponents);
  memset(c, 0, sizeof *c);
}

void datamunge_algorithms_DixonTrace_free(datamunge_algorithms_DixonTrace* t) {
  if (!t) return;
  datamunge_algorithms_DixonCollection_free(&t->collection);
  datamunge_free(t->dependencies);
  datamunge_free(t->dependency_indices);
  datamunge_free(t->exponent_sums);
  memset(t, 0, sizeof *t);
}

/** @brief Collection loop; @p target zero scans the whole window. */
static datamunge_status dx_collect(uint64_t n, size_t k, uint64_t start, size_t candidates, size_t target, size_t cap,
                                   datamunge_algorithms_DixonTrace* t) {
  datamunge_algorithms_DixonCollection* c = &t->collection;
  DATAMUNGE_TRY(dx_capture(0, k, cap, &t->captured_cells));
  c->n = n;
  c->start = start;
  c->base = datamunge_alloc(k * sizeof(uint64_t));
  unsigned* exps = datamunge_alloc(k * sizeof(unsigned));
  if (!c->base || !exps) {
    datamunge_free(exps);
    return DATAMUNGE_NO_MEMORY;
  }
  c->base_size = k;
  size_t found = 0;
  for (uint64_t cand = 2; found < k; ++cand) {
    bool prime = true;
    for (size_t i = 0; i < found; ++i) {
      const uint64_t p = c->base[i];
      if (p > cand / p) break;
      if (cand % p == 0) {
        prime = false;
        break;
      }
    }
    if (prime) c->base[found++] = cand;
  }
  size_t rel_cap = 0, k3 = 0;
  datamunge_status s = dx_add(k, 3, &k3);
  for (size_t offset = 0; s == DATAMUNGE_OK && offset < candidates && (!target || c->relation_count < target); ++offset) {
    const uint64_t x = start + (uint64_t)offset, q = datamunge_mulmod64(x % n, x % n, n);
    ++c->scanned;
    if (!q) {
      ++c->zero_residues;
      continue;
    }
    uint64_t r = q;
    memset(exps, 0, k * sizeof(unsigned));
    for (size_t i = 0; i < k && s == DATAMUNGE_OK; ++i)
      while (r % c->base[i] == 0) {
        r /= c->base[i];
        ++exps[i];
        s = dx_add(t->successful_divisions, 1, &t->successful_divisions);
        if (s != DATAMUNGE_OK) break;
      }
    if (s != DATAMUNGE_OK || r != 1) continue;
    s = dx_capture(t->captured_cells, k3, cap, &t->captured_cells);
    if (s != DATAMUNGE_OK) break;
    if (c->relation_count == rel_cap) {
      const size_t next = rel_cap ? 2 * rel_cap : 16;
      datamunge_algorithms_DixonRelation* rel = datamunge_realloc(c->relations, next * sizeof *rel);
      if (rel) c->relations = rel;
      unsigned* e = rel ? datamunge_realloc(c->exponents, next * k * sizeof(unsigned)) : NULL;
      if (e) c->exponents = e;
      if (!rel || !e) {
        s = DATAMUNGE_NO_MEMORY;
        break;
      }
      rel_cap = next;
    }
    datamunge_algorithms_DixonRelation* rel = &c->relations[c->relation_count];
    rel->x = x;
    rel->residue = q;
    rel->offset = offset;
    memcpy(c->exponents + c->relation_count * k, exps, k * sizeof(unsigned));
    ++c->relation_count;
  }
  datamunge_free(exps);
  return s;
}

datamunge_status datamunge_algorithms_dixon_collect(uint64_t n, int k, size_t candidates, size_t cap,
                                                    datamunge_algorithms_DixonCollection* out) {
  memset(out, 0, sizeof *out);
  uint64_t start = 0;
  DATAMUNGE_TRY(dx_validate(n, k, candidates, &start));
  datamunge_algorithms_DixonTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s = dx_collect(n, (size_t)k, start, candidates, 0, cap, &t);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_DixonTrace_free(&t);
    return s;
  }
  *out = t.collection;
  return DATAMUNGE_OK;
}

#define DX_BIT(row, b) (((row)[(b) / 64] >> ((b) % 64)) & 1u)

/** @brief Elimination and dependency tests after collection. */
static datamunge_status dx_eliminate(uint64_t n, size_t cap, bool history, datamunge_algorithms_DixonTrace* t) {
  const datamunge_algorithms_DixonCollection* c = &t->collection;
  const size_t rows = c->relation_count, cols = c->base_size, mw = (cols + 63) / 64, cw = (rows + 63) / 64;
  uint64_t* matrix = datamunge_calloc(rows * mw + 1, sizeof(uint64_t));
  uint64_t* combos = datamunge_calloc(rows * cw + 1, sizeof(uint64_t));
  uint64_t* sums = datamunge_alloc((cols ? cols : 1) * sizeof(uint64_t));
  size_t* picked = datamunge_alloc((rows ? rows : 1) * sizeof(size_t));
  datamunge_status s = DATAMUNGE_OK;
  if (!matrix || !combos || !sums || !picked) s = DATAMUNGE_NO_MEMORY;
  size_t dep_cap = 0, idx_used = 0, idx_cap = 0;
  if (s == DATAMUNGE_OK) {
    for (size_t r = 0; r < rows; ++r) {
      combos[r * cw + r / 64] |= (uint64_t)1 << (r % 64);
      for (size_t p = 0; p < cols; ++p)
        if (c->exponents[r * cols + p] & 1) matrix[r * mw + p / 64] |= (uint64_t)1 << (p % 64);
    }
    for (size_t col = 0; col < cols && t->rank < rows; ++col) {
      size_t pivot = t->rank;
      while (pivot < rows && !DX_BIT(matrix + pivot * mw, col)) ++pivot;
      if (pivot == rows) continue;
      for (size_t w = 0; w < mw; ++w) {
        const uint64_t tmp = matrix[pivot * mw + w];
        matrix[pivot * mw + w] = matrix[t->rank * mw + w];
        matrix[t->rank * mw + w] = tmp;
      }
      for (size_t w = 0; w < cw; ++w) {
        const uint64_t tmp = combos[pivot * cw + w];
        combos[pivot * cw + w] = combos[t->rank * cw + w];
        combos[t->rank * cw + w] = tmp;
      }
      for (size_t r = 0; r < rows; ++r)
        if (r != t->rank && DX_BIT(matrix + r * mw, col)) {
          for (size_t w = 0; w < mw; ++w) matrix[r * mw + w] ^= matrix[t->rank * mw + w];
          for (size_t w = 0; w < cw; ++w) combos[r * cw + w] ^= combos[t->rank * cw + w];
          ++t->row_xors;
        }
      ++t->rank;
    }
  }
  for (size_t r = 0; r < rows && s == DATAMUNGE_OK; ++r) {
    bool zero = true;
    for (size_t w = 0; w < mw; ++w)
      if (matrix[r * mw + w]) zero = false;
    if (!zero) continue;
    const uint64_t* combo = combos + r * cw;
    size_t selected = 0;
    for (size_t w = 0; w < cw; ++w)
      for (uint64_t v = combo[w]; v; v &= v - 1) ++selected;
    if (history) {
      size_t extra = 0;
      s = dx_add(selected, cols, &extra);
      if (s == DATAMUNGE_OK) s = dx_add(extra, 4, &extra);
      if (s == DATAMUNGE_OK) s = dx_capture(t->captured_cells, extra, cap, &t->captured_cells);
      if (s != DATAMUNGE_OK) break;
    }
    datamunge_algorithms_DixonDependency d;
    memset(&d, 0, sizeof d);
    memset(sums, 0, cols * sizeof(uint64_t));
    d.X = d.Y = 1;
    size_t np = 0;
    for (size_t q = 0; q < rows; ++q)
      if (DX_BIT(combo, q)) {
        picked[np++] = q;
        d.X = datamunge_mulmod64(d.X, c->relations[q].x % c->n, c->n);
        for (size_t p = 0; p < cols; ++p) sums[p] += c->exponents[q * cols + p];
      }
    for (size_t p = 0; p < cols; ++p) d.Y = datamunge_mulmod64(d.Y, dx_power(c->base[p], sums[p] / 2, c->n), c->n);
    d.gcd_minus = dx_gcd(d.X > d.Y ? d.X - d.Y : d.Y - d.X, c->n);
    const uint64_t low = d.X + d.Y, carry = low < d.X;
    d.gcd_plus = dx_gcd(datamunge_mod128(carry, low, c->n), c->n);
    if (d.gcd_minus > 1 && d.gcd_minus < n) t->factor = d.gcd_minus;
    else if (d.gcd_plus > 1 && d.gcd_plus < n) t->factor = d.gcd_plus;
    if (history) {
      if (t->dependency_count == dep_cap) {
        const size_t next = dep_cap ? 2 * dep_cap : 8;
        datamunge_algorithms_DixonDependency* dp = datamunge_realloc(t->dependencies, next * sizeof *dp);
        if (dp) t->dependencies = dp;
        uint64_t* es = dp ? datamunge_realloc(t->exponent_sums, (next * cols + 1) * sizeof(uint64_t)) : NULL;
        if (es) t->exponent_sums = es;
        if (!dp || !es) {
          s = DATAMUNGE_NO_MEMORY;
          break;
        }
        dep_cap = next;
      }
      if (idx_used + np > idx_cap) {
        size_t next = idx_cap ? 2 * idx_cap : 16;
        while (next < idx_used + np) next *= 2;
        size_t* ip = datamunge_realloc(t->dependency_indices, next * sizeof(size_t));
        if (!ip) {
          s = DATAMUNGE_NO_MEMORY;
          break;
        }
        t->dependency_indices = ip;
        idx_cap = next;
      }
      d.index_begin = idx_used;
      d.index_count = np;
      if (np) memcpy(t->dependency_indices + idx_used, picked, np * sizeof(size_t));
      idx_used += np;
      if (cols) memcpy(t->exponent_sums + t->dependency_count * cols, sums, cols * sizeof(uint64_t));
      t->dependencies[t->dependency_count++] = d;
    }
    if (t->factor) break;
  }
  datamunge_free(matrix);
  datamunge_free(combos);
  datamunge_free(sums);
  datamunge_free(picked);
  return s;
}

/** @brief Collection plus elimination. */
static datamunge_status dx_run(uint64_t n, int k, size_t candidates, size_t cap, bool history, datamunge_algorithms_DixonTrace* t) {
  memset(t, 0, sizeof *t);
  uint64_t start = 0;
  DATAMUNGE_TRY(dx_validate(n, k, candidates, &start));
  datamunge_status s = dx_collect(n, (size_t)k, start, candidates, (size_t)k + 1, cap, t);
  if (s == DATAMUNGE_OK) s = dx_eliminate(n, cap, history, t);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DixonTrace_free(t);
  return s;
}

datamunge_status datamunge_algorithms_dixon_factor_trace(uint64_t n, int k, size_t max_candidates, size_t max_cells,
                                                         datamunge_algorithms_DixonTrace* out) {
  return dx_run(n, k, max_candidates, max_cells, true, out);
}

datamunge_status datamunge_algorithms_dixon_factor(uint64_t n, int k, uint64_t* out) {
  datamunge_algorithms_DixonTrace t;
  DATAMUNGE_TRY(dx_run(n, k, 2000000, 0, false, &t));
  *out = t.factor;
  datamunge_algorithms_DixonTrace_free(&t);
  return DATAMUNGE_OK;
}
