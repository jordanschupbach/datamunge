/** @file arithmetic_extra.c
 *  @brief Addition chains (C port of arithmetic_extra.cpp).
 */
#include <datamunge/algorithms/arithmetic_extra.h>
#include <datamunge/base/alloc.h>
#include <string.h>

/* A binary-method chain has at most 2 * 63 + 1 terms. */
#define CHAIN_CAP 128

static size_t binary_chain(uint64_t e, uint64_t* chain) {
  size_t n = 0;
  chain[n++] = 1;
  if (e == 1) return n;
  int hb = 63;
  while (!((e >> hb) & 1)) --hb;
  uint64_t cur = 1;
  for (int b = hb - 1; b >= 0; --b) {
    cur *= 2;
    chain[n++] = cur;
    if ((e >> b) & 1) {
      cur += 1;
      chain[n++] = cur;
    }
  }
  return n;
}

typedef struct chain_search {
  uint64_t e;
  uint64_t chain[CHAIN_CAP];
  size_t size;
} chain_search;

static int dfs(chain_search* s, int max_len) {
  const uint64_t last = s->chain[s->size - 1];
  if (last == s->e) return 1;
  if ((int)s->size >= max_len) return 0;
  uint64_t reach = last;
  for (int k = (int)s->size; k < max_len; ++k) reach <<= 1;
  if (reach < s->e) return 0;
  for (int i = (int)s->size - 1; i >= 0; --i)
    for (int j = i; j >= 0; --j) {
      const uint64_t sum = s->chain[i] + s->chain[j];
      if (sum <= last || sum > s->e) continue;
      s->chain[s->size++] = sum;
      if (dfs(s, max_len)) return 1;
      --s->size;
    }
  return 0;
}

static datamunge_status emit(const uint64_t* chain, size_t n, uint64_t** out, size_t* size) {
  uint64_t* p = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memcpy(p, chain, n * sizeof(uint64_t));
  *out = p;
  *size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_addition_chain(uint64_t e, uint64_t** out, size_t* size) {
  uint64_t fallback[CHAIN_CAP];
  if (e <= 1) {
    fallback[0] = 1;
    return emit(fallback, 1, out, size);
  }
  const size_t nf = binary_chain(e, fallback);
  if (e > 4096) return emit(fallback, nf, out, size);
  chain_search s;
  s.e = e;
  for (int len = 1; len <= (int)nf; ++len) {
    s.chain[0] = 1;
    s.size = 1;
    if (dfs(&s, len)) return emit(s.chain, s.size, out, size);
  }
  return emit(fallback, nf, out, size);
}
