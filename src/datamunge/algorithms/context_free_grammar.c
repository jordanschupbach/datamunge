/** @file context_free_grammar.c
 *  @brief Nonterminal/terminal classification of grammar symbols. */
#include <datamunge/algorithms/context_free_grammar.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static bool equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

static int compare(const void* x, const void* y) {
  const datamunge_text* a = (const datamunge_text*)x;
  const datamunge_text* b = (const datamunge_text*)y;
  const size_t n = a->size < b->size ? a->size : b->size;
  const int c = n ? memcmp(a->data, b->data, n) : 0;
  if (c) return c;
  return (a->size > b->size) - (a->size < b->size);
}

/* Sorts and removes duplicates in place; returns the new count. */
static size_t unique(datamunge_text* s, size_t n) {
  if (n < 2) return n;
  qsort(s, n, sizeof *s, compare);
  size_t w = 1;
  for (size_t r = 1; r < n; ++r)
    if (compare(&s[r], &s[w - 1]) != 0) s[w++] = s[r];
  return w;
}

static datamunge_status nonterminals(const datamunge_algorithms_Production* p, size_t count, datamunge_text** out,
                                     size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  if (count > SIZE_MAX / sizeof(datamunge_text)) return datamunge_error(DATAMUNGE_NO_MEMORY, "cfg: out of memory");
  datamunge_text* s = (datamunge_text*)datamunge_alloc((count ? count : 1) * sizeof *s);
  if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "cfg: out of memory");
  for (size_t i = 0; i < count; ++i) s[i] = p[i].lhs;
  *out = s;
  *out_count = unique(s, count);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cfg_nonterminals(const datamunge_algorithms_Production* productions, size_t count,
                                                       datamunge_text** out, size_t* out_count) {
  return nonterminals(productions, count, out, out_count);
}

bool datamunge_algorithms_cfg_is_nonterminal(const datamunge_algorithms_Production* productions, size_t count,
                                             datamunge_text symbol) {
  for (size_t i = 0; i < count; ++i)
    if (equal(productions[i].lhs, symbol)) return true;
  return false;
}

datamunge_status datamunge_algorithms_cfg_terminals(const datamunge_algorithms_Production* productions, size_t count,
                                                    datamunge_text** out, size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  datamunge_text* nt = NULL;
  size_t nt_count = 0;
  DATAMUNGE_TRY(nonterminals(productions, count, &nt, &nt_count));
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) total += productions[i].rhs_count;
  datamunge_text* t = (datamunge_text*)datamunge_alloc((total ? total : 1) * sizeof *t);
  if (!t) {
    datamunge_free(nt);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cfg: out of memory");
  }
  size_t n = 0;
  for (size_t i = 0; i < count; ++i)
    for (size_t k = 0; k < productions[i].rhs_count; ++k) {
      const datamunge_text sym = productions[i].rhs[k];
      if (!bsearch(&sym, nt, nt_count, sizeof *nt, compare)) t[n++] = sym;
    }
  datamunge_free(nt);
  *out = t;
  *out_count = unique(t, n);
  return DATAMUNGE_OK;
}
