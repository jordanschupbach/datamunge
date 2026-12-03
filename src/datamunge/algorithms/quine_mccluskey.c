/** @file quine_mccluskey.c
 *  @brief Checked exact Boolean minimization with optional round capture (quine_mccluskey.h). */
#include <datamunge/algorithms/quine_mccluskey.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_Implicant Imp;
typedef datamunge_algorithms_ImplicantList List;
typedef datamunge_algorithms_QuineMcCluskeyOptions Options;
typedef datamunge_algorithms_QuineMcCluskeyRun Run;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "quine_mccluskey: out of memory"); }

static datamunge_status domain(int n, uint32_t* mask) {
  if (n < 0 || n > 32) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quine_mccluskey: variables outside0..32");
  *mask = n == 32 ? 0xffffffffu : ((uint32_t)1 << n) - 1;
  return DATAMUNGE_OK;
}

static datamunge_status terms(size_t count, const Options* o) {
  if (count > (size_t)INT_MAX || (o->max_terms && count > o->max_terms))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: term policy");
  return DATAMUNGE_OK;
}

typedef struct Vec {
  Imp* p;
  size_t n, cap;
} Vec;

static datamunge_status push(Vec* v, Imp x) {
  if (v->n == v->cap) {
    const size_t next = v->cap ? v->cap * 2 : 16;
    void* p = datamunge_realloc(v->p, next * sizeof(Imp));
    if (!p) return no_memory();
    v->p = (Imp*)p;
    v->cap = next;
  }
  v->p[v->n++] = x;
  return DATAMUNGE_OK;
}

static int cmp_imp(const void* a, const void* b) {
  const Imp *x = (const Imp*)a, *y = (const Imp*)b;
  if (x->bits != y->bits) return x->bits < y->bits ? -1 : 1;
  if (x->mask != y->mask) return x->mask < y->mask ? -1 : 1;
  return 0;
}

static int cmp_u32(const void* a, const void* b) {
  const uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
  return x < y ? -1 : x > y;
}

/* Sort and deduplicate (keys are total, so the result is unique). */
static void unique(Imp* v, size_t* n) {
  size_t i, k = 0;
  if (*n < 2) return;
  qsort(v, *n, sizeof(Imp), cmp_imp);
  for (i = 1; i < *n; ++i)
    if (cmp_imp(&v[k], &v[i]) != 0) v[++k] = v[i];
  *n = k + 1;
}

static size_t unique_u32(uint32_t* v, size_t n) {
  size_t i, k = 0;
  if (n < 2) return n;
  qsort(v, n, sizeof(uint32_t), cmp_u32);
  for (i = 1; i < n; ++i)
    if (v[k] != v[i]) v[++k] = v[i];
  return k + 1;
}

static int covers(Imp p, uint32_t m) { return ((m ^ p.bits) & ~p.mask) == 0; }

static unsigned popcount32(uint32_t x) {
  unsigned c = 0;
  while (x) {
    x &= x - 1;
    ++c;
  }
  return c;
}

static datamunge_status copy_list(const Imp* v, size_t n, List* out) {
  out->items = (Imp*)datamunge_alloc((n ? n : 1) * sizeof(Imp));
  out->count = n;
  if (!out->items) return no_memory();
  if (n) memcpy(out->items, v, n * sizeof(Imp));
  return DATAMUNGE_OK;
}

datamunge_algorithms_QuineMcCluskeyOptions datamunge_algorithms_quine_mccluskey_default_options(void) {
  Options o;
  o.max_variables = 16;
  o.max_terms = 4096;
  o.max_pair_tests = 10000000;
  o.max_chart_entries = 1000000;
  o.max_trace_entries = 1000000;
  o.covering.max_candidates = 1000000;
  o.covering.max_trace_entries = 1000000;
  return o;
}

datamunge_status datamunge_algorithms_implicant_to_string(Imp imp, int n, char* out) {
  uint32_t mask = 0;
  int i, k = 0;
  DATAMUNGE_TRY(domain(n, &mask));
  if ((imp.bits | imp.mask) & ~mask)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "implicant_to_string: bits outside domain");
  for (i = n - 1; i >= 0; --i)
    out[k++] = imp.mask & ((uint32_t)1 << i) ? '-' : (imp.bits >> i) & 1 ? '1' : '0';
  out[k] = 0;
  return DATAMUNGE_OK;
}

typedef struct Work {
  Vec current, next, added, primes;
  unsigned char* used;
  size_t round_cap;
  int** rows;
  size_t* row_sizes;
  bool* essential;
  int* chosen;
} Work;

static datamunge_status solve(int n, const uint32_t* minterms, size_t mc, const uint32_t* dontcares, size_t dc,
                              const Options* o, int capture, Run* run, Work* w) {
  uint32_t mask = 0;
  size_t i, j, history = 0, chart_entries = 0, remaining = 0, chosen = 0;
  DATAMUNGE_TRY(domain(n, &mask));
  if (o->max_variables && (size_t)n > o->max_variables)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: variable policy");
  if (dc > SIZE_MAX - mc) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: input capacity");
  DATAMUNGE_TRY(terms(mc + dc, o));
  for (i = 0; i < mc; ++i)
    if (minterms[i] & ~mask)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quine_mccluskey: required minterm outside domain");
  for (i = 0; i < dc; ++i)
    if (dontcares[i] & ~mask)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quine_mccluskey: optional minterm outside domain");
  run->minterms = (uint32_t*)datamunge_alloc((mc ? mc : 1) * sizeof(uint32_t));
  run->dontcares = (uint32_t*)datamunge_alloc((dc ? dc : 1) * sizeof(uint32_t));
  if (!run->minterms || !run->dontcares) return no_memory();
  if (mc) memcpy(run->minterms, minterms, mc * sizeof(uint32_t));
  if (dc) memcpy(run->dontcares, dontcares, dc * sizeof(uint32_t));
  run->minterm_count = unique_u32(run->minterms, mc);
  run->dontcare_count = unique_u32(run->dontcares, dc);
  for (i = 0; i < run->minterm_count; ++i) {
    Imp x;
    x.bits = run->minterms[i];
    x.mask = 0;
    DATAMUNGE_TRY(push(&w->current, x));
  }
  for (i = 0; i < run->dontcare_count; ++i) {
    Imp x;
    x.bits = run->dontcares[i];
    x.mask = 0;
    DATAMUNGE_TRY(push(&w->current, x));
  }
  unique(w->current.p, &w->current.n);
  while (w->current.n) {
    const Imp* cur = w->current.p;
    const size_t cn = w->current.n;
    Vec tmp;
    datamunge_free(w->used);
    w->used = (unsigned char*)datamunge_alloc(cn);
    if (!w->used) return no_memory();
    memset(w->used, 0, cn);
    w->next.n = 0;
    w->added.n = 0;
    for (i = 0; i < cn; ++i)
      for (j = i + 1; j < cn; ++j) {
        uint32_t diff;
        if (run->pair_tests == SIZE_MAX || (o->max_pair_tests && run->pair_tests >= o->max_pair_tests))
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: pair policy");
        ++run->pair_tests;
        if (cur[i].mask != cur[j].mask) continue;
        diff = cur[i].bits ^ cur[j].bits;
        if (diff && (diff & (diff - 1)) == 0) {
          Imp x;
          DATAMUNGE_TRY(terms(w->next.n + 1, o));
          w->used[i] = w->used[j] = 1;
          x.bits = cur[i].bits & ~diff;
          x.mask = cur[i].mask | diff;
          DATAMUNGE_TRY(push(&w->next, x));
          ++run->merges;
        }
      }
    for (i = 0; i < cn; ++i)
      if (!w->used[i]) {
        DATAMUNGE_TRY(terms(w->primes.n + 1, o));
        DATAMUNGE_TRY(push(&w->primes, cur[i]));
        if (capture) DATAMUNGE_TRY(push(&w->added, cur[i]));
      }
    unique(w->next.p, &w->next.n);
    if (capture) {
      const size_t limit = SIZE_MAX;
      size_t cost;
      datamunge_algorithms_QuineMcCluskeyRound* r;
      if (cn > (limit - 1) / 3 || w->next.n > (limit - 1 - 3 * cn) / 2 ||
          w->added.n > (limit - 1 - 3 * cn - 2 * w->next.n) / 2)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: history capacity");
      cost = 1 + 3 * cn + 2 * w->next.n + 2 * w->added.n;
      if (cost > limit - history ||
          (o->max_trace_entries && (history > o->max_trace_entries || cost > o->max_trace_entries - history)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: history policy");
      history += cost;
      if (run->round_count == w->round_cap) {
        const size_t next = w->round_cap ? w->round_cap * 2 : 8;
        void* p = datamunge_realloc(run->rounds, next * sizeof(*r));
        if (!p) return no_memory();
        run->rounds = (datamunge_algorithms_QuineMcCluskeyRound*)p;
        w->round_cap = next;
      }
      r = &run->rounds[run->round_count++];
      memset(r, 0, sizeof(*r));
      DATAMUNGE_TRY(copy_list(cur, cn, &r->terms));
      r->used = w->used;
      w->used = NULL;
      DATAMUNGE_TRY(copy_list(w->next.p, w->next.n, &r->next));
      DATAMUNGE_TRY(copy_list(w->added.p, w->added.n, &r->primes));
    }
    tmp = w->current;
    w->current = w->next;
    w->next = tmp;
  }
  unique(w->primes.p, &w->primes.n);
  DATAMUNGE_TRY(copy_list(w->primes.p, w->primes.n, &run->prime_implicants));
  {
    const Imp* primes = run->prime_implicants.items;
    const size_t pc = run->prime_implicants.count;
    size_t cap = 16, mi, pi;
    run->chart.count = run->minterm_count;
    run->chart.offsets = (size_t*)datamunge_alloc((run->minterm_count + 1) * sizeof(size_t));
    run->chart.ids = (int*)datamunge_alloc(cap * sizeof(int));
    if (!run->chart.offsets || !run->chart.ids) return no_memory();
    run->chart.offsets[0] = 0;
    for (mi = 0; mi < run->minterm_count; ++mi) {
      for (pi = 0; pi < pc; ++pi)
        if (covers(primes[pi], run->minterms[mi])) {
          if (chart_entries == SIZE_MAX || (o->max_chart_entries && chart_entries >= o->max_chart_entries))
            return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quine_mccluskey: chart policy");
          if (chart_entries == cap) {
            void* p = datamunge_realloc(run->chart.ids, cap * 2 * sizeof(int));
            if (!p) return no_memory();
            run->chart.ids = (int*)p;
            cap *= 2;
          }
          run->chart.ids[chart_entries++] = (int)pi;
        }
      run->chart.offsets[mi + 1] = chart_entries;
    }
    w->essential = (bool*)datamunge_alloc(pc ? pc : 1);
    w->chosen = (int*)datamunge_alloc((pc ? pc : 1) * sizeof(int) * 2);
    w->rows = (int**)datamunge_alloc((run->minterm_count ? run->minterm_count : 1) * sizeof(int*));
    w->row_sizes = (size_t*)datamunge_alloc((run->minterm_count ? run->minterm_count : 1) * sizeof(size_t));
    if (!w->essential || !w->chosen || !w->rows || !w->row_sizes) return no_memory();
    memset(w->essential, 0, pc ? pc : 1);
    for (mi = 0; mi < run->minterm_count; ++mi)
      if (run->chart.offsets[mi + 1] - run->chart.offsets[mi] == 1)
        w->essential[run->chart.ids[run->chart.offsets[mi]]] = true;
    {
      Vec ess = {NULL, 0, 0};
      for (pi = 0; pi < pc; ++pi)
        if (w->essential[pi]) {
          datamunge_status st = push(&ess, primes[pi]);
          if (st != DATAMUNGE_OK) {
            datamunge_free(ess.p);
            return st;
          }
          w->chosen[chosen++] = (int)pi;
        }
      run->essential.items = ess.p;
      run->essential.count = ess.n;
    }
    for (mi = 0; mi < run->minterm_count; ++mi) {
      const size_t b = run->chart.offsets[mi], e = run->chart.offsets[mi + 1];
      bool covered = false;
      size_t k;
      for (k = b; k < e; ++k)
        if (w->essential[run->chart.ids[k]]) {
          covered = true;
          break;
        }
      if (!covered) {
        w->rows[remaining] = run->chart.ids + b;
        w->row_sizes[remaining++] = e - b;
      }
    }
    if (remaining) {
      const datamunge_algorithms_PetrickTerms* mc_ = &run->covering.minimal_covers;
      size_t best = SIZE_MAX, best_literals = SIZE_MAX, c, k;
      DATAMUNGE_TRY(datamunge_algorithms_petrick_trace((const int* const*)w->rows, w->row_sizes, remaining,
                                                       o->covering, &run->covering));
      if (mc_->count == 0)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "quine_mccluskey: impossible native coverage chart");
      for (c = 0; c < mc_->count; ++c) {
        size_t literals = 0;
        for (k = mc_->offsets[c]; k < mc_->offsets[c + 1]; ++k)
          literals += (size_t)(n - (int)popcount32(primes[mc_->ids[k]].mask));
        if (literals < best_literals) {
          best_literals = literals;
          best = c;
        }
      }
      for (k = mc_->offsets[best]; k < mc_->offsets[best + 1]; ++k) w->chosen[chosen++] = mc_->ids[k];
    }
    /* sort and deduplicate the chosen prime ids */
    {
      size_t a, b2, u = 0;
      for (a = 1; a < chosen; ++a) {
        const int v = w->chosen[a];
        for (b2 = a; b2 > 0 && w->chosen[b2 - 1] > v; --b2) w->chosen[b2] = w->chosen[b2 - 1];
        w->chosen[b2] = v;
      }
      for (a = 0; a < chosen; ++a)
        if (a == 0 || w->chosen[a] != w->chosen[u - 1]) w->chosen[u++] = w->chosen[a];
      run->minimal_cover.items = (Imp*)datamunge_alloc((u ? u : 1) * sizeof(Imp));
      if (!run->minimal_cover.items) return no_memory();
      for (a = 0; a < u; ++a) run->minimal_cover.items[a] = primes[w->chosen[a]];
      run->minimal_cover.count = u;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_quine_mccluskey_run(int n, const uint32_t* minterms, size_t mc,
                                                          const uint32_t* dontcares, size_t dc, const Options* o,
                                                          int capture, Run* out) {
  const Options d = datamunge_algorithms_quine_mccluskey_default_options();
  Work w;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  memset(&w, 0, sizeof w);
  st = solve(n, minterms, mc, dontcares, dc, o ? o : &d, capture, out, &w);
  datamunge_free(w.current.p);
  datamunge_free(w.next.p);
  datamunge_free(w.added.p);
  datamunge_free(w.primes.p);
  datamunge_free(w.used);
  datamunge_free(w.rows);
  datamunge_free(w.row_sizes);
  datamunge_free(w.essential);
  datamunge_free(w.chosen);
  if (st != DATAMUNGE_OK) datamunge_algorithms_QuineMcCluskeyRun_free(out);
  return st;
}

void datamunge_algorithms_QuineMcCluskeyRun_free(Run* run) {
  size_t i;
  if (!run) return;
  datamunge_free(run->prime_implicants.items);
  datamunge_free(run->essential.items);
  datamunge_free(run->minimal_cover.items);
  datamunge_free(run->minterms);
  datamunge_free(run->dontcares);
  datamunge_free(run->chart.ids);
  datamunge_free(run->chart.offsets);
  for (i = 0; i < run->round_count; ++i) {
    datamunge_free(run->rounds[i].terms.items);
    datamunge_free(run->rounds[i].used);
    datamunge_free(run->rounds[i].next.items);
    datamunge_free(run->rounds[i].primes.items);
  }
  datamunge_free(run->rounds);
  datamunge_algorithms_PetrickTrace_free(&run->covering);
  memset(run, 0, sizeof(*run));
}
