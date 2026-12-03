/** @file slr_parser.c
 *  @brief SLR(1) construction and table-driven parsing (C port of the former header-only
 *         slr_parser.hpp).
 *
 *  Symbols are interned in bytewise order, so symbol ids order like std::string keys; item sets
 *  are sorted (production, dot) arrays; ACTION/GOTO entries are kept sorted by (state, symbol).
 *  Every visit, check and iteration follows the order of the former std::set/std::map code.
 */
#include <datamunge/algorithms/slr_parser.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_SLRActionKind Kind;

typedef struct Item {
  int prod;
  int dot;
} Item;

/** @brief Sorted item array. */
typedef struct ItemSet {
  Item* v;
  size_t n, cap;
} ItemSet;

/** @brief Sorted symbol-id array plus the epsilon flag. */
typedef struct IdSet {
  size_t* v;
  size_t n, cap;
  bool eps;
} IdSet;

/** @brief A (state, symbol) keyed entry. */
typedef struct Entry {
  size_t state;
  size_t sym;
  Kind kind;
  int value;
} Entry;

/** @brief Growable entry array sorted by (state, sym). */
typedef struct EntryList {
  Entry* v;
  size_t n, cap;
} EntryList;

struct datamunge_algorithms_SLRParser {
  datamunge_algorithms_SLROptions options;
  char* bytes;           /* interned symbol bytes */
  datamunge_text* names; /* sorted symbols */
  size_t nsym;
  bool* is_nt;
  size_t sym_end, sym_start, start_sym;
  size_t nprod; /* augmented */
  size_t* lhs;
  size_t* rhs_off;
  size_t* rhs_len;
  size_t* rhs; /* symbol ids */
  IdSet* first;  /* per symbol */
  IdSet* follow; /* per symbol (nonterminals only used) */
  ItemSet* states;
  size_t nstates, states_cap;
  EntryList transitions, actions, gotos;
  bool has_conflict;
  size_t work, stored_items, conflicts;
};

typedef datamunge_algorithms_SLRParser Parser;

static const char k_end[] = "$";
static const char k_start[] = "__START__";

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "SLR: out of memory"); }

/** @brief Grows a buffer of @p elem-byte items to hold @p need items. */
static datamunge_status reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > SIZE_MAX / elem) return no_memory();
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return no_memory();
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief std::string ordering: bytewise (unsigned) on the common prefix, then shorter first. */
static int text_cmp(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : a.size > b.size ? 1 : 0;
}

static bool text_eq(datamunge_text a, const char* lit, size_t n) { return a.size == n && (!n || memcmp(a.data, lit, n) == 0); }

static int item_cmp(Item a, Item b) {
  if (a.prod != b.prod) return a.prod < b.prod ? -1 : 1;
  return a.dot < b.dot ? -1 : a.dot > b.dot ? 1 : 0;
}

/** @brief Inserts @p it; @p inserted reports whether it was new. */
static datamunge_status item_insert(ItemSet* s, Item it, bool* inserted) {
  size_t lo = 0, hi = s->n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (item_cmp(s->v[mid], it) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo < s->n && item_cmp(s->v[lo], it) == 0) {
    *inserted = false;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(reserve((void**)&s->v, &s->cap, s->n + 1, sizeof(Item)));
  memmove(s->v + lo + 1, s->v + lo, (s->n - lo) * sizeof(Item));
  s->v[lo] = it;
  ++s->n;
  *inserted = true;
  return DATAMUNGE_OK;
}

static datamunge_status id_insert(IdSet* s, size_t id, bool* inserted) {
  size_t lo = 0, hi = s->n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (s->v[mid] < id)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo < s->n && s->v[lo] == id) {
    *inserted = false;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(reserve((void**)&s->v, &s->cap, s->n + 1, sizeof(size_t)));
  memmove(s->v + lo + 1, s->v + lo, (s->n - lo) * sizeof(size_t));
  s->v[lo] = id;
  ++s->n;
  *inserted = true;
  return DATAMUNGE_OK;
}

/** @brief Index of (state, sym) in @p l, or SIZE_MAX. */
static size_t entry_find(const EntryList* l, size_t state, size_t sym) {
  size_t lo = 0, hi = l->n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const Entry* e = &l->v[mid];
    if (e->state < state || (e->state == state && e->sym < sym))
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < l->n && l->v[lo].state == state && l->v[lo].sym == sym ? lo : SIZE_MAX;
}

/** @brief Inserts a new (state, sym) entry in order (the key must be absent). */
static datamunge_status entry_insert(EntryList* l, Entry e) {
  size_t lo = 0, hi = l->n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const Entry* x = &l->v[mid];
    if (x->state < e.state || (x->state == e.state && x->sym < e.sym))
      lo = mid + 1;
    else
      hi = mid;
  }
  DATAMUNGE_TRY(reserve((void**)&l->v, &l->cap, l->n + 1, sizeof(Entry)));
  memmove(l->v + lo + 1, l->v + lo, (l->n - lo) * sizeof(Entry));
  l->v[lo] = e;
  ++l->n;
  return DATAMUNGE_OK;
}

/** @brief Symbol id of @p t, or SIZE_MAX when it is not a grammar symbol. */
static size_t sym_find(const Parser* p, datamunge_text t) {
  size_t lo = 0, hi = p->nsym;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (text_cmp(p->names[mid], t) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < p->nsym && text_cmp(p->names[lo], t) == 0 ? lo : SIZE_MAX;
}

void datamunge_algorithms_SLRParser_free(Parser* p) {
  if (!p) return;
  datamunge_free(p->bytes);
  datamunge_free(p->names);
  datamunge_free(p->is_nt);
  datamunge_free(p->lhs);
  datamunge_free(p->rhs_off);
  datamunge_free(p->rhs_len);
  datamunge_free(p->rhs);
  if (p->first)
    for (size_t i = 0; i < p->nsym; ++i) datamunge_free(p->first[i].v);
  if (p->follow)
    for (size_t i = 0; i < p->nsym; ++i) datamunge_free(p->follow[i].v);
  datamunge_free(p->first);
  datamunge_free(p->follow);
  for (size_t i = 0; i < p->nstates; ++i) datamunge_free(p->states[i].v);
  datamunge_free(p->states);
  datamunge_free(p->transitions.v);
  datamunge_free(p->actions.v);
  datamunge_free(p->gotos.v);
  datamunge_free(p);
}

static datamunge_status visit(Parser* p) {
  if (p->work == SIZE_MAX || (p->options.max_construction_work && p->work >= p->options.max_construction_work))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: construction work");
  ++p->work;
  return DATAMUNGE_OK;
}

/** @brief Checks symbols and byte budget in the order of the former validate_grammar(). */
static datamunge_status validate_grammar(const datamunge_algorithms_SLROptions* o,
                                         const datamunge_algorithms_Production* g, size_t count, datamunge_text start) {
  size_t bytes = 0;
#define SLR_SYMBOL(x)                                                                                    \
  do {                                                                                                   \
    const datamunge_text sym_ = (x);                                                                     \
    if (sym_.size == 0 || text_eq(sym_, k_end, 1) || text_eq(sym_, k_start, sizeof k_start - 1))       \
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SLR: reserved/empty grammar symbol");          \
    if (sym_.size > SIZE_MAX - bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: grammar capacity"); \
    bytes += sym_.size;                                                                                  \
    if (o->max_grammar_bytes && bytes > o->max_grammar_bytes)                                            \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: grammar bytes");                              \
  } while (0)
  SLR_SYMBOL(start);
  bool has_start = false;
  if (count >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: production indices");
  for (size_t i = 0; i < count; ++i) {
    SLR_SYMBOL(g[i].lhs);
    if (text_cmp(g[i].lhs, start) == 0) has_start = true;
    if (g[i].rhs_count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: dot index");
    for (size_t k = 0; k < g[i].rhs_count; ++k) SLR_SYMBOL(g[i].rhs[k]);
  }
#undef SLR_SYMBOL
  if (!has_start) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SLR: undefined start");
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of text views. */
static void sort_texts(datamunge_text* a, datamunge_text* tmp, size_t n) {
  for (size_t w = 1; w < n; w *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * w) {
      const size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = text_cmp(a[j], a[i]) < 0 ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

/** @brief Interns every symbol and stores the augmented productions as ids (collect_symbols()). */
static datamunge_status intern(Parser* p, const datamunge_algorithms_Production* g, size_t count,
                               datamunge_text start) {
  size_t occurrences = 3, total_rhs = 1;
  for (size_t i = 0; i < count; ++i) {
    occurrences += 1 + g[i].rhs_count;
    total_rhs += g[i].rhs_count;
  }
  datamunge_text* all = (datamunge_text*)datamunge_alloc(occurrences * sizeof *all);
  datamunge_text* tmp = (datamunge_text*)datamunge_alloc(occurrences * sizeof *tmp);
  if (!all || !tmp) {
    datamunge_free(all);
    datamunge_free(tmp);
    return no_memory();
  }
  size_t k = 0;
  all[k++] = datamunge_text_n(k_end, 1);
  all[k++] = datamunge_text_n(k_start, sizeof k_start - 1);
  all[k++] = start;
  for (size_t i = 0; i < count; ++i) {
    all[k++] = g[i].lhs;
    for (size_t r = 0; r < g[i].rhs_count; ++r) all[k++] = g[i].rhs[r];
  }
  sort_texts(all, tmp, k);
  size_t unique = 0, bytes = 0;
  for (size_t i = 0; i < k; ++i)
    if (!unique || text_cmp(all[unique - 1], all[i]) != 0) {
      all[unique++] = all[i];
      bytes += all[i].size;
    }
  datamunge_free(tmp);
  p->nsym = unique;
  p->bytes = (char*)datamunge_alloc(bytes + 1);
  p->names = (datamunge_text*)datamunge_alloc(unique * sizeof *p->names);
  p->is_nt = (bool*)datamunge_alloc(unique * sizeof *p->is_nt);
  p->nprod = count + 1;
  p->lhs = (size_t*)datamunge_alloc(p->nprod * sizeof(size_t));
  p->rhs_off = (size_t*)datamunge_alloc(p->nprod * sizeof(size_t));
  p->rhs_len = (size_t*)datamunge_alloc(p->nprod * sizeof(size_t));
  p->rhs = (size_t*)datamunge_alloc(total_rhs * sizeof(size_t));
  if (!p->bytes || !p->names || !p->is_nt || !p->lhs || !p->rhs_off || !p->rhs_len || !p->rhs) {
    datamunge_free(all);
    return no_memory();
  }
  size_t at = 0;
  for (size_t i = 0; i < unique; ++i) {
    if (all[i].size) memcpy(p->bytes + at, all[i].data, all[i].size);
    p->names[i] = datamunge_text_n(p->bytes + at, all[i].size);
    p->is_nt[i] = false;
    at += all[i].size;
  }
  datamunge_free(all);
  p->sym_end = sym_find(p, datamunge_text_n(k_end, 1));
  p->sym_start = sym_find(p, datamunge_text_n(k_start, sizeof k_start - 1));
  p->start_sym = sym_find(p, start);
  /* production 0: __START__ -> start */
  p->lhs[0] = p->sym_start;
  p->rhs_off[0] = 0;
  p->rhs_len[0] = 1;
  p->rhs[0] = p->start_sym;
  size_t r_at = 1;
  for (size_t i = 0; i < count; ++i) {
    p->lhs[i + 1] = sym_find(p, g[i].lhs);
    p->rhs_off[i + 1] = r_at;
    p->rhs_len[i + 1] = g[i].rhs_count;
    for (size_t r = 0; r < g[i].rhs_count; ++r) p->rhs[r_at++] = sym_find(p, g[i].rhs[r]);
  }
  for (size_t i = 0; i < p->nprod; ++i) p->is_nt[p->lhs[i]] = true;
  return DATAMUNGE_OK;
}

static datamunge_status compute_first(Parser* p) {
  for (size_t s = 0; s < p->nsym; ++s)
    if (!p->is_nt[s]) {
      bool ins;
      DATAMUNGE_TRY(id_insert(&p->first[s], s, &ins));
    }
  IdSet add = {NULL, 0, 0, false};
  datamunge_status st = DATAMUNGE_OK;
  bool changed = true;
  while (changed && st == DATAMUNGE_OK) {
    changed = false;
    for (size_t i = 0; i < p->nprod && st == DATAMUNGE_OK; ++i) {
      if ((st = visit(p)) != DATAMUNGE_OK) break;
      add.n = 0;
      add.eps = false;
      const size_t len = p->rhs_len[i];
      if (!len) {
        add.eps = true;
      } else {
        bool all_nullable = true;
        for (size_t k = 0; k < len && st == DATAMUNGE_OK; ++k) {
          const IdSet* f = &p->first[p->rhs[p->rhs_off[i] + k]];
          for (size_t m = 0; m < f->n; ++m) {
            bool ins;
            if ((st = id_insert(&add, f->v[m], &ins)) != DATAMUNGE_OK) break;
          }
          if (!f->eps) {
            all_nullable = false;
            break;
          }
        }
        if (all_nullable) add.eps = true;
      }
      IdSet* target = &p->first[p->lhs[i]];
      if (add.eps && !target->eps) {
        target->eps = true;
        changed = true;
      }
      for (size_t m = 0; m < add.n && st == DATAMUNGE_OK; ++m) {
        bool ins = false;
        st = id_insert(target, add.v[m], &ins);
        if (ins) changed = true;
      }
    }
  }
  datamunge_free(add.v);
  return st;
}

static datamunge_status compute_follow(Parser* p) {
  bool ins;
  DATAMUNGE_TRY(id_insert(&p->follow[p->sym_start], p->sym_end, &ins));
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < p->nprod; ++i) {
      DATAMUNGE_TRY(visit(p));
      const size_t len = p->rhs_len[i], off = p->rhs_off[i];
      for (size_t k = 0; k < len; ++k) {
        const size_t B = p->rhs[off + k];
        if (!p->is_nt[B]) continue;
        bool all_nullable = true;
        for (size_t j = k + 1; j < len; ++j) {
          const IdSet* f = &p->first[p->rhs[off + j]];
          for (size_t m = 0; m < f->n; ++m) {
            DATAMUNGE_TRY(id_insert(&p->follow[B], f->v[m], &ins));
            if (ins) changed = true;
          }
          if (!f->eps) {
            all_nullable = false;
            break;
          }
        }
        if (all_nullable) {
          /* Iterating FOLLOW(lhs) while inserting into FOLLOW(B): when B == lhs every member is
             already present, so nothing is inserted and the array is not reallocated. */
          const IdSet* src = &p->follow[p->lhs[i]];
          for (size_t m = 0; m < src->n; ++m) {
            DATAMUNGE_TRY(id_insert(&p->follow[B], src->v[m], &ins));
            if (ins) changed = true;
          }
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Closes @p items in place (passes over a snapshot, as the former std::set copy loop). */
static datamunge_status closure(Parser* p, ItemSet* items) {
  ItemSet snap = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  bool changed = true;
  while (changed && st == DATAMUNGE_OK) {
    changed = false;
    if ((st = reserve((void**)&snap.v, &snap.cap, items->n, sizeof(Item))) != DATAMUNGE_OK) break;
    snap.n = items->n;
    if (snap.n) memcpy(snap.v, items->v, snap.n * sizeof(Item));
    for (size_t s = 0; s < snap.n && st == DATAMUNGE_OK; ++s) {
      if ((st = visit(p)) != DATAMUNGE_OK) break;
      if (p->options.max_items && items->n > p->options.max_items) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: closure items");
        break;
      }
      const Item it = snap.v[s];
      if ((size_t)it.dot < p->rhs_len[it.prod]) {
        const size_t B = p->rhs[p->rhs_off[it.prod] + (size_t)it.dot];
        if (p->is_nt[B])
          for (size_t i = 0; i < p->nprod; ++i)
            if (p->lhs[i] == B) {
              bool ins = false;
              const Item x = {(int)i, 0};
              if ((st = item_insert(items, x, &ins)) != DATAMUNGE_OK) break;
              if (ins) changed = true;
            }
      }
    }
  }
  datamunge_free(snap.v);
  return st;
}

static datamunge_status goto_set(Parser* p, const ItemSet* I, size_t X, ItemSet* moved) {
  moved->n = 0;
  for (size_t s = 0; s < I->n; ++s) {
    DATAMUNGE_TRY(visit(p));
    const Item it = I->v[s];
    if ((size_t)it.dot < p->rhs_len[it.prod] && p->rhs[p->rhs_off[it.prod] + (size_t)it.dot] == X) {
      bool ins;
      const Item x = {it.prod, it.dot + 1};
      DATAMUNGE_TRY(item_insert(moved, x, &ins));
    }
  }
  return closure(p, moved);
}

static datamunge_status find_state(Parser* p, const ItemSet* s, int* out) {
  for (size_t i = 0; i < p->nstates; ++i) {
    DATAMUNGE_TRY(visit(p));
    const ItemSet* t = &p->states[i];
    if (t->n == s->n && (!s->n || memcmp(t->v, s->v, s->n * sizeof(Item)) == 0)) {
      *out = (int)i;
      return DATAMUNGE_OK;
    }
  }
  *out = -1;
  return DATAMUNGE_OK;
}

static datamunge_status store_state(Parser* p) {
  const size_t n = p->states[p->nstates - 1].n;
  if (p->nstates > (size_t)INT_MAX || (p->options.max_states && p->nstates > p->options.max_states) ||
      n > SIZE_MAX - p->stored_items)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: states/items");
  p->stored_items += n;
  if (p->options.max_items && p->stored_items > p->options.max_items)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: stored items");
  return DATAMUNGE_OK;
}

/** @brief Appends @p s (ownership moves to the parser). */
static datamunge_status push_state(Parser* p, ItemSet* s) {
  DATAMUNGE_TRY(reserve((void**)&p->states, &p->states_cap, p->nstates + 1, sizeof(ItemSet)));
  p->states[p->nstates++] = *s;
  s->v = NULL;
  s->n = s->cap = 0;
  return DATAMUNGE_OK;
}

static datamunge_status build_automaton(Parser* p) {
  ItemSet s0 = {NULL, 0, 0}, J = {NULL, 0, 0};
  IdSet syms = {NULL, 0, 0, false};
  datamunge_status st;
  bool ins;
  const Item first = {0, 0};
  if ((st = item_insert(&s0, first, &ins)) != DATAMUNGE_OK || (st = closure(p, &s0)) != DATAMUNGE_OK ||
      (st = push_state(p, &s0)) != DATAMUNGE_OK || (st = store_state(p)) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < p->nstates; ++i) {
    syms.n = 0;
    for (size_t s = 0; s < p->states[i].n; ++s) {
      const Item it = p->states[i].v[s];
      if ((size_t)it.dot < p->rhs_len[it.prod])
        if ((st = id_insert(&syms, p->rhs[p->rhs_off[it.prod] + (size_t)it.dot], &ins)) != DATAMUNGE_OK) goto done;
    }
    for (size_t x = 0; x < syms.n; ++x) {
      const size_t X = syms.v[x];
      if ((st = goto_set(p, &p->states[i], X, &J)) != DATAMUNGE_OK) goto done;
      if (!J.n) continue;
      int j;
      if ((st = find_state(p, &J, &j)) != DATAMUNGE_OK) goto done;
      if (j == -1) {
        if ((st = push_state(p, &J)) != DATAMUNGE_OK || (st = store_state(p)) != DATAMUNGE_OK) goto done;
        j = (int)p->nstates - 1;
      }
      const Entry e = {i, X, DATAMUNGE_ALGORITHMS_SLR_SHIFT, j};
      if ((st = entry_insert(&p->transitions, e)) != DATAMUNGE_OK) goto done;
    }
  }
done:
  datamunge_free(s0.v);
  datamunge_free(J.v);
  datamunge_free(syms.v);
  return st;
}

static datamunge_status set_action(Parser* p, size_t state, size_t a, Kind kind, int value) {
  DATAMUNGE_TRY(visit(p));
  const size_t at = entry_find(&p->actions, state, a);
  if (at != SIZE_MAX) {
    if (p->actions.v[at].kind != kind || p->actions.v[at].value != value) {
      p->has_conflict = true;
      ++p->conflicts;
    }
    return DATAMUNGE_OK;
  }
  if (p->options.max_table_entries && p->actions.n + p->gotos.n >= p->options.max_table_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: table");
  const Entry e = {state, a, kind, value};
  return entry_insert(&p->actions, e);
}

static datamunge_status build_table(Parser* p) {
  for (size_t i = 0; i < p->nstates; ++i) {
    for (size_t s = 0; s < p->states[i].n; ++s) {
      const Item it = p->states[i].v[s];
      const size_t prod = (size_t)it.prod;
      if ((size_t)it.dot < p->rhs_len[prod]) {
        const size_t X = p->rhs[p->rhs_off[prod] + (size_t)it.dot];
        const size_t tr = entry_find(&p->transitions, i, X);
        if (tr == SIZE_MAX) continue;
        const int to = p->transitions.v[tr].value;
        if (!p->is_nt[X]) {
          DATAMUNGE_TRY(set_action(p, i, X, DATAMUNGE_ALGORITHMS_SLR_SHIFT, to));
        } else {
          const size_t g = entry_find(&p->gotos, i, X);
          if (p->options.max_table_entries && p->actions.n + p->gotos.n >= p->options.max_table_entries &&
              g == SIZE_MAX)
            return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: table");
          if (g != SIZE_MAX) {
            p->gotos.v[g].value = to;
          } else {
            const Entry e = {i, X, DATAMUNGE_ALGORITHMS_SLR_SHIFT, to};
            DATAMUNGE_TRY(entry_insert(&p->gotos, e));
          }
        }
      } else if (p->lhs[prod] == p->sym_start) {
        DATAMUNGE_TRY(set_action(p, i, p->sym_end, DATAMUNGE_ALGORITHMS_SLR_ACCEPT, 0));
      } else {
        const IdSet* f = &p->follow[p->lhs[prod]];
        for (size_t m = 0; m < f->n; ++m)
          DATAMUNGE_TRY(set_action(p, i, f->v[m], DATAMUNGE_ALGORITHMS_SLR_REDUCE, it.prod));
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_SLRParser_create(const datamunge_algorithms_Production* productions, size_t count,
                                                       datamunge_text start,
                                                       const datamunge_algorithms_SLROptions* options, Parser** out) {
  DATAMUNGE_TRY(validate_grammar(options, productions, count, start));
  Parser* p = (Parser*)datamunge_alloc(sizeof *p);
  if (!p) return no_memory();
  memset(p, 0, sizeof *p);
  p->options = *options;
  datamunge_status st = intern(p, productions, count, start);
  if (st == DATAMUNGE_OK) {
    p->first = (IdSet*)datamunge_alloc(p->nsym * sizeof(IdSet));
    p->follow = (IdSet*)datamunge_alloc(p->nsym * sizeof(IdSet));
    if (!p->first || !p->follow) {
      st = no_memory();
    } else {
      memset(p->first, 0, p->nsym * sizeof(IdSet));
      memset(p->follow, 0, p->nsym * sizeof(IdSet));
    }
  }
  if (st == DATAMUNGE_OK) st = compute_first(p);
  if (st == DATAMUNGE_OK) st = compute_follow(p);
  if (st == DATAMUNGE_OK) st = build_automaton(p);
  if (st == DATAMUNGE_OK) st = build_table(p);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SLRParser_free(p);
    return st;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_SLRParser_clone(const Parser* parser, Parser** out) {
  /* Construction is deterministic: rebuild from the stored grammar with the same policies. */
  const size_t count = parser->nprod - 1;
  datamunge_algorithms_Production* g =
      (datamunge_algorithms_Production*)datamunge_alloc((count ? count : 1) * sizeof *g);
  const size_t total = parser->rhs_off[parser->nprod - 1] + parser->rhs_len[parser->nprod - 1];
  datamunge_text* rhs = (datamunge_text*)datamunge_alloc((total ? total : 1) * sizeof *rhs);
  if (!g || !rhs) {
    datamunge_free(g);
    datamunge_free(rhs);
    return no_memory();
  }
  for (size_t i = 0; i < total; ++i) rhs[i] = parser->names[parser->rhs[i]];
  for (size_t i = 0; i < count; ++i) {
    g[i].lhs = parser->names[parser->lhs[i + 1]];
    g[i].rhs = rhs + parser->rhs_off[i + 1];
    g[i].rhs_count = parser->rhs_len[i + 1];
  }
  const datamunge_status st =
      datamunge_algorithms_SLRParser_create(g, count, parser->names[parser->start_sym], &parser->options, out);
  datamunge_free(g);
  datamunge_free(rhs);
  return st;
}

bool datamunge_algorithms_SLRParser_is_slr(const Parser* parser) { return !parser->has_conflict; }

size_t datamunge_algorithms_SLRParser_state_count(const Parser* parser) { return parser->nstates; }

void datamunge_algorithms_SLRParseRun_free(datamunge_algorithms_SLRParseRun* run) {
  if (!run) return;
  datamunge_free(run->depths);
  datamunge_free(run->steps);
  datamunge_free(run->stacks);
  memset(run, 0, sizeof *run);
}

/** @brief Parse-time state. */
typedef struct ParseState {
  const Parser* p;
  datamunge_algorithms_SLRParseRun* r;
  bool capture;
  int* stack;
  size_t depth, stack_cap, depths_cap, steps_cap, stacks_cap, retained;
} ParseState;

static size_t kind_length(Kind k) { return k == DATAMUNGE_ALGORITHMS_SLR_SHIFT ? 5 : 6; }

static datamunge_status record(ParseState* s, datamunge_text look, Kind kind, int value) {
  if (!s->capture) return DATAMUNGE_OK;
  const size_t adds[4] = {1, look.size, kind_length(kind), s->depth};
  for (int k = 0; k < 4; ++k) {
    if (adds[k] > SIZE_MAX - s->retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: history capacity");
    s->retained += adds[k];
    if (s->p->options.max_history_values && s->retained > s->p->options.max_history_values)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: history");
  }
  datamunge_algorithms_SLRParseRun* r = s->r;
  DATAMUNGE_TRY(reserve((void**)&r->steps, &s->steps_cap, r->step_count + 1, sizeof *r->steps));
  DATAMUNGE_TRY(reserve((void**)&r->stacks, &s->stacks_cap, r->stacks_size + s->depth, sizeof(int)));
  datamunge_algorithms_SLRParseStep* step = &r->steps[r->step_count++];
  step->input_offset = r->consumed;
  step->lookahead = look;
  step->action = kind;
  step->value = value;
  step->stack_offset = r->stacks_size;
  step->stack_size = s->depth;
  memcpy(r->stacks + r->stacks_size, s->stack, s->depth * sizeof(int));
  r->stacks_size += s->depth;
  return DATAMUNGE_OK;
}

static datamunge_status push_depth(ParseState* s, int d) {
  datamunge_algorithms_SLRParseRun* r = s->r;
  DATAMUNGE_TRY(reserve((void**)&r->depths, &s->depths_cap, r->depth_count + 1, sizeof(int)));
  r->depths[r->depth_count++] = d;
  return DATAMUNGE_OK;
}

static datamunge_status parse_loop(ParseState* s, const datamunge_text* tokens, size_t count) {
  const Parser* p = s->p;
  datamunge_algorithms_SLRParseRun* r = s->r;
  DATAMUNGE_TRY(reserve((void**)&s->stack, &s->stack_cap, 1, sizeof(int)));
  s->stack[0] = 0;
  s->depth = 1;
  if (s->capture) {
    DATAMUNGE_TRY(push_depth(s, 1));
    s->retained = 1;
  }
  for (;;) {
    if (r->actions == SIZE_MAX || (p->options.max_actions && r->actions >= p->options.max_actions))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: parse actions");
    ++r->actions;
    const datamunge_text look = r->consumed < count ? tokens[r->consumed] : datamunge_text_n(k_end, 1);
    const size_t sym = sym_find(p, look);
    const size_t at = sym == SIZE_MAX ? SIZE_MAX : entry_find(&p->actions, (size_t)s->stack[s->depth - 1], sym);
    if (at == SIZE_MAX) return record(s, look, DATAMUNGE_ALGORITHMS_SLR_REJECT, 0);
    const Entry act = p->actions.v[at];
    if (act.kind == DATAMUNGE_ALGORITHMS_SLR_ACCEPT) {
      r->accepted = r->consumed == count;
      return record(s, look, DATAMUNGE_ALGORITHMS_SLR_ACCEPT, 0);
    }
    if (act.kind == DATAMUNGE_ALGORITHMS_SLR_SHIFT) {
      DATAMUNGE_TRY(reserve((void**)&s->stack, &s->stack_cap, s->depth + 1, sizeof(int)));
      s->stack[s->depth++] = act.value;
      ++r->consumed;
      DATAMUNGE_TRY(record(s, look, DATAMUNGE_ALGORITHMS_SLR_SHIFT, act.value));
    } else {
      const size_t prod = (size_t)act.value;
      if (prod >= p->nprod) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "SLR: production index");
      if (p->rhs_len[prod] >= s->depth) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "SLR: reduction stack");
      s->depth -= p->rhs_len[prod];
      const size_t g = entry_find(&p->gotos, (size_t)s->stack[s->depth - 1], p->lhs[prod]);
      if (g == SIZE_MAX) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "SLR: missing goto");
      DATAMUNGE_TRY(reserve((void**)&s->stack, &s->stack_cap, s->depth + 1, sizeof(int)));
      s->stack[s->depth++] = p->gotos.v[g].value;
      DATAMUNGE_TRY(record(s, look, DATAMUNGE_ALGORITHMS_SLR_REDUCE, act.value));
    }
    if (s->capture) {
      if (s->depth > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: depth index");
      DATAMUNGE_TRY(push_depth(s, (int)s->depth));
    }
  }
}

datamunge_status datamunge_algorithms_SLRParser_parse(const Parser* p, const datamunge_text* tokens, size_t count,
                                                      bool capture, datamunge_algorithms_SLRParseRun* out) {
  if (p->has_conflict) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "SLR: conflicted table");
  if (p->options.max_input_tokens && count > p->options.max_input_tokens)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SLR: input tokens");
  datamunge_algorithms_SLRParseRun r;
  memset(&r, 0, sizeof r);
  for (size_t i = 0; i < count; ++i)
    if (text_eq(tokens[i], k_end, 1)) {
      *out = r;
      return DATAMUNGE_OK;
    }
  ParseState s;
  memset(&s, 0, sizeof s);
  s.p = p;
  s.r = &r;
  s.capture = capture;
  const datamunge_status st = parse_loop(&s, tokens, count);
  datamunge_free(s.stack);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SLRParseRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SLRConstruction_free(datamunge_algorithms_SLRConstruction* c) {
  if (!c) return;
  datamunge_free(c->productions);
  datamunge_free(c->rhs_storage);
  datamunge_free(c->first.keys);
  datamunge_free(c->first.offsets);
  datamunge_free(c->first.members);
  datamunge_free(c->follow.keys);
  datamunge_free(c->follow.offsets);
  datamunge_free(c->follow.members);
  datamunge_free(c->state_offsets);
  datamunge_free(c->items);
  datamunge_free(c->actions);
  memset(c, 0, sizeof *c);
}

/** @brief Fills symbol sets for every symbol (FIRST, with epsilon) or every nonterminal (FOLLOW). */
static datamunge_status symbol_sets(const Parser* p, const IdSet* sets, bool nonterminals_only,
                                    datamunge_algorithms_SLRSymbolSets* out) {
  size_t keys = 0, members = 0;
  for (size_t s = 0; s < p->nsym; ++s)
    if (!nonterminals_only || p->is_nt[s]) {
      ++keys;
      members += sets[s].n + (sets[s].eps ? 1 : 0);
    }
  out->count = keys;
  out->keys = (datamunge_text*)datamunge_alloc((keys ? keys : 1) * sizeof(datamunge_text));
  out->offsets = (size_t*)datamunge_alloc((keys + 1) * sizeof(size_t));
  out->members = (datamunge_text*)datamunge_alloc((members ? members : 1) * sizeof(datamunge_text));
  if (!out->keys || !out->offsets || !out->members) return no_memory();
  size_t k = 0, m = 0;
  for (size_t s = 0; s < p->nsym; ++s) {
    if (nonterminals_only && !p->is_nt[s]) continue;
    out->keys[k] = p->names[s];
    out->offsets[k++] = m;
    if (sets[s].eps) out->members[m++] = datamunge_text_n("", 0);
    for (size_t i = 0; i < sets[s].n; ++i) out->members[m++] = p->names[sets[s].v[i]];
  }
  out->offsets[k] = m;
  return DATAMUNGE_OK;
}

static datamunge_status inspection(const Parser* p, datamunge_algorithms_SLRConstruction* c) {
  c->production_count = p->nprod;
  const size_t total = p->rhs_off[p->nprod - 1] + p->rhs_len[p->nprod - 1];
  c->productions = (datamunge_algorithms_Production*)datamunge_alloc(p->nprod * sizeof *c->productions);
  c->rhs_storage = (datamunge_text*)datamunge_alloc(total * sizeof(datamunge_text));
  if (!c->productions || !c->rhs_storage) return no_memory();
  for (size_t i = 0; i < total; ++i) c->rhs_storage[i] = p->names[p->rhs[i]];
  for (size_t i = 0; i < p->nprod; ++i) {
    c->productions[i].lhs = p->names[p->lhs[i]];
    c->productions[i].rhs = c->rhs_storage + p->rhs_off[i];
    c->productions[i].rhs_count = p->rhs_len[i];
  }
  DATAMUNGE_TRY(symbol_sets(p, p->first, false, &c->first));
  DATAMUNGE_TRY(symbol_sets(p, p->follow, true, &c->follow));
  c->state_count = p->nstates;
  c->state_offsets = (size_t*)datamunge_alloc((p->nstates + 1) * sizeof(size_t));
  c->items = (datamunge_algorithms_SLRItemRecord*)datamunge_alloc((p->stored_items ? p->stored_items : 1) *
                                                                   sizeof *c->items);
  c->actions = (datamunge_algorithms_SLRActionRecord*)datamunge_alloc((p->actions.n ? p->actions.n : 1) *
                                                                       sizeof *c->actions);
  if (!c->state_offsets || !c->items || !c->actions) return no_memory();
  size_t at = 0;
  for (size_t i = 0; i < p->nstates; ++i) {
    c->state_offsets[i] = at;
    for (size_t k = 0; k < p->states[i].n; ++k) {
      c->items[at].production = p->states[i].v[k].prod;
      c->items[at].dot = p->states[i].v[k].dot;
      ++at;
    }
  }
  c->state_offsets[p->nstates] = at;
  c->action_count = p->actions.n;
  for (size_t i = 0; i < p->actions.n; ++i) {
    const Entry* e = &p->actions.v[i];
    c->actions[i].state = (int)e->state;
    c->actions[i].terminal = p->names[e->sym];
    c->actions[i].action = e->kind;
    c->actions[i].value = e->value;
  }
  c->conflicts = p->conflicts;
  c->selected_work = p->work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_SLRParser_inspection(const Parser* p, datamunge_algorithms_SLRConstruction* out) {
  datamunge_algorithms_SLRConstruction c;
  memset(&c, 0, sizeof c);
  const datamunge_status st = inspection(p, &c);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SLRConstruction_free(&c);
    return st;
  }
  *out = c;
  return DATAMUNGE_OK;
}
