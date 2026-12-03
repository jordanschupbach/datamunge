/** @file ll1_parser.c
 *  @brief FIRST/FOLLOW fixed points, earliest-rule predictive table and table-driven parsing. */
#include <datamunge/algorithms/ll1_parser.h>

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_text Text;
typedef datamunge_algorithms_Production Production;
typedef datamunge_algorithms_LL1Build Build;
typedef datamunge_algorithms_LL1ParseTrace Trace;

static const char ll1_end_chars[2] = "$";
static const char ll1_eps_chars[1] = "";

/** @brief Largest std::vector<std::string> (32-byte strings) the C++ parser could hold. */
#define LL1_MAX_SYMBOLS ((size_t)PTRDIFF_MAX / 32)

static Text ll1_end(void) { return datamunge_text_n(ll1_end_chars, 1); }
static Text ll1_eps(void) { return datamunge_text_n(ll1_eps_chars, 0); }

/** @brief std::string ordering: bytewise over the common prefix, then by length. */
static int ll1_cmp(Text a, Text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : a.size > b.size ? 1 : 0;
}
static bool ll1_eq(Text a, Text b) { return a.size == b.size && (!a.size || memcmp(a.data, b.data, a.size) == 0); }
static bool ll1_is_end(Text t) { return t.size == 1 && t.data[0] == '$'; }

static datamunge_status ll1_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LL1 count geometry");
  *count += amount;
  return DATAMUNGE_OK;
}

static datamunge_status ll1_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "LL1: out of memory"); }

/* ---------------------------------------------------------------- id sets */

/** @brief Sorted set of symbol ids. */
typedef struct ll1_set {
  size_t* ids;
  size_t size, cap;
} ll1_set;

static bool ll1_set_has(const ll1_set* s, size_t id) {
  size_t lo = 0, hi = s->size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (s->ids[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  return lo < s->size && s->ids[lo] == id;
}

/** @brief Inserts @p id; @p added reports whether it was new. */
static datamunge_status ll1_set_insert(ll1_set* s, size_t id, bool* added) {
  size_t lo = 0, hi = s->size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (s->ids[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  *added = false;
  if (lo < s->size && s->ids[lo] == id) return DATAMUNGE_OK;
  if (s->size == s->cap) {
    const size_t cap = s->cap ? s->cap * 2 : 4;
    if (cap > SIZE_MAX / sizeof(size_t)) return ll1_oom();
    size_t* p = (size_t*)datamunge_realloc(s->ids, cap * sizeof(size_t));
    if (!p) return ll1_oom();
    s->ids = p;
    s->cap = cap;
  }
  memmove(s->ids + lo + 1, s->ids + lo, (s->size - lo) * sizeof(size_t));
  s->ids[lo] = id;
  ++s->size;
  *added = true;
  return DATAMUNGE_OK;
}

static void ll1_set_free(ll1_set* s) {
  datamunge_free(s->ids);
  memset(s, 0, sizeof *s);
}

/* ---------------------------------------------------------------- build */

/** @brief Build state; symbol ids are positions in the sorted symbol array. */
typedef struct ll1_builder {
  const Production* ps;
  size_t count;
  Text* symbols;
  int* kinds;
  size_t n;          /**< Symbol count. */
  size_t* lhs;       /**< Production lhs ids. */
  size_t* rhs_off;   /**< Production rhs offsets (count + 1). */
  size_t* rhs;       /**< Rhs ids. */
  ll1_set* first;    /**< FIRST per symbol. */
  ll1_set* follow;   /**< FOLLOW per symbol. */
  ll1_set seq;       /**< first_of_seq scratch. */
  ll1_set add;       /**< compute_first scratch. */
  datamunge_algorithms_LL1BuildWork work;
  /* Table rows per nonterminal: (lookahead, production) sorted by lookahead. */
  size_t** cell_look;
  int** cell_prod;
  size_t* cell_size;
  size_t* cell_cap;
  datamunge_algorithms_LL1Conflict* conflicts;
  size_t conflict_count, conflict_cap;
  size_t* order_tmp; /**< Sort scratch. */
} ll1_builder;

static void ll1_text_sort(Text* a, Text* tmp, size_t lo, size_t hi) {
  if (hi - lo < 2) return;
  const size_t mid = lo + (hi - lo) / 2;
  ll1_text_sort(a, tmp, lo, mid);
  ll1_text_sort(a, tmp, mid, hi);
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) tmp[k++] = ll1_cmp(a[j], a[i]) < 0 ? a[j++] : a[i++];
  while (i < mid) tmp[k++] = a[i++];
  while (j < hi) tmp[k++] = a[j++];
  memcpy(a + lo, tmp + lo, (hi - lo) * sizeof *a);
}

static size_t ll1_find(const Text* sorted, size_t n, Text t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (ll1_cmp(sorted[mid], t) < 0) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static bool ll1_defined(const Production* ps, size_t count, Text t) {
  for (size_t i = 0; i < count; ++i)
    if (ll1_eq(ps[i].lhs, t)) return true;
  return false;
}

/** @brief Grammar validation in the C++ order. */
static datamunge_status ll1_validate(const Production* ps, size_t count, Text start) {
  if (start.size == 0 || ll1_is_end(start) || count == 0 || !ll1_defined(ps, count, start))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LL1 defined nonempty start required");
  if (count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LL1 production index geometry");
  size_t symbols = 0;
  for (size_t i = 0; i < count; ++i) {
    if (ps[i].lhs.size == 0 || ll1_is_end(ps[i].lhs))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LL1 reserved/empty lhs");
    DATAMUNGE_TRY(ll1_add(&symbols, ps[i].rhs_count));
    for (size_t k = 0; k < ps[i].rhs_count; ++k)
      if (ps[i].rhs[k].size == 0 || ll1_is_end(ps[i].rhs[k]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LL1 epsilon must be empty rhs; reserved end marker");
  }
  return DATAMUNGE_OK;
}

static datamunge_status ll1_insert_first(ll1_builder* b, size_t sym, size_t t, bool* added) {
  DATAMUNGE_TRY(ll1_set_insert(&b->first[sym], t, added));
  if (*added) DATAMUNGE_TRY(ll1_add(&b->work.first_insertions, 1));
  return DATAMUNGE_OK;
}
static datamunge_status ll1_insert_follow(ll1_builder* b, size_t sym, size_t t, bool* added) {
  DATAMUNGE_TRY(ll1_set_insert(&b->follow[sym], t, added));
  if (*added) DATAMUNGE_TRY(ll1_add(&b->work.follow_insertions, 1));
  return DATAMUNGE_OK;
}

/** @brief FIRST of the id sequence [seq, seq + len) into b->seq (epsilon id 0 when nullable). */
static datamunge_status ll1_first_of_seq(ll1_builder* b, const size_t* seq, size_t len) {
  b->seq.size = 0;
  bool all_nullable = true, added;
  for (size_t i = 0; i < len; ++i) {
    const ll1_set* fs = &b->first[seq[i]];
    for (size_t k = 0; k < fs->size; ++k)
      if (fs->ids[k] != 0) DATAMUNGE_TRY(ll1_set_insert(&b->seq, fs->ids[k], &added));
    if (!ll1_set_has(fs, 0)) {
      all_nullable = false;
      break;
    }
  }
  if (all_nullable) DATAMUNGE_TRY(ll1_set_insert(&b->seq, 0, &added));
  return DATAMUNGE_OK;
}

static datamunge_status ll1_compute_first(ll1_builder* b) {
  bool added;
  for (size_t s = 0; s < b->n; ++s)
    if (b->kinds[s] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_TERMINAL) DATAMUNGE_TRY(ll1_insert_first(b, s, s, &added));
  bool changed = true;
  while (changed) {
    DATAMUNGE_TRY(ll1_add(&b->work.first_passes, 1));
    changed = false;
    for (size_t p = 0; p < b->count; ++p) {
      b->add.size = 0;
      const size_t lo = b->rhs_off[p], hi = b->rhs_off[p + 1];
      if (lo == hi) {
        DATAMUNGE_TRY(ll1_set_insert(&b->add, 0, &added));
      } else {
        bool all_nullable = true;
        for (size_t i = lo; i < hi; ++i) {
          const ll1_set* fs = &b->first[b->rhs[i]];
          for (size_t k = 0; k < fs->size; ++k)
            if (fs->ids[k] != 0) DATAMUNGE_TRY(ll1_set_insert(&b->add, fs->ids[k], &added));
          if (!ll1_set_has(fs, 0)) {
            all_nullable = false;
            break;
          }
        }
        if (all_nullable) DATAMUNGE_TRY(ll1_set_insert(&b->add, 0, &added));
      }
      for (size_t k = 0; k < b->add.size; ++k) {
        DATAMUNGE_TRY(ll1_insert_first(b, b->lhs[p], b->add.ids[k], &added));
        if (added) changed = true;
      }
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status ll1_compute_follow(ll1_builder* b, size_t start, size_t end) {
  bool added;
  DATAMUNGE_TRY(ll1_insert_follow(b, start, end, &added));
  bool changed = true;
  while (changed) {
    DATAMUNGE_TRY(ll1_add(&b->work.follow_passes, 1));
    changed = false;
    for (size_t p = 0; p < b->count; ++p) {
      const size_t lo = b->rhs_off[p], hi = b->rhs_off[p + 1];
      for (size_t i = lo; i < hi; ++i) {
        const size_t B = b->rhs[i];
        if (b->kinds[B] != DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL) continue;
        DATAMUNGE_TRY(ll1_first_of_seq(b, b->rhs + i + 1, hi - i - 1));
        for (size_t k = 0; k < b->seq.size; ++k)
          if (b->seq.ids[k] != 0) {
            DATAMUNGE_TRY(ll1_insert_follow(b, B, b->seq.ids[k], &added));
            if (added) changed = true;
          }
        if (i + 1 == hi || ll1_set_has(&b->seq, 0)) {
          const size_t L = b->lhs[p];
          for (size_t k = 0; k < b->follow[L].size; ++k) {
            DATAMUNGE_TRY(ll1_insert_follow(b, B, b->follow[L].ids[k], &added));
            if (added) changed = true;
          }
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status ll1_insert_entry(ll1_builder* b, size_t nt, size_t look, int production) {
  DATAMUNGE_TRY(ll1_add(&b->work.table_attempts, 1));
  size_t* looks = b->cell_look[nt];
  size_t lo = 0, hi = b->cell_size[nt];
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (looks[mid] < look) lo = mid + 1;
    else hi = mid;
  }
  if (lo < b->cell_size[nt] && looks[lo] == look) {
    const int retained = b->cell_prod[nt][lo];
    if (retained != production) {
      DATAMUNGE_TRY(ll1_add(&b->work.conflicts, 1));
      if (b->conflict_count == b->conflict_cap) {
        const size_t cap = b->conflict_cap ? b->conflict_cap * 2 : 8;
        if (cap > SIZE_MAX / sizeof *b->conflicts) return ll1_oom();
        void* q = datamunge_realloc(b->conflicts, cap * sizeof *b->conflicts);
        if (!q) return ll1_oom();
        b->conflicts = (datamunge_algorithms_LL1Conflict*)q;
        b->conflict_cap = cap;
      }
      datamunge_algorithms_LL1Conflict* c = &b->conflicts[b->conflict_count++];
      c->nonterminal = nt;
      c->lookahead = look;
      c->retained = retained;
      c->incoming = production;
    }
    return DATAMUNGE_OK;
  }
  if (b->cell_size[nt] == b->cell_cap[nt]) {
    const size_t cap = b->cell_cap[nt] ? b->cell_cap[nt] * 2 : 4;
    if (cap > SIZE_MAX / sizeof(size_t)) return ll1_oom();
    size_t* l = (size_t*)datamunge_realloc(b->cell_look[nt], cap * sizeof(size_t));
    if (!l) return ll1_oom();
    b->cell_look[nt] = l;
    int* q = (int*)datamunge_realloc(b->cell_prod[nt], cap * sizeof(int));
    if (!q) return ll1_oom();
    b->cell_prod[nt] = q;
    b->cell_cap[nt] = cap;
  }
  const size_t m = b->cell_size[nt] - lo;
  memmove(b->cell_look[nt] + lo + 1, b->cell_look[nt] + lo, m * sizeof(size_t));
  memmove(b->cell_prod[nt] + lo + 1, b->cell_prod[nt] + lo, m * sizeof(int));
  b->cell_look[nt][lo] = look;
  b->cell_prod[nt][lo] = production;
  ++b->cell_size[nt];
  return DATAMUNGE_OK;
}

static datamunge_status ll1_build_table(ll1_builder* b) {
  for (size_t p = 0; p < b->count; ++p) {
    const size_t lo = b->rhs_off[p], hi = b->rhs_off[p + 1], L = b->lhs[p];
    DATAMUNGE_TRY(ll1_first_of_seq(b, b->rhs + lo, hi - lo));
    /* The scratch set is reused by nothing below, so iterate it directly. */
    for (size_t k = 0; k < b->seq.size; ++k)
      if (b->seq.ids[k] != 0) DATAMUNGE_TRY(ll1_insert_entry(b, L, b->seq.ids[k], (int)p));
    if (ll1_set_has(&b->seq, 0))
      for (size_t k = 0; k < b->follow[L].size; ++k)
        DATAMUNGE_TRY(ll1_insert_entry(b, L, b->follow[L].ids[k], (int)p));
  }
  return DATAMUNGE_OK;
}

/** @brief Copies sets into CSR arrays. */
static datamunge_status ll1_csr(const ll1_set* sets, size_t n, size_t** offsets, size_t** members) {
  size_t total = 0;
  for (size_t s = 0; s < n; ++s) total += sets[s].size;
  *offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  *members = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  if (!*offsets || !*members) return ll1_oom();
  size_t k = 0;
  for (size_t s = 0; s < n; ++s) {
    (*offsets)[s] = k;
    if (sets[s].size) memcpy(*members + k, sets[s].ids, sets[s].size * sizeof(size_t));
    k += sets[s].size;
  }
  (*offsets)[n] = k;
  return DATAMUNGE_OK;
}

static datamunge_status ll1_build_body(ll1_builder* b, Text start, Build* out) {
  const Production* ps = b->ps;
  const size_t count = b->count;
  size_t total = 2 + count; /* markers + every lhs */
  for (size_t i = 0; i < count; ++i) total += ps[i].rhs_count; /* validated not to overflow */
  if (total > SIZE_MAX / sizeof(Text) / 2) return ll1_oom();
  Text* all = (Text*)datamunge_alloc(total * sizeof(Text));
  Text* tmp = (Text*)datamunge_alloc(total * sizeof(Text));
  if (!all || !tmp) {
    datamunge_free(all);
    datamunge_free(tmp);
    return ll1_oom();
  }
  size_t k = 0;
  all[k++] = ll1_eps();
  all[k++] = ll1_end();
  for (size_t i = 0; i < count; ++i) {
    all[k++] = ps[i].lhs;
    for (size_t j = 0; j < ps[i].rhs_count; ++j) all[k++] = ps[i].rhs[j];
  }
  ll1_text_sort(all, tmp, 0, total);
  datamunge_free(tmp);
  size_t n = 0;
  for (size_t i = 0; i < total; ++i)
    if (n == 0 || !ll1_eq(all[n - 1], all[i])) all[n++] = all[i];
  b->symbols = all;
  b->n = n;
  b->kinds = (int*)datamunge_calloc(n, sizeof(int));
  b->lhs = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
  b->rhs_off = (size_t*)datamunge_alloc((count + 1) * sizeof(size_t));
  b->rhs = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  b->first = (ll1_set*)datamunge_calloc(n, sizeof(ll1_set));
  b->follow = (ll1_set*)datamunge_calloc(n, sizeof(ll1_set));
  b->cell_look = (size_t**)datamunge_calloc(n, sizeof(size_t*));
  b->cell_prod = (int**)datamunge_calloc(n, sizeof(int*));
  b->cell_size = (size_t*)datamunge_calloc(n, sizeof(size_t));
  b->cell_cap = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!b->kinds || !b->lhs || !b->rhs_off || !b->rhs || !b->first || !b->follow || !b->cell_look || !b->cell_prod ||
      !b->cell_size || !b->cell_cap)
    return ll1_oom();
  for (size_t i = 0; i < count; ++i) b->kinds[ll1_find(all, n, ps[i].lhs)] = DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL;
  size_t r = 0;
  for (size_t i = 0; i < count; ++i) {
    b->lhs[i] = ll1_find(all, n, ps[i].lhs);
    b->rhs_off[i] = r;
    for (size_t j = 0; j < ps[i].rhs_count; ++j) {
      const size_t id = ll1_find(all, n, ps[i].rhs[j]);
      b->rhs[r++] = id;
      if (b->kinds[id] != DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL)
        b->kinds[id] = DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_TERMINAL;
    }
  }
  b->rhs_off[count] = r;
  DATAMUNGE_TRY(ll1_compute_first(b));
  DATAMUNGE_TRY(ll1_compute_follow(b, ll1_find(all, n, start), ll1_find(all, n, ll1_end())));
  DATAMUNGE_TRY(ll1_build_table(b));

  out->symbols = all;
  b->symbols = NULL;
  out->kinds = b->kinds;
  b->kinds = NULL;
  out->symbol_count = n;
  DATAMUNGE_TRY(ll1_csr(b->first, n, &out->first_offsets, &out->first));
  DATAMUNGE_TRY(ll1_csr(b->follow, n, &out->follow_offsets, &out->follow));
  size_t cells = 0;
  for (size_t s = 0; s < n; ++s) cells += b->cell_size[s];
  out->table = (datamunge_algorithms_LL1TableEntry*)datamunge_alloc((cells ? cells : 1) * sizeof *out->table);
  if (!out->table) return ll1_oom();
  k = 0;
  for (size_t s = 0; s < n; ++s)
    for (size_t c = 0; c < b->cell_size[s]; ++c) {
      out->table[k].nonterminal = s;
      out->table[k].lookahead = b->cell_look[s][c];
      out->table[k].production = b->cell_prod[s][c];
      ++k;
    }
  out->table_count = cells;
  out->conflicts = b->conflicts;
  b->conflicts = NULL;
  out->conflict_count = b->conflict_count;
  out->work = b->work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ll1_build(const Production* productions, size_t count, Text start, Build* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(ll1_validate(productions, count, start));
  ll1_builder b;
  memset(&b, 0, sizeof b);
  b.ps = productions;
  b.count = count;
  const datamunge_status s = ll1_build_body(&b, start, out);
  for (size_t i = 0; i < b.n; ++i) {
    if (b.first) ll1_set_free(&b.first[i]);
    if (b.follow) ll1_set_free(&b.follow[i]);
    if (b.cell_look) datamunge_free(b.cell_look[i]);
    if (b.cell_prod) datamunge_free(b.cell_prod[i]);
  }
  ll1_set_free(&b.seq);
  ll1_set_free(&b.add);
  datamunge_free(b.symbols);
  datamunge_free(b.kinds);
  datamunge_free(b.lhs);
  datamunge_free(b.rhs_off);
  datamunge_free(b.rhs);
  datamunge_free(b.first);
  datamunge_free(b.follow);
  datamunge_free(b.cell_look);
  datamunge_free(b.cell_prod);
  datamunge_free(b.cell_size);
  datamunge_free(b.cell_cap);
  datamunge_free(b.conflicts);
  if (s != DATAMUNGE_OK) datamunge_algorithms_LL1Build_free(out);
  return s;
}

void datamunge_algorithms_LL1Build_free(Build* b) {
  if (!b) return;
  datamunge_free(b->symbols);
  datamunge_free(b->kinds);
  datamunge_free(b->first_offsets);
  datamunge_free(b->first);
  datamunge_free(b->follow_offsets);
  datamunge_free(b->follow);
  datamunge_free(b->table);
  datamunge_free(b->conflicts);
  memset(b, 0, sizeof *b);
}

/* ---------------------------------------------------------------- parse */

void datamunge_algorithms_LL1ParseTrace_free(Trace* t) {
  if (!t) return;
  datamunge_free(t->events);
  datamunge_free(t->stacks);
  memset(t, 0, sizeof *t);
}

static datamunge_status ll1_admit(Trace* t, size_t amount, size_t cap) {
  if (cap && (t->captured_entries > cap || amount > cap - t->captured_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LL1 actual capture quota");
  return ll1_add(&t->captured_entries, amount);
}

/** @brief Growable symbol array. */
typedef struct ll1_texts {
  Text* data;
  size_t size, cap;
} ll1_texts;

static datamunge_status ll1_reserve(ll1_texts* v, size_t extra) {
  if (extra <= v->cap - v->size) return DATAMUNGE_OK;
  if (extra > SIZE_MAX / sizeof(Text) / 2 - v->size) return ll1_oom();
  size_t cap = v->cap ? v->cap : 8;
  while (cap - v->size < extra) cap *= 2;
  Text* p = (Text*)datamunge_realloc(v->data, cap * sizeof(Text));
  if (!p) return ll1_oom();
  v->data = p;
  v->cap = cap;
  return DATAMUNGE_OK;
}

static datamunge_status ll1_append(ll1_texts* dst, const Text* src, size_t n) {
  DATAMUNGE_TRY(ll1_reserve(dst, n));
  if (n) memcpy(dst->data + dst->size, src, n * sizeof(Text));
  dst->size += n;
  return DATAMUNGE_OK;
}

typedef struct ll1_parse_in {
  const Production* ps;
  const Text* nts;
  size_t nt_count;
  const datamunge_algorithms_LL1TextEntry* table;
  size_t table_count;
} ll1_parse_in;

static bool ll1_is_nt(const ll1_parse_in* in, Text t) {
  const size_t i = ll1_find(in->nts, in->nt_count, t);
  return i < in->nt_count && ll1_eq(in->nts[i], t);
}

static int ll1_lookup(const ll1_parse_in* in, Text nt, Text look) {
  size_t lo = 0, hi = in->table_count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const datamunge_algorithms_LL1TextEntry* e = &in->table[mid];
    int c = ll1_cmp(e->nonterminal, nt);
    if (c == 0) c = ll1_cmp(e->lookahead, look);
    if (c < 0) lo = mid + 1;
    else hi = mid;
  }
  if (lo < in->table_count && ll1_eq(in->table[lo].nonterminal, nt) && ll1_eq(in->table[lo].lookahead, look))
    return in->table[lo].production;
  return -1;
}

static datamunge_status ll1_run(const ll1_parse_in* in, Text start, const Text* tokens, size_t token_count,
                                size_t max_steps, bool capture, size_t cap, ll1_texts* stack, ll1_texts* stacks,
                                size_t* event_cap, Trace* out) {
  datamunge_algorithms_LL1ParseAnalysis* a = &out->analysis;
  DATAMUNGE_TRY(ll1_reserve(stack, 2));
  stack->data[0] = ll1_end();
  stack->data[1] = start;
  stack->size = 2;
  if (capture) {
    out->initial_stack[0] = ll1_end();
    out->initial_stack[1] = start;
  }
  size_t ip = 0;
  while (a->steps < max_steps) {
    const Text top = stack->data[stack->size - 1];
    const Text look = ip < token_count ? tokens[ip] : ll1_end();
    datamunge_algorithms_LL1ParseAction action = DATAMUNGE_ALGORITHMS_LL1PARSEACTION_REJECT;
    datamunge_algorithms_LL1ParseStatus status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT;
    int production = -1;
    bool finished = false;
    size_t after_size = stack->size;
    if (ll1_is_end(top)) {
      finished = true;
      if (ll1_is_end(look) && ip == token_count) {
        action = DATAMUNGE_ALGORITHMS_LL1PARSEACTION_ACCEPT;
        status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_ACCEPTED;
      } else {
        status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_EXTRA_INPUT;
      }
    } else if (!ll1_is_nt(in, top)) {
      if (ll1_eq(top, look)) {
        action = DATAMUNGE_ALGORITHMS_LL1PARSEACTION_MATCH;
        --after_size;
      } else {
        status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_TERMINAL_MISMATCH;
        finished = true;
      }
    } else {
      production = ll1_lookup(in, top, look);
      if (production < 0) {
        status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_NO_ENTRY;
        finished = true;
      } else {
        action = DATAMUNGE_ALGORITHMS_LL1PARSEACTION_EXPAND;
        const size_t size = in->ps[production].rhs_count;
        --after_size;
        if (size > LL1_MAX_SYMBOLS - after_size)
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LL1 actual stack geometry");
        after_size += size;
      }
    }
    datamunge_algorithms_LL1ParseEvent* ev = NULL;
    if (capture) {
      size_t records = 1;
      DATAMUNGE_TRY(ll1_add(&records, stack->size));
      DATAMUNGE_TRY(ll1_add(&records, after_size));
      DATAMUNGE_TRY(ll1_admit(out, records, cap));
      if (out->event_count == *event_cap) {
        const size_t c = *event_cap ? *event_cap * 2 : 16;
        if (c > SIZE_MAX / sizeof *out->events) return ll1_oom();
        void* p = datamunge_realloc(out->events, c * sizeof *out->events);
        if (!p) return ll1_oom();
        out->events = (datamunge_algorithms_LL1ParseEvent*)p;
        *event_cap = c;
      }
      ev = &out->events[out->event_count];
      ev->step = a->steps;
      ev->input_offset = ip;
      ev->top = top;
      ev->lookahead = look;
      ev->action = action;
      ev->production = production;
      ev->before_offset = stacks->size;
      ev->before_count = stack->size;
      DATAMUNGE_TRY(ll1_append(stacks, stack->data, stack->size));
    }
    if (action == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_MATCH) {
      --stack->size;
      ++ip;
    } else if (action == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_EXPAND) {
      const Production* p = &in->ps[production];
      DATAMUNGE_TRY(ll1_reserve(stack, p->rhs_count));
      --stack->size;
      for (size_t k = p->rhs_count; k-- > 0;) stack->data[stack->size++] = p->rhs[k];
    }
    ++a->steps;
    a->consumed = ip;
    a->remaining_stack = stack->size;
    if (a->maximum_stack < stack->size) a->maximum_stack = stack->size;
    if (capture) {
      ev->after_offset = stacks->size;
      ev->after_count = stack->size;
      DATAMUNGE_TRY(ll1_append(stacks, stack->data, stack->size));
      ++out->event_count;
    }
    if (finished) {
      a->status = status;
      a->accepted = status == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_ACCEPTED;
      return DATAMUNGE_OK;
    }
  }
  a->status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT;
  a->consumed = ip;
  a->remaining_stack = stack->size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_ll1_parse(const Production* productions, size_t count, Text start,
                                                const Text* nonterminals, size_t nonterminal_count,
                                                const datamunge_algorithms_LL1TextEntry* table, size_t table_count,
                                                size_t conflict_count, const Text* tokens, size_t token_count,
                                                size_t max_steps, int trace, size_t max_entries, Trace* out) {
  (void)count;
  memset(out, 0, sizeof *out);
  out->analysis.status = DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT;
  out->analysis.maximum_stack = 2;
  out->analysis.remaining_stack = 2;
  if (conflict_count)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, trace ? "LL1 tracing refuses conflicting table"
                                                        : "LL1 parsing refuses conflicting table");
  if (token_count >= LL1_MAX_SYMBOLS || max_steps == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LL1 input/action geometry");
  for (size_t i = 0; i < token_count; ++i)
    if (tokens[i].size == 0 || ll1_is_end(tokens[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LL1 reserved/empty input token");
  if (trace) {
    size_t records = token_count;
    DATAMUNGE_TRY(ll1_add(&records, 2));
    DATAMUNGE_TRY(ll1_admit(out, records, max_entries));
  }
  const ll1_parse_in in = {productions, nonterminals, nonterminal_count, table, table_count};
  ll1_texts stack = {NULL, 0, 0}, stacks = {NULL, 0, 0};
  size_t event_cap = 0;
  const datamunge_status s =
      ll1_run(&in, start, tokens, token_count, max_steps, trace != 0, max_entries, &stack, &stacks, &event_cap, out);
  datamunge_free(stack.data);
  out->stacks = stacks.data;
  out->stack_count = stacks.size;
  if (s != DATAMUNGE_OK) datamunge_algorithms_LL1ParseTrace_free(out);
  return s;
}
