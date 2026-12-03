/** @file davis_putnam.c
 *  @brief Canonical checked finite-CNF Davis-Putnam kernel and formula snapshots (see davis_putnam.h).
 *
 *  A formula is a set of clauses (sorted distinct literals) kept in a hash set for deduplication and
 *  ordered lexicographically (as std::set<std::set<int>>) when it is complete. */
#include <datamunge/algorithms/davis_putnam.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Checked size sum. */
static datamunge_status dp_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Davis-Putnam count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Optional inclusive ceiling. */
static datamunge_status dp_cap(size_t value, size_t limit) {
  if (limit && value > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Davis-Putnam resource limit");
  return DATAMUNGE_OK;
}

/** @brief A set of distinct sorted clauses. */
typedef struct dp_set {
  int* lits;
  size_t lits_size, lits_cap;
  size_t* off;
  size_t* len;
  size_t count, cap;
  size_t* slots; /* open addressing: clause index + 1, 0 = empty */
  size_t slot_cap;
  size_t* order; /* lexicographic order after dp_finish */
} dp_set;

/** @brief Releases a set. */
static void dp_set_free(dp_set* s) {
  datamunge_free(s->lits);
  datamunge_free(s->off);
  datamunge_free(s->len);
  datamunge_free(s->slots);
  datamunge_free(s->order);
  memset(s, 0, sizeof *s);
}

/** @brief Hash of a clause. */
static size_t dp_hash(const int* c, size_t n) {
  uint64_t h = 1469598103934665603ULL ^ n;
  for (size_t i = 0; i < n; ++i) {
    h ^= (uint32_t)c[i];
    h *= 1099511628211ULL;
  }
  return (size_t)(h ^ (h >> 29));
}

/** @brief Whether stored clause @p k equals @p c. */
static int dp_equal(const dp_set* s, size_t k, const int* c, size_t n) {
  return s->len[k] == n && (n == 0 || memcmp(s->lits + s->off[k], c, n * sizeof(int)) == 0);
}

/** @brief Places index @p k in the hash table (capacity available). */
static void dp_slot_put(dp_set* s, size_t k) {
  size_t i = dp_hash(s->lits + s->off[k], s->len[k]) & (s->slot_cap - 1);
  while (s->slots[i]) i = (i + 1) & (s->slot_cap - 1);
  s->slots[i] = k + 1;
}

/** @brief Inserts clause @p c (sorted, distinct); *inserted tells whether it was new. */
static datamunge_status dp_insert(dp_set* s, const int* c, size_t n, int* inserted) {
  if (s->slot_cap) {
    size_t i = dp_hash(c, n) & (s->slot_cap - 1);
    while (s->slots[i]) {
      if (dp_equal(s, s->slots[i] - 1, c, n)) {
        *inserted = 0;
        return DATAMUNGE_OK;
      }
      i = (i + 1) & (s->slot_cap - 1);
    }
  }
  if (s->count == s->cap) {
    const size_t next = s->cap ? 2 * s->cap : 16;
    size_t* off = datamunge_realloc(s->off, next * sizeof(size_t));
    if (!off) return DATAMUNGE_NO_MEMORY;
    s->off = off;
    size_t* len = datamunge_realloc(s->len, next * sizeof(size_t));
    if (!len) return DATAMUNGE_NO_MEMORY;
    s->len = len;
    s->cap = next;
  }
  if (n > s->lits_cap - s->lits_size) {
    size_t next = s->lits_cap ? 2 * s->lits_cap : 64;
    while (next - s->lits_size < n) next *= 2;
    int* lits = datamunge_realloc(s->lits, next * sizeof(int));
    if (!lits) return DATAMUNGE_NO_MEMORY;
    s->lits = lits;
    s->lits_cap = next;
  }
  if (2 * (s->count + 1) > s->slot_cap) {
    const size_t next = s->slot_cap ? 2 * s->slot_cap : 32;
    size_t* slots = datamunge_calloc(next, sizeof(size_t));
    if (!slots) return DATAMUNGE_NO_MEMORY;
    datamunge_free(s->slots);
    s->slots = slots;
    s->slot_cap = next;
    for (size_t k = 0; k < s->count; ++k) dp_slot_put(s, k);
  }
  const size_t k = s->count++;
  s->off[k] = s->lits_size;
  s->len[k] = n;
  if (n) memcpy(s->lits + s->lits_size, c, n * sizeof(int));
  s->lits_size += n;
  dp_slot_put(s, k);
  *inserted = 1;
  return DATAMUNGE_OK;
}

/** @brief Lexicographic comparison of stored clauses @p a and @p b. */
static int dp_less(const dp_set* s, size_t a, size_t b) {
  const int* x = s->lits + s->off[a];
  const int* y = s->lits + s->off[b];
  const size_t nx = s->len[a], ny = s->len[b];
  for (size_t i = 0; i < nx && i < ny; ++i) {
    if (x[i] < y[i]) return 1;
    if (y[i] < x[i]) return 0;
  }
  return nx < ny;
}

/** @brief Orders the clauses lexicographically into s->order. */
static datamunge_status dp_finish(dp_set* s) {
  const size_t n = s->count;
  datamunge_free(s->order);
  s->order = datamunge_alloc((n ? 2 * n : 1) * sizeof(size_t));
  if (!s->order) return DATAMUNGE_NO_MEMORY;
  size_t* v = s->order;
  size_t* tmp = v + n;
  for (size_t i = 0; i < n; ++i) v[i] = i;
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = dp_less(s, v[j], v[i]) ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof(size_t));
  }
  return DATAMUNGE_OK;
}

/** @brief Whether sorted clause @p c contains @p x. */
static int dp_contains(const int* c, size_t n, int x) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (c[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo < n && c[lo] == x;
}

/** @brief Whether a sorted clause contains a complementary pair. */
static int dp_tautology(const int* c, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (dp_contains(c, n, -c[i])) return 1;
  return 0;
}

/** @brief Ascending int comparison. */
static int dp_cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

/** @brief Sorts and deduplicates @p c in place; returns the new length. */
static size_t dp_normalize(int* c, size_t n) {
  qsort(c, n, sizeof(int), dp_cmp_int);
  size_t u = 0;
  for (size_t i = 0; i < n; ++i)
    if (u == 0 || c[i] != c[u - 1]) c[u++] = c[i];
  return u;
}

/** @brief Copies an ordered set into a formula after charging its entries. */
static datamunge_status dp_snapshot(const dp_set* f, size_t* used, size_t limit, datamunge_algorithms_DpFormula* out) {
  size_t cost = 0;
  DATAMUNGE_TRY(dp_add(1, f->count, &cost));
  for (size_t k = 0; k < f->count; ++k) DATAMUNGE_TRY(dp_add(cost, f->len[k], &cost));
  DATAMUNGE_TRY(dp_add(*used, cost, used));
  DATAMUNGE_TRY(dp_cap(*used, limit));
  out->offsets = datamunge_alloc((f->count + 1) * sizeof(size_t));
  out->literals = datamunge_alloc((f->lits_size ? f->lits_size : 1) * sizeof(int));
  if (!out->offsets || !out->literals) {
    datamunge_algorithms_DpFormula_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  out->clause_count = f->count;
  size_t at = 0;
  out->offsets[0] = 0;
  for (size_t r = 0; r < f->count; ++r) {
    const size_t k = f->order[r];
    if (f->len[k]) memcpy(out->literals + at, f->lits + f->off[k], f->len[k] * sizeof(int));
    at += f->len[k];
    out->offsets[r + 1] = at;
  }
  return DATAMUNGE_OK;
}

/** @brief Appends a step to a trace. */
static datamunge_status dp_push_step(datamunge_algorithms_DpTrace* t, size_t* capacity, const datamunge_algorithms_DpStep* s) {
  if (t->step_count == *capacity) {
    const size_t next = *capacity ? 2 * *capacity : 8;
    datamunge_algorithms_DpStep* p = datamunge_realloc(t->steps, next * sizeof *p);
    if (!p) return DATAMUNGE_NO_MEMORY;
    t->steps = p;
    *capacity = next;
  }
  t->steps[t->step_count++] = *s;
  return DATAMUNGE_OK;
}

/** @brief Scratch buffers of the kernel. */
typedef struct dp_scratch {
  int* buf;
  size_t buf_cap;
  size_t* pos;
  size_t* neg;
  size_t pn_cap;
} dp_scratch;

/** @brief Ensures room for @p n ints in the scratch clause buffer. */
static datamunge_status dp_reserve(dp_scratch* w, size_t n) {
  if (n <= w->buf_cap) return DATAMUNGE_OK;
  int* p = datamunge_realloc(w->buf, (n ? n : 1) * sizeof(int));
  if (!p) return DATAMUNGE_NO_MEMORY;
  w->buf = p;
  w->buf_cap = n;
  return DATAMUNGE_OK;
}

/** @brief The solver loop over @p f (consumed); results in *sat and the optional trace. */
static datamunge_status dp_loop(int n, dp_set* f, datamunge_algorithms_DpTrace* trace, size_t clause_limit,
                                size_t pair_limit, size_t entry_limit, dp_scratch* w, bool* sat) {
  (void)n;
  datamunge_algorithms_DpWork work;
  memset(&work, 0, sizeof work);
  work.peak_clauses = f->count;
  size_t entries = 0, step_capacity = 0;
  DATAMUNGE_TRY(dp_finish(f));
  if (trace) DATAMUNGE_TRY(dp_snapshot(f, &entries, entry_limit, &trace->initial));
  for (;;) {
    if (f->count == 0 || f->len[f->order[0]] == 0) {
      *sat = f->count == 0;
      if (trace) {
        trace->satisfiable = *sat;
        trace->work = work;
      }
      return DATAMUNGE_OK;
    }
    datamunge_algorithms_DpStep step;
    memset(&step, 0, sizeof step);
    step.before_clauses = f->count;
    int literal = 0;
    for (size_t r = 0; r < f->count; ++r) {
      const size_t k = f->order[r];
      if (f->len[k] == 1) {
        literal = f->lits[f->off[k]];
        break;
      }
    }
    if (literal) step.rule = DATAMUNGE_ALGORITHMS_DP_UNIT;
    else {
      /* All literals, sorted and distinct. */
      DATAMUNGE_TRY(dp_reserve(w, f->lits_size));
      memcpy(w->buf, f->lits, f->lits_size * sizeof(int));
      const size_t m = dp_normalize(w->buf, f->lits_size);
      for (size_t i = 0; i < m; ++i)
        if (!dp_contains(w->buf, m, -w->buf[i])) {
          literal = w->buf[i];
          break;
        }
      if (literal) step.rule = DATAMUNGE_ALGORITHMS_DP_PURE;
      else {
        step.rule = DATAMUNGE_ALGORITHMS_DP_RESOLUTION;
        literal = INT_MAX;
        for (size_t i = 0; i < m; ++i) {
          const int a = w->buf[i] < 0 ? -w->buf[i] : w->buf[i];
          if (a < literal) literal = a;
        }
      }
    }
    step.literal = literal;
    dp_set next;
    memset(&next, 0, sizeof next);
    datamunge_status s = DATAMUNGE_OK;
    int inserted = 0;
    if (step.rule != DATAMUNGE_ALGORITHMS_DP_RESOLUTION) {
      for (size_t r = 0; r < f->count && s == DATAMUNGE_OK; ++r) {
        const size_t k = f->order[r];
        const int* c = f->lits + f->off[k];
        const size_t len = f->len[k];
        if (dp_contains(c, len, literal)) continue;
        s = dp_reserve(w, len);
        if (s != DATAMUNGE_OK) break;
        size_t u = 0;
        for (size_t i = 0; i < len; ++i)
          if (c[i] != -literal) w->buf[u++] = c[i];
        s = dp_insert(&next, w->buf, u, &inserted);
        if (s == DATAMUNGE_OK) s = dp_cap(next.count, clause_limit);
      }
      if (s == DATAMUNGE_OK) {
        if (step.rule == DATAMUNGE_ALGORITHMS_DP_UNIT) s = dp_add(work.unit_steps, 1, &work.unit_steps);
        else s = dp_add(work.pure_steps, 1, &work.pure_steps);
      }
    } else {
      if (f->count > w->pn_cap) {
        size_t* p = datamunge_realloc(w->pos, f->count * sizeof(size_t));
        if (p) w->pos = p;
        size_t* q = p ? datamunge_realloc(w->neg, f->count * sizeof(size_t)) : NULL;
        if (q) w->neg = q;
        if (!p || !q) s = DATAMUNGE_NO_MEMORY;
        else w->pn_cap = f->count;
      }
      size_t np = 0, nn = 0;
      for (size_t r = 0; r < f->count && s == DATAMUNGE_OK; ++r) {
        const size_t k = f->order[r];
        const int* c = f->lits + f->off[k];
        if (dp_contains(c, f->len[k], literal)) w->pos[np++] = k;
        else if (dp_contains(c, f->len[k], -literal)) w->neg[nn++] = k;
        else s = dp_insert(&next, c, f->len[k], &inserted);
      }
      step.positive_clauses = np;
      step.negative_clauses = nn;
      size_t total = 0;
      if (s == DATAMUNGE_OK && np && nn > SIZE_MAX / np)
        s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Davis-Putnam pair product overflow");
      if (s == DATAMUNGE_OK) {
        step.pairs = np * nn;
        s = dp_add(work.resolution_pairs, step.pairs, &total);
      }
      if (s == DATAMUNGE_OK) s = dp_cap(total, pair_limit);
      for (size_t x = 0; x < np && s == DATAMUNGE_OK; ++x)
        for (size_t y = 0; y < nn && s == DATAMUNGE_OK; ++y) {
          const int* a = f->lits + f->off[w->pos[x]];
          const size_t la = f->len[w->pos[x]];
          const int* b = f->lits + f->off[w->neg[y]];
          const size_t lb = f->len[w->neg[y]];
          s = dp_reserve(w, la + lb);
          if (s != DATAMUNGE_OK) break;
          /* merge a \ {literal} and b \ {-literal} into a sorted distinct clause */
          size_t i = 0, j = 0, u = 0;
          while (i < la || j < lb) {
            int v;
            if (j >= lb || (i < la && a[i] < b[j])) v = a[i++];
            else if (i >= la || b[j] < a[i]) v = b[j++];
            else {
              v = a[i++];
              ++j;
            }
            if (v == literal || v == -literal) {
              /* a contributes literal (dropped); b contributes -literal (dropped). A literal from b
                 equal to the pivot or a -pivot from a cannot occur: a holds literal, not -literal
                 (it would be classified positive either way), b holds -literal but not literal. */
              continue;
            }
            w->buf[u++] = v;
          }
          if (dp_tautology(w->buf, u)) s = dp_add(step.tautologies, 1, &step.tautologies);
          else {
            s = dp_insert(&next, w->buf, u, &inserted);
            if (s == DATAMUNGE_OK && !inserted) s = dp_add(step.duplicates, 1, &step.duplicates);
            if (s == DATAMUNGE_OK) s = dp_cap(next.count, clause_limit);
          }
        }
      if (s == DATAMUNGE_OK) s = dp_add(work.resolution_steps, 1, &work.resolution_steps);
      if (s == DATAMUNGE_OK) {
        work.resolution_pairs = total;
        s = dp_add(work.tautological_resolvents, step.tautologies, &work.tautological_resolvents);
      }
      if (s == DATAMUNGE_OK) s = dp_add(work.duplicate_resolvents, step.duplicates, &work.duplicate_resolvents);
    }
    if (s == DATAMUNGE_OK) {
      if (work.peak_clauses < next.count) work.peak_clauses = next.count;
      s = dp_finish(&next);
    }
    if (s == DATAMUNGE_OK && trace) {
      s = dp_snapshot(&next, &entries, entry_limit, &step.after);
      if (s == DATAMUNGE_OK) {
        s = dp_push_step(trace, &step_capacity, &step);
        if (s != DATAMUNGE_OK) datamunge_algorithms_DpFormula_free(&step.after);
      }
    }
    dp_set_free(f);
    *f = next;
    if (s != DATAMUNGE_OK) return s;
  }
}

/** @brief Validates and normalizes the input, then runs the loop. */
static datamunge_status dp_solve(int n, const datamunge_algorithms_DpFormula* input, datamunge_algorithms_DpTrace* trace,
                                 size_t clause_limit, size_t pair_limit, size_t entry_limit, bool* sat) {
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Davis-Putnam negative variable bound");
  const size_t total = input->offsets[input->clause_count];
  for (size_t i = 0; i < total; ++i) {
    const int l = input->literals[i];
    if (l == 0 || l == INT_MIN || l > n || l < -n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Davis-Putnam literal outside domain");
  }
  dp_set f;
  memset(&f, 0, sizeof f);
  dp_scratch w;
  memset(&w, 0, sizeof w);
  datamunge_status s = DATAMUNGE_OK;
  int inserted = 0;
  for (size_t k = 0; k < input->clause_count && s == DATAMUNGE_OK; ++k) {
    const size_t len = input->offsets[k + 1] - input->offsets[k];
    s = dp_reserve(&w, len);
    if (s != DATAMUNGE_OK) break;
    if (len) memcpy(w.buf, input->literals + input->offsets[k], len * sizeof(int));
    const size_t u = dp_normalize(w.buf, len);
    if (!dp_tautology(w.buf, u)) {
      s = dp_insert(&f, w.buf, u, &inserted);
      if (s == DATAMUNGE_OK) s = dp_cap(f.count, clause_limit);
    }
  }
  if (s == DATAMUNGE_OK) {
    if (trace) trace->num_vars = n;
    s = dp_loop(n, &f, trace, clause_limit, pair_limit, entry_limit, &w, sat);
  }
  dp_set_free(&f);
  datamunge_free(w.buf);
  datamunge_free(w.pos);
  datamunge_free(w.neg);
  return s;
}

datamunge_status datamunge_algorithms_davis_putnam(int num_vars, const datamunge_algorithms_DpFormula* clauses, bool* out) {
  return dp_solve(num_vars, clauses, NULL, 0, 0, 0, out);
}

datamunge_status datamunge_algorithms_davis_putnam_trace(int num_vars, const datamunge_algorithms_DpFormula* clauses,
                                                         size_t max_clauses, size_t max_pairs, size_t max_trace_entries,
                                                         datamunge_algorithms_DpTrace* out) {
  memset(out, 0, sizeof *out);
  bool sat = false;
  datamunge_status s = dp_solve(num_vars, clauses, out, max_clauses, max_pairs, max_trace_entries, &sat);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DpTrace_free(out);
  return s;
}

void datamunge_algorithms_DpFormula_free(datamunge_algorithms_DpFormula* formula) {
  if (!formula) return;
  datamunge_free(formula->offsets);
  datamunge_free(formula->literals);
  memset(formula, 0, sizeof *formula);
}

void datamunge_algorithms_DpTrace_free(datamunge_algorithms_DpTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_DpFormula_free(&trace->initial);
  for (size_t i = 0; i < trace->step_count; ++i) datamunge_algorithms_DpFormula_free(&trace->steps[i].after);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_davis_putnam_grid_formula(size_t order, size_t max_clauses,
                                                                datamunge_algorithms_DpFormula* out) {
  memset(out, 0, sizeof *out);
  if (!order) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Davis-Putnam grid order must be positive");
  if (order > (size_t)((INT_MAX - 1) / 2)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Davis-Putnam grid variable ids overflow");
  size_t two = 0, count = 0, t = 0;
  DATAMUNGE_TRY(dp_add(order, order, &two));
  DATAMUNGE_TRY(dp_add(two, 2, &count));
  DATAMUNGE_TRY(dp_cap(count, max_clauses));
  DATAMUNGE_TRY(dp_add(two, two, &t));
  DATAMUNGE_TRY(dp_add(two, t, &t));
  const size_t lits = 4 * order + 2 * order; /* 2 per binary clause, order per long clause */
  out->offsets = datamunge_alloc((count + 1) * sizeof(size_t));
  out->literals = datamunge_alloc(lits * sizeof(int));
  if (!out->offsets || !out->literals) {
    datamunge_algorithms_DpFormula_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  out->clause_count = count;
  size_t at = 0, c = 0;
  out->offsets[0] = 0;
  for (size_t i = 0; i < order; ++i) {
    const int x = 2 + (int)i, y = 2 + (int)(order + i);
    out->literals[at++] = 1;
    out->literals[at++] = x;
    out->offsets[++c] = at;
    out->literals[at++] = -1;
    out->literals[at++] = y;
    out->offsets[++c] = at;
  }
  for (size_t i = 0; i < order; ++i) out->literals[at++] = -(2 + (int)i);
  out->offsets[++c] = at;
  for (size_t i = 0; i < order; ++i) out->literals[at++] = -(2 + (int)(order + i));
  out->offsets[++c] = at;
  return DATAMUNGE_OK;
}
