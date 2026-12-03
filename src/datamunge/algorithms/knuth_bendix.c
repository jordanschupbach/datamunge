/** @file knuth_bendix.c
 *  @brief Strict-shortlex completion and deterministic rewrite capture (see knuth_bendix.h). */
#include <datamunge/algorithms/knuth_bendix.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_RewriteRule kb_rule;

/** @brief Growable owned rule list. */
typedef struct kb_rules {
  kb_rule* v; /**< Rules (texts owned). */
  size_t n;   /**< Count. */
  size_t cap; /**< Capacity. */
} kb_rules;

/** @brief Growable list of word pairs (texts owned). */
typedef kb_rules kb_pairs;

/** @brief Releases an owned text. */
static void kb_drop(datamunge_text* t) {
  datamunge_free((void*)t->data);
  t->data = NULL;
  t->size = 0;
}

/** @brief Owned NUL-terminated concatenation of up to three byte ranges. */
static datamunge_status kb_cat(const char* a, size_t an, const char* b, size_t bn, const char* c, size_t cn,
                               datamunge_text* out) {
  out->data = NULL;
  out->size = 0;
  if (an > SIZE_MAX - 1 - bn || an + bn > SIZE_MAX - 1 - cn)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KB word length");
  const size_t n = an + bn + cn;
  char* p = datamunge_alloc(n + 1);
  if (!p) return DATAMUNGE_NO_MEMORY;
  if (an) memcpy(p, a, an);
  if (bn) memcpy(p + an, b, bn);
  if (cn) memcpy(p + an + bn, c, cn);
  p[n] = '\0';
  out->data = p;
  out->size = n;
  return DATAMUNGE_OK;
}

/** @brief Owned copy. */
static datamunge_status kb_dup(datamunge_text t, datamunge_text* out) {
  return kb_cat(t.data, t.size, NULL, 0, NULL, 0, out);
}

/** @brief Byte equality. */
static bool kb_eq(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Strict shortlex a > b (length, then unsigned bytes). */
static bool kb_gt(datamunge_text a, datamunge_text b) {
  if (a.size != b.size) return a.size > b.size;
  return a.size != 0 && memcmp(a.data, b.data, a.size) > 0;
}

/** @brief Leftmost occurrence of @p needle in @p w, or SIZE_MAX. */
static size_t kb_find(datamunge_text w, datamunge_text needle) {
  if (needle.size == 0) return 0;
  if (needle.size > w.size) return SIZE_MAX;
  for (size_t p = 0; p + needle.size <= w.size; ++p)
    if (w.data[p] == needle.data[0] && memcmp(w.data + p, needle.data, needle.size) == 0) return p;
  return SIZE_MAX;
}

/** @brief Releases every rule. */
static void kb_rules_free(kb_rules* r) {
  for (size_t i = 0; i < r->n; ++i) {
    kb_drop(&r->v[i].lhs);
    kb_drop(&r->v[i].rhs);
  }
  datamunge_free(r->v);
  r->v = NULL;
  r->n = r->cap = 0;
}

/** @brief Appends an owned rule (ownership moves in; released on failure). */
static datamunge_status kb_rules_push(kb_rules* r, datamunge_text lhs, datamunge_text rhs) {
  if (r->n == r->cap) {
    const size_t cap = r->cap ? 2 * r->cap : 16;
    void* p = cap > (size_t)PTRDIFF_MAX / sizeof(kb_rule) ? NULL : datamunge_realloc(r->v, cap * sizeof(kb_rule));
    if (!p) {
      kb_drop(&lhs);
      kb_drop(&rhs);
      return DATAMUNGE_NO_MEMORY;
    }
    r->v = p;
    r->cap = cap;
  }
  r->v[r->n].lhs = lhs;
  r->v[r->n].rhs = rhs;
  ++r->n;
  return DATAMUNGE_OK;
}

/** @brief Appends owned copies. */
static datamunge_status kb_rules_push_copy(kb_rules* r, datamunge_text lhs, datamunge_text rhs) {
  datamunge_text l, s;
  DATAMUNGE_TRY(kb_dup(lhs, &l));
  const datamunge_status st = kb_dup(rhs, &s);
  if (st != DATAMUNGE_OK) {
    kb_drop(&l);
    return st;
  }
  return kb_rules_push(r, l, s);
}

/** @brief Checks that every rule is strictly shortlex decreasing with nonempty lhs. */
static datamunge_status kb_validate(const kb_rule* rules, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (rules[i].lhs.size == 0 || !kb_gt(rules[i].lhs, rules[i].rhs))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KB requires strict shortlex rules");
  return DATAMUNGE_OK;
}

/** @brief Optional capture state. */
typedef struct kb_capture {
  datamunge_algorithms_KBRewriteTrace* trace; /**< Target, NULL when not capturing. */
  size_t cap;                                 /**< Record ceiling, zero off. */
  size_t step_cap;                            /**< Step storage capacity. */
} kb_capture;

/** @brief Admits @p amount records. */
static datamunge_status kb_admit(kb_capture* c, size_t amount) {
  if (!c || !c->trace) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - c->trace->captured_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KB trace count");
  const size_t next = c->trace->captured_entries + amount;
  if (c->cap && next > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KB trace quota");
  c->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief Applies the first applicable rule (skipping index @p skip) once at its leftmost occurrence. */
static datamunge_status kb_rewrite_once(datamunge_text* w, const kb_rule* rules, size_t n, size_t skip,
                                        kb_capture* c, bool* rewrote) {
  *rewrote = false;
  for (size_t i = 0; i < n; ++i) {
    if (i == skip) continue;
    const kb_rule* r = &rules[i];
    const size_t pos = kb_find(*w, r->lhs);
    if (pos == SIZE_MAX) continue;
    DATAMUNGE_TRY(kb_admit(c, 1));
    datamunge_text next;
    DATAMUNGE_TRY(kb_cat(w->data, pos, r->rhs.data, r->rhs.size, w->data + pos + r->lhs.size,
                         w->size - pos - r->lhs.size, &next));
    if (c && c->trace) {
      datamunge_algorithms_KBRewriteTrace* t = c->trace;
      datamunge_text after;
      datamunge_status st = kb_dup(next, &after);
      if (st == DATAMUNGE_OK && t->step_count == c->step_cap) {
        const size_t cap = c->step_cap ? 2 * c->step_cap : 16;
        void* p = cap > (size_t)PTRDIFF_MAX / sizeof *t->steps ? NULL : datamunge_realloc(t->steps, cap * sizeof *t->steps);
        if (!p) {
          st = DATAMUNGE_NO_MEMORY;
          kb_drop(&after);
        } else {
          t->steps = p;
          c->step_cap = cap;
        }
      }
      if (st != DATAMUNGE_OK) {
        kb_drop(&next);
        return st;
      }
      datamunge_algorithms_KBRewriteStep* s = &t->steps[t->step_count++];
      s->rule_index = i;
      s->position = pos;
      s->before = *w; /* the old word moves into the record */
      s->after = after;
    } else {
      kb_drop(w);
    }
    *w = next;
    *rewrote = true;
    return DATAMUNGE_OK;
  }
  return DATAMUNGE_OK;
}

/** @brief Reduces owned @p w in place to its normal form. */
static datamunge_status kb_reduce(datamunge_text* w, const kb_rule* rules, size_t n, size_t skip, kb_capture* c) {
  bool again = true;
  while (again) DATAMUNGE_TRY(kb_rewrite_once(w, rules, n, skip, c, &again));
  return DATAMUNGE_OK;
}

/** @brief Owned normal form of a borrowed word. */
static datamunge_status kb_nf(datamunge_text word, const kb_rule* rules, size_t n, size_t skip, datamunge_text* out) {
  DATAMUNGE_TRY(kb_dup(word, out));
  const datamunge_status st = kb_reduce(out, rules, n, skip, NULL);
  if (st != DATAMUNGE_OK) kb_drop(out);
  return st;
}

/** @brief Whether the exact oriented pair exists. */
static bool kb_exists(const kb_rules* rules, datamunge_text l, datamunge_text r) {
  for (size_t i = 0; i < rules->n; ++i)
    if (kb_eq(rules->v[i].lhs, l) && kb_eq(rules->v[i].rhs, r)) return true;
  return false;
}

/** @brief Orients and appends a distinct nontrivial equation; @p added reports whether it did. */
static datamunge_status kb_add_equation(kb_rules* rules, datamunge_text u, datamunge_text v, bool* added) {
  *added = false;
  if (kb_eq(u, v)) return DATAMUNGE_OK;
  const bool gt = kb_gt(u, v);
  const datamunge_text big = gt ? u : v, small = gt ? v : u;
  if (kb_exists(rules, big, small)) return DATAMUNGE_OK;
  DATAMUNGE_TRY(kb_rules_push_copy(rules, big, small));
  *added = true;
  return DATAMUNGE_OK;
}

/** @brief Appends the overlap and containment critical pairs of (r1, r2). */
static datamunge_status kb_critical_pairs(const kb_rule* r1, const kb_rule* r2, kb_pairs* pairs) {
  const datamunge_text L1 = r1->lhs, L2 = r2->lhs;
  const size_t maxk = L1.size < L2.size ? L1.size : L2.size;
  for (size_t k = 1; k <= maxk; ++k) {
    if (k == L1.size && k == L2.size) continue;
    if (memcmp(L1.data + L1.size - k, L2.data, k) == 0) {
      datamunge_text u, v;
      DATAMUNGE_TRY(kb_cat(r1->rhs.data, r1->rhs.size, L2.data + k, L2.size - k, NULL, 0, &u));
      const datamunge_status st = kb_cat(L1.data, L1.size - k, r2->rhs.data, r2->rhs.size, NULL, 0, &v);
      if (st != DATAMUNGE_OK) {
        kb_drop(&u);
        return st;
      }
      DATAMUNGE_TRY(kb_rules_push(pairs, u, v));
    }
  }
  if (L2.size <= L1.size) {
    for (size_t p = 0; p + L2.size <= L1.size; ++p) {
      if (L2.size == 0 || memcmp(L1.data + p, L2.data, L2.size) == 0) {
        datamunge_text u, v;
        DATAMUNGE_TRY(kb_dup(r1->rhs, &u));
        const datamunge_status st = kb_cat(L1.data, p, r2->rhs.data, r2->rhs.size, L1.data + p + L2.size,
                                           L1.size - p - L2.size, &v);
        if (st != DATAMUNGE_OK) {
          kb_drop(&u);
          return st;
        }
        DATAMUNGE_TRY(kb_rules_push(pairs, u, v));
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Reduces every side against the other rules; reducible lhs rules are re-added as equations. */
static datamunge_status kb_interreduce(kb_rules* rules) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t i = 0; i < rules->n;) {
      datamunge_text lnf, rnf;
      DATAMUNGE_TRY(kb_nf(rules->v[i].lhs, rules->v, rules->n, i, &lnf));
      if (!kb_eq(lnf, rules->v[i].lhs)) {
        datamunge_status st = kb_nf(rules->v[i].rhs, rules->v, rules->n, i, &rnf);
        if (st != DATAMUNGE_OK) {
          kb_drop(&lnf);
          return st;
        }
        kb_drop(&rules->v[i].lhs);
        kb_drop(&rules->v[i].rhs);
        memmove(rules->v + i, rules->v + i + 1, (rules->n - i - 1) * sizeof(kb_rule));
        --rules->n;
        bool added;
        st = kb_add_equation(rules, lnf, rnf, &added);
        kb_drop(&lnf);
        kb_drop(&rnf);
        DATAMUNGE_TRY(st);
        changed = true;
        continue;
      }
      kb_drop(&lnf);
      DATAMUNGE_TRY(kb_nf(rules->v[i].rhs, rules->v, rules->n, i, &rnf));
      if (!kb_eq(rnf, rules->v[i].rhs)) {
        kb_drop(&rules->v[i].rhs);
        rules->v[i].rhs = rnf;
        changed = true;
      } else {
        kb_drop(&rnf);
      }
      ++i;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief One completion round: critical pairs of a snapshot, reduced against the live rules. */
static datamunge_status kb_round(kb_rules* rules, int max_rules, bool* added, bool* stop) {
  *added = false;
  *stop = false;
  kb_rules snap = {NULL, 0, 0};
  kb_pairs pairs = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < rules->n && st == DATAMUNGE_OK; ++i)
    st = kb_rules_push_copy(&snap, rules->v[i].lhs, rules->v[i].rhs);
  for (size_t a = 0; a < snap.n && st == DATAMUNGE_OK; ++a)
    for (size_t b = 0; b < snap.n && st == DATAMUNGE_OK; ++b) st = kb_critical_pairs(&snap.v[a], &snap.v[b], &pairs);
  for (size_t k = 0; k < pairs.n && st == DATAMUNGE_OK; ++k) {
    datamunge_text nu, nv;
    st = kb_nf(pairs.v[k].lhs, rules->v, rules->n, SIZE_MAX, &nu);
    if (st != DATAMUNGE_OK) break;
    st = kb_nf(pairs.v[k].rhs, rules->v, rules->n, SIZE_MAX, &nv);
    if (st != DATAMUNGE_OK) {
      kb_drop(&nu);
      break;
    }
    if (!kb_eq(nu, nv)) {
      const bool gt = kb_gt(nu, nv);
      if (!kb_exists(rules, gt ? nu : nv, gt ? nv : nu) && rules->n >= (size_t)max_rules) {
        *stop = true;
      } else {
        bool a;
        st = kb_add_equation(rules, nu, nv, &a);
        if (a) *added = true;
      }
    }
    kb_drop(&nu);
    kb_drop(&nv);
    if (*stop) break;
  }
  kb_rules_free(&snap);
  kb_rules_free(&pairs);
  return st;
}

datamunge_status datamunge_algorithms_knuth_bendix(const datamunge_algorithms_RewriteRule* equations,
                                                   size_t equation_count, int max_rules,
                                                   datamunge_algorithms_KnuthBendixResult* out) {
  memset(out, 0, sizeof *out);
  if (max_rules <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KB max_rules must be positive");
  kb_rules rules = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  bool complete = false, stopped = false;
  for (size_t e = 0; e < equation_count; ++e) {
    const datamunge_text l = equations[e].lhs, r = equations[e].rhs;
    if (kb_eq(l, r)) continue;
    const bool gt = kb_gt(l, r);
    if (kb_exists(&rules, gt ? l : r, gt ? r : l)) continue;
    if (rules.n >= (size_t)max_rules) {
      stopped = true;
      break;
    }
    bool added;
    if ((st = kb_add_equation(&rules, l, r, &added)) != DATAMUNGE_OK) goto fail;
  }
  if (!stopped) {
    int guard = 0;
    while (guard++ < 2000) {
      if ((st = kb_interreduce(&rules)) != DATAMUNGE_OK) goto fail;
      bool added;
      if ((st = kb_round(&rules, max_rules, &added, &stopped)) != DATAMUNGE_OK) goto fail;
      if (stopped) break;
      if (!added) {
        complete = true;
        break;
      }
    }
    if (!stopped && (st = kb_interreduce(&rules)) != DATAMUNGE_OK) goto fail;
  }
  out->rules = rules.v;
  out->rule_count = rules.n;
  out->complete = complete;
  return DATAMUNGE_OK;
fail:
  kb_rules_free(&rules);
  return st;
}

datamunge_status datamunge_algorithms_kb_normal_form(datamunge_text word, const datamunge_algorithms_RewriteRule* rules,
                                                     size_t rule_count, char** out, size_t* out_size) {
  *out = NULL;
  if (out_size) *out_size = 0;
  DATAMUNGE_TRY(kb_validate(rules, rule_count));
  datamunge_text nf;
  DATAMUNGE_TRY(kb_nf(word, rules, rule_count, SIZE_MAX, &nf));
  *out = (char*)nf.data;
  if (out_size) *out_size = nf.size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kb_rewrite_trace(datamunge_text word,
                                                       const datamunge_algorithms_RewriteRule* rules,
                                                       size_t rule_count, size_t max_entries,
                                                       datamunge_algorithms_KBRewriteTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(kb_validate(rules, rule_count));
  kb_capture c = {out, max_entries, 0};
  datamunge_status st = kb_admit(&c, 1);
  if (st == DATAMUNGE_OK) st = kb_admit(&c, rule_count);
  datamunge_text w = {NULL, 0};
  if (st == DATAMUNGE_OK) st = kb_dup(word, &w);
  if (st == DATAMUNGE_OK) st = kb_reduce(&w, rules, rule_count, SIZE_MAX, &c);
  if (st != DATAMUNGE_OK) {
    kb_drop(&w);
    datamunge_algorithms_KBRewriteTrace_free(out);
    return st;
  }
  out->normal_form = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KnuthBendixResult_free(datamunge_algorithms_KnuthBendixResult* result) {
  if (!result) return;
  kb_rules r = {result->rules, result->rule_count, result->rule_count};
  kb_rules_free(&r);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_KBRewriteTrace_free(datamunge_algorithms_KBRewriteTrace* trace) {
  if (!trace) return;
  for (size_t i = 0; i < trace->step_count; ++i) {
    kb_drop(&trace->steps[i].before);
    kb_drop(&trace->steps[i].after);
  }
  datamunge_free(trace->steps);
  kb_drop(&trace->normal_form);
  memset(trace, 0, sizeof *trace);
}
