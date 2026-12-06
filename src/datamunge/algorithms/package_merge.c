/** @file package_merge.c
 *  @brief Canonical checked explicit-member package-merge with exact 128-bit cost and actual list histories.
 */
#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/algorithms/package_merge.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/wide_integer.h"

#include <limits.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_uint128 pm_wide;
typedef datamunge_algorithms_PackageMergeCost pm_cost;
typedef datamunge_algorithms_PackageMergeOptions pm_options;
typedef datamunge_algorithms_PackageMergeRun pm_run;
typedef datamunge_algorithms_PackageMergeTrace pm_trace;
typedef datamunge_algorithms_PackageMergeCoin pm_coin_record;
typedef datamunge_algorithms_PackageMergeLevel pm_level;

#define PM_OOM "package merge: out of memory"
/* The C++ bounded N by vector<int> and by its private 48-byte working coin vector. */
#define PM_CXX_COIN_SIZE 48

void datamunge_algorithms_PackageMergeRun_free(pm_run* r) {
  if (!r) return;
  datamunge_free(r->lengths);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_PackageMergeTrace_free(pm_trace* t) {
  if (!t) return;
  datamunge_free(t->weights);
  datamunge_algorithms_PackageMergeRun_free(&t->run);
  for (size_t i = 0; i < t->coin_count; ++i) datamunge_free(t->coins[i].members);
  datamunge_free(t->coins);
  for (size_t i = 0; i < t->level_count; ++i) datamunge_free(t->levels[i].coins);
  datamunge_free(t->levels);
  datamunge_free(t->selected);
  memset(t, 0, sizeof *t);
}

static pm_cost pm_packed(pm_wide v) {
  pm_cost c = {datamunge_algorithms_uint128_high(v), datamunge_algorithms_uint128_low(v)};
  return c;
}

static pm_wide pm_unpacked(pm_cost v) { return datamunge_algorithms_uint128_from_words(v.high, v.low); }

size_t datamunge_algorithms_package_merge_cost_decimal(pm_cost value, char* out) {
  return datamunge_algorithms_uint128_text(pm_unpacked(value), out);
}

double datamunge_algorithms_package_merge_cost_approximation(pm_cost value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (double)pm_unpacked(value);
#else
  if (!value.high) return (double)value.low;
  // Keep the leading 53 bits and round exactly once, including halfway cases.
  unsigned discard = 11;
  for (uint64_t high = value.high; high; high >>= 1) ++discard;
  uint64_t top, guard, sticky;
  if (discard < 64) {
    top = (value.high << (64 - discard)) | (value.low >> discard);
    guard = (value.low >> (discard - 1)) & 1u;
    sticky = value.low & ((UINT64_C(1) << (discard - 1)) - 1);
  } else if (discard == 64) {
    top = value.high;
    guard = value.low >> 63;
    sticky = value.low & (UINT64_MAX >> 1);
  } else {
    const unsigned shift = discard - 64;
    top = value.high >> shift;
    guard = (value.high >> (shift - 1)) & 1u;
    sticky = value.low | (value.high & ((UINT64_C(1) << (shift - 1)) - 1));
  }
  if (guard && (sticky || (top & 1u))) ++top;
  return ldexp((double)top, (int)discard);
#endif
}

static datamunge_status pm_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status pm_sum(pm_wide a, pm_wide b, pm_wide* out) {
  const pm_wide sum = dm_u128_add(a, b);
  if (dm_u128_cmp(sum, a) < 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "package merge: exact128-bit cost exceeded");
  *out = sum;
  return DATAMUNGE_OK;
}

static datamunge_status pm_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 16;
  if (next < need) next = need;
  void* q = datamunge_realloc(*p, next * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

/** @brief Working coin: exact weight, owned membership occurrences, construction id. */
typedef struct pm_coin {
  pm_wide weight;
  size_t* members;
  size_t count;
  size_t id;
} pm_coin;

typedef struct pm_ctx {
  pm_options options;
  pm_trace* history; /* NULL when not capturing */
  pm_run* run;
  pm_coin* pool; /* singletons 0..n-1, then packages in creation order */
  size_t pool_count, pool_cap;
  size_t* current; /* pool indices */
  size_t current_count;
  size_t* next; /* pool indices */
  size_t* tmp;
  size_t* sorted_singletons;
  size_t* counts;
  size_t coin_cap, level_cap;
} pm_ctx;

static datamunge_status pm_charge(pm_ctx* c, size_t units) {
  if (!c->history) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(pm_add(c->history->captured_entries, units, &next));
  if (c->options.max_trace_entries && next > c->options.max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: actual trace quota");
  c->history->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status pm_members(pm_ctx* c, size_t entries) {
  size_t next = 0;
  DATAMUNGE_TRY(pm_add(c->run->work.member_copies, entries, &next));
  if (c->options.max_member_copies && next > c->options.max_member_copies)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: actual membership-copy quota");
  c->run->work.member_copies = next;
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of pool indices by weight. */
static void pm_sort(size_t* a, size_t* tmp, size_t count, const pm_coin* pool) {
  for (size_t width = 1; width < count; width *= 2) {
    for (size_t lo = 0; lo < count; lo += 2 * width) {
      const size_t mid = lo + width < count ? lo + width : count;
      const size_t hi = lo + 2 * width < count ? lo + 2 * width : count;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = dm_u128_cmp(pool[a[j]].weight, pool[a[i]].weight) < 0 ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, count * sizeof *a);
    if (width > SIZE_MAX / 4) break;
  }
}

static datamunge_status pm_push_coin_record(pm_ctx* c, size_t id, pm_wide cost, const size_t* members, size_t count,
                                            bool package, size_t left, size_t right, size_t level) {
  pm_trace* h = c->history;
  DATAMUNGE_TRY(pm_grow((void**)&h->coins, &c->coin_cap, h->coin_count + 1, sizeof *h->coins));
  pm_coin_record* r = &h->coins[h->coin_count];
  memset(r, 0, sizeof *r);
  r->members = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
  if (!r->members) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  if (count) memcpy(r->members, members, count * sizeof(size_t));
  r->member_count = count;
  r->id = id;
  r->cost = pm_packed(cost);
  r->package = package;
  r->left = left;
  r->right = right;
  r->level = level;
  ++h->coin_count;
  return DATAMUNGE_OK;
}

static datamunge_status pm_level_record(pm_ctx* c, size_t level, size_t unpaired, size_t pruned) {
  DATAMUNGE_TRY(pm_add(c->run->work.levels, 1, &c->run->work.levels));
  if (!c->history) return DATAMUNGE_OK;
  size_t units = 0;
  DATAMUNGE_TRY(pm_add(1, c->current_count, &units));
  DATAMUNGE_TRY(pm_charge(c, units));
  pm_trace* h = c->history;
  DATAMUNGE_TRY(pm_grow((void**)&h->levels, &c->level_cap, h->level_count + 1, sizeof *h->levels));
  pm_level* row = &h->levels[h->level_count];
  memset(row, 0, sizeof *row);
  row->coins = (size_t*)datamunge_alloc((c->current_count ? c->current_count : 1) * sizeof(size_t));
  if (!row->coins) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  for (size_t i = 0; i < c->current_count; ++i) row->coins[i] = c->pool[c->current[i]].id;
  row->coin_count = c->current_count;
  row->level = level;
  row->discarded_unpaired = unpaired;
  row->pruned = pruned;
  ++h->level_count;
  return DATAMUNGE_OK;
}

static datamunge_status pm_execute(const uint64_t* weights, size_t n, int max_len, pm_ctx* c) {
  if (max_len < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "package merge: positive maximum length required");
  for (size_t i = 0; i < n; ++i)
    if (!weights[i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "package merge: complete positive weights required");
  size_t bits = 0;
  for (size_t remaining = n ? n - 1 : 0; remaining; remaining >>= 1) ++bits;
  if (n > 1 && (size_t)max_len < bits)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "package merge: infeasible symbol/length capacity");
  if (c->options.max_symbols && n > c->options.max_symbols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: complete symbol quota");
  if (n > (size_t)PTRDIFF_MAX / sizeof(int) || n > (size_t)PTRDIFF_MAX / PM_CXX_COIN_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: complete vector geometry");
  size_t take = 0;
  if (n > 1) DATAMUNGE_TRY(pm_add(n - 1, n - 1, &take));
  pm_run* run = c->run;
  run->requested_max_length = max_len;
  run->effective_levels = n > 1 ? ((n - 1) < (size_t)max_len ? n - 1 : (size_t)max_len) : n;
  if (c->history) {
    size_t twice = 0, units = 0;
    DATAMUNGE_TRY(pm_add(n, n, &twice));
    DATAMUNGE_TRY(pm_add(2, twice, &units));
    DATAMUNGE_TRY(pm_charge(c, units));
    if (n) {
      c->history->weights = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
      if (!c->history->weights) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
      memcpy(c->history->weights, weights, n * sizeof(uint64_t));
      c->history->weight_count = n;
    }
  }
  run->lengths = (int*)datamunge_calloc(n ? n : 1, sizeof(int));
  if (!run->lengths) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  run->length_count = n;
  if (!n) return DATAMUNGE_OK;
  if (n == 1) {
    run->lengths[0] = 1;
    run->actual_max_length = 1;
    run->kraft_sum = .5L;
    run->weighted_cost.high = 0;
    run->weighted_cost.low = weights[0];
    run->work.levels = 1;
    return DATAMUNGE_OK;
  }
  /* list buffers: at most n + take/2 entries before pruning */
  const size_t list_cap = n + n;
  c->current = (size_t*)datamunge_alloc(list_cap * sizeof(size_t));
  c->next = (size_t*)datamunge_alloc(list_cap * sizeof(size_t));
  c->tmp = (size_t*)datamunge_alloc(list_cap * sizeof(size_t));
  c->sorted_singletons = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!c->current || !c->next || !c->tmp || !c->sorted_singletons) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  DATAMUNGE_TRY(pm_grow((void**)&c->pool, &c->pool_cap, n, sizeof(pm_coin)));
  for (size_t i = 0; i < n; ++i) {
    DATAMUNGE_TRY(pm_members(c, 1));
    pm_coin* coin = &c->pool[c->pool_count];
    coin->members = (size_t*)datamunge_alloc(sizeof(size_t));
    if (!coin->members) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
    ++c->pool_count;
    coin->members[0] = i;
    coin->count = 1;
    coin->weight = dm_u128_word(weights[i]);
    coin->id = i;
    if (c->history) {
      DATAMUNGE_TRY(pm_charge(c, 2));
      DATAMUNGE_TRY(pm_push_coin_record(c, i, coin->weight, &i, 1, false, 0, 0, 0));
    }
  }
  for (size_t i = 0; i < n; ++i) c->sorted_singletons[i] = i;
  pm_sort(c->sorted_singletons, c->tmp, n, c->pool);
  DATAMUNGE_TRY(pm_members(c, n));
  memcpy(c->current, c->sorted_singletons, n * sizeof(size_t));
  c->current_count = n;
  size_t next_id = n;
  DATAMUNGE_TRY(pm_level_record(c, 0, 0, 0));
  for (size_t level = 1; level < run->effective_levels; ++level) {
    const size_t unpaired = c->current_count % 2;
    const size_t first_package = c->pool_count;
    for (size_t j = 0; j + 1 < c->current_count; j += 2) {
      const pm_coin a = c->pool[c->current[j]], b = c->pool[c->current[j + 1]];
      size_t count = 0;
      DATAMUNGE_TRY(pm_add(a.count, b.count, &count));
      DATAMUNGE_TRY(pm_members(c, count));
      pm_wide weight = dm_u128_word(0);
      DATAMUNGE_TRY(pm_sum(a.weight, b.weight, &weight));
      const size_t id = next_id;
      DATAMUNGE_TRY(pm_add(next_id, 1, &next_id));
      DATAMUNGE_TRY(pm_grow((void**)&c->pool, &c->pool_cap, c->pool_count + 1, sizeof(pm_coin)));
      pm_coin* coin = &c->pool[c->pool_count];
      coin->members = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
      if (!coin->members) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
      ++c->pool_count;
      memcpy(coin->members, a.members, a.count * sizeof(size_t));
      memcpy(coin->members + a.count, b.members, b.count * sizeof(size_t));
      coin->count = count;
      coin->weight = weight;
      coin->id = id;
      if (c->history) {
        size_t units = 0;
        DATAMUNGE_TRY(pm_add(1, count, &units));
        DATAMUNGE_TRY(pm_charge(c, units));
        DATAMUNGE_TRY(pm_push_coin_record(c, id, weight, coin->members, count, true, a.id, b.id, level));
      }
      DATAMUNGE_TRY(pm_add(run->work.packages, 1, &run->work.packages));
    }
    const size_t packages = c->pool_count - first_package;
    size_t total = 0;
    DATAMUNGE_TRY(pm_add(n, packages, &total));
    DATAMUNGE_TRY(pm_members(c, n));
    memcpy(c->next, c->sorted_singletons, n * sizeof(size_t));
    for (size_t k = 0; k < packages; ++k) {
      DATAMUNGE_TRY(pm_members(c, c->pool[first_package + k].count));
      c->next[n + k] = first_package + k;
    }
    pm_sort(c->next, c->tmp, total, c->pool);
    const size_t pruned = total > take ? total - take : 0;
    {
      size_t* t = c->current;
      c->current = c->next;
      c->next = t;
    }
    c->current_count = pruned ? take : total;
    DATAMUNGE_TRY(pm_add(run->work.pruned_coins, pruned, &run->work.pruned_coins));
    DATAMUNGE_TRY(pm_level_record(c, level, unpaired, pruned));
  }
  if (c->current_count < take)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "package merge: internal feasible-list invariant");
  if (c->history) {
    DATAMUNGE_TRY(pm_charge(c, take));
    c->history->selected = (size_t*)datamunge_alloc(take * sizeof(size_t));
    if (!c->history->selected) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  }
  for (size_t i = 0; i < take; ++i) {
    const pm_coin* coin = &c->pool[c->current[i]];
    if (c->history) c->history->selected[c->history->selected_count++] = coin->id;
    for (size_t k = 0; k < coin->count; ++k) {
      const size_t symbol = coin->members[k];
      if (run->lengths[symbol] == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "package merge: code length geometry");
      ++run->lengths[symbol];
      DATAMUNGE_TRY(pm_add(run->work.selected_member_visits, 1, &run->work.selected_member_visits));
    }
  }
  pm_wide cost = dm_u128_word(0);
  for (size_t i = 0; i < n; ++i) {
    const int length = run->lengths[i];
    if (length < 1 || length > max_len)
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "package merge: internal length invariant");
    DATAMUNGE_TRY(pm_sum(cost, dm_u128_product(weights[i], (size_t)length), &cost));
    run->actual_max_length = run->actual_max_length < length ? length : run->actual_max_length;
    run->kraft_sum += ldexpl(1.L, -length);
  }
  run->weighted_cost = pm_packed(cost);
  c->counts = (size_t*)datamunge_calloc((size_t)run->actual_max_length + 1, sizeof(size_t));
  if (!c->counts) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  for (size_t i = 0; i < n; ++i) ++c->counts[run->lengths[i]];
  size_t slots = 1;
  for (size_t depth = 1; depth < (size_t)run->actual_max_length + 1; ++depth) {
    DATAMUNGE_TRY(pm_add(slots, slots, &slots));
    if (c->counts[depth] > slots)
      return datamunge_error(DATAMUNGE_LOGIC_ERROR, "package merge: internal oversubscribed Kraft slots");
    slots -= c->counts[depth];
  }
  run->kraft_equality = slots == 0;
  if (!run->kraft_equality) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "package merge: internal incomplete Kraft slots");
  return DATAMUNGE_OK;
}

static datamunge_status pm_dispatch(const uint64_t* weights, size_t n, int max_len, pm_options options, pm_trace* t,
                                    bool capture) {
  memset(t, 0, sizeof *t);
  pm_ctx c;
  memset(&c, 0, sizeof c);
  c.options = options;
  c.history = capture ? t : NULL;
  c.run = &t->run;
  const datamunge_status st = pm_execute(weights, n, max_len, &c);
  for (size_t i = 0; i < c.pool_count; ++i) datamunge_free(c.pool[i].members);
  datamunge_free(c.pool);
  datamunge_free(c.current);
  datamunge_free(c.next);
  datamunge_free(c.tmp);
  datamunge_free(c.sorted_singletons);
  datamunge_free(c.counts);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PackageMergeTrace_free(t);
  return st;
}

datamunge_status datamunge_algorithms_package_merge_run(const uint64_t* weights, size_t count, int max_len,
                                                        pm_options options, pm_run* out) {
  pm_trace t;
  DATAMUNGE_TRY(pm_dispatch(weights, count, max_len, options, &t, false));
  *out = t.run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_package_merge_trace(const uint64_t* weights, size_t count, int max_len,
                                                          pm_options options, pm_trace* out) {
  pm_trace t;
  DATAMUNGE_TRY(pm_dispatch(weights, count, max_len, options, &t, true));
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_package_merge_demo_weights(uint64_t** out, size_t* count) {
  static const uint64_t demo[9] = {20, 17, 6, 3, 2, 2, 2, 1, 1};
  uint64_t* w = (uint64_t*)datamunge_alloc(sizeof demo);
  if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, PM_OOM);
  memcpy(w, demo, sizeof demo);
  *out = w;
  *count = 9;
  return DATAMUNGE_OK;
}
