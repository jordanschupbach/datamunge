/** @file earley_parser.c
 *  @brief Indexed Earley closure with both arrival orders for nullable completion and first
 *         causes. Symbols are interned by sorting their byte strings; chart membership, waiter
 *         lists, completed spans and predictions use private hash indexes that never drive
 *         iteration order (results follow insertion order only).
 */
#include <datamunge/algorithms/earley_parser.h>

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <string.h>

#include "../base/u64map.h"

typedef datamunge_algorithms_EarleyItem Item;
typedef datamunge_algorithms_EarleyReason Reason;
typedef datamunge_algorithms_EarleyLocation Location;
typedef datamunge_algorithms_EarleyWork Work;

#define NO_ITEM DATAMUNGE_ALGORITHMS_EARLEY_NO_ITEM

void datamunge_algorithms_EarleyResult_free(datamunge_algorithms_EarleyResult* r) {
  if (!r) return;
  datamunge_free(r->chart_sizes);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_EarleyTrace_free(datamunge_algorithms_EarleyTrace* t) {
  if (!t) return;
  datamunge_free(t->offsets);
  datamunge_free(t->items);
  datamunge_free(t->reasons);
  memset(t, 0, sizeof *t);
}

/** @brief Records an allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Earley: out of memory"); }

/** @brief Checked size addition.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status sum_size(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley capture arithmetic overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Increments a work counter.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status count(uint64_t* value) {
  if (*value == UINT64_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley work counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_earley_trace_base_entries(const datamunge_algorithms_Production* productions,
                                                               size_t count_, size_t n, size_t* out) {
  const size_t bound = (size_t)INT_MAX;
  if (n > bound || count_ > bound)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley input or production indices exceed int");
  size_t rhs = 0;
  for (size_t i = 0; i < count_; ++i) {
    if (productions[i].rhs_count > bound) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley dot exceeds int");
    DATAMUNGE_TRY(sum_size(rhs, productions[i].rhs_count, &rhs));
  }
  size_t total = 0;
  DATAMUNGE_TRY(sum_size(n, n, &total));
  DATAMUNGE_TRY(sum_size(total, count_, &total));
  DATAMUNGE_TRY(sum_size(total, rhs, &total));
  DATAMUNGE_TRY(sum_size(total, 2, &total));
  *out = total;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ compiled grammar */

/** @brief Integer view of the grammar and tokens. */
typedef struct Prepared {
  size_t nonterminals; /**< Ids below this are nonterminals. */
  size_t start;        /**< Start id, or NO_ITEM. */
  size_t rules;        /**< Number of productions. */
  size_t* lhs;         /**< Left-hand id per production. */
  size_t* rhs_offset;  /**< rules + 1 offsets into rhs. */
  size_t* rhs;         /**< Right-hand ids. */
  size_t* group_offset; /**< nonterminals + 1 offsets into group. */
  int* group;          /**< Production ids per nonterminal, in production order. */
  size_t tokens;       /**< Number of tokens. */
  size_t* token;       /**< Token ids. */
} Prepared;

/** @brief Releases a prepared grammar.  @param p The grammar. */
static void prepared_free(Prepared* p) {
  datamunge_free(p->lhs);
  datamunge_free(p->rhs_offset);
  datamunge_free(p->rhs);
  datamunge_free(p->group_offset);
  datamunge_free(p->group);
  datamunge_free(p->token);
  memset(p, 0, sizeof *p);
}

/** @brief Byte order of two texts.  @return <0, 0 or >0. */
static int text_compare(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : (a.size > b.size ? 1 : 0);
}

/** @brief Compiles productions and tokens into integer ids.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status prepare(const datamunge_algorithms_Production* productions, size_t count_,
                                datamunge_text start, const datamunge_text* tokens, size_t n, Prepared* p) {
  memset(p, 0, sizeof *p);
  size_t rhs_total = 0;
  for (size_t i = 0; i < count_; ++i) rhs_total += productions[i].rhs_count;
  const size_t occurrences = count_ + rhs_total + n;
  datamunge_status s = DATAMUNGE_OK;
  datamunge_text* view = (datamunge_text*)datamunge_calloc(occurrences, sizeof(datamunge_text));
  size_t* order = (size_t*)datamunge_calloc(2 * occurrences, sizeof(size_t));
  size_t* cls = (size_t*)datamunge_calloc(occurrences, sizeof(size_t));
  size_t* id_of = (size_t*)datamunge_calloc(occurrences, sizeof(size_t));
  p->rules = count_;
  p->tokens = n;
  p->lhs = (size_t*)datamunge_calloc(count_, sizeof(size_t));
  p->rhs_offset = (size_t*)datamunge_calloc(count_ + 1, sizeof(size_t));
  p->rhs = (size_t*)datamunge_calloc(rhs_total, sizeof(size_t));
  p->token = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!view || !order || !cls || !id_of || !p->lhs || !p->rhs_offset || !p->rhs || !p->token) {
    s = no_memory();
    goto done;
  }
  {
    size_t k = 0;
    for (size_t i = 0; i < count_; ++i) view[k++] = productions[i].lhs;
    for (size_t i = 0; i < count_; ++i)
      for (size_t j = 0; j < productions[i].rhs_count; ++j) view[k++] = productions[i].rhs[j];
    for (size_t i = 0; i < n; ++i) view[k++] = tokens[i];
  }
  /* Stable merge sort of occurrences by bytes, then equal runs share a class. */
  for (size_t i = 0; i < occurrences; ++i) order[i] = i;
  {
    size_t* a = order;
    size_t* b = order + occurrences;
    for (size_t width = 1; width < occurrences; width *= 2) {
      for (size_t lo = 0; lo < occurrences; lo += 2 * width) {
        const size_t mid = lo + width < occurrences ? lo + width : occurrences;
        const size_t hi = lo + 2 * width < occurrences ? lo + 2 * width : occurrences;
        size_t x = lo, y = mid, z = lo;
        while (x < mid && y < hi) b[z++] = text_compare(view[a[y]], view[a[x]]) < 0 ? a[y++] : a[x++];
        while (x < mid) b[z++] = a[x++];
        while (y < hi) b[z++] = a[y++];
      }
      size_t* t = a;
      a = b;
      b = t;
    }
    if (a != order) memcpy(order, a, occurrences * sizeof(size_t));
  }
  size_t classes = 0;
  for (size_t r = 0; r < occurrences; ++r) {
    if (r == 0 || text_compare(view[order[r - 1]], view[order[r]]) != 0) ++classes;
    cls[order[r]] = classes - 1;
  }
  /* Nonterminal classes (left-hand sides) get ids 0..nonterminals-1 by first appearance. */
  for (size_t c = 0; c < classes; ++c) id_of[c] = NO_ITEM;
  for (size_t i = 0; i < count_; ++i)
    if (id_of[cls[i]] == NO_ITEM) id_of[cls[i]] = p->nonterminals++;
  {
    size_t next = p->nonterminals;
    for (size_t o = count_; o < occurrences; ++o)
      if (id_of[cls[o]] == NO_ITEM) id_of[cls[o]] = next++;
  }
  p->start = NO_ITEM;
  for (size_t i = 0; i < count_; ++i)
    if (text_compare(productions[i].lhs, start) == 0) {
      p->start = id_of[cls[i]];
      break;
    }
  {
    size_t k = count_;
    for (size_t i = 0; i < count_; ++i) {
      p->lhs[i] = id_of[cls[i]];
      p->rhs_offset[i] = k - count_;
      for (size_t j = 0; j < productions[i].rhs_count; ++j, ++k) p->rhs[k - count_] = id_of[cls[k]];
    }
    p->rhs_offset[count_] = rhs_total;
    for (size_t i = 0; i < n; ++i) p->token[i] = id_of[cls[count_ + rhs_total + i]];
  }
  p->group_offset = (size_t*)datamunge_calloc(p->nonterminals + 1, sizeof(size_t));
  p->group = (int*)datamunge_calloc(count_, sizeof(int));
  if (!p->group_offset || !p->group) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0; i < count_; ++i) ++p->group_offset[p->lhs[i] + 1];
  for (size_t v = 0; v < p->nonterminals; ++v) p->group_offset[v + 1] += p->group_offset[v];
  {
    size_t* fill = id_of; /* reuse as cursor */
    for (size_t v = 0; v < p->nonterminals; ++v) fill[v] = p->group_offset[v];
    for (size_t i = 0; i < count_; ++i) p->group[fill[p->lhs[i]]++] = (int)i;
  }
done:
  datamunge_free(view);
  datamunge_free(order);
  datamunge_free(cls);
  datamunge_free(id_of);
  if (s != DATAMUNGE_OK) prepared_free(p);
  return s;
}

/* ------------------------------------------------------------------ columns */

/** @brief One lazily allocated column. */
typedef struct Column {
  Item* items;            /**< Unique items in insertion order. */
  Reason* reasons;        /**< First causes (trace only). */
  size_t count;           /**< Number of items. */
  size_t capacity;        /**< Capacity of items/reasons. */
  size_t* set;            /**< Open-addressing membership: item index + 1, 0 empty. */
  size_t set_capacity;    /**< Power of two, or 0. */
  datamunge_u64map waiting;   /**< Nonterminal -> waiter list id. */
  size_t* list_head;      /**< First node of each list. */
  size_t* list_tail;      /**< Last node of each list. */
  size_t lists;           /**< Number of lists. */
  size_t list_capacity;   /**< Capacity of list arrays. */
  size_t* node_ordinal;   /**< Waiter ordinal of each node. */
  size_t* node_next;      /**< Next node (NO_ITEM ends). */
  size_t nodes;           /**< Number of nodes. */
  size_t node_capacity;   /**< Capacity of node arrays. */
  datamunge_u64map complete;  /**< (lhs << 32 | origin) -> first completed ordinal. */
  datamunge_u64map predicted; /**< Nonterminals already predicted here. */
} Column;

/** @brief Releases a column.  @param c The column (NULL allowed). */
static void column_free(Column* c) {
  if (!c) return;
  datamunge_free(c->items);
  datamunge_free(c->reasons);
  datamunge_free(c->set);
  datamunge_u64map_free(&c->waiting);
  datamunge_free(c->list_head);
  datamunge_free(c->list_tail);
  datamunge_free(c->node_ordinal);
  datamunge_free(c->node_next);
  datamunge_u64map_free(&c->complete);
  datamunge_u64map_free(&c->predicted);
  datamunge_free(c);
}

/** @brief Hash of an item.  @return The hash. */
static size_t item_hash(Item item) {
  uint64_t h = (uint64_t)(uint32_t)item.prod * 0x9E3779B97F4A7C15ULL;
  h ^= (uint64_t)(uint32_t)item.dot + 0x632BE59BD9B4E019ULL + (h << 6) + (h >> 2);
  h ^= (uint64_t)(uint32_t)item.origin + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
  h ^= h >> 31;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 29;
  return (size_t)h;
}

/** @brief Whether two items agree.  @return The comparison. */
static bool item_equal(Item a, Item b) { return a.prod == b.prod && a.dot == b.dot && a.origin == b.origin; }

/** @brief Whether @p item is in the column.  @return The membership. */
static bool column_contains(const Column* c, Item item) {
  if (!c->set_capacity) return false;
  const size_t mask = c->set_capacity - 1;
  for (size_t i = item_hash(item) & mask;; i = (i + 1) & mask) {
    if (!c->set[i]) return false;
    if (item_equal(c->items[c->set[i] - 1], item)) return true;
  }
}

/** @brief Inserts item ordinal @p index into the membership table.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status column_index(Column* c, size_t index) {
  if ((c->count + 1) * 4 > c->set_capacity * 3) {
    const size_t capacity = c->set_capacity ? 2 * c->set_capacity : 16;
    size_t* set = (size_t*)datamunge_calloc(capacity, sizeof(size_t));
    if (!set) return no_memory();
    for (size_t i = 0; i < c->set_capacity; ++i)
      if (c->set[i]) {
        size_t j = item_hash(c->items[c->set[i] - 1]) & (capacity - 1);
        while (set[j]) j = (j + 1) & (capacity - 1);
        set[j] = c->set[i];
      }
    datamunge_free(c->set);
    c->set = set;
    c->set_capacity = capacity;
  }
  const size_t mask = c->set_capacity - 1;
  size_t i = item_hash(c->items[index]) & mask;
  while (c->set[i]) i = (i + 1) & mask;
  c->set[i] = index + 1;
  return DATAMUNGE_OK;
}

/** @brief Grows a pair of arrays to @p need elements.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status grow(void** a, void** b, size_t elem_a, size_t elem_b, size_t* capacity, size_t need) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 8;
  while (cap < need) cap *= 2;
  void* na = datamunge_realloc(*a, cap * elem_a);
  if (!na) return no_memory();
  *a = na;
  if (b) {
    void* nb = datamunge_realloc(*b, cap * elem_b);
    if (!nb) return no_memory();
    *b = nb;
  }
  *capacity = cap;
  return DATAMUNGE_OK;
}

/** @brief Appends a waiter ordinal to the list of @p symbol.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status column_wait(Column* c, size_t symbol, size_t ordinal) {
  size_t list = 0;
  int inserted = 0;
  DATAMUNGE_TRY(datamunge_u64map_emplace(&c->waiting, symbol, c->lists, &list, &inserted));
  DATAMUNGE_TRY(grow((void**)&c->node_ordinal, (void**)&c->node_next, sizeof(size_t), sizeof(size_t),
                     &c->node_capacity, c->nodes + 1));
  const size_t node = c->nodes++;
  c->node_ordinal[node] = ordinal;
  c->node_next[node] = NO_ITEM;
  if (inserted) {
    DATAMUNGE_TRY(grow((void**)&c->list_head, (void**)&c->list_tail, sizeof(size_t), sizeof(size_t),
                       &c->list_capacity, c->lists + 1));
    ++c->lists;
    c->list_head[list] = node;
  } else {
    c->node_next[c->list_tail[list]] = node;
  }
  c->list_tail[list] = node;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ run */

/** @brief One recognition. */
typedef struct Run {
  const Prepared* p;  /**< Compiled grammar. */
  Column** columns;   /**< token_count + 1 lazily allocated columns. */
  size_t column_count; /**< Number of columns. */
  bool capture;       /**< Whether reasons are recorded. */
  size_t limit;       /**< Capture cap (0 disables). */
  size_t captured;    /**< Captured entries so far. */
  Work work;          /**< Work counts. */
} Run;

/** @brief Inserts a unique item and its first reason.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status add(Run* run, size_t k, Item item, Reason reason) {
  DATAMUNGE_TRY(count(&run->work.insert_attempts));
  Column* c = run->columns[k];
  if (c && column_contains(c, item)) return count(&run->work.duplicate_items);
  if (c && c->count >= (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley column exceeds int item count");
  if (run->capture) {
    size_t next = 0;
    DATAMUNGE_TRY(sum_size(run->captured, 2, &next));
    if (run->limit && next > run->limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley unique-item capture cap exceeded");
    run->captured = next;
  }
  if (!c) {
    c = (Column*)datamunge_calloc(1, sizeof(Column));
    if (!c) return no_memory();
    datamunge_u64map_init(&c->waiting);
    datamunge_u64map_init(&c->complete);
    datamunge_u64map_init(&c->predicted);
    run->columns[k] = c;
  }
  DATAMUNGE_TRY(grow((void**)&c->items, run->capture ? (void**)&c->reasons : NULL, sizeof(Item), sizeof(Reason),
                     &c->capacity, c->count + 1));
  c->items[c->count] = item;
  if (run->capture) c->reasons[c->count] = reason;
  DATAMUNGE_TRY(column_index(c, c->count));
  ++c->count;
  return count(&run->work.unique_items);
}

/** @brief An absent location.  @return The sentinel location. */
static Location absent(void) {
  Location l = {NO_ITEM, NO_ITEM};
  return l;
}

/** @brief Joins a waiter with a completed span.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status join(Run* run, size_t k, Item waiter, Location from, Location completed) {
  DATAMUNGE_TRY(count(&run->work.completion_joins));
  Item next = {waiter.prod, waiter.dot + 1, waiter.origin};
  Reason r = {DATAMUNGE_ALGORITHMS_EARLEY_COMPLETE, from, completed};
  return add(run, k, next, r);
}

/** @brief Closes every column in order.
 *  @param accepted Receives the verdict.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status finish(Run* run, bool* accepted) {
  const Prepared* p = run->p;
  if (p->start != NO_ITEM)
    for (size_t g = p->group_offset[p->start]; g < p->group_offset[p->start + 1]; ++g) {
      Item seed = {p->group[g], 0, 0};
      Reason r = {DATAMUNGE_ALGORITHMS_EARLEY_SEED, absent(), absent()};
      DATAMUNGE_TRY(add(run, 0, seed, r));
    }
  for (size_t k = 0; k < run->column_count; ++k) {
    if (!run->columns[k]) continue;
    for (size_t index = 0; index < run->columns[k]->count; ++index) {
      Column* column = run->columns[k];
      const Item item = column->items[index];
      const Location here = {k, index};
      const size_t prod = (size_t)item.prod;
      const size_t rhs_size = p->rhs_offset[prod + 1] - p->rhs_offset[prod];
      DATAMUNGE_TRY(count(&run->work.items_processed));
      if ((size_t)item.dot < rhs_size) {
        const size_t symbol = p->rhs[p->rhs_offset[prod] + (size_t)item.dot];
        if (symbol < p->nonterminals) {
          DATAMUNGE_TRY(column_wait(column, symbol, index));
          size_t unused = 0;
          int inserted = 0;
          DATAMUNGE_TRY(datamunge_u64map_emplace(&column->predicted, symbol, 1, &unused, &inserted));
          if (inserted) {
            DATAMUNGE_TRY(count(&run->work.prediction_batches));
            for (size_t g = p->group_offset[symbol]; g < p->group_offset[symbol + 1]; ++g) {
              DATAMUNGE_TRY(count(&run->work.predicted_productions));
              Item predicted = {p->group[g], 0, (int)k};
              Reason r = {DATAMUNGE_ALGORITHMS_EARLEY_PREDICT, here, absent()};
              DATAMUNGE_TRY(add(run, k, predicted, r));
            }
          }
          column = run->columns[k];
          size_t completed = 0;
          if (datamunge_u64map_find(&column->complete, ((uint64_t)symbol << 32) | (uint64_t)k, &completed)) {
            DATAMUNGE_TRY(count(&run->work.nullable_joins));
            const Location span = {k, completed};
            DATAMUNGE_TRY(join(run, k, item, here, span));
          }
        } else {
          DATAMUNGE_TRY(count(&run->work.scan_checks));
          if (k < p->tokens && p->token[k] == symbol) {
            DATAMUNGE_TRY(count(&run->work.scan_matches));
            Item next = {item.prod, item.dot + 1, item.origin};
            Reason r = {DATAMUNGE_ALGORITHMS_EARLEY_SCAN, here, absent()};
            DATAMUNGE_TRY(add(run, k + 1, next, r));
          }
        }
      } else {
        const size_t lhs = p->lhs[prod];
        size_t existing = 0;
        int inserted = 0;
        DATAMUNGE_TRY(datamunge_u64map_emplace(&column->complete, ((uint64_t)lhs << 32) | (uint64_t)(uint32_t)item.origin,
                                               index, &existing, &inserted));
        if (!inserted) continue;
        DATAMUNGE_TRY(count(&run->work.completed_spans));
        const Column* origin = run->columns[(size_t)item.origin];
        size_t list = 0;
        if (datamunge_u64map_find(&origin->waiting, lhs, &list))
          for (size_t node = origin->list_head[list]; node != NO_ITEM; node = origin->node_next[node]) {
            const size_t ordinal = origin->node_ordinal[node];
            const Item waiter = origin->items[ordinal];
            const Location from = {(size_t)item.origin, ordinal};
            DATAMUNGE_TRY(join(run, k, waiter, from, here));
            origin = run->columns[(size_t)item.origin];
          }
      }
    }
  }
  *accepted = false;
  const size_t last = p->tokens;
  const Column* c = run->columns[last];
  if (c)
    for (size_t i = 0; i < c->count; ++i) {
      const size_t prod = (size_t)c->items[i].prod;
      if (p->lhs[prod] == p->start && c->items[i].origin == 0 &&
          (size_t)c->items[i].dot == p->rhs_offset[prod + 1] - p->rhs_offset[prod])
        *accepted = true;
    }
  return DATAMUNGE_OK;
}

/** @brief Runs a recognition, filling @p result and optionally @p trace.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status recognize(const datamunge_algorithms_Production* productions, size_t count_,
                                  datamunge_text start, const datamunge_text* tokens, size_t n, bool capture,
                                  size_t limit, size_t base, datamunge_algorithms_EarleyResult* result,
                                  datamunge_algorithms_EarleyTrace* trace) {
  Prepared prepared;
  DATAMUNGE_TRY(prepare(productions, count_, start, tokens, n, &prepared));
  Run run;
  memset(&run, 0, sizeof run);
  run.p = &prepared;
  run.column_count = n + 1;
  run.capture = capture;
  run.limit = limit;
  run.captured = base;
  datamunge_status s = DATAMUNGE_OK;
  run.columns = (Column**)datamunge_calloc(n + 1, sizeof(Column*));
  if (!run.columns) {
    s = no_memory();
    goto done;
  }
  bool accepted = false;
  if ((s = finish(&run, &accepted)) != DATAMUNGE_OK) goto done;
  if (result) {
    result->chart_sizes = (int*)datamunge_calloc(n + 1, sizeof(int));
    if (!result->chart_sizes) {
      s = no_memory();
      goto done;
    }
    for (size_t k = 0; k <= n; ++k) result->chart_sizes[k] = run.columns[k] ? (int)run.columns[k]->count : 0;
    result->column_count = n + 1;
    result->accepted = accepted;
    result->work = run.work;
  }
  if (trace) {
    size_t total = 0;
    for (size_t k = 0; k <= n; ++k) total += run.columns[k] ? run.columns[k]->count : 0;
    trace->offsets = (size_t*)datamunge_calloc(n + 2, sizeof(size_t));
    trace->items = (Item*)datamunge_calloc(total, sizeof(Item));
    trace->reasons = (Reason*)datamunge_calloc(total, sizeof(Reason));
    if (!trace->offsets || !trace->items || !trace->reasons) {
      s = no_memory();
      goto done;
    }
    size_t at = 0;
    for (size_t k = 0; k <= n; ++k) {
      trace->offsets[k] = at;
      const Column* c = run.columns[k];
      if (!c) continue;
      if (c->count) {
        memcpy(trace->items + at, c->items, c->count * sizeof(Item));
        memcpy(trace->reasons + at, c->reasons, c->count * sizeof(Reason));
      }
      at += c->count;
    }
    trace->offsets[n + 1] = at;
    trace->column_count = n + 1;
    trace->accepted = accepted;
    trace->work = run.work;
    trace->captured_entries = run.captured;
  }
done:
  if (run.columns)
    for (size_t k = 0; k <= n; ++k) column_free(run.columns[k]);
  datamunge_free(run.columns);
  prepared_free(&prepared);
  return s;
}

datamunge_status datamunge_algorithms_earley_recognize_work(const datamunge_algorithms_Production* productions,
                                                           size_t count_, datamunge_text start,
                                                           const datamunge_text* tokens, size_t token_count,
                                                           datamunge_algorithms_EarleyResult* out) {
  memset(out, 0, sizeof *out);
  size_t base = 0;
  DATAMUNGE_TRY(datamunge_algorithms_earley_trace_base_entries(productions, count_, token_count, &base));
  datamunge_algorithms_EarleyResult r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = recognize(productions, count_, start, tokens, token_count, false, 0, 0, &r, NULL);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_EarleyResult_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_earley_trace(const datamunge_algorithms_Production* productions, size_t count_,
                                                  datamunge_text start, const datamunge_text* tokens,
                                                  size_t token_count, size_t max_entries,
                                                  datamunge_algorithms_EarleyTrace* out) {
  memset(out, 0, sizeof *out);
  size_t base = 0;
  DATAMUNGE_TRY(datamunge_algorithms_earley_trace_base_entries(productions, count_, token_count, &base));
  if (max_entries && base > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Earley base capture cap exceeded");
  datamunge_algorithms_EarleyTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s =
      recognize(productions, count_, start, tokens, token_count, true, max_entries, base, NULL, &t);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_EarleyTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}
