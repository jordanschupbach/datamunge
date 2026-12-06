/** @file association_rules.c
 *  @brief Apriori candidate mining, association scoring, and transaction dictionaries. */
#include <datamunge/algorithms/association_rules.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "../base/u64map.h"

#define V datamunge_cvec_sz_of
#define GET datamunge_cvec_sz_get

/** @brief Allocate a bounded array, or return NULL for an empty array. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "association rules storage capacity");
  *out = count ? datamunge_alloc(count * unit) : NULL;
  return count && !*out ? DATAMUNGE_NO_MEMORY : DATAMUNGE_OK;
}

/** @brief Make room for one more record. */
static datamunge_status
reserve(void* old, size_t count, size_t* capacity, size_t unit, void** out) {
  *out = old;
  if (count < *capacity)
    return DATAMUNGE_OK;
  const size_t max = (size_t)PTRDIFF_MAX / unit;
  if (count >= max)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "association rules storage capacity");
  const size_t next  = !count ? 1 : count > max / 2 ? max : count * 2;
  void*        grown = datamunge_realloc(old, next * unit);
  if (!grown)
    return DATAMUNGE_NO_MEMORY;
  *out      = grown;
  *capacity = next;
  return DATAMUNGE_OK;
}

static int size_order(const void* lhs, const void* rhs) {
  const size_t a = *(const size_t*)lhs, b = *(const size_t*)rhs;
  return (a > b) - (a < b);
}

/** @brief Numeric lexicographic ordering of borrowed item sequences. */
static int items_order(datamunge_cvec_sz a, datamunge_cvec_sz b) {
  for (size_t i = 0; i < a.size && i < b.size; ++i) {
    const size_t x = GET(a, i), y = GET(b, i);
    if (x != y)
      return x < y ? -1 : 1;
  }
  return (a.size > b.size) - (a.size < b.size);
}

void datamunge_algorithms_AprioriResult_free(datamunge_algorithms_AprioriResult* result) {
  if (!result)
    return;
  for (size_t i = 0; i < result->count; ++i)
    datamunge_free(result->itemsets[i].items);
  datamunge_free(result->itemsets);
  datamunge_free(result->levels);
  *result = (datamunge_algorithms_AprioriResult){0};
}

/** @brief Result buffers and their append capacities. */
typedef struct {
  datamunge_algorithms_AprioriResult result;
  size_t                             itemset_capacity, level_capacity;
} Apriori;

static datamunge_status
append_itemset(Apriori* a, const size_t* items, size_t width, size_t support) {
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(
      a->result.itemsets,
      a->result.count,
      &a->itemset_capacity,
      sizeof *a->result.itemsets,
      &storage));
  a->result.itemsets = storage;
  DATAMUNGE_TRY(array(width, sizeof *items, &storage));
  memcpy(storage, items, width * sizeof *items);
  a->result.itemsets[a->result.count++] =
      (datamunge_algorithms_FrequentItemset){storage, width, support};
  return DATAMUNGE_OK;
}

static datamunge_status append_level(Apriori* a, datamunge_algorithms_AprioriLevel level) {
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(
      a->result.levels,
      a->result.level_count,
      &a->level_capacity,
      sizeof *a->result.levels,
      &storage));
  a->result.levels                          = storage;
  a->result.levels[a->result.level_count++] = level;
  return DATAMUNGE_OK;
}

/** @brief All one-item deletions must occur in the previous sorted level. */
static bool all_subsets(
    const datamunge_algorithms_FrequentItemset* level,
    size_t                                      count,
    const size_t*                               candidate,
    size_t                                      width,
    size_t*                                     subset) {
  for (size_t drop = 0; drop < width; ++drop) {
    for (size_t i = 0; i < width - 1; ++i)
      subset[i] = candidate[i + (i >= drop)];
    size_t lo = 0, hi = count;
    while (lo < hi) {
      const size_t mid   = lo + (hi - lo) / 2;
      const int    order = items_order(V(subset, width - 1), V(level[mid].items, width - 1));
      if (!order)
        break;
      if (order < 0)
        hi = mid;
      else
        lo = mid + 1;
    }
    if (lo == hi)
      return false;
  }
  return true;
}

/** @brief Fetch the tidset of an item already known to be in the database. */
static datamunge_cvec_sz tids_of(const datamunge_algorithms_VerticalTidsets* db, size_t item) {
  size_t lo = 0, hi = db->count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (db->items[mid].item < item)
      lo = mid + 1;
    else
      hi = mid;
  }
  return db->items[lo].tids;
}

/** @brief Count matching transaction ids, using the shortest tidset as the scan driver. */
static size_t candidate_support(
    const datamunge_algorithms_VerticalTidsets* db,
    const size_t*                               items,
    size_t                                      width,
    datamunge_cvec_sz*                          tids) {
  size_t shortest = 0;
  for (size_t i = 0; i < width; ++i) {
    tids[i] = tids_of(db, items[i]);
    if (tids[i].size < tids[shortest].size)
      shortest = i;
  }
  size_t support = 0;
  for (size_t i = 0; i < tids[shortest].size; ++i) {
    const size_t tid   = GET(tids[shortest], i);
    bool         found = true;
    for (size_t j = 0; j < width && found; ++j) {
      if (j == shortest)
        continue;
      size_t lo = 0, hi = tids[j].size;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (GET(tids[j], mid) < tid)
          lo = mid + 1;
        else
          hi = mid;
      }
      found = lo < tids[j].size && GET(tids[j], lo) == tid;
    }
    support += found;
  }
  return support;
}

static datamunge_status join_level(
    Apriori*                                    a,
    const datamunge_algorithms_VerticalTidsets* db,
    size_t                                      begin,
    size_t                                      end,
    size_t                                      threshold) {
  if (end - begin < 2)
    return DATAMUNGE_OK;
  const size_t k       = a->result.itemsets[begin].count;
  const size_t width   = k + 1;
  void*        storage = NULL;
  DATAMUNGE_TRY(array(width, 2 * sizeof(size_t), &storage));
  size_t*          candidate = storage;
  size_t*          subset    = candidate + width;
  datamunge_status status    = array(width, sizeof(datamunge_cvec_sz), &storage);
  if (status != DATAMUNGE_OK) {
    datamunge_free(candidate);
    return status;
  }
  datamunge_cvec_sz*                tids  = storage;
  datamunge_algorithms_AprioriLevel level = {width, 0, 0, 0};
  for (size_t i = begin; i < end && status == DATAMUNGE_OK; ++i) {
    const size_t* x = a->result.itemsets[i].items;
    memcpy(candidate, x, k * sizeof *x);
    for (size_t j = i + 1; j < end && status == DATAMUNGE_OK; ++j) {
      const size_t* y = a->result.itemsets[j].items;
      if (memcmp(x, y, (k - 1) * sizeof *x))
        break;
      if (level.joined == SIZE_MAX) {
        status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Apriori join count overflow");
        break;
      }
      ++level.joined;
      candidate[k] = y[k - 1];
      if (!all_subsets(a->result.itemsets + begin, end - begin, candidate, width, subset))
        continue;
      ++level.candidates;
      const size_t support = candidate_support(db, candidate, width, tids);
      if (support >= threshold)
        status = append_itemset(a, candidate, width, support);
    }
  }
  datamunge_free(tids);
  datamunge_free(candidate);
  if (status != DATAMUNGE_OK || !level.joined)
    return status;
  level.frequent = a->result.count - end;
  return append_level(a, level);
}

datamunge_status datamunge_algorithms_apriori(
    datamunge_algorithms_Transactions   transactions,
    size_t                              threshold,
    datamunge_algorithms_AprioriResult* out) {
  datamunge_algorithms_VerticalTidsets db = {0};
  DATAMUNGE_TRY(datamunge_algorithms_vertical_tidsets(transactions, &db));
  Apriori          a      = {0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < db.count && status == DATAMUNGE_OK; ++i)
    if (db.items[i].tids.size >= threshold)
      status = append_itemset(&a, &db.items[i].item, 1, db.items[i].tids.size);
  if (status == DATAMUNGE_OK)
    status = append_level(
        &a, (datamunge_algorithms_AprioriLevel){1, db.count, db.count, a.result.count});
  for (size_t begin = 0; status == DATAMUNGE_OK && begin < a.result.count;) {
    const size_t end = a.result.count;
    status           = join_level(&a, &db, begin, end, threshold);
    begin            = end;
  }
  datamunge_algorithms_VerticalTidsets_free(&db);
  if (status == DATAMUNGE_OK)
    *out = a.result;
  else
    datamunge_algorithms_AprioriResult_free(&a.result);
  return status;
}

/** @brief One support entry and the input ordinal used to resolve duplicates. */
typedef struct {
  datamunge_algorithms_ItemsetSupport entry;
  size_t                              ordinal;
} SupportEntry;

static int support_order(const void* lhs, const void* rhs) {
  const SupportEntry* a     = lhs;
  const SupportEntry* b     = rhs;
  const int           order = items_order(a->entry.items, b->entry.items);
  return order ? order : size_order(&a->ordinal, &b->ordinal);
}

static datamunge_status index_support(
    const datamunge_algorithms_ItemsetSupport* frequent,
    size_t                                     count,
    SupportEntry**                             out) {
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof(SupportEntry), &storage));
  SupportEntry* index = storage;
  for (size_t i = 0; i < count; ++i)
    index[i] = (SupportEntry){frequent[i], i};
  if (count > 1)
    qsort(index, count, sizeof *index, support_order);
  *out = index;
  return DATAMUNGE_OK;
}

/** @brief Find the last input record for an exact item sequence. */
static const SupportEntry*
lookup(const SupportEntry* index, size_t count, datamunge_cvec_sz items) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (items_order(index[mid].entry.items, items) <= 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo && !items_order(index[lo - 1].entry.items, items) ? index + lo - 1 : NULL;
}

static int rule_order(const void* lhs, const void* rhs) {
  const datamunge_algorithms_AssociationRule* a = lhs;
  const datamunge_algorithms_AssociationRule* b = rhs;
  if (a->confidence != b->confidence)
    return a->confidence > b->confidence ? -1 : 1;
  const int order = items_order(a->antecedent, b->antecedent);
  return order ? order : items_order(a->consequent, b->consequent);
}

void datamunge_algorithms_RuleList_free(datamunge_algorithms_RuleList* list) {
  if (!list)
    return;
  for (size_t i = 0; i < list->count; ++i)
    datamunge_free((void*)list->rules[i].antecedent.data);
  datamunge_free(list->rules);
  *list = (datamunge_algorithms_RuleList){0};
}

static datamunge_status append_rule(
    datamunge_algorithms_RuleList*       list,
    size_t*                              capacity,
    datamunge_algorithms_AssociationRule rule) {
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(list->rules, list->count, capacity, sizeof *list->rules, &storage));
  list->rules       = storage;
  const size_t left = rule.antecedent.size, right = rule.consequent.size;
  DATAMUNGE_TRY(array(left + right, sizeof(size_t), &storage));
  size_t* items = storage;
  memcpy(items, rule.antecedent.data, left * sizeof *items);
  memcpy(items + left, rule.consequent.data, right * sizeof *items);
  rule.antecedent            = V(items, left);
  rule.consequent            = V(items + left, right);
  list->rules[list->count++] = rule;
  return DATAMUNGE_OK;
}

static datamunge_status mask_limit(size_t width, size_t* out) {
  if (width >= sizeof(size_t) * CHAR_BIT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "association rules subset mask capacity");
  *out = ((size_t)1 << width) - 1;
  return DATAMUNGE_OK;
}

static datamunge_status rules_for_itemset(
    datamunge_algorithms_ItemsetSupport frequent,
    const SupportEntry*                 index,
    size_t                              count,
    size_t                              transactions,
    double                              min_confidence,
    datamunge_algorithms_RuleList*      list,
    size_t*                             capacity) {
  const size_t width = frequent.items.size;
  if (width < 2)
    return DATAMUNGE_OK;
  size_t limit = 0;
  DATAMUNGE_TRY(mask_limit(width, &limit));
  void* storage = NULL;
  DATAMUNGE_TRY(array(width, 2 * sizeof(size_t), &storage));
  size_t*          a      = storage;
  size_t*          c      = a + width;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t mask = 1; mask < limit && status == DATAMUNGE_OK; ++mask) {
    size_t ac = 0, cc = 0;
    for (size_t i = 0; i < width; ++i) {
      const size_t item = GET(frequent.items, i);
      if ((mask >> i) & 1u)
        a[ac++] = item;
      else
        c[cc++] = item;
    }
    const datamunge_cvec_sz antecedent = V(a, ac), consequent = V(c, cc);
    const SupportEntry*     sa = lookup(index, count, antecedent);
    if (!sa || !sa->entry.support)
      continue;
    const double confidence = (double)frequent.support / (double)sa->entry.support;
    if (confidence < min_confidence)
      continue;
    const SupportEntry* sc = lookup(index, count, consequent);
    const double        lift =
        sc && transactions ? confidence / ((double)sc->entry.support / (double)transactions) : 0.0;
    status = append_rule(
        list,
        capacity,
        (datamunge_algorithms_AssociationRule){
            antecedent, consequent, frequent.support, confidence, lift});
  }
  datamunge_free(storage);
  return status;
}

datamunge_status datamunge_algorithms_association_rules(
    const datamunge_algorithms_ItemsetSupport* frequent,
    size_t                                     count,
    size_t                                     transactions,
    double                                     min_confidence,
    datamunge_algorithms_RuleList*             out) {
  SupportEntry* index;
  DATAMUNGE_TRY(index_support(frequent, count, &index));
  datamunge_algorithms_RuleList list     = {0};
  size_t                        capacity = 0;
  datamunge_status              status   = DATAMUNGE_OK;
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i)
    status = rules_for_itemset(
        frequent[i], index, count, transactions, min_confidence, &list, &capacity);
  datamunge_free(index);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_RuleList_free(&list);
    return status;
  }
  if (list.count > 1)
    qsort(list.rules, list.count, sizeof *list.rules, rule_order);
  *out = list;
  return DATAMUNGE_OK;
}

static size_t
support_of(const SupportEntry* index, size_t count, size_t transactions, datamunge_cvec_sz items) {
  if (!items.size)
    return transactions;
  const SupportEntry* entry = lookup(index, count, items);
  return entry ? entry->entry.support : 0;
}

static datamunge_status improvement(
    const datamunge_algorithms_AssociationRule* rule,
    const SupportEntry*                         index,
    size_t                                      count,
    size_t                                      transactions,
    double*                                     out) {
  const size_t width = rule->antecedent.size, right = rule->consequent.size;
  size_t       limit = 0;
  DATAMUNGE_TRY(mask_limit(width, &limit));
  double best = -1.0;
  if (limit) {
    if (right > SIZE_MAX - width)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "association rules storage capacity");
    void* storage = NULL;
    DATAMUNGE_TRY(array(width + right, sizeof(size_t), &storage));
    size_t* items = storage;
    for (size_t mask = 0; mask < limit; ++mask) {
      size_t left = 0;
      for (size_t i = 0; i < width; ++i)
        if ((mask >> i) & 1u)
          items[left++] = GET(rule->antecedent, i);
      const size_t sa = support_of(index, count, transactions, V(items, left));
      if (!sa)
        continue;
      for (size_t i = 0; i < right; ++i)
        items[left + i] = GET(rule->consequent, i);
      if (left + right > 1)
        qsort(items, left + right, sizeof *items, size_order);
      const double confidence =
          (double)support_of(index, count, transactions, V(items, left + right)) / (double)sa;
      if (confidence > best)
        best = confidence;
    }
    datamunge_free(storage);
  }
  *out = rule->confidence - best;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rule_improvements(
    const datamunge_algorithms_AssociationRule* rules,
    size_t                                      rule_count,
    const datamunge_algorithms_ItemsetSupport*  frequent,
    size_t                                      count,
    size_t                                      transactions,
    double*                                     out) {
  SupportEntry* index;
  DATAMUNGE_TRY(index_support(frequent, count, &index));
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < rule_count && status == DATAMUNGE_OK; ++i)
    status = improvement(&rules[i], index, count, transactions, &out[i]);
  datamunge_free(index);
  return status;
}

void datamunge_algorithms_TransactionData_free(datamunge_algorithms_TransactionData* data) {
  if (!data)
    return;
  for (size_t i = 0; i < data->label_count; ++i)
    datamunge_free((void*)data->labels[i].data);
  datamunge_free(data->labels);
  datamunge_free(data->items);
  datamunge_free(data->rows);
  *data = (datamunge_algorithms_TransactionData){0};
}

/** @brief Label index with a chain for each hash collision group. */
typedef struct {
  datamunge_u64map      hashes;
  size_t*               next;
  size_t                next_capacity, label_capacity;
  datamunge_text_buffer scratch;
} LabelIndex;

static uint64_t label_hash(datamunge_text label) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < label.size; ++i) {
    hash ^= (unsigned char)label.data[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

/** @brief Reuse the id of an exact byte match or append the new label. */
static datamunge_status intern_label(
    LabelIndex*                           index,
    datamunge_algorithms_TransactionData* data,
    datamunge_text                        column,
    datamunge_text                        value,
    size_t*                               out) {
  datamunge_text_buffer* text = &index->scratch;
  text->size                  = 0;
  datamunge_text_append(text, column);
  datamunge_text_append(text, datamunge_text_n("=", 1));
  datamunge_text_append(text, value);
  if (text->failed)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_text label = datamunge_text_n(text->data, text->size);
  const uint64_t       hash  = label_hash(label);
  size_t               head;
  const bool           have_head = datamunge_u64map_find(&index->hashes, hash, &head);
  if (have_head) {
    for (size_t i = head; i != SIZE_MAX; i = index->next[i]) {
      const datamunge_text prev = data->labels[i];
      if (prev.size == label.size && !memcmp(prev.data, label.data, label.size)) {
        *out = i;
        return DATAMUNGE_OK;
      }
    }
  }

  const size_t id      = data->label_count;
  void*        storage = NULL;
  DATAMUNGE_TRY(reserve(data->labels, id, &index->label_capacity, sizeof *data->labels, &storage));
  data->labels = storage;
  DATAMUNGE_TRY(reserve(index->next, id, &index->next_capacity, sizeof *index->next, &storage));
  index->next = storage;
  char* copy;
  DATAMUNGE_TRY(datamunge_text_dup(label, &copy));
  data->labels[data->label_count++] = datamunge_text_n(copy, label.size);
  if (have_head) {
    index->next[id]   = index->next[head];
    index->next[head] = id;
  } else {
    int inserted;
    index->next[id] = SIZE_MAX;
    DATAMUNGE_TRY(datamunge_u64map_emplace(&index->hashes, hash, id, &head, &inserted));
  }
  *out = id;
  return DATAMUNGE_OK;
}

static datamunge_status encode_rows(
    datamunge_algorithms_TransactionData* data,
    LabelIndex*                           index,
    const datamunge_text*                 columns,
    size_t                                count,
    datamunge_algorithms_TransactionCell  read,
    void*                                 user) {
  size_t used = 0, capacity = 0;
  for (size_t row = 0; row < data->row_count; ++row) {
    const size_t start = used;
    for (size_t col = 0; col < count; ++col) {
      datamunge_text value;
      bool           present;
      DATAMUNGE_TRY(read(user, row, col, &value, &present));
      if (!present)
        continue;
      size_t id;
      DATAMUNGE_TRY(intern_label(index, data, columns[col], value, &id));
      void* storage = NULL;
      DATAMUNGE_TRY(reserve(data->items, used, &capacity, sizeof *data->items, &storage));
      data->items         = storage;
      data->items[used++] = id;
    }
    if (used - start > 1)
      qsort(data->items + start, used - start, sizeof *data->items, size_order);
    data->rows[row] = V(NULL, used - start);
  }
  size_t offset = 0;
  for (size_t row = 0; row < data->row_count; ++row) {
    if (data->rows[row].size)
      data->rows[row].data = data->items + offset;
    offset += data->rows[row].size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_encode_transactions(
    size_t                                rows,
    const datamunge_text*                 columns,
    size_t                                count,
    datamunge_algorithms_TransactionCell  read,
    void*                                 user,
    datamunge_algorithms_TransactionData* out) {
  void* storage = NULL;
  DATAMUNGE_TRY(array(rows, sizeof(datamunge_cvec_sz), &storage));
  datamunge_algorithms_TransactionData data  = {.rows = storage, .row_count = rows};
  LabelIndex                           index = {0};
  const datamunge_status status = encode_rows(&data, &index, columns, count, read, user);
  datamunge_u64map_free(&index.hashes);
  datamunge_free(index.next);
  datamunge_text_buffer_free(&index.scratch);
  if (status == DATAMUNGE_OK)
    *out = data;
  else
    datamunge_algorithms_TransactionData_free(&data);
  return status;
}

datamunge_status datamunge_algorithms_itemset_label(
    datamunge_cvec_sz     items,
    const datamunge_text* labels,
    size_t                count,
    datamunge_text*       out) {
  for (size_t i = 0; i < items.size; ++i)
    if (GET(items, i) >= count)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "association rules label index out of range");

  datamunge_text_buffer buffer = {0};
  datamunge_text_append(&buffer, datamunge_text_n("{", 1));
  for (size_t i = 0; i < items.size; ++i) {
    if (i)
      datamunge_text_append(&buffer, datamunge_text_n(", ", 2));
    datamunge_text_append(&buffer, labels[GET(items, i)]);
  }
  datamunge_text_append(&buffer, datamunge_text_n("}", 1));
  const size_t length = buffer.size;
  char*        text;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &text));
  *out = datamunge_text_n(text, length);
  return DATAMUNGE_OK;
}
