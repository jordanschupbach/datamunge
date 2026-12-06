/** @file eclat.c
 *  @brief Vertical transaction indexing and explicit depth-first Eclat traversal. */
#include <datamunge/algorithms/eclat.h>
#include <datamunge/base/alloc.h>
#include <stdlib.h>
#include <string.h>

#define V datamunge_cvec_sz_of

/** @brief Count without unsigned wrap. */
static datamunge_status add(size_t left, size_t right, size_t* out) {
  DATAMUNGE_TRY(datamunge_algorithms_eclat_trace_add_entries(&left, right));
  *out = left;
  return DATAMUNGE_OK;
}

/** @brief Allocate a bounded contiguous array, returning an empty pointer for zero length. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eclat storage capacity");
  *out = count ? datamunge_alloc(count * unit) : NULL;
  return count && !*out ? DATAMUNGE_NO_MEMORY : DATAMUNGE_OK;
}

/** @brief Grow a record array geometrically when it is full. */
static datamunge_status
reserve(void* old, size_t count, size_t* capacity, size_t unit, void** out) {
  if (count < *capacity) {
    *out = old;
    return DATAMUNGE_OK;
  }
  const size_t max = (size_t)PTRDIFF_MAX / unit;
  if (count == max)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eclat storage capacity");
  const size_t next  = !count ? 1 : count > max / 2 ? max : count * 2;
  void*        grown = datamunge_realloc(old, next * unit);
  if (!grown)
    return DATAMUNGE_NO_MEMORY;
  *out      = grown;
  *capacity = next;
  return DATAMUNGE_OK;
}

/** @brief One sparse item occurrence and its source row. */
typedef struct {
  size_t item, tid;
} Incidence;

/** @brief Order incidences by opaque item id and then by transaction. */
static int incidence_order(const void* lhs, const void* rhs) {
  const Incidence* a = lhs;
  const Incidence* b = rhs;
  if (a->item != b->item)
    return a->item < b->item ? -1 : 1;
  return (a->tid > b->tid) - (a->tid < b->tid);
}

/** @brief Sum raw basket lengths, without adding the transaction count. */
static datamunge_status raw_items(datamunge_algorithms_Transactions tx, size_t* out) {
  size_t count = 0;
  for (size_t i = 0; i < tx.count; ++i)
    DATAMUNGE_TRY(add(count, tx.rows[i].size, &count));
  *out = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_eclat_trace_base_entries(
    datamunge_algorithms_Transactions tx,
    size_t*                           out) {
  size_t count = 0;
  DATAMUNGE_TRY(raw_items(tx, &count));
  return add(tx.count, count, out);
}

void datamunge_algorithms_VerticalTidsets_free(datamunge_algorithms_VerticalTidsets* tidsets) {
  if (!tidsets)
    return;
  datamunge_free(tidsets->items);
  datamunge_free(tidsets->storage);
  *tidsets = (datamunge_algorithms_VerticalTidsets){0};
}

/** @brief Compact adjacent duplicates and count item groups. */
static size_t compact(Incidence* data, size_t count, size_t* groups) {
  size_t used = 0;
  *groups     = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!used || data[i].item != data[used - 1].item)
      ++*groups;
    else if (data[i].tid == data[used - 1].tid)
      continue;
    data[used++] = data[i];
  }
  return used;
}

/** @brief Materialize grouped views of contiguous sorted transaction indices. */
static datamunge_status
group(Incidence* data, size_t count, datamunge_algorithms_VerticalTidsets* result) {
  size_t groups = 0;
  count         = compact(data, count, &groups);
  void* records = NULL;
  DATAMUNGE_TRY(array(groups, sizeof *result->items, &records));
  result->items = records;
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof *result->storage, &storage));
  result->storage = storage;
  result->count   = groups;
  size_t start = 0, item = 0;
  for (size_t i = 0; i < count; ++i) {
    result->storage[i] = data[i].tid;
    if (i + 1 == count || data[i + 1].item != data[i].item) {
      result->items[item++] = (datamunge_algorithms_ItemTidset){
          data[i].item, V(result->storage + start, i + 1 - start)};
      start = i + 1;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_vertical_tidsets(
    datamunge_algorithms_Transactions     tx,
    datamunge_algorithms_VerticalTidsets* out) {
  size_t count = 0;
  DATAMUNGE_TRY(raw_items(tx, &count));
  void* memory = NULL;
  DATAMUNGE_TRY(array(count, sizeof(Incidence), &memory));
  Incidence* data  = memory;
  size_t     index = 0;
  for (size_t tid = 0; tid < tx.count; ++tid)
    for (size_t j = 0; j < tx.rows[tid].size; ++j)
      data[index++] = (Incidence){datamunge_cvec_sz_get(tx.rows[tid], j), tid};
  if (count)
    qsort(data, count, sizeof *data, incidence_order);
  datamunge_algorithms_VerticalTidsets result = {0};
  const datamunge_status               status = group(data, count, &result);
  datamunge_free(data);
  if (status != DATAMUNGE_OK)
    datamunge_algorithms_VerticalTidsets_free(&result);
  else
    *out = result;
  return status;
}

void datamunge_algorithms_EclatResult_free(datamunge_algorithms_EclatResult* result) {
  if (!result)
    return;
  for (size_t i = 0; i < result->count; ++i)
    datamunge_free(result->itemsets[i].items);
  datamunge_free(result->itemsets);
  *result = (datamunge_algorithms_EclatResult){0};
}

/** @brief Compare emitted itemsets in public canonical order. */
static int itemset_order(const void* lhs, const void* rhs) {
  const datamunge_algorithms_FrequentItemset* a = lhs;
  const datamunge_algorithms_FrequentItemset* b = rhs;
  if (a->count != b->count)
    return a->count < b->count ? -1 : 1;
  for (size_t i = 0; i < a->count; ++i)
    if (a->items[i] != b->items[i])
      return a->items[i] < b->items[i] ? -1 : 1;
  return 0;
}

/** @brief Working candidate with a borrowed root or independently owned intersection. */
typedef struct {
  size_t            item, state;
  datamunge_cvec_sz tids;
  size_t*           owned;
} Candidate;

/** @brief One live level of the iterative DFS. */
typedef struct {
  Candidate* candidates;
  size_t     count, capacity, next;
} Frame;

/** @brief Invocation-local result, prefix buffer, work and observation state. */
typedef struct {
  datamunge_algorithms_EclatResult          result;
  size_t                                    capacity, threshold, cap, next_state;
  const datamunge_algorithms_EclatObserver* observe;
  size_t*                                   prefix;
} Miner;

/** @brief Release one frame's independent candidate allocations. */
static void free_frame(Frame* frame) {
  for (size_t i = 0; i < frame->count; ++i)
    datamunge_free(frame->candidates[i].owned);
  datamunge_free(frame->candidates);
  *frame = (Frame){0};
}

/** @brief Add an extension and transfer its storage ownership to the frame. */
static datamunge_status append_candidate(Frame* frame, Candidate extension) {
  void* grown = NULL;
  DATAMUNGE_TRY(
      reserve(frame->candidates, frame->count, &frame->capacity, sizeof extension, &grown));
  frame->candidates                 = grown;
  frame->candidates[frame->count++] = extension;
  return DATAMUNGE_OK;
}

/** @brief Admission of actual retained history before publishing an observation. */
static datamunge_status admit(Miner* m, size_t amount) {
  if (!m->observe)
    return DATAMUNGE_OK;
  size_t total = 0;
  DATAMUNGE_TRY(add(m->result.captured_entries, amount, &total));
  if (m->cap && total > m->cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eclat capture limit exceeded");
  m->result.captured_entries = total;
  return DATAMUNGE_OK;
}

/** @brief Publish a root or actual intersection in order and assign its state id. */
static datamunge_status record(Miner* m, datamunge_algorithms_EclatState state, size_t* id) {
  if (!m->observe) {
    *id = 0;
    return DATAMUNGE_OK;
  }
  size_t charge = 0;
  DATAMUNGE_TRY(add(state.items.size, state.tids.size, &charge));
  DATAMUNGE_TRY(add(1, charge, &charge));
  DATAMUNGE_TRY(admit(m, charge));
  *id = m->next_state++;
  return m->observe->state ? m->observe->state(m->observe->user, &state) : DATAMUNGE_OK;
}

/** @brief Retain an emitted frequent prefix independently from traversal buffers. */
static datamunge_status emit(Miner* m, const Candidate* extension, size_t length) {
  DATAMUNGE_TRY(admit(m, 1));
  if (m->observe && m->observe->emit)
    DATAMUNGE_TRY(m->observe->emit(m->observe->user, extension->state));
  DATAMUNGE_TRY(add(m->result.work.emitted_itemsets, 1, &m->result.work.emitted_itemsets));
  void* grown = NULL;
  DATAMUNGE_TRY(reserve(
      m->result.itemsets, m->result.count, &m->capacity, sizeof *m->result.itemsets, &grown));
  m->result.itemsets = grown;
  void* set          = NULL;
  DATAMUNGE_TRY(array(length, sizeof(size_t), &set));
  memcpy(set, m->prefix, length * sizeof(size_t));
  m->result.itemsets[m->result.count++] =
      (datamunge_algorithms_FrequentItemset){set, length, extension->tids.size};
  return DATAMUNGE_OK;
}

/** @brief Populate the root frame in ascending item order, observing infrequent roots as well. */
static datamunge_status
root_frame(Miner* m, const datamunge_algorithms_VerticalTidsets* roots, Frame* frame) {
  for (size_t i = 0; i < roots->count; ++i) {
    const datamunge_algorithms_ItemTidset* root = &roots->items[i];
    DATAMUNGE_TRY(add(m->result.work.incidences, root->tids.size, &m->result.work.incidences));
    const bool                            keep      = root->tids.size >= m->threshold;
    Candidate                             candidate = {.item = root->item, .tids = root->tids};
    const datamunge_algorithms_EclatState event     = {
        V(&root->item, 1), root->tids, SIZE_MAX, SIZE_MAX, 0, keep};
    DATAMUNGE_TRY(record(m, event, &candidate.state));
    if (keep) {
      DATAMUNGE_TRY(
          add(m->result.work.frequent_singletons, 1, &m->result.work.frequent_singletons));
      DATAMUNGE_TRY(append_candidate(frame, candidate));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Merge one pair with its exact paired-head count. */
static datamunge_status
merge(datamunge_cvec_sz left, datamunge_cvec_sz right, size_t* tids, size_t* count, size_t* steps) {
  size_t a = 0, b = 0;
  while (a < left.size && b < right.size) {
    DATAMUNGE_TRY(add(*steps, 1, steps));
    if (left.data[a] < right.data[b])
      ++a;
    else if (right.data[b] < left.data[a])
      ++b;
    else {
      tids[(*count)++] = left.data[a++];
      ++b;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Count and record a formed intersection, then retain it if frequent. */
static datamunge_status intersect_into(
    Miner*           m,
    const Candidate* left,
    const Candidate* right,
    size_t           length,
    size_t*          tids,
    bool*            kept,
    Frame*           children) {
  size_t count = 0, steps = 0;
  DATAMUNGE_TRY(merge(left->tids, right->tids, tids, &count, &steps));
  DATAMUNGE_TRY(add(m->result.work.intersection_steps, steps, &m->result.work.intersection_steps));
  DATAMUNGE_TRY(add(m->result.work.matched_tids, count, &m->result.work.matched_tids));
  m->prefix[length]    = right->item;
  const bool keep      = count >= m->threshold;
  Candidate  candidate = {.item = right->item, .tids = V(tids, count), .owned = tids};
  const datamunge_algorithms_EclatState event = {
      V(m->prefix, length + 1), candidate.tids, left->state, right->state, steps, keep};
  DATAMUNGE_TRY(record(m, event, &candidate.state));
  if (keep) {
    DATAMUNGE_TRY(append_candidate(children, candidate));
    *kept = true;
  }
  return DATAMUNGE_OK;
}

/** @brief Own scratch for one intersection until the next frame adopts it. */
static datamunge_status
intersect(Miner* m, const Candidate* left, const Candidate* right, size_t length, Frame* children) {
  DATAMUNGE_TRY(add(m->result.work.intersections, 1, &m->result.work.intersections));
  const size_t capacity = left->tids.size < right->tids.size ? left->tids.size : right->tids.size;
  void*        tids     = NULL;
  DATAMUNGE_TRY(array(capacity, sizeof(size_t), &tids));
  bool                   kept   = false;
  const datamunge_status status = intersect_into(m, left, right, length, tids, &kept, children);
  if (!kept)
    datamunge_free(tids);
  return status;
}

/** @brief Process all sibling intersections before descending. */
static datamunge_status visit(Miner* m, Frame* parent, size_t length, Frame* children) {
  const Candidate* left = &parent->candidates[parent->next++];
  m->prefix[length - 1] = left->item;
  DATAMUNGE_TRY(emit(m, left, length));
  for (size_t i = parent->next; i < parent->count; ++i)
    DATAMUNGE_TRY(intersect(m, left, &parent->candidates[i], length, children));
  return DATAMUNGE_OK;
}

/** @brief Traverse using a bounded stack indexed by the available distinct items. */
static datamunge_status
traverse(Miner* m, const datamunge_algorithms_VerticalTidsets* roots, Frame* frames) {
  if (!roots->count)
    return DATAMUNGE_OK;
  datamunge_status status = root_frame(m, roots, &frames[0]);
  size_t           depth  = 1;
  if (status == DATAMUNGE_OK && frames[0].count)
    m->result.work.peak_frames = depth;
  while (status == DATAMUNGE_OK && depth) {
    Frame* active = &frames[depth - 1];
    if (active->next == active->count) {
      free_frame(active);
      --depth;
      continue;
    }
    Frame children = {0};
    status         = visit(m, active, depth, &children);
    if (status == DATAMUNGE_OK && children.count) {
      frames[depth++] = children;
      if (depth > m->result.work.peak_frames)
        m->result.work.peak_frames = depth;
    } else {
      free_frame(&children);
    }
  }
  while (depth)
    free_frame(&frames[--depth]);
  return status;
}

/** @brief Own the vertical database and traversal scratch for a complete pass. */
static datamunge_status mine(datamunge_algorithms_Transactions tx, Miner* m) {
  datamunge_algorithms_VerticalTidsets roots = {0};
  DATAMUNGE_TRY(datamunge_algorithms_vertical_tidsets(tx, &roots));
  m->result.singleton_count = roots.count;
  void *           prefix = NULL, *frames = NULL;
  datamunge_status status = array(roots.count, sizeof *m->prefix, &prefix);
  if (status == DATAMUNGE_OK)
    status = array(roots.count, sizeof(Frame), &frames);
  if (status == DATAMUNGE_OK) {
    m->prefix = prefix;
    if (roots.count)
      memset(frames, 0, roots.count * sizeof(Frame));
    status = traverse(m, &roots, frames);
  }
  datamunge_free(frames);
  datamunge_free(prefix);
  datamunge_algorithms_VerticalTidsets_free(&roots);
  return status;
}

datamunge_status datamunge_algorithms_eclat(
    datamunge_algorithms_Transactions         tx,
    size_t                                    threshold,
    size_t                                    max_entries,
    const datamunge_algorithms_EclatObserver* observe,
    datamunge_algorithms_EclatResult*         out) {
  Miner m                    = {.threshold = threshold, .cap = max_entries, .observe = observe};
  m.result.work.transactions = tx.count;
  DATAMUNGE_TRY(raw_items(tx, &m.result.work.raw_items));
  if (observe) {
    size_t base = 0;
    DATAMUNGE_TRY(add(tx.count, m.result.work.raw_items, &base));
    DATAMUNGE_TRY(admit(&m, base));
  }
  const datamunge_status status = mine(tx, &m);
  if (status != DATAMUNGE_OK)
    datamunge_algorithms_EclatResult_free(&m.result);
  else {
    if (m.result.count)
      qsort(m.result.itemsets, m.result.count, sizeof *m.result.itemsets, itemset_order);
    *out = m.result;
  }
  return status;
}
