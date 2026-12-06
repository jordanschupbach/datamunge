/** @file fp_growth.c
 *  @brief Build actual weighted FP trees and mine them with an explicit DFS stack. */
#include <datamunge/algorithms/fp_growth.h>
#include <stdlib.h>
#include <string.h>

#include "../base/u64map.h"

#define V datamunge_cvec_sz_of
#define GET datamunge_cvec_sz_get
typedef datamunge_algorithms_FPGrowthWork     Work;
typedef datamunge_algorithms_FPGrowthPath     Path;
typedef datamunge_algorithms_FPGrowthNode     NodeRecord;
typedef datamunge_algorithms_FPGrowthHeader   HeaderRecord;
typedef datamunge_algorithms_FPGrowthObserver Observer;
typedef datamunge_algorithms_FPGrowthResult   Result;

/** @brief Checked addition for weights, work and retained-history entries. */
static datamunge_status add(size_t* total, size_t amount) {
  if (amount > SIZE_MAX - *total)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FP-growth count overflow");
  *total += amount;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fp_growth_trace_add_entries(size_t* total, size_t entries) {
  return add(total, entries);
}

static datamunge_status array(size_t count, size_t unit, void** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FP-growth storage capacity");
  if (!count)
    return DATAMUNGE_OK;
  *out = datamunge_alloc(count * unit);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Grow a full record buffer for one additional append. */
static datamunge_status
reserve(void* old, size_t count, size_t* capacity, size_t unit, void** out) {
  *out = old;
  if (count < *capacity)
    return DATAMUNGE_OK;
  const size_t maximum = (size_t)PTRDIFF_MAX / unit;
  if (count >= maximum)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FP-growth storage capacity");
  const size_t next    = !count ? 1 : count > maximum / 2 ? maximum : count * 2;
  void*        storage = datamunge_realloc(old, next * unit);
  if (!storage)
    return DATAMUNGE_NO_MEMORY;
  *capacity = next;
  *out      = storage;
  return DATAMUNGE_OK;
}

static int size_order(const void* lhs, const void* rhs) {
  const size_t a = *(const size_t*)lhs, b = *(const size_t*)rhs;
  return (a > b) - (a < b);
}

typedef struct {
  Path*  rows;
  size_t count, capacity;
} Paths;

static void free_paths(Paths* paths) {
  for (size_t i = 0; i < paths->count; ++i)
    datamunge_free((void*)paths->rows[i].items.data);
  datamunge_free(paths->rows);
  *paths = (Paths){0};
}

/** @brief Reserve one path and publish its owned item buffer for cleanup. */
static datamunge_status append_path(Paths* paths, size_t width, size_t weight, size_t** out) {
  void* storage = NULL;
  DATAMUNGE_TRY(
      reserve(paths->rows, paths->count, &paths->capacity, sizeof *paths->rows, &storage));
  paths->rows = storage;
  DATAMUNGE_TRY(array(width, sizeof(size_t), &storage));
  paths->rows[paths->count++] = (Path){V(storage, width), weight};
  *out                        = storage;
  return DATAMUNGE_OK;
}

static datamunge_status normalize(datamunge_algorithms_Transactions tx, Paths* rows, Work* work) {
  for (size_t r = 0; r < tx.count; ++r) {
    const datamunge_cvec_sz row = tx.rows[r];
    if (!row.size)
      continue;
    size_t* ids = NULL;
    DATAMUNGE_TRY(append_path(rows, row.size, 1, &ids));
    for (size_t i = 0; i < row.size; ++i)
      ids[i] = GET(row, i);
    if (row.size > 1)
      qsort(ids, row.size, sizeof *ids, size_order);
    size_t count = 1;
    for (size_t i = 1; i < row.size; ++i)
      if (ids[i] != ids[count - 1])
        ids[count++] = ids[i];
    rows->rows[rows->count - 1].items.size = count;
    DATAMUNGE_TRY(add(&work->incidences, count));
  }
  return DATAMUNGE_OK;
}

/** @brief Item rank and the creation-order node chain for one tree. */
typedef struct {
  size_t item, support, first, last;
} Rank;

/** @brief Actual tree node plus metadata used during insertion and conditional walks. */
typedef struct {
  NodeRecord record;
  size_t     depth, next_header, next_collision;
} Node;

typedef struct {
  Node*  nodes;
  size_t count, capacity;
  Rank*  ranks;
  size_t rank_count;
  size_t id;
} Tree;

static void free_tree(Tree* tree) {
  datamunge_free(tree->nodes);
  datamunge_free(tree->ranks);
  *tree = (Tree){0};
}

static int insertion_order(const void* lhs, const void* rhs) {
  const Rank* a = lhs;
  const Rank* b = rhs;
  if (a->support != b->support)
    return a->support > b->support ? -1 : 1;
  return size_order(&a->item, &b->item);
}

static int mining_order(const void* lhs, const void* rhs) {
  const Rank* a = lhs;
  const Rank* b = rhs;
  if (a->support != b->support)
    return a->support < b->support ? -1 : 1;
  return size_order(&a->item, &b->item);
}

static int header_order(const void* lhs, const void* rhs) {
  const HeaderRecord* a = lhs;
  const HeaderRecord* b = rhs;
  return size_order(&a->item, &b->item);
}

/** @brief Construction-only indexes over item ranks and parent/item pairs. */
typedef struct {
  datamunge_u64map items, children;
  size_t           rank_capacity;
  size_t*          path;
  size_t           path_capacity;
} Builder;

static void free_builder(Builder* builder) {
  datamunge_u64map_free(&builder->items);
  datamunge_u64map_free(&builder->children);
  datamunge_free(builder->path);
}

/** @brief Sum weighted frequencies, then rebuild the index for retained insertion order. */
static datamunge_status
rank_items(const Paths* paths, size_t threshold, Tree* tree, Builder* builder, Work* work) {
  for (size_t r = 0; r < paths->count; ++r) {
    const Path row = paths->rows[r];
    for (size_t i = 0; i < row.items.size; ++i) {
      const size_t item = GET(row.items, i);
      size_t       index;
      int          inserted;
      DATAMUNGE_TRY(datamunge_u64map_emplace(
          &builder->items, (uint64_t)item, tree->rank_count, &index, &inserted));
      if (inserted) {
        void* storage = NULL;
        DATAMUNGE_TRY(reserve(
            tree->ranks, tree->rank_count, &builder->rank_capacity, sizeof *tree->ranks, &storage));
        tree->ranks                     = storage;
        tree->ranks[tree->rank_count++] = (Rank){item, 0, 0, 0};
      }
      DATAMUNGE_TRY(add(&tree->ranks[index].support, row.weight));
      DATAMUNGE_TRY(add(&work->frequency_item_visits, 1));
    }
  }
  datamunge_u64map_free(&builder->items);
  size_t kept = 0;
  for (size_t i = 0; i < tree->rank_count; ++i)
    if (tree->ranks[i].support >= threshold)
      tree->ranks[kept++] = tree->ranks[i];
  tree->rank_count = kept;
  if (kept > 1)
    qsort(tree->ranks, kept, sizeof *tree->ranks, insertion_order);
  for (size_t i = 0; i < kept; ++i) {
    size_t index;
    int    inserted;
    DATAMUNGE_TRY(datamunge_u64map_emplace(
        &builder->items, (uint64_t)tree->ranks[i].item, i, &index, &inserted));
  }
  return DATAMUNGE_OK;
}

static datamunge_status append_node(Tree* tree, Node value) {
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(tree->nodes, tree->count, &tree->capacity, sizeof *tree->nodes, &storage));
  tree->nodes                = storage;
  tree->nodes[tree->count++] = value;
  return DATAMUNGE_OK;
}

/** @brief Hash a parent/item pair. Collisions retain a chain checked against both full ids. */
static uint64_t child_key(size_t parent, size_t item) {
  const uint64_t a = (uint64_t)parent, b = (uint64_t)item;
  return (a * UINT64_C(0x9e3779b97f4a7c15)) ^ ((b << 29) | (b >> 35));
}

/** @brief Insert one ranked item below the current parent, updating both tree indexes. */
static datamunge_status
insert_node(Tree* tree, Builder* builder, size_t* parent, size_t rank, size_t weight, Work* work) {
  DATAMUNGE_TRY(add(&work->insert_visits, 1));
  Rank*          entry = &tree->ranks[rank];
  const size_t   item  = entry->item;
  const uint64_t key   = child_key(*parent, item);
  size_t         head  = 0;
  if (datamunge_u64map_find(&builder->children, key, &head)) {
    for (size_t index = head; index; index = tree->nodes[index].next_collision) {
      NodeRecord* node = &tree->nodes[index].record;
      if (node->item == item && node->parent == *parent) {
        DATAMUNGE_TRY(add(&work->reused_nodes, 1));
        DATAMUNGE_TRY(add(&node->count, weight));
        *parent = index;
        return DATAMUNGE_OK;
      }
    }
  }

  const size_t index = tree->count;
  DATAMUNGE_TRY(
      append_node(tree, (Node){{item, weight, *parent}, tree->nodes[*parent].depth + 1, 0, 0}));
  if (entry->last)
    tree->nodes[entry->last].next_header = index;
  else
    entry->first = index;
  entry->last = index;
  if (head) {
    tree->nodes[index].next_collision = tree->nodes[head].next_collision;
    tree->nodes[head].next_collision  = index;
  } else {
    int inserted;
    DATAMUNGE_TRY(datamunge_u64map_emplace(&builder->children, key, index, &head, &inserted));
  }
  DATAMUNGE_TRY(add(&work->nodes_created, 1));
  *parent = index;
  return DATAMUNGE_OK;
}

static datamunge_status insert_rows(const Paths* paths, Tree* tree, Builder* builder, Work* work) {
  DATAMUNGE_TRY(append_node(tree, (Node){{SIZE_MAX, 0, SIZE_MAX}, 0, 0, 0}));
  for (size_t r = 0; r < paths->count; ++r) {
    const Path row  = paths->rows[r];
    size_t     kept = 0;
    for (size_t i = 0; i < row.items.size; ++i) {
      DATAMUNGE_TRY(add(&work->filter_item_visits, 1));
      size_t index;
      if (!datamunge_u64map_find(&builder->items, (uint64_t)GET(row.items, i), &index))
        continue;
      void* storage = NULL;
      DATAMUNGE_TRY(
          reserve(builder->path, kept, &builder->path_capacity, sizeof *builder->path, &storage));
      builder->path         = storage;
      builder->path[kept++] = index;
    }
    if (kept > 1)
      qsort(builder->path, kept, sizeof *builder->path, size_order);
    size_t parent = 0;
    for (size_t i = 0; i < kept; ++i)
      DATAMUNGE_TRY(insert_node(tree, builder, &parent, builder->path[i], row.weight, work));
  }
  return DATAMUNGE_OK;
}

typedef struct {
  const Observer* observer;
  Result          result;
  size_t          itemset_capacity;
} Run;

static datamunge_status admit(Run* run, size_t count) {
  if (!run->observer)
    return DATAMUNGE_OK;
  size_t total = run->result.captured_entries;
  DATAMUNGE_TRY(add(&total, count));
  if (run->observer->max_entries && total > run->observer->max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FP-growth retained history cap");
  run->result.captured_entries = total;
  return DATAMUNGE_OK;
}

static datamunge_status
tree_records(const Tree* tree, datamunge_cvec_sz prefix, const Observer* observer) {
  void* storage = NULL;
  DATAMUNGE_TRY(array(tree->count, sizeof(NodeRecord), &storage));
  NodeRecord*      records = storage;
  HeaderRecord*    headers = NULL;
  size_t*          order   = NULL;
  size_t*          links   = NULL;
  datamunge_status status  = array(tree->rank_count, sizeof *headers, &storage);
  headers                  = storage;
  if (status == DATAMUNGE_OK) {
    status = array(tree->rank_count, sizeof *order, &storage);
    order  = storage;
  }
  if (status == DATAMUNGE_OK) {
    status = array(tree->count - 1, sizeof *links, &storage);
    links  = storage;
  }
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < tree->count; ++i)
      records[i] = tree->nodes[i].record;
    size_t used = 0;
    for (size_t i = 0; i < tree->rank_count; ++i) {
      const Rank   rank  = tree->ranks[i];
      const size_t start = used;
      for (size_t n = rank.first; n; n = tree->nodes[n].next_header)
        links[used++] = n;
      order[i]   = rank.item;
      headers[i] = (HeaderRecord){rank.item, V(links + start, used - start)};
    }
    if (tree->rank_count > 1)
      qsort(headers, tree->rank_count, sizeof *headers, header_order);
    const datamunge_algorithms_FPGrowthTree view = {
        prefix, V(order, tree->rank_count), records, tree->count, headers, tree->rank_count};
    status = observer->tree(observer->user, &view);
  }
  datamunge_free(links);
  datamunge_free(order);
  datamunge_free(headers);
  datamunge_free(records);
  return status;
}

static datamunge_status capture_tree(Run* run, const Tree* tree, datamunge_cvec_sz prefix) {
  if (!run->observer)
    return DATAMUNGE_OK;
  size_t entries = tree->count;
  DATAMUNGE_TRY(add(&entries, prefix.size));
  DATAMUNGE_TRY(add(&entries, tree->rank_count));
  DATAMUNGE_TRY(add(&entries, tree->rank_count));
  DATAMUNGE_TRY(add(&entries, tree->count - 1));
  DATAMUNGE_TRY(add(&entries, 1));
  DATAMUNGE_TRY(admit(run, entries));
  return run->observer->tree ? tree_records(tree, prefix, run->observer) : DATAMUNGE_OK;
}

static datamunge_status
build_tree(Run* run, const Paths* paths, size_t threshold, datamunge_cvec_sz prefix, Tree* tree) {
  Work* work = &run->result.work;
  tree->id   = work->trees_built;
  DATAMUNGE_TRY(add(&work->trees_built, 1));
  Builder          builder = {0};
  datamunge_status status  = rank_items(paths, threshold, tree, &builder, work);
  if (status == DATAMUNGE_OK)
    status = insert_rows(paths, tree, &builder, work);
  free_builder(&builder);
  if (status != DATAMUNGE_OK)
    return status;
  if (tree->count > 1)
    DATAMUNGE_TRY(add(&work->nonempty_trees, 1));
  return capture_tree(run, tree, prefix);
}

static datamunge_status prepare_mining(Tree* tree, Work* work) {
  for (size_t i = 0; i < tree->rank_count; ++i) {
    Rank* rank    = &tree->ranks[i];
    rank->support = 0;
    for (size_t n = rank->first; n; n = tree->nodes[n].next_header) {
      DATAMUNGE_TRY(add(&rank->support, tree->nodes[n].record.count));
      DATAMUNGE_TRY(add(&work->header_count_visits, 1));
    }
  }
  if (tree->rank_count > 1)
    qsort(tree->ranks, tree->rank_count, sizeof *tree->ranks, mining_order);
  return DATAMUNGE_OK;
}

static datamunge_status conditional_base(const Tree* tree, Rank rank, Paths* paths, Work* work) {
  for (size_t n = rank.first; n; n = tree->nodes[n].next_header) {
    DATAMUNGE_TRY(add(&work->header_extract_visits, 1));
    const Node*  node  = &tree->nodes[n];
    const size_t depth = node->depth - 1;
    if (!depth)
      continue;
    size_t* items = NULL;
    DATAMUNGE_TRY(append_path(paths, depth, node->record.count, &items));
    size_t i = 0;
    for (size_t p = node->record.parent; p; p = tree->nodes[p].record.parent)
      items[i++] = tree->nodes[p].record.item;
    DATAMUNGE_TRY(add(&work->parent_hops, depth));
    DATAMUNGE_TRY(add(&work->conditional_paths, 1));
  }
  return DATAMUNGE_OK;
}

static datamunge_status
capture_step(Run* run, size_t source, Rank rank, datamunge_cvec_sz prefix, const Paths* base) {
  if (!run->observer)
    return DATAMUNGE_OK;
  size_t entries = base->count;
  for (size_t i = 0; i < base->count; ++i)
    DATAMUNGE_TRY(add(&entries, base->rows[i].items.size));
  DATAMUNGE_TRY(admit(run, entries));
  if (!run->observer->step)
    return DATAMUNGE_OK;
  const datamunge_algorithms_FPGrowthStep step = {
      source,
      rank.item,
      rank.support,
      base->count ? run->result.work.trees_built : SIZE_MAX,
      prefix,
      base->rows,
      base->count};
  return run->observer->step(run->observer->user, &step);
}

static datamunge_status emit(Run* run, datamunge_cvec_sz prefix, size_t support) {
  if (run->observer) {
    size_t entries = prefix.size;
    DATAMUNGE_TRY(add(&entries, 1));
    DATAMUNGE_TRY(admit(run, entries));
  }
  DATAMUNGE_TRY(add(&run->result.work.emitted_itemsets, 1));
  DATAMUNGE_TRY(add(&run->result.work.emitted_items, prefix.size));
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(
      run->result.itemsets,
      run->result.count,
      &run->itemset_capacity,
      sizeof *run->result.itemsets,
      &storage));
  run->result.itemsets = storage;
  DATAMUNGE_TRY(array(prefix.size, sizeof(size_t), &storage));
  size_t* sorted = storage;
  memcpy(sorted, prefix.data, prefix.size * sizeof *sorted);
  if (prefix.size > 1)
    qsort(sorted, prefix.size, sizeof *sorted, size_order);
  run->result.itemsets[run->result.count++] =
      (datamunge_algorithms_FrequentItemset){sorted, prefix.size, support};
  return DATAMUNGE_OK;
}

typedef struct {
  Tree    tree;
  size_t* prefix;
  size_t  width, next;
} Frame;

typedef struct {
  Frame* frames;
  size_t count, capacity, live;
} Stack;

static void free_frame(Frame* frame) {
  datamunge_free(frame->prefix);
  free_tree(&frame->tree);
}

static datamunge_status push(Stack* stack, Frame* frame, Work* work) {
  DATAMUNGE_TRY(prepare_mining(&frame->tree, work));
  void* storage = NULL;
  DATAMUNGE_TRY(
      reserve(stack->frames, stack->count, &stack->capacity, sizeof *stack->frames, &storage));
  stack->frames = storage;
  DATAMUNGE_TRY(add(&stack->live, frame->tree.count));
  stack->frames[stack->count++] = *frame;
  *frame                        = (Frame){0};
  if (stack->count > work->peak_frames)
    work->peak_frames = stack->count;
  if (stack->live > work->peak_live_nodes)
    work->peak_live_nodes = stack->live;
  return DATAMUNGE_OK;
}

static void pop(Stack* stack) {
  Frame* frame = &stack->frames[--stack->count];
  stack->live -= frame->tree.count;
  free_frame(frame);
}

/** @brief Emit one extension and build its child even if all child items are filtered. */
static datamunge_status advance(Run* run, Stack* stack, Frame* frame, size_t threshold) {
  const Rank rank    = frame->tree.ranks[frame->next++];
  Frame      child   = {.width = frame->width + 1};
  void*      storage = NULL;
  DATAMUNGE_TRY(array(child.width, sizeof *child.prefix, &storage));
  child.prefix = storage;
  if (frame->width)
    memcpy(child.prefix, frame->prefix, frame->width * sizeof *child.prefix);
  child.prefix[frame->width]     = rank.item;
  const datamunge_cvec_sz prefix = V(child.prefix, child.width);
  Paths                   base   = {0};
  datamunge_status        status = emit(run, prefix, rank.support);
  if (status == DATAMUNGE_OK)
    status = conditional_base(&frame->tree, rank, &base, &run->result.work);
  if (status == DATAMUNGE_OK)
    status = capture_step(run, frame->tree.id, rank, prefix, &base);
  if (status == DATAMUNGE_OK && base.count)
    status = build_tree(run, &base, threshold, prefix, &child.tree);
  if (status == DATAMUNGE_OK && child.tree.count > 1)
    status = push(stack, &child, &run->result.work);
  free_paths(&base);
  free_frame(&child);
  return status;
}

static datamunge_status walk(Run* run, const Paths* rows, size_t threshold) {
  Frame            root   = {0};
  Stack            stack  = {0};
  datamunge_status status = build_tree(run, rows, threshold, V(NULL, 0), &root.tree);
  if (status == DATAMUNGE_OK)
    status = push(&stack, &root, &run->result.work);
  free_frame(&root);
  while (status == DATAMUNGE_OK && stack.count) {
    Frame* frame = &stack.frames[stack.count - 1];
    if (frame->next == frame->tree.rank_count)
      pop(&stack);
    else
      status = advance(run, &stack, frame, threshold);
  }
  while (stack.count)
    pop(&stack);
  datamunge_free(stack.frames);
  return status;
}

static int itemset_order(const void* lhs, const void* rhs) {
  const datamunge_algorithms_FrequentItemset* a = lhs;
  const datamunge_algorithms_FrequentItemset* b = rhs;
  if (a->count != b->count)
    return size_order(&a->count, &b->count);
  for (size_t i = 0; i < a->count; ++i)
    if (a->items[i] != b->items[i])
      return size_order(a->items + i, b->items + i);
  return 0;
}

static datamunge_status raw_items(datamunge_algorithms_Transactions tx, size_t* count) {
  *count = 0;
  for (size_t r = 0; r < tx.count; ++r)
    DATAMUNGE_TRY(add(count, tx.rows[r].size));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fp_growth_trace_base_entries(
    datamunge_algorithms_Transactions tx,
    size_t*                           out) {
  size_t total = 0;
  DATAMUNGE_TRY(raw_items(tx, &total));
  DATAMUNGE_TRY(add(&total, tx.count));
  *out = total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fp_growth(
    datamunge_algorithms_Transactions tx,
    size_t                            threshold,
    const Observer*                   observer,
    Result*                           out) {
  Run   run          = {.observer = observer};
  Work* work         = &run.result.work;
  work->transactions = tx.count;
  DATAMUNGE_TRY(raw_items(tx, &work->raw_items));
  if (observer) {
    size_t base = work->raw_items;
    DATAMUNGE_TRY(add(&base, tx.count));
    DATAMUNGE_TRY(admit(&run, base));
    if (observer->input)
      DATAMUNGE_TRY(observer->input(observer->user, tx));
  }
  Paths            rows   = {0};
  datamunge_status status = normalize(tx, &rows, work);
  if (status == DATAMUNGE_OK)
    status = walk(&run, &rows, threshold);
  free_paths(&rows);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_FPGrowthResult_free(&run.result);
    return status;
  }
  if (run.result.count > 1)
    qsort(run.result.itemsets, run.result.count, sizeof *run.result.itemsets, itemset_order);
  *out = run.result;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_FPGrowthResult_free(Result* result) {
  if (!result)
    return;
  for (size_t i = 0; i < result->count; ++i)
    datamunge_free(result->itemsets[i].items);
  datamunge_free(result->itemsets);
  *result = (Result){0};
}

datamunge_algorithms_Transactions datamunge_algorithms_fp_growth_example_transactions(void) {
  static const size_t            items[] = {0, 1, 2, 3, 4, 0, 3, 4};
  static const datamunge_cvec_sz rows[]  = {
      {items, 3, 1},
      {items, 2, 1},
      {items + 1, 2, 1},
      {items, 3, 1},
      {items + 3, 2, 1},
      {items + 5, 3, 1},
      {items + 3, 2, 1},
      {items, 4, 1}};
  return (datamunge_algorithms_Transactions){rows, sizeof rows / sizeof *rows};
}

const datamunge_text* datamunge_algorithms_fp_growth_example_labels(size_t* count) {
  static const datamunge_text labels[] = {
      {"bread", 5}, {"milk", 4}, {"butter", 6}, {"beer", 4}, {"diapers", 7}};
  *count = sizeof labels / sizeof *labels;
  return labels;
}
