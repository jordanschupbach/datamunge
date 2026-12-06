/** @file profiler_plots.c
 *  @brief Ranked profile summaries and iterative aggregation and layout of flame frames. */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/profiler_plots.h>
#include <limits.h>
#include <stdlib.h>

/** @brief A value together with its original row index for stable ranking. */
typedef struct RankedBar {
  size_t row;   /**< Index of the source summary row. */
  double value; /**< Time or memory after unit conversion. */
} RankedBar;

/** @brief Order descending by value, then by original row position. */
static int compare_bars(const void* lhs, const void* rhs) {
  const RankedBar* a = lhs;
  const RankedBar* b = rhs;
  if (a->value != b->value)
    return (a->value < b->value) - (a->value > b->value);
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Convert and rank rows, accumulating percentages and folding any remainder. */
static void fill_panel(
    const datamunge_nn_ProfileRow* rows,
    size_t                         count,
    size_t                         shown,
    int                            memory,
    RankedBar*                     ranked,
    datamunge_nn_ProfileBarValue*  bars,
    double*                        total,
    double*                        top) {
  for (size_t i = 0; i < count; ++i) {
    const double bytes = (double)rows[i].self_allocated_bytes;
    const double value = memory ? (bytes > 0 ? bytes : 0) / 1e6 : rows[i].self_us / 1e3;
    ranked[i]          = (RankedBar){i, value};
  }
  qsort(ranked, count, sizeof(*ranked), compare_bars);
  double sum = 0;
  for (size_t i = 0; i < count; ++i)
    sum += ranked[i].value;
  for (size_t i = 0; i < shown; ++i) {
    const double value = ranked[i].value;
    bars[i]            = (datamunge_nn_ProfileBarValue){
        rows[ranked[i].row].name, value, sum > 0 ? 100 * value / sum : 0};
  }
  if (shown < count) {
    double other = 0;
    for (size_t i = shown; i < count; ++i)
      other += ranked[i].value;
    bars[shown] = (datamunge_nn_ProfileBarValue){
        datamunge_text_of("(other)"), other, sum > 0 ? 100 * other / sum : 0};
  }
  const double last = bars[shown < count ? shown : shown - 1].value;
  *total            = sum;
  *top              = bars[0].value < last ? last : bars[0].value;
}

datamunge_status datamunge_nn_profile_bars(
    const datamunge_nn_ProfileRow* rows,
    size_t                         count,
    size_t                         max_rows,
    datamunge_nn_ProfileBars*      out) {
  if (!max_rows)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_profile_bars: max_rows must be at least 1");
  if (!count)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_profile_bars: the profiler has no events");
  if (!rows || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_profile_bars: missing rows or destination");
  const size_t shown = max_rows < count ? max_rows : count;
  const size_t size  = shown + (shown < count);
  if (size > SIZE_MAX / (2 * sizeof(datamunge_nn_ProfileBarValue)) ||
      count > SIZE_MAX / sizeof(RankedBar))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_profile_bars: too many rows");
  RankedBar*                    ranked = datamunge_alloc(count * sizeof(*ranked));
  datamunge_nn_ProfileBarValue* bars   = datamunge_alloc(2 * size * sizeof(*bars));
  if (!ranked || !bars) {
    datamunge_free(bars);
    datamunge_free(ranked);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_profile_bars: allocating bar panels");
  }

  datamunge_nn_ProfileBars result = {.time = bars, .memory = bars + size, .size = size};
  fill_panel(rows, count, shown, 0, ranked, bars, &result.total_ms, &result.max_ms);
  fill_panel(rows, count, shown, 1, ranked, bars + size, &result.total_mb, &result.max_mb);
  datamunge_free(ranked);
  *out = result;
  return DATAMUNGE_OK;
}

void datamunge_nn_ProfileBars_free(datamunge_nn_ProfileBars* bars) {
  if (!bars)
    return;
  datamunge_free((void*)bars->time);
  *bars = (datamunge_nn_ProfileBars){0};
}

/** @brief One name relative to its parent in the aggregated stack tree. Zero denotes the virtual
 * root. */
typedef struct FlameNode {
  datamunge_text name;         /**< Borrowed name from a source event. */
  size_t         parent;       /**< Unique parent ID, smaller than this node's ID. */
  size_t         first_child;  /**< First child in ranked order, zero for a leaf. */
  size_t         next_sibling; /**< Next sibling in ranked order, or zero. */
  size_t         path_size;    /**< Number of bytes in the folded path. */
  const char*    path;         /**< Borrowed pointer into the owned result during traversal. */
  uint64_t       hash;         /**< Name and parent hash for aggregation. */
  double         start;        /**< Offset from the time origin in microseconds. */
  double         total;        /**< Summed inclusive time. */
  size_t         calls;        /**< Number of matching events. */
  int            depth;        /**< Actual frame depth, with the virtual root at -1. */
} FlameNode;

/** @brief Current source nesting and corresponding aggregate node. */
typedef struct StackEntry {
  int    depth; /**< Source event depth, which may skip levels. */
  size_t id;    /**< Aggregate node for this event. */
} StackEntry;

/** @brief Ordering of two borrowed names, preserving arbitrary bytes. */
static int compare_names(datamunge_text a, datamunge_text b) {
  const size_t length = a.size < b.size ? a.size : b.size;
  const int    prefix = length ? memcmp(a.data, b.data, length) : 0;
  return prefix ? prefix : (a.size > b.size) - (a.size < b.size);
}

/** @brief Sort source events by start, depth and their order in the snapshot. */
static int compare_events(const void* lhs, const void* rhs) {
  const datamunge_nn_ProfileEvent* a = *(const datamunge_nn_ProfileEvent* const*)lhs;
  const datamunge_nn_ProfileEvent* b = *(const datamunge_nn_ProfileEvent* const*)rhs;
  if (a->start_us != b->start_us)
    return (a->start_us > b->start_us) - (a->start_us < b->start_us);
  if (a->depth != b->depth)
    return (a->depth > b->depth) - (a->depth < b->depth);
  return (a > b) - (a < b);
}

/** @brief Group children by parent ID and rank each group by duration and name. */
static int compare_children(const void* lhs, const void* rhs) {
  const FlameNode* a = *(FlameNode* const*)lhs;
  const FlameNode* b = *(FlameNode* const*)rhs;
  if (a->parent != b->parent)
    return (a->parent > b->parent) - (a->parent < b->parent);
  if (a->total != b->total)
    return (a->total < b->total) - (a->total > b->total);
  return compare_names(a->name, b->name);
}

/** @brief Locate a parent's child in the aggregation table, adding it when first seen. */
static size_t child_node(
    FlameNode*     tree,
    size_t*        used,
    size_t*        table,
    size_t         mask,
    size_t         parent,
    datamunge_text name) {
  const uint64_t hash = datamunge_algorithms_fnv1a_64(name) + parent * UINT64_C(0x9e3779b97f4a7c15);
  size_t         slot = (size_t)hash & mask;
  while (table[slot]) {
    const FlameNode* child = &tree[table[slot]];
    if (child->hash == hash && child->parent == parent && !compare_names(child->name, name))
      return table[slot];
    slot = (slot + 1) & mask;
  }
  const size_t id = (*used)++;
  table[slot]     = id;
  tree[id]        = (FlameNode){.name = name, .parent = parent, .hash = hash};
  return id;
}

/** @brief Merge chronologically ordered events with the same stack of names. */
static size_t aggregate_events(
    const datamunge_nn_ProfileEvent* const* events,
    size_t                                  count,
    FlameNode*                              tree,
    StackEntry*                             stack,
    size_t*                                 table,
    size_t                                  mask) {
  size_t used = 1, levels = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_ProfileEvent* event = events[i];
    while (levels && stack[levels - 1].depth >= event->depth)
      --levels;
    const size_t parent = levels ? stack[levels - 1].id : 0;
    const size_t id     = child_node(tree, &used, table, mask, parent, event->name);
    tree[id].total += event->duration_us;
    ++tree[id].calls;
    stack[levels++] = (StackEntry){event->depth, id};
  }
  return used;
}

/** @brief Assign offsets, depths and folded path sizes in parent-first order. */
static datamunge_status layout_tree(
    FlameNode*  tree,
    FlameNode** order,
    size_t      count,
    size_t*     bytes,
    int*        max_depth,
    double*     root_us) {
  tree[0].depth = -1;
  *bytes        = count * sizeof(datamunge_nn_FlameFrame);
  for (size_t i = 0; i < count; ++i) {
    FlameNode* node   = order[i];
    FlameNode* parent = &tree[node->parent];
    if (!parent->first_child) {
      parent->first_child = (size_t)(node - tree);
      node->start         = parent->start;
    } else {
      FlameNode* previous    = order[i - 1];
      previous->next_sibling = (size_t)(node - tree);
      node->start            = previous->start + previous->total;
    }
    if (parent->depth == INT_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flame_frames: stack depth exceeds INT_MAX");
    node->depth = parent->depth + 1;
    if (node->depth > *max_depth)
      *max_depth = node->depth;
    if (!node->parent)
      *root_us += node->total;
    const size_t separator = parent->path_size != 0;
    if (parent->path_size > SIZE_MAX - separator ||
        node->name.size > SIZE_MAX - parent->path_size - separator)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flame_frames: folded path is too long");
    node->path_size = parent->path_size + separator + node->name.size;
    if (node->path_size > SIZE_MAX - *bytes)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flame_frames: result is too large");
    *bytes += node->path_size;
  }
  return DATAMUNGE_OK;
}

/** @brief Emit frames in depth-first order without consuming the native call stack. */
static void write_frames(FlameNode* tree, datamunge_nn_FlameFrame* frames, char* paths) {
  FlameNode* node = &tree[tree[0].first_child];
  while (node != tree) {
    const FlameNode* parent = &tree[node->parent];
    node->path              = paths;
    if (parent->path_size) {
      memcpy(paths, parent->path, parent->path_size);
      paths += parent->path_size;
      *paths++ = ';';
    }
    if (node->name.size) {
      memcpy(paths, node->name.data, node->name.size);
      paths += node->name.size;
    }
    *frames++ = (datamunge_nn_FlameFrame){{node->path, node->path_size},
                                          node->name,
                                          node->depth,
                                          node->start,
                                          node->total,
                                          node->calls};
    if (node->first_child)
      node = &tree[node->first_child];
    else {
      while (node != tree && !node->next_sibling)
        node = &tree[node->parent];
      node = &tree[node->next_sibling];
    }
  }
}

/** @brief Sort aggregate siblings and build the owned frame array and folded paths. */
static datamunge_status flatten(FlameNode* tree, size_t nodes, datamunge_nn_FlameFrames* out) {
  FlameNode** order = datamunge_alloc((nodes - 1) * sizeof(*order));
  if (!order)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "flame_frames: sorting siblings");
  for (size_t i = 1; i < nodes; ++i)
    order[i - 1] = &tree[i];
  qsort(order, nodes - 1, sizeof(*order), compare_children);
  datamunge_nn_FlameFrames result = {.size = nodes - 1};
  size_t                   bytes  = 0;
  const datamunge_status   status =
      layout_tree(tree, order, result.size, &bytes, &result.max_depth, &result.root_us);
  datamunge_free(order);
  if (status != DATAMUNGE_OK)
    return status;
  datamunge_nn_FlameFrame* frames = datamunge_alloc(bytes);
  if (!frames)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "flame_frames: allocating folded paths");
  write_frames(tree, frames, (char*)(frames + result.size));
  result.frames = frames;
  *out          = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_flame_frames(
    const datamunge_nn_ProfileSnapshot* snapshot,
    int                                 thread,
    datamunge_nn_FlameFrames*           out) {
  if (!snapshot || !out || (snapshot->size && !snapshot->events))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "flame_frames: missing trace or destination");
  size_t count = 0;
  for (size_t i = 0; i < snapshot->size; ++i)
    count += snapshot->events[i].thread == thread;
  if (!count) {
    *out = (datamunge_nn_FlameFrames){0};
    return DATAMUNGE_OK;
  }
  if (count >= SIZE_MAX / sizeof(FlameNode) || count > SIZE_MAX / sizeof(datamunge_nn_FlameFrame))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flame_frames: too many events");
  size_t capacity = 8;
  while (capacity / 2 < count)
    capacity *= 2;

  const datamunge_nn_ProfileEvent** ordered = datamunge_alloc(count * sizeof(*ordered));
  StackEntry*                       stack   = datamunge_alloc(count * sizeof(*stack));
  FlameNode*                        tree    = datamunge_alloc((count + 1) * sizeof(*tree));
  size_t*                           table   = datamunge_calloc(capacity, sizeof(*table));
  datamunge_status                  status;
  if (ordered && stack && tree && table) {
    size_t used = 0;
    for (size_t i = 0; i < snapshot->size; ++i)
      if (snapshot->events[i].thread == thread)
        ordered[used++] = &snapshot->events[i];
    qsort(ordered, count, sizeof(*ordered), compare_events);
    tree[0]            = (FlameNode){0};
    const size_t nodes = aggregate_events(ordered, count, tree, stack, table, capacity - 1);
    status             = flatten(tree, nodes, out);
  } else {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "flame_frames: allocating stack tree");
  }
  datamunge_free(table);
  datamunge_free(tree);
  datamunge_free(stack);
  datamunge_free(ordered);
  return status;
}

void datamunge_nn_FlameFrames_free(datamunge_nn_FlameFrames* frames) {
  if (!frames)
    return;
  datamunge_free((void*)frames->frames);
  *frames = (datamunge_nn_FlameFrames){0};
}
