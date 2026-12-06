/** @file tape.c
 *  @brief Autograd-tape discovery, byte formatting, and stable layered coordinates. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/tape.h>
#include <stdlib.h>

#include "autograd_graph_impl.h"

/** @brief Reverse the existing native planner's root and edge order for tape discovery. */
typedef struct Discovery {
  const datamunge_nn_TapeReader* reader; /**< Borrowed graph reader. */
  size_t                         roots;  /**< Number of output entries. */
} Discovery;

/** @brief Return the next root in the tape's last-first traversal. */
static void* root(void* user, size_t index) {
  const Discovery* d = user;
  return d->reader->root(d->reader->user, d->roots - 1 - index);
}

/** @brief Describe an operation's edges without allocating any gradient slots. */
static datamunge_nn_BackwardInfo describe(void* user, const void* node) {
  const Discovery* d = user;
  return (datamunge_nn_BackwardInfo){.edges = d->reader->input_count(d->reader->user, node)};
}

/** @brief Reverse the outgoing edge order when discovering nodes. */
static void* edge(void* user, const void* node, size_t index) {
  const Discovery* d     = user;
  const size_t     count = d->reader->input_count(d->reader->user, node);
  return d->reader->input(d->reader->user, node, count - 1 - index);
}

/** @brief Recording order paired with the node's stable discovery position. */
typedef struct Order {
  uint64_t sequence;   /**< Recording order. */
  size_t   discovered; /**< Index in the native graph planner's node array. */
} Order;

/** @brief Sort by descending sequence and ascending discovery index for equal sequences. */
static int compare_order(const void* lhs, const void* rhs) {
  const Order* a = lhs;
  const Order* b = rhs;
  if (a->sequence != b->sequence)
    return (a->sequence < b->sequence) - (a->sequence > b->sequence);
  return (a->discovered > b->discovered) - (a->discovered < b->discovered);
}

/** @brief Write a decimal integer backwards, returning its first byte. */
static char* decimal(char* end, uintmax_t value) {
  do {
    *--end = (char)('0' + value % 10);
    value /= 10;
  } while (value);
  return end;
}

/** @brief Emit borrowed metadata, ordered inputs and the label's generated suffix. */
static datamunge_status write_node(
    const datamunge_nn_TapeWriter*   writer,
    const datamunge_nn_TapeInfo*     info,
    const datamunge_nn_BackwardNode* entry,
    size_t                           id,
    uint64_t                         sequence,
    const size_t*                    inputs,
    size_t*                          unnamed) {
  const datamunge_text op = info->leaf ? datamunge_text_of("Leaf") : info->op;
  char                 suffix[1 + sizeof(uintmax_t) * 3];
  char* const          end   = suffix + sizeof(suffix);
  char*                start = end;
  datamunge_text       label = op;
  if (!info->leaf) {
    start    = decimal(end, sequence);
    *--start = '_';
  } else if (info->named) {
    label = info->leaf_name;
  } else {
    start = decimal(end, (*unnamed)++);
    label = datamunge_text_of("leaf_");
  }
  if ((op.size && !op.data) || (label.size && !label.data) || (info->rank && !info->shape))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing node metadata");
  const datamunge_nn_TapeNode node = {
      .id          = id,
      .sequence_nr = sequence,
      .leaf        = info->leaf,
      .op          = op,
      .label       = label,
      .shape       = info->shape,
      .rank        = info->rank,
      .inputs      = inputs,
      .input_count = entry->edges,
      .depth       = entry->offset};
  return writer->node(writer->user, &node, datamunge_text_n(start, (size_t)(end - start)));
}

/** @brief Store input indices in sorted order and propagate longest-path depths. */
static void index_edges(
    const datamunge_nn_TapeReader* reader,
    datamunge_nn_BackwardPlan*     graph,
    const Order*                   order,
    size_t*                        inputs) {
  for (size_t i = 0; i < graph->count; ++i) {
    const datamunge_nn_BackwardNode* entry = &graph->nodes[order[i].discovered];
    for (size_t j = 0; j < entry->edges; ++j) {
      const void*  upstream = reader->input(reader->user, entry->node, j);
      const size_t index    = datamunge_nn_backward_find_inline(graph, upstream);
      *inputs++             = index == SIZE_MAX ? SIZE_MAX : graph->postorder[index];
      if (index != SIZE_MAX && graph->nodes[index].offset <= entry->offset)
        graph->nodes[index].offset = entry->offset + 1;
    }
  }
}

/** @brief Sort the graph and emit nodes, using the empty gradient-slot offsets for depths. */
static datamunge_status write_sorted(
    const datamunge_nn_TapeReader* reader,
    datamunge_nn_BackwardPlan*     graph,
    const datamunge_nn_TapeWriter* writer) {
  const size_t count = graph->count;
  if (!count)
    return writer->begin(writer->user, 0, 0);
  size_t edges = 0;
  for (size_t i = 0; i < count; ++i) {
    if (graph->nodes[i].edges > SIZE_MAX - edges)
      return datamunge_error(DATAMUNGE_OVERFLOW, "tape: edge array overflow");
    edges += graph->nodes[i].edges;
  }
  if (count > SIZE_MAX / sizeof(Order) ||
      edges > (SIZE_MAX - count * sizeof(Order)) / sizeof(size_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tape: graph array overflow");
  Order* order = datamunge_alloc(count * sizeof(*order) + edges * sizeof(size_t));
  if (!order)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tape: allocating graph order");
  for (size_t i = 0; i < count; ++i)
    order[i] = (Order){reader->sequence(reader->user, graph->nodes[i].node), i};
  qsort(order, count, sizeof(*order), compare_order);
  for (size_t i = 0; i < count; ++i)
    graph->postorder[order[i].discovered] = i;
  size_t* inputs = (size_t*)(order + count);
  index_edges(reader, graph, order, inputs);

  size_t           unnamed = 0;
  datamunge_status status  = writer->begin(writer->user, count, edges);
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i) {
    const datamunge_nn_BackwardNode* entry = &graph->nodes[order[i].discovered];
    datamunge_nn_TapeInfo            info  = {0};
    status                                 = reader->info(reader->user, entry->node, &info);
    if (status == DATAMUNGE_OK)
      status = write_node(writer, &info, entry, i, order[i].sequence, inputs, &unnamed);
    inputs += entry->edges;
  }
  datamunge_free(order);
  return status;
}

datamunge_status datamunge_nn_tape_write(
    const datamunge_nn_TapeReader* reader,
    size_t                         root_count,
    const datamunge_nn_TapeWriter* writer) {
  if (!reader || !reader->root || !reader->input_count || !reader->input || !reader->sequence ||
      !reader->info || !writer || !writer->begin || !writer->node)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing graph reader or writer");
  Discovery                         discovery = {reader, root_count};
  const datamunge_nn_BackwardReader backwards = {
      .userdata = &discovery, .root = root, .describe = describe, .edge = edge};
  datamunge_nn_BackwardPlan plan = {0};
  DATAMUNGE_TRY(datamunge_nn_backward_plan_build(backwards, root_count, 0, false, 0, &plan));
  const datamunge_status status = write_sorted(reader, &plan, writer);
  datamunge_nn_backward_plan_free(&plan);
  return status;
}

/** @brief State used to build an owned native snapshot. */
typedef struct Snapshot {
  datamunge_nn_TapeNode* nodes;  /**< Node array and trailing input indices. */
  size_t*                inputs; /**< Write cursor into the trailing indices. */
  size_t                 built;  /**< Number of initialized records, for cleanup on failure. */
} Snapshot;

/** @brief Allocate the node and input arrays for a native snapshot. */
static datamunge_status prepare_snapshot(void* user, size_t count, size_t edges) {
  Snapshot* snapshot = user;
  if (!count)
    return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(datamunge_nn_TapeNode) ||
      edges > (SIZE_MAX - count * sizeof(datamunge_nn_TapeNode)) / sizeof(size_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tape: snapshot array overflow");
  snapshot->nodes = datamunge_alloc(count * sizeof(datamunge_nn_TapeNode) + edges * sizeof(size_t));
  if (!snapshot->nodes)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tape: allocating snapshot");
  snapshot->inputs = (size_t*)(snapshot->nodes + count);
  return DATAMUNGE_OK;
}

/** @brief Copy one borrowed record and its label suffix into the native snapshot. */
static datamunge_status
store_node(void* user, const datamunge_nn_TapeNode* node, datamunge_text suffix) {
  Snapshot* snapshot = user;
  if (node->label.size > SIZE_MAX - suffix.size || node->rank > SIZE_MAX / sizeof(int64_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tape: node metadata overflow");
  const size_t label_size = node->label.size + suffix.size;
  const size_t shape_size = node->rank * sizeof(int64_t);
  if (node->op.size > SIZE_MAX - shape_size || label_size > SIZE_MAX - shape_size - node->op.size)
    return datamunge_error(DATAMUNGE_OVERFLOW, "tape: node metadata overflow");
  int64_t* shape = datamunge_alloc(shape_size + node->op.size + label_size);
  if (!shape)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tape: allocating node metadata");
  char* op    = (char*)(shape + node->rank);
  char* label = op + node->op.size;
  if (shape_size)
    memcpy(shape, node->shape, shape_size);
  if (node->op.size)
    memcpy(op, node->op.data, node->op.size);
  if (node->label.size)
    memcpy(label, node->label.data, node->label.size);
  if (suffix.size)
    memcpy(label + node->label.size, suffix.data, suffix.size);
  if (node->input_count)
    memcpy(snapshot->inputs, node->inputs, node->input_count * sizeof(size_t));
  datamunge_nn_TapeNode stored = *node;
  stored.shape                 = shape;
  stored.op                    = (datamunge_text){op, node->op.size};
  stored.label                 = (datamunge_text){label, label_size};
  stored.inputs                = snapshot->inputs;
  snapshot->inputs += node->input_count;
  snapshot->nodes[snapshot->built++] = stored;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tape_collect(
    const datamunge_nn_TapeReader* reader,
    size_t                         root_count,
    datamunge_nn_Tape*             out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing snapshot output");
  Snapshot                      snapshot = {0};
  const datamunge_nn_TapeWriter writer   = {&snapshot, prepare_snapshot, store_node};
  const datamunge_status        status   = datamunge_nn_tape_write(reader, root_count, &writer);
  datamunge_nn_Tape             result   = {snapshot.nodes, snapshot.built};
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_nn_Tape_free(&result);
  return status;
}

void datamunge_nn_Tape_free(datamunge_nn_Tape* tape) {
  if (!tape)
    return;
  for (size_t i = 0; i < tape->count; ++i)
    datamunge_free((void*)tape->nodes[i].shape);
  datamunge_free((void*)tape->nodes);
  *tape = (datamunge_nn_Tape){0};
}

/** @brief Append text, escaping only the ASCII bytes that can change a Markdown table. */
static void append_cell(datamunge_text_buffer* buffer, datamunge_text value, bool markdown) {
  static const char* const entities[128] = {
      ['&']  = "&#38;",
      ['<']  = "&#60;",
      ['>']  = "&#62;",
      ['|']  = "&#124;",
      ['`']  = "&#96;",
      ['\\'] = "&#92;",
      ['*']  = "&#42;",
      ['_']  = "&#95;",
      ['[']  = "&#91;",
      [']']  = "&#93;",
      ['\n'] = "&#10;",
      ['\r'] = "&#13;",
      ['\t'] = "&#9;"};
  if (!markdown) {
    datamunge_text_append(buffer, value);
    return;
  }
  size_t start = 0;
  for (size_t i = 0; i < value.size; ++i) {
    const unsigned char byte = (unsigned char)value.data[i];
    if (byte < 128 && entities[byte]) {
      if (i > start)
        datamunge_text_append(buffer, datamunge_text_n(value.data + start, i - start));
      datamunge_text_append(buffer, datamunge_text_of(entities[byte]));
      start = i + 1;
    }
  }
  if (start < value.size)
    datamunge_text_append(buffer, datamunge_text_n(value.data + start, value.size - start));
}

/** @brief Append dimensions with the same delimiters in every representation. */
static void
append_shape(datamunge_text_buffer* buffer, const datamunge_nn_TapeNode* node, bool markdown) {
  datamunge_text_append(buffer, datamunge_text_of(markdown ? "&#91;" : "["));
  for (size_t i = 0; i < node->rank; ++i) {
    const int64_t dimension = node->shape[i];
    char          number[3 + sizeof(uintmax_t) * 3];
    char* const   end = number + sizeof(number);
    char*         start =
        decimal(end, dimension < 0 ? UINT64_C(0) - (uint64_t)dimension : (uint64_t)dimension);
    if (dimension < 0)
      *--start = '-';
    if (i) {
      *--start = ' ';
      *--start = ',';
    }
    datamunge_text_append(buffer, datamunge_text_n(start, (size_t)(end - start)));
  }
  datamunge_text_append(buffer, datamunge_text_of(markdown ? "&#93;" : "]"));
}

/** @brief Append a text or Markdown row, looking up input labels by index. */
static datamunge_status append_row(
    datamunge_text_buffer*       buffer,
    const datamunge_nn_TapeNode* nodes,
    size_t                       count,
    const datamunge_nn_TapeNode* node,
    bool                         markdown) {
  if (markdown)
    datamunge_text_append(buffer, datamunge_text_of("| "));
  append_cell(buffer, node->label, markdown);
  datamunge_text_append(buffer, datamunge_text_of(markdown ? " | " : " ["));
  append_cell(buffer, node->op, markdown);
  datamunge_text_append(buffer, datamunge_text_of(markdown ? " | " : "] "));
  append_shape(buffer, node, markdown);
  if (markdown || !node->leaf) {
    datamunge_text_append(buffer, datamunge_text_of(markdown ? " | " : " <-"));
    for (size_t j = 0; j < node->input_count; ++j) {
      const size_t input = node->inputs[j];
      if (input != SIZE_MAX && input >= count)
        return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tape: input index out of range");
      if (!markdown || j)
        datamunge_text_append(buffer, datamunge_text_of(markdown ? ", " : " "));
      append_cell(
          buffer, input == SIZE_MAX ? datamunge_text_of("const") : nodes[input].label, markdown);
    }
  }
  datamunge_text_append(buffer, datamunge_text_of(markdown ? " |\n" : "\n"));
  return DATAMUNGE_OK;
}

/** @brief Append a DOT node identifier with optional surrounding punctuation. */
static void
append_id(datamunge_text_buffer* buffer, const char* prefix, size_t id, const char* suffix) {
  char        number[sizeof(uintmax_t) * 3];
  char* const end   = number + sizeof(number);
  const char* start = decimal(end, id);
  datamunge_text_append(buffer, datamunge_text_of(prefix));
  datamunge_text_append(buffer, datamunge_text_n(start, (size_t)(end - start)));
  datamunge_text_append(buffer, datamunge_text_of(suffix));
}

/** @brief Append DOT nodes and edges in separate passes, in input order. */
static void
append_dot(datamunge_text_buffer* buffer, const datamunge_nn_TapeNode* nodes, size_t count) {
  datamunge_text_append(buffer, datamunge_text_of("digraph tape {\n  rankdir=BT;\n"));
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_TapeNode* node = &nodes[i];
    append_id(buffer, "  n", node->id, " [label=\"");
    datamunge_text_append(buffer, node->label);
    datamunge_text_append(buffer, datamunge_text_of("\\n"));
    append_shape(buffer, node, false);
    datamunge_text_append(buffer, datamunge_text_of(node->leaf ? "\", shape=box];\n" : "\"];\n"));
  }
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j < nodes[i].input_count; ++j)
      if (nodes[i].inputs[j] != SIZE_MAX) {
        append_id(buffer, "  n", nodes[i].inputs[j], " -> ");
        append_id(buffer, "n", nodes[i].id, ";\n");
      }
  datamunge_text_append(buffer, datamunge_text_of("}\n"));
}

datamunge_status datamunge_nn_tape_format(
    const datamunge_nn_TapeNode* nodes,
    size_t                       count,
    datamunge_nn_TapeFormat      format,
    datamunge_text*              out) {
  if (!out || (count && !nodes) ||
      (format != DATAMUNGE_NN_TAPE_TEXT && format != DATAMUNGE_NN_TAPE_MARKDOWN &&
       format != DATAMUNGE_NN_TAPE_DOT))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "tape: missing nodes or unrecognized display format");
  for (size_t i = 0; i < count; ++i)
    if ((nodes[i].rank && !nodes[i].shape) || (nodes[i].input_count && !nodes[i].inputs) ||
        (nodes[i].label.size && !nodes[i].label.data) || (nodes[i].op.size && !nodes[i].op.data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing node metadata");
  datamunge_text_buffer buffer = {0};
  if (format == DATAMUNGE_NN_TAPE_DOT) {
    append_dot(&buffer, nodes, count);
  } else {
    const bool markdown = format == DATAMUNGE_NN_TAPE_MARKDOWN;
    if (markdown)
      datamunge_text_append(
          &buffer,
          datamunge_text_of(
              "| Node | Operation | Shape | Inputs |\n| :--- | :--- | :--- | :--- |\n"));
    for (size_t i = 0; i < count && !buffer.failed; ++i) {
      const datamunge_status status = append_row(&buffer, nodes, count, &nodes[i], markdown);
      if (status != DATAMUNGE_OK) {
        datamunge_text_buffer_free(&buffer);
        return status;
      }
    }
  }
  const size_t size = buffer.size;
  char*        data;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &data));
  *out = (datamunge_text){data, size};
  return DATAMUNGE_OK;
}

/** @brief Indices grouped by row or input, using contiguous ranges in ids. */
typedef struct Groups {
  size_t* offsets; /**< Start of each group, followed by the end of the last group. */
  size_t* ids;     /**< Node IDs in all groups. */
} Groups;

/** @brief Convert counts into end offsets, to be filled backwards in input order. */
static void group_ends(size_t* offsets, size_t count) {
  size_t end = 0;
  for (size_t i = 0; i < count; ++i) {
    end += offsets[i];
    offsets[i] = end;
  }
  offsets[count] = end;
}

/** @brief Work arrays for sorting layer rows and gathering node neighbours. */
typedef struct Layering {
  const datamunge_nn_TapeNode* nodes; /**< Borrowed tape nodes. */
  Groups                       rows;  /**< Nodes grouped by depth. */
  Groups                       users; /**< Consumers grouped by producer. */
  double*                      rank;  /**< Current normalized row position by node ID. */
} Layering;

/** @brief Recompute the ranks of all IDs in a row. */
static void renumber(const Layering* layers, size_t begin, size_t end) {
  const size_t scale = end > begin + 1 ? end - begin - 1 : 1;
  for (size_t k = begin; k < end; ++k)
    layers->rank[layers->rows.ids[k]] = (double)(k - begin) / (double)scale;
}

/** @brief A row entry keyed by the mean rank of its neighbours. */
typedef struct RankKey {
  double center; /**< Mean rank of adjacent nodes. */
  size_t id;     /**< Node ID. */
} RankKey;

/** @brief Stable merge sort that skips merging already ordered halves on later sweeps. */
static void sort_ranks(RankKey* keys, RankKey* scratch, size_t count) {
  if (count <= 16) {
    for (size_t i = 1; i < count; ++i) {
      const RankKey key = keys[i];
      size_t        j   = i;
      while (j && key.center < keys[j - 1].center) {
        keys[j] = keys[j - 1];
        --j;
      }
      keys[j] = key;
    }
    return;
  }
  const size_t middle = count / 2;
  sort_ranks(keys, scratch, middle);
  sort_ranks(keys + middle, scratch, count - middle);
  if (keys[middle - 1].center <= keys[middle].center)
    return;
  memcpy(scratch, keys, middle * sizeof(*scratch));
  size_t left = 0, right = middle, dest = 0;
  while (left < middle && right < count) {
    if (keys[right].center < scratch[left].center)
      keys[dest++] = keys[right++];
    else
      keys[dest++] = scratch[left++];
  }
  if (left < middle)
    memcpy(keys + dest, scratch + left, (middle - left) * sizeof(*keys));
}

/** @brief Order a row using its consumers or inputs, then update its ranks. */
static void
reorder(const Layering* layers, size_t depth, bool from_above, RankKey* keys, RankKey* scratch) {
  const size_t begin = layers->rows.offsets[depth], end = layers->rows.offsets[depth + 1];
  if (end - begin < 2) {
    renumber(layers, begin, end);
    return;
  }
  for (size_t k = begin; k < end; ++k) {
    const size_t  id       = layers->rows.ids[k];
    const size_t* adjacent = layers->nodes[id].inputs;
    size_t        first = 0, last = layers->nodes[id].input_count;
    if (from_above) {
      adjacent = layers->users.ids;
      first    = layers->users.offsets[id];
      last     = layers->users.offsets[id + 1];
    }
    double total = 0;
    size_t count = 0;
    for (size_t j = first; j < last; ++j)
      if (adjacent[j] != SIZE_MAX) {
        total += layers->rank[adjacent[j]];
        ++count;
      }
    keys[k - begin] = (RankKey){count ? total / (double)count : layers->rank[id], id};
  }
  sort_ranks(keys, scratch, end - begin);
  for (size_t k = begin; k < end; ++k)
    layers->rows.ids[k] = keys[k - begin].id;
  renumber(layers, begin, end);
}

/** @brief Validate input indices and determine the work-array extents. */
static datamunge_status
measure(const datamunge_nn_TapeNode* nodes, size_t count, size_t* depth, size_t* edges) {
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_TapeNode* node = &nodes[i];
    if (node->id >= count)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tape: node ID out of range");
    if (node->input_count && !node->inputs)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing node inputs");
    if (node->depth > *depth)
      *depth = node->depth;
    for (size_t j = 0; j < node->input_count; ++j)
      if (node->inputs[j] != SIZE_MAX) {
        if (node->inputs[j] >= count)
          return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tape: input index out of range");
        if (*edges == SIZE_MAX)
          return datamunge_error(DATAMUNGE_OVERFLOW, "tape: edge array overflow");
        ++*edges;
      }
  }
  if (*depth > SIZE_MAX / sizeof(size_t) - 2 || *edges > SIZE_MAX / sizeof(size_t) ||
      count > SIZE_MAX / sizeof(size_t) - 1 || count > SIZE_MAX / (2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tape: layout extent overflow");
  return DATAMUNGE_OK;
}

/** @brief Group nodes by depth and consumers by input while preserving their original order. */
static size_t populate(Layering* layers, size_t count, size_t depth) {
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_TapeNode* node = &layers->nodes[i];
    ++layers->rows.offsets[node->depth];
    for (size_t j = 0; j < node->input_count; ++j)
      if (node->inputs[j] != SIZE_MAX)
        ++layers->users.offsets[node->inputs[j]];
  }
  group_ends(layers->rows.offsets, depth + 1);
  group_ends(layers->users.offsets, count);
  for (size_t i = count; i-- > 0;) {
    const datamunge_nn_TapeNode* node                     = &layers->nodes[i];
    layers->rows.ids[--layers->rows.offsets[node->depth]] = node->id;
    for (size_t j = node->input_count; j-- > 0;)
      if (node->inputs[j] != SIZE_MAX)
        layers->users.ids[--layers->users.offsets[node->inputs[j]]] = node->id;
  }
  size_t width = 1;
  for (size_t d = 0; d <= depth; ++d) {
    const size_t begin = layers->rows.offsets[d], end = layers->rows.offsets[d + 1];
    renumber(layers, begin, end);
    if (end - begin > width)
      width = end - begin;
  }
  return width;
}

/** @brief Apply the four sweeps and assign the final coordinates by node ID. */
static void
sweep(Layering* layers, size_t depth, size_t width, RankKey* keys, double* x, double* y) {
  for (int pass = 0; pass < 4; ++pass) {
    for (size_t d = 1; d <= depth; ++d)
      reorder(layers, d, true, keys, keys + width);
    for (size_t d = depth; d-- > 0;)
      reorder(layers, d, false, keys, keys + width);
  }
  for (size_t d = 0; d <= depth; ++d) {
    const size_t begin = layers->rows.offsets[d], end = layers->rows.offsets[d + 1];
    for (size_t k = begin; k < end; ++k) {
      const size_t id = layers->rows.ids[k];
      x[id]           = ((double)(k - begin) + 0.5) * (double)width / (double)(end - begin);
      y[id]           = -(double)d;
    }
  }
}

datamunge_status datamunge_nn_tape_layout(
    const datamunge_nn_TapeNode* nodes,
    size_t                       count,
    datamunge_nn_TapeLayout*     out) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tape: the tape is empty");
  if (!nodes || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tape: missing nodes or layout");
  size_t depth = 0, edges = 0;
  DATAMUNGE_TRY(measure(nodes, count, &depth, &edges));
  Layering layers = {
      .nodes = nodes,
      .rows =
          {datamunge_calloc(depth + 2, sizeof(size_t)), datamunge_alloc(count * sizeof(size_t))},
      .users =
          {datamunge_calloc(count + 1, sizeof(size_t)),
           edges ? datamunge_alloc(edges * sizeof(size_t)) : NULL},
      .rank = datamunge_calloc(count, sizeof(double))};
  datamunge_status status = DATAMUNGE_OK;
  double*          xy     = datamunge_calloc(count, 2 * sizeof(double));
  if (!layers.rows.offsets || !layers.rows.ids || !layers.users.offsets ||
      (edges && !layers.users.ids) || !layers.rank || !xy) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "tape: allocating layout");
  } else {
    const size_t width = populate(&layers, count, depth);
    RankKey*     keys =
        width <= SIZE_MAX / (2 * sizeof(*keys)) ? datamunge_alloc(2 * width * sizeof(*keys)) : NULL;
    if (keys) {
      sweep(&layers, depth, width, keys, xy, xy + count);
      *out = (datamunge_nn_TapeLayout){xy, xy + count, depth, width};
    } else {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "tape: allocating layout sort keys");
    }
    datamunge_free(keys);
  }
  if (status != DATAMUNGE_OK)
    datamunge_free(xy);
  datamunge_free(layers.rank);
  datamunge_free(layers.users.ids);
  datamunge_free(layers.users.offsets);
  datamunge_free(layers.rows.ids);
  datamunge_free(layers.rows.offsets);
  return status;
}

void datamunge_nn_TapeLayout_free(datamunge_nn_TapeLayout* layout) {
  if (layout) {
    datamunge_free((void*)layout->x);
    *layout = (datamunge_nn_TapeLayout){0};
  }
}
