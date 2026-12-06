/** @file huffman_analysis.c
 *  @brief Native Huffman diagnostics and actual-tree geometry. */
#include <datamunge/algorithms/huffman_analysis.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>

#include "../base/u64map.h"

typedef datamunge_algorithms_HuffmanCountNode    Node;
typedef datamunge_algorithms_HuffmanDiagramMerge Merge;

datamunge_text datamunge_algorithms_huffman_example_text(void) {
  static const char text[] =
      "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy dog.";
  return datamunge_text_n(text, sizeof text - 1);
}

datamunge_status datamunge_algorithms_huffman_summary(
    const uint64_t*                      counts,
    size_t                               count,
    const int*                           lengths,
    size_t                               length_count,
    datamunge_algorithms_HuffmanSummary* out) {
  if (count != length_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman summary dimensions");
  long double total    = 0;
  size_t      positive = 0;
  for (size_t i = 0; i < count; ++i) {
    if ((!counts[i] && lengths[i] != 0) || (counts[i] && lengths[i] <= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman summary support/length");
    total += (long double)counts[i];
    positive += counts[i] != 0;
  }
  if (!positive) {
    *out = (datamunge_algorithms_HuffmanSummary){0};
    return DATAMUNGE_OK;
  }
  long double entropy = 0, mean = 0, kraft = 0;
  for (size_t i = 0; i < count; ++i)
    if (counts[i]) {
      const long double p = (long double)counts[i] / total;
      entropy -= p * log2l(p);
      mean += p * lengths[i];
      kraft += ldexpl(1.L, -lengths[i]);
    }
  *out =
      (datamunge_algorithms_HuffmanSummary){positive, (double)entropy, (double)mean, (double)kraft};
  return DATAMUNGE_OK;
}

/** @brief Borrowed count-tree fields used by the diagram. */
typedef struct {
  const uint64_t* counts;
  const int*      lengths;
  const Node*     nodes;
  const Merge*    merges;
  size_t          count, node_count, root, positive, merge_count;
} Tree;

/** @brief Per-node coordinates and decimal parent label, borrowed from its actual merge. */
typedef struct {
  double         x;
  size_t         depth;
  bool           seen;
  datamunge_text weight;
} Position;

/** @brief Check complete node metadata and cap before allocating layout. */
static datamunge_status validate(Tree tree, size_t max_leaves) {
  const size_t n = tree.node_count, positive = tree.positive;
  if (!positive) {
    if (n || tree.root != DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE || tree.merge_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram empty metadata");
    return DATAMUNGE_OK;
  }
  if (positive > SIZE_MAX / 2 || n != 2 * positive - 1 || tree.root >= n ||
      tree.merge_count != positive - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram topology size");
  for (size_t i = 0; i < n; ++i) {
    const Node a = tree.nodes[i];
    if (a.leaf) {
      if (a.symbol >= tree.count || !tree.counts[a.symbol] ||
          a.left != DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE ||
          a.right != DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram leaf");
    } else if (a.left >= n || a.right >= n || a.left == a.right) {
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram children");
    }
  }
  if (max_leaves && positive > max_leaves)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman diagram complete leaf cap");
  return DATAMUNGE_OK;
}

/** @brief Walk the actual tree left-to-right and record the preorder for bottom-up centring. */
static datamunge_status
walk(Tree tree, Position* xy, size_t* order, size_t* stack, datamunge_u64map* symbols) {
  size_t pending = 0, visited = 0;
  double next      = 0;
  stack[pending++] = tree.root;
  while (pending) {
    const size_t i = stack[--pending];
    Position*    p = &xy[i];
    const Node   a = tree.nodes[i];
    if (p->seen)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram repeated node");
    p->seen          = true;
    order[visited++] = i;
    if (a.leaf) {
      size_t saved;
      int    inserted;
      DATAMUNGE_TRY(datamunge_u64map_emplace(symbols, (uint64_t)a.symbol, i, &saved, &inserted));
      const size_t length = p->depth ? p->depth : 1;
      if (!inserted || length > INT_MAX || tree.lengths[a.symbol] != (int)length)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram leaf/depth");
      p->x = next;
      next += 4;
    } else {
      if (p->depth == SIZE_MAX)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman diagram depth");
      xy[a.left].depth = xy[a.right].depth = p->depth + 1;
      stack[pending++]                     = a.right;
      stack[pending++]                     = a.left;
    }
  }
  if (visited != tree.node_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram unreachable nodes");
  while (visited) {
    const size_t i = order[--visited];
    const Node   a = tree.nodes[i];
    if (!a.leaf)
      xy[i].x = (xy[a.left].x + xy[a.right].x) / 2;
  }
  return DATAMUNGE_OK;
}

/** @brief Accept a nonempty string containing only decimal digits. */
static bool decimal(datamunge_text weight) {
  for (size_t i = 0; i < weight.size; ++i)
    if (weight.data[i] < '0' || weight.data[i] > '9')
      return false;
  return weight.size != 0;
}

/** @brief Bind each actual parent to its unique valid merge and exact decimal weight. */
static datamunge_status weights(Tree tree, Position* xy) {
  for (size_t i = 0; i < tree.merge_count; ++i) {
    const Merge m = tree.merges[i];
    if (m.parent >= tree.node_count || tree.nodes[m.parent].leaf ||
        tree.nodes[m.parent].left != m.left || tree.nodes[m.parent].right != m.right ||
        xy[m.parent].weight.size || !decimal(m.weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram merge metadata");
    xy[m.parent].weight = m.weight;
  }
  for (size_t i = 0; i < tree.node_count; ++i)
    if (!tree.nodes[i].leaf && !xy[i].weight.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram missing weight");
  return DATAMUNGE_OK;
}

enum { ID_SIZE = sizeof(size_t) * CHAR_BIT + 1 };

/** @brief Draw one node at its actual tree position, abbreviating only the displayed weight. */
static datamunge_status draw_node(
    datamunge_plot_Diagram*                diagram,
    Tree                                   tree,
    Position                               p,
    size_t                                 index,
    const datamunge_plot_DiagramNodeStyle* style) {
  const Node a = tree.nodes[index];
  char       id[ID_SIZE], leaf_weight[sizeof(uint64_t) * CHAR_BIT + 1];
  if (datamunge_text_snprintf(id, sizeof id, "%zu", index) < 0 ||
      (a.leaf && datamunge_text_snprintf(
                     leaf_weight, sizeof leaf_weight, "%" PRIu64, tree.counts[a.symbol]) < 0))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Huffman diagram label");
  const datamunge_text weight = a.leaf ? datamunge_text_of(leaf_weight) : p.weight;
  const int            shown  = weight.size > 12 ? 9 : (int)weight.size;
  const char*          suffix = weight.size > 12 ? "..." : "";
  char                 label[ID_SIZE + sizeof(int) * CHAR_BIT + 48];
  const int            length =
      a.leaf ? datamunge_text_snprintf(
                   label,
                   sizeof label,
                   "symbol %zu\nw=%.*s%s; len=%d",
                   a.symbol,
                   shown,
                   weight.data,
                   suffix,
                   tree.lengths[a.symbol])
                        : datamunge_text_snprintf(
                   label, sizeof label, "node %zu\nw=%.*s%s", index, shown, weight.data, suffix);
  if (length < 0)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Huffman diagram label");
  return datamunge_plot_Diagram_node(
      diagram,
      datamunge_text_of(id),
      (datamunge_plot_DiagramPoint){p.x, -3.5 * (double)p.depth},
      datamunge_text_of(label),
      style);
}

/** @brief Draw nodes in original ID order, then bit-0 and bit-1 edges in parent order. */
static datamunge_status draw(datamunge_plot_Diagram* diagram, Tree tree, const Position* xy) {
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 2.8;
  style.height                          = 1.9;
  style.font_size                       = 20;
  for (size_t i = 0; i < tree.node_count; ++i)
    DATAMUNGE_TRY(draw_node(diagram, tree, xy[i], i, &style));
  for (size_t i = 0; i < tree.node_count; ++i) {
    const Node a = tree.nodes[i];
    if (a.leaf)
      continue;
    char parent[ID_SIZE], left[ID_SIZE], right[ID_SIZE];
    if (datamunge_text_snprintf(parent, sizeof parent, "%zu", i) < 0 ||
        datamunge_text_snprintf(left, sizeof left, "%zu", a.left) < 0 ||
        datamunge_text_snprintf(right, sizeof right, "%zu", a.right) < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Huffman diagram label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
        diagram,
        datamunge_text_of(parent),
        datamunge_text_of(left),
        datamunge_text_n("0", 1),
        NULL));
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
        diagram,
        datamunge_text_of(parent),
        datamunge_text_of(right),
        datamunge_text_n("1", 1),
        NULL));
  }
  return DATAMUNGE_OK;
}

/** @brief Own all temporary coordinates and tree-walk storage during validation and drawing. */
static datamunge_status layout(Tree tree, datamunge_plot_Diagram* diagram) {
  const size_t n = tree.node_count;
  if (!n)
    return datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of("empty"),
        (datamunge_plot_DiagramPoint){0, 0},
        datamunge_text_of("Empty alphabet"),
        NULL);
  if (n > (size_t)PTRDIFF_MAX / sizeof(Position) ||
      n > ((size_t)PTRDIFF_MAX / sizeof(size_t) - 1) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Huffman diagram layout capacity");
  Position*        xy      = datamunge_calloc(n, sizeof *xy);
  size_t*          order   = datamunge_alloc((2 * n + 1) * sizeof *order);
  datamunge_u64map symbols = {0};
  datamunge_status status  = DATAMUNGE_NO_MEMORY;
  if (xy && order) {
    status = walk(tree, xy, order, order + n, &symbols);
    if (status == DATAMUNGE_OK)
      status = weights(tree, xy);
    if (status == DATAMUNGE_OK)
      status = draw(diagram, tree, xy);
  }
  datamunge_u64map_free(&symbols);
  datamunge_free(order);
  datamunge_free(xy);
  return status;
}

datamunge_status datamunge_algorithms_huffman_tree_diagram(
    const uint64_t*          counts,
    size_t                   count,
    const int*               lengths,
    size_t                   length_count,
    const Node*              nodes,
    size_t                   node_count,
    size_t                   root,
    size_t                   active_symbols,
    const Merge*             merges,
    size_t                   merge_count,
    size_t                   max_leaves,
    datamunge_plot_Diagram** out) {
  if (length_count != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram dimensions");
  size_t positive = 0;
  for (size_t i = 0; i < count; ++i)
    positive += counts[i] != 0;
  if (positive != active_symbols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Huffman diagram support");
  const Tree tree = {
      counts, lengths, nodes, merges, count, node_count, root, positive, merge_count};
  DATAMUNGE_TRY(validate(tree, max_leaves));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(65, 1100, &diagram));
  const datamunge_status status = layout(tree, diagram);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
