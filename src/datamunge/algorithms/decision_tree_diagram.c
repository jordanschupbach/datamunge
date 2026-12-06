/** @file decision_tree_diagram.c
 *  @brief Prepares fitted decision trees and routed training data for the shared tree layout. */
#include <datamunge/algorithms/decision_tree_diagram.h>
#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef datamunge_algorithms_DecisionTree               Tree;
typedef datamunge_algorithms_DecisionTreeNode           Node;
typedef datamunge_algorithms_DecisionTreeDiagramOptions Options;
typedef datamunge_algorithms_TreeDiagramNames           Names;

/** @brief Temporary storage for the borrowed layout inputs and generated strings. */
typedef struct Picture {
  datamunge_plot_TreeDiagramNode* nodes;
  size_t*                         children;
  datamunge_text*                 branches;
  datamunge_text*                 class_names;
  double*                         counts;
  datamunge_text_buffer*          texts;
  size_t                          used_texts;
} Picture;

/** @brief Validate the graph's node references and count its display branches. */
static datamunge_status check_nodes(const Tree* tree, const Options* opt, size_t* branches) {
  for (size_t i = 0; i < tree->node_count; ++i) {
    const Node* node = &tree->nodes[i];
    if (node->leaf)
      continue;
    if (node->child_count) {
      const size_t begin = node->child_begin, count = node->child_count;
      if (!tree->child_nodes || !tree->child_values || begin > tree->child_total ||
          count > tree->child_total - begin)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: child index out of range");
      for (size_t k = 0; k < count; ++k) {
        const size_t at    = begin + k;
        const int    child = tree->child_nodes[at];
        if (child <= 0 || (size_t)child >= tree->node_count)
          return datamunge_error(
              DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: child index out of range");
        if (k && tree->child_values[at - 1] >= tree->child_values[at])
          return datamunge_error(
              DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: categories must be ordered");
      }
    } else if (
        node->left <= 0 || (size_t)node->left >= tree->node_count || node->right <= 0 ||
        (size_t)node->right >= tree->node_count)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: internal node without children");
    if (opt->feature_names.count && node->feature >= opt->feature_names.count)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: too few feature names");
    const size_t degree = node->child_count ? node->child_count : 2;
    if (degree > SIZE_MAX - *branches)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_decision_tree: storage size");
    *branches += degree;
  }
  return DATAMUNGE_OK;
}

/** @brief Compare two int labels without subtraction overflow. */
static int compare_labels(const void* lhs, const void* rhs) {
  const int a = *(const int*)lhs, b = *(const int*)rhs;
  return (a > b) - (a < b);
}

/** @brief Index of the first ordered value greater than or equal to the target. */
static size_t lower_bound(const int* values, size_t count, int target) {
  size_t first = 0;
  while (first < count) {
    const size_t middle = first + (count - first) / 2;
    if (values[middle] < target)
      first = middle + 1;
    else
      count = middle;
  }
  return first;
}

/** @brief Collect the ordered, distinct class labels in the rows and leaves. */
static datamunge_status
collect_classes(const Tree* tree, const Options* opt, int** out, size_t* count) {
  const size_t limit = (size_t)PTRDIFF_MAX / sizeof(int);
  if (tree->node_count > limit || opt->label_count > limit - tree->node_count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_decision_tree: storage size");
  int* classes = datamunge_alloc((opt->label_count + tree->node_count) * sizeof *classes);
  if (!classes)
    return DATAMUNGE_NO_MEMORY;
  size_t n = opt->label_count;
  for (size_t i = 0; i < n; ++i)
    classes[i] = opt->labels[i];
  for (size_t i = 0; i < tree->node_count; ++i)
    if (tree->nodes[i].leaf)
      classes[n++] = tree->nodes[i].prediction;
  qsort(classes, n, sizeof *classes, compare_labels);
  size_t unique = 0;
  for (size_t i = 0; i < n; ++i)
    if (i == 0 || classes[i] != classes[unique - 1])
      classes[unique++] = classes[i];
  *out   = classes;
  *count = unique;
  return DATAMUNGE_OK;
}

/** @brief Return the chosen child or -1 when the categorical node has no matching branch. */
static int child_for(const Tree* tree, const Node* node, double value) {
  if (!node->child_count)
    return value <= node->threshold ? node->left : node->right;
  const double key = trunc(value);
  if (!isfinite(key) || key < INT_MIN || key > INT_MAX)
    return -1;
  const int*   values = tree->child_values + node->child_begin;
  const size_t k      = lower_bound(values, node->child_count, (int)key);
  return k == node->child_count || values[k] != (int)key ? -1
                                                         : tree->child_nodes[node->child_begin + k];
}

/** @brief Count each label at every node reached by one of its supplied training rows. */
static datamunge_status route_rows(
    const Tree*    tree,
    const Options* opt,
    const int*     classes,
    size_t         class_count,
    double*        counts) {
  for (size_t r = 0; r < opt->row_count; ++r) {
    const datamunge_cvec_f64 row = opt->rows[r];
    const size_t             k   = lower_bound(classes, class_count, opt->labels[r]);
    size_t                   at  = 0;
    for (size_t steps = 0;; ++steps) {
      counts[at * class_count + k] += 1;
      const Node* node = &tree->nodes[at];
      if (node->leaf)
        break;
      if (node->feature >= row.size || !row.data)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT,
            "plot_decision_tree: a row is too short for a split feature");
      const int child = child_for(tree, node, datamunge_cvec_f64_get(row, node->feature));
      if (child < 0)
        break;
      if (steps == tree->node_count)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: the tree has a cycle");
      at = (size_t)child;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Publish a generated label for the duration of the layout call. */
static datamunge_status label(datamunge_text_buffer* buffer, datamunge_text* out) {
  if (buffer->failed)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_decision_tree: label allocation");
  *out = datamunge_text_n(buffer->data, buffer->size);
  return DATAMUNGE_OK;
}

/** @brief Prefer a supplied name for a nonnegative code, falling back to decimal text. */
static datamunge_status named_code(Picture* picture, Names names, int code, datamunge_text* out) {
  if (code >= 0 && (size_t)code < names.count) {
    *out = names.names[code];
    return DATAMUNGE_OK;
  }
  datamunge_text_buffer* b = &picture->texts[picture->used_texts++];
  datamunge_text_appendf(b, "%d", code);
  return label(b, out);
}

/** @brief Set the question heading and ordered names of the split branches. */
static datamunge_status describe_split(
    Picture*                        picture,
    const Tree*                     tree,
    const Options*                  opt,
    const Node*                     node,
    size_t                          edge,
    datamunge_plot_TreeDiagramNode* out) {
  const size_t           f       = node->feature;
  datamunge_text_buffer* heading = &picture->texts[picture->used_texts++];
  if (opt->feature_names.count)
    datamunge_text_append(heading, opt->feature_names.names[f]);
  else
    datamunge_text_appendf(heading, "x%zu", f);
  if (node->child_count)
    datamunge_text_append(heading, datamunge_text_of("?"));
  DATAMUNGE_TRY(label(heading, &out->heading));

  out->children        = picture->children + edge;
  out->branch_labels   = picture->branches + edge;
  out->n_branch_labels = out->n_children = node->child_count ? node->child_count : 2;
  if (node->child_count) {
    const Names values = f < opt->value_name_count ? opt->value_names[f] : (Names){0};
    if (values.count && !values.names)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: missing value names");
    for (size_t k = 0; k < node->child_count; ++k) {
      const size_t at             = node->child_begin + k;
      picture->children[edge + k] = (size_t)tree->child_nodes[at];
      DATAMUNGE_TRY(
          named_code(picture, values, tree->child_values[at], &picture->branches[edge + k]));
    }
    return DATAMUNGE_OK;
  }
  char* cut = NULL;
  DATAMUNGE_TRY(datamunge_plot_tree_diagram_number(node->threshold, 4, &cut));
  picture->children[edge]      = (size_t)node->left;
  picture->children[edge + 1]  = (size_t)node->right;
  datamunge_text_buffer* left  = &picture->texts[picture->used_texts++];
  datamunge_text_buffer* right = &picture->texts[picture->used_texts++];
  datamunge_text_appendf(left, "≤ %s", cut);
  datamunge_text_appendf(right, "> %s", cut);
  datamunge_free(cut);
  DATAMUNGE_TRY(label(left, &picture->branches[edge]));
  return label(right, &picture->branches[edge + 1]);
}

/** @brief Format the routed observation count and entropy, sharing the underlying counts with the
 * layout. */
static datamunge_status describe_counts(
    Picture*                        picture,
    const double*                   counts,
    size_t                          n,
    datamunge_plot_TreeDiagramNode* out) {
  double total = 0, entropy = 0;
  for (size_t j = 0; j < n; ++j)
    total += counts[j];
  if (total == 0) {
    out->detail = datamunge_text_of("n = 0");
    return DATAMUNGE_OK;
  }
  for (size_t j = 0; j < n; ++j)
    if (counts[j] > 0) {
      const double p = counts[j] / total;
      entropy -= p * log2(p);
    }
  datamunge_text_buffer* text = &picture->texts[picture->used_texts++];
  char                   count[64];
  datamunge_text_format_double(total, count, sizeof count);
  datamunge_text_appendf(text, "n = %s · H %.3f", count, entropy);
  out->shares   = counts;
  out->n_shares = n;
  return label(text, &out->detail);
}

/** @brief Fill the native layout nodes and draw the completed tree. */
static datamunge_status draw(
    Picture*                 picture,
    const Tree*              tree,
    const Options*           opt,
    const int*               classes,
    size_t                   n_classes,
    datamunge_plot_Diagram** out) {
  const datamunge_plot_RGB* palette;
  const size_t              n_colors = datamunge_plot_tree_diagram_palette(&palette);
  for (size_t j = 0; j < n_classes; ++j)
    DATAMUNGE_TRY(named_code(picture, opt->class_names, classes[j], &picture->class_names[j]));
  size_t edge = 0;
  for (size_t i = 0; i < tree->node_count; ++i) {
    const Node*                     node = &tree->nodes[i];
    datamunge_plot_TreeDiagramNode* item = &picture->nodes[i];
    *item = (datamunge_plot_TreeDiagramNode)DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT;
    if (opt->row_count)
      DATAMUNGE_TRY(describe_counts(picture, picture->counts + i * n_classes, n_classes, item));
    if (node->leaf) {
      const size_t k = lower_bound(classes, n_classes, node->prediction);
      item->heading  = picture->class_names[k];
      item->fill     = datamunge_plot_tint(palette[k % n_colors], 0.8);
    } else {
      DATAMUNGE_TRY(describe_split(picture, tree, opt, node, edge, item));
      edge += item->n_children;
    }
  }
  datamunge_plot_TreeDiagramOptions layout = datamunge_plot_TreeDiagramOptions_default();
  layout.title                             = opt->title;
  if (opt->row_count) {
    layout.legend   = picture->class_names;
    layout.n_legend = n_classes;
  }
  layout.max_nodes = 0;
  return datamunge_plot_tree_diagram(picture->nodes, tree->node_count, &layout, out);
}

/** @brief Allocate the checked scratch bounds and reuse the shared layout and class palette. */
static datamunge_status render(
    const Tree*              tree,
    const Options*           opt,
    size_t                   edges,
    const int*               classes,
    size_t                   n_classes,
    datamunge_plot_Diagram** out) {
  const size_t n = tree->node_count;
  if (n > (SIZE_MAX - n_classes) / 2 || edges > SIZE_MAX - n_classes - 2 * n ||
      (opt->row_count && n_classes > ((size_t)PTRDIFF_MAX / sizeof(double)) / n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_decision_tree: storage size");
  Picture picture = {
      .nodes       = datamunge_calloc(n, sizeof(datamunge_plot_TreeDiagramNode)),
      .children    = edges ? datamunge_calloc(edges, sizeof(size_t)) : NULL,
      .branches    = edges ? datamunge_calloc(edges, sizeof(datamunge_text)) : NULL,
      .class_names = n_classes ? datamunge_calloc(n_classes, sizeof(datamunge_text)) : NULL,
      .counts      = opt->row_count ? datamunge_calloc(n * n_classes, sizeof(double)) : NULL,
      .texts       = datamunge_calloc(n_classes + 2 * n + edges, sizeof(datamunge_text_buffer))};
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (picture.nodes && picture.texts && (!edges || (picture.children && picture.branches)) &&
      (!n_classes || picture.class_names) && (!opt->row_count || picture.counts)) {
    status = route_rows(tree, opt, classes, n_classes, picture.counts);
    if (status == DATAMUNGE_OK)
      status = draw(&picture, tree, opt, classes, n_classes, out);
  }
  for (size_t i = 0; i < picture.used_texts; ++i)
    datamunge_text_buffer_free(&picture.texts[i]);
  datamunge_free(picture.texts);
  datamunge_free(picture.counts);
  datamunge_free(picture.class_names);
  datamunge_free(picture.branches);
  datamunge_free(picture.children);
  datamunge_free(picture.nodes);
  return status;
}

datamunge_status datamunge_algorithms_plot_decision_tree(
    const Tree*              tree,
    const Options*           options,
    datamunge_plot_Diagram** out) {
  const Options  defaults = {.max_nodes = 255};
  const Options* opt      = options ? options : &defaults;
  if (!tree || !tree->node_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: empty tree");
  if (opt->max_nodes && tree->node_count > opt->max_nodes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_decision_tree: more nodes than max_nodes");
  if (opt->row_count != opt->label_count)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "plot_decision_tree: rows and labels must have the same length");
  if (!tree->nodes || (opt->row_count && (!opt->rows || !opt->labels)) ||
      (opt->feature_names.count && !opt->feature_names.names) ||
      (opt->class_names.count && !opt->class_names.names) ||
      (opt->value_name_count && !opt->value_names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_tree: missing input");
  size_t edges = 0, n_classes = 0;
  int*   classes = NULL;
  DATAMUNGE_TRY(check_nodes(tree, opt, &edges));
  DATAMUNGE_TRY(collect_classes(tree, opt, &classes, &n_classes));
  const datamunge_status status = render(tree, opt, edges, classes, n_classes, out);
  datamunge_free(classes);
  return status;
}
