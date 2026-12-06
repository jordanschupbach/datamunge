/** @file id3_diagnostics.c
 *  @brief Categorical partitions, producing query traces, and the historical ID3 plot. */
#include <datamunge/algorithms/id3_diagnostics.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_ID3Samples       Samples;
typedef datamunge_algorithms_ID3Branch        Branch;
typedef datamunge_algorithms_ID3Split         Split;
typedef datamunge_algorithms_DecisionTree     Tree;
typedef datamunge_algorithms_DecisionTreeNode Node;
typedef datamunge_algorithms_ID3TraceRow      TraceRow;
typedef datamunge_plot_PlotBuilder            Plot;

datamunge_algorithms_ID3Samples datamunge_algorithms_id3_tennis(
    const datamunge_text** feature_names) {
  static const int            x[]       = {0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 2, 1, 0, 0, 2, 2, 1,
                                           0, 2, 2, 1, 1, 1, 2, 1, 1, 0, 1, 0, 0, 0, 2, 1, 0, 2, 1,
                                           1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 2, 1, 0, 1};
  static const int            y[]       = {0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0};
  static const size_t         offsets[] = {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56};
  static const datamunge_text names[]   = {
      {"outlook", 7}, {"temperature", 11}, {"humidity", 8}, {"windy", 5}};
  if (feature_names)
    *feature_names = names;
  return (Samples){{14, offsets}, x, y, 14};
}

/** @brief Validate labels and complete rectangular row offsets, then report the feature count. */
static datamunge_status shape(Samples samples, size_t* dim) {
  const size_t n = samples.layout.rows;
  if (samples.label_count != n || (n && !samples.labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: label count mismatch");
  const size_t* offsets = samples.layout.offsets;
  *dim                  = 0;
  if (!n)
    return DATAMUNGE_OK;
  if (!offsets || offsets[1] < offsets[0])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: ragged matrix");
  *dim = offsets[1] - offsets[0];
  if (*dim && !samples.values)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: ragged matrix");
  for (size_t i = 1; i < n; ++i)
    if (offsets[i + 1] < offsets[i] || offsets[i + 1] - offsets[i] != *dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: ragged matrix");
  return DATAMUNGE_OK;
}

/** @brief One sortable category and its original row id. */
typedef struct CategoryRow {
  int    value;
  size_t row;
} CategoryRow;

/** @brief Group by category while retaining original order within equal categories. */
static int compare_categories(const void* lhs, const void* rhs) {
  const CategoryRow* a = lhs;
  const CategoryRow* b = rhs;
  if (a->value != b->value)
    return a->value < b->value ? -1 : 1;
  return (a->row > b->row) - (a->row < b->row);
}

/** @brief Partition one feature and aggregate branches in the map's historical sorted order. */
static datamunge_status partition(
    Samples      samples,
    size_t       feature,
    CategoryRow* items,
    size_t*      rows,
    Branch*      output,
    size_t*      count,
    double*      conditional) {
  const size_t n = samples.layout.rows;
  for (size_t i = 0; i < n; ++i)
    items[i] = (CategoryRow){samples.values[samples.layout.offsets[i] + feature], i};
  qsort(items, n, sizeof *items, compare_categories);
  for (size_t i = 0; i < n; ++i)
    rows[i] = items[i].row;
  size_t branches = 0;
  double sum      = 0;
  for (size_t i = 0; i < n;) {
    size_t end = i + 1;
    while (end < n && items[end].value == items[i].value)
      ++end;
    const size_t k       = end - i;
    const double weight  = (double)k / (double)n;
    double       entropy = 0;
    DATAMUNGE_TRY(datamunge_algorithms_tree_class_entropy(samples.labels, rows + i, k, &entropy));
    const double weighted = weight * entropy;
    sum += weighted;
    if (output) {
      int majority = 0;
      DATAMUNGE_TRY(
          datamunge_algorithms_tree_majority_class(samples.labels, rows + i, k, &majority));
      output[branches] = (Branch){items[i].value, k, weight, entropy, weighted, majority};
    }
    ++branches;
    i = end;
  }
  *count       = branches;
  *conditional = sum;
  return DATAMUNGE_OK;
}

/** @brief Compute the base entropy once, then reuse partition storage for all features. */
static datamunge_status
splits(Samples samples, size_t d, CategoryRow* items, size_t* rows, Split* out) {
  const size_t n = samples.layout.rows;
  for (size_t i = 0; i < n; ++i)
    rows[i] = i;
  double entropy = 0;
  DATAMUNGE_TRY(datamunge_algorithms_tree_class_entropy(samples.labels, rows, n, &entropy));
  for (size_t f = 0; f < d; ++f) {
    size_t branches    = 0;
    double conditional = 0;
    DATAMUNGE_TRY(partition(samples, f, items, rows, NULL, &branches, &conditional));
    out[f] = (Split){branches, entropy, conditional, entropy - conditional};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_id3_split_table(
    Samples samples,
    size_t  name_count,
    Split** out,
    size_t* count) {
  size_t d = 0;
  DATAMUNGE_TRY(shape(samples, &d));
  if (name_count && name_count != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: wrong names count");
  if (!d) {
    *out   = NULL;
    *count = 0;
    return DATAMUNGE_OK;
  }
  const size_t n = samples.layout.rows;
  if (n > (size_t)PTRDIFF_MAX / sizeof(CategoryRow) || d > (size_t)PTRDIFF_MAX / sizeof(Split))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "id3: split table extent");
  CategoryRow*           items   = datamunge_alloc(n * sizeof *items);
  size_t*                rows    = datamunge_alloc(n * sizeof *rows);
  Split*                 results = datamunge_alloc(d * sizeof *results);
  const datamunge_status status =
      items && rows && results ? splits(samples, d, items, rows, results) : DATAMUNGE_NO_MEMORY;
  datamunge_free(rows);
  datamunge_free(items);
  if (status == DATAMUNGE_OK) {
    *out   = results;
    *count = d;
  } else
    datamunge_free(results);
  return status;
}

datamunge_status datamunge_algorithms_id3_branch_table(
    Samples  samples,
    size_t   feature,
    Branch** out,
    size_t*  count) {
  size_t d = 0;
  DATAMUNGE_TRY(shape(samples, &d));
  if (feature >= d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: invalid branch feature");
  const size_t n = samples.layout.rows;
  if (n > (size_t)PTRDIFF_MAX / sizeof(Branch) || n > (size_t)PTRDIFF_MAX / sizeof(CategoryRow))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "id3: branch table extent");
  CategoryRow*           items    = datamunge_alloc(n * sizeof *items);
  size_t*                rows     = datamunge_alloc(n * sizeof *rows);
  Branch*                branches = datamunge_alloc(n * sizeof *branches);
  double                 conditional;
  size_t                 seen = 0;
  const datamunge_status status =
      items && rows && branches
          ? partition(samples, feature, items, rows, branches, &seen, &conditional)
          : DATAMUNGE_NO_MEMORY;
  datamunge_free(rows);
  datamunge_free(items);
  if (status == DATAMUNGE_OK) {
    *out   = branches;
    *count = seen;
  } else
    datamunge_free(branches);
  return status;
}

/** @brief Fill depth by a checked root-first walk and reject cycles, shared children, and
 * unreachable nodes. */
static datamunge_status depths(const Tree* tree, size_t* depth, size_t* stack) {
  const size_t n = tree->node_count;
  if (!tree->nodes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: invalid categorical topology");
  for (size_t i = 1; i < n; ++i)
    depth[i] = SIZE_MAX;
  depth[0]   = 0;
  size_t top = 1, visited = 0;
  stack[0] = 0;
  while (top) {
    const size_t i = stack[--top];
    ++visited;
    const Node*  node  = &tree->nodes[i];
    const size_t first = node->child_begin, count = node->child_count;
    if (node->leaf == (count != 0) || node->left != -1 || node->right != -1 ||
        (count && (!tree->child_nodes || !tree->child_values || first > tree->child_total ||
                   count > tree->child_total - first)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: invalid categorical topology");
    for (size_t k = 0; k < count; ++k) {
      const int child = tree->child_nodes[first + k];
      if (child < 0 || (size_t)child >= n || depth[child] != SIZE_MAX)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: invalid or repeated child");
      depth[child] = depth[i] + 1;
      stack[top++] = (size_t)child;
    }
  }
  if (visited != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: unreachable node");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_id3_node_depths(const Tree* tree, size_t** out) {
  const size_t n = tree->node_count;
  if (!n) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  if (n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "id3: node table extent");
  size_t*                depth  = datamunge_alloc(n * sizeof *depth);
  size_t*                stack  = datamunge_alloc(n * sizeof *stack);
  const datamunge_status status = depth && stack ? depths(tree, depth, stack) : DATAMUNGE_NO_MEMORY;
  datamunge_free(stack);
  if (status == DATAMUNGE_OK)
    *out = depth;
  else
    datamunge_free(depth);
  return status;
}

/** @brief Growing scratch for an owned query trace; only visited nodes consume space. */
typedef struct Trace {
  TraceRow* rows;
  size_t    size, capacity;
} Trace;

/** @brief Capture one producing step before the prediction walker proceeds. */
static datamunge_status
record(void* context, size_t index, const Node* node, int value, bool unseen) {
  Trace* trace = context;
  if (trace->size == trace->capacity) {
    const size_t max = (size_t)PTRDIFF_MAX / sizeof(TraceRow);
    if (trace->size == max)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "id3: trace extent");
    const size_t cap  = trace->capacity > max / 2 ? max : trace->capacity ? 2 * trace->capacity : 8;
    TraceRow*    rows = datamunge_realloc(trace->rows, cap * sizeof *rows);
    if (!rows)
      return DATAMUNGE_NO_MEMORY;
    trace->rows     = rows;
    trace->capacity = cap;
  }
  trace->rows[trace->size++] = (TraceRow){
      index, node->leaf ? SIZE_MAX : node->feature, value, node->prediction, node->leaf, unseen};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_id3_trace(
    const Tree* tree,
    const int*  x,
    size_t      x_size,
    TraceRow**  out,
    size_t*     count) {
  Trace                  trace = {0};
  int                    prediction;
  const datamunge_status status =
      datamunge_algorithms_id3_predict_visit(tree, x, x_size, record, &trace, &prediction, NULL);
  if (status == DATAMUNGE_OK) {
    *out   = trace.rows;
    *count = trace.size;
  } else
    datamunge_free(trace.rows);
  return status;
}

datamunge_status datamunge_algorithms_id3_evaluate(
    const Tree*                         tree,
    Samples                             samples,
    datamunge_algorithms_ID3Evaluation* out) {
  size_t d = 0;
  DATAMUNGE_TRY(shape(samples, &d));
  const size_t n = samples.layout.rows;
  if (!n || !tree->node_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: evaluation needs rows and a tree");
  size_t correct = 0, fallbacks = 0, baseline = 0;
  for (size_t i = 0; i < n; ++i) {
    int        label;
    bool       unseen;
    const int* row = d ? samples.values + samples.layout.offsets[i] : NULL;
    DATAMUNGE_TRY(
        datamunge_algorithms_id3_predict_visit(tree, row, d, NULL, NULL, &label, &unseen));
    correct += label == samples.labels[i];
    fallbacks += unseen;
    baseline += tree->nodes[0].prediction == samples.labels[i];
  }
  *out = (datamunge_algorithms_ID3Evaluation){
      n, correct, (double)correct / n, fallbacks, (double)baseline / n};
  return DATAMUNGE_OK;
}

/** @brief Place leaves left to right and parents at the mean of their child positions. */
static void place(const Tree* tree, size_t index, double* pos, double* next) {
  const Node* node = &tree->nodes[index];
  if (node->leaf) {
    pos[index] = (*next)++;
    return;
  }
  for (size_t j = 0; j < node->child_count; ++j) {
    const size_t child = (size_t)tree->child_nodes[node->child_begin + j];
    place(tree, child, pos, next);
    pos[index] += pos[child];
  }
  pos[index] /= node->child_count;
}

/** @brief Draw the branches and the question/prediction labels in native node order. */
static datamunge_status tree_layers(
    Plot*                 plot,
    const Tree*           tree,
    const size_t*         depth,
    const double*         pos,
    const datamunge_text* names) {
  for (size_t i = 0; i < tree->node_count; ++i) {
    const Node*  node  = &tree->nodes[i];
    const double level = (double)depth[i];
    for (size_t j = 0; j < node->child_count; ++j) {
      const size_t at = node->child_begin + j, child = (size_t)tree->child_nodes[at];
      const double x[] = {pos[i], pos[child]}, y[] = {-level - .13, -(double)depth[child] + .13};
      DATAMUNGE_TRY(datamunge_plot_line(
          plot, x, 2, y, 2, datamunge_text_of(""), (datamunge_plot_RGB){140, 150, 165, 1}, 2));
      char branch[sizeof(int) * CHAR_BIT + 2];
      datamunge_text_snprintf(branch, sizeof branch, "%d", tree->child_values[at]);
      DATAMUNGE_TRY(datamunge_plot_text(
          plot,
          (pos[i] + pos[child]) / 2,
          (-level - (double)depth[child]) / 2 + .08,
          datamunge_text_of(branch),
          (datamunge_plot_RGB){80, 80, 80, 1},
          15,
          0.5));
    }
    char           buffer[sizeof(size_t) * CHAR_BIT + 16];
    datamunge_text label;
    if (node->leaf) {
      datamunge_text_snprintf(buffer, sizeof buffer, "class %d", node->prediction);
      label = datamunge_text_of(buffer);
    } else if (names)
      label = names[node->feature];
    else {
      datamunge_text_snprintf(buffer, sizeof buffer, "f%zu", node->feature);
      label = datamunge_text_of(buffer);
    }
    const datamunge_plot_RGB color =
        node->leaf ? (datamunge_plot_RGB){25, 125, 65, 1} : (datamunge_plot_RGB){30, 70, 160, 1};
    DATAMUNGE_TRY(datamunge_plot_text(plot, pos[i], -level, label, color, 17, 0.5));
  }
  return DATAMUNGE_OK;
}

/** @brief Apply the historical tree size policy and draw the categorical plot. */
static datamunge_status plot_tree(
    Plot*                 plot,
    const Tree*           tree,
    const size_t*         depth,
    const datamunge_text* names,
    size_t                count) {
  enum { MAX_NODES = 31, MAX_DEPTH = 7 };
  size_t deepest = 0;
  for (size_t i = 0; i < tree->node_count && deepest <= MAX_DEPTH; ++i)
    if (depth[i] > deepest)
      deepest = depth[i];
  if (!tree->node_count || tree->node_count > MAX_NODES || deepest > MAX_DEPTH)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "id3: plot needs 1..31 nodes and at most eight levels");
  for (size_t i = 0; i < tree->node_count; ++i)
    if (!tree->nodes[i].leaf && count && (!names || tree->nodes[i].feature >= count))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: too few plot names");
  double pos[MAX_NODES] = {0}, next = 0;
  place(tree, 0, pos, &next);
  DATAMUNGE_TRY(tree_layers(plot, tree, depth, pos, count ? names : NULL));
  DATAMUNGE_TRY(datamunge_plot_set_text(
      plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Categorical decision tree")));
  DATAMUNGE_TRY(
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("leaf order")));
  DATAMUNGE_TRY(
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("negative depth")));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(
      datamunge_plot_PlotSettings_set_x_limits(settings, -.6, next - .4 > .6 ? next - .4 : .6));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -(double)deepest - .45, .45);
}

datamunge_status datamunge_algorithms_plot_id3_tree(
    Plot*                 plot,
    const Tree*           tree,
    const datamunge_text* names,
    size_t                count) {
  size_t* depth = NULL;
  DATAMUNGE_TRY(datamunge_algorithms_id3_node_depths(tree, &depth));
  const datamunge_status status = plot_tree(plot, tree, depth, names, count);
  datamunge_free(depth);
  return status;
}

typedef datamunge_algorithms_ID3Category Category;
typedef datamunge_algorithms_ID3Level    Level;

/** @brief Order typed keys while treating both signs of numeric zero as equal. */
static int compare_keys(Category a, Category b) {
  if (a.numeric != b.numeric)
    return a.numeric ? -1 : 1;
  if (a.numeric)
    return (a.number > b.number) - (a.number < b.number);
  const size_t n   = a.text.size < b.text.size ? a.text.size : b.text.size;
  const int    cmp = n ? memcmp(a.text.data, b.text.data, n) : 0;
  return cmp ? cmp : (a.text.size > b.text.size) - (a.text.size < b.text.size);
}

/** @brief Reject incomplete string views and nonfinite numbers. */
static bool valid_key(Category value) {
  return value.numeric ? isfinite(value.number) != 0 : value.text.data || !value.text.size;
}

/** @brief Sorted category record retaining its first-occurrence and source positions. */
typedef struct TrainingKey {
  Category key;
  size_t   index; /**< Source position of the key in this record. */
  size_t   first; /**< Scratch map indexed by source position. */
} TrainingKey;

/** @brief Group equal keys, with the first training observation first in each group. */
static int compare_training_keys(const void* lhs, const void* rhs) {
  const TrainingKey* a   = lhs;
  const TrainingKey* b   = rhs;
  const int          cmp = compare_keys(a->key, b->key);
  return cmp ? cmp : (a->index > b->index) - (a->index < b->index);
}

datamunge_status
datamunge_algorithms_id3_learn_levels(const Category* values, size_t count, int* codes) {
  if (!count)
    return DATAMUNGE_OK;
  if (!values || !codes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: missing category storage");
  if (count > (size_t)PTRDIFF_MAX / sizeof(TrainingKey))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "id3: category extent");
  for (size_t i = 0; i < count; ++i)
    if (!valid_key(values[i]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "id3: complete finite categorical predictors required");
  TrainingKey* keys = datamunge_alloc(count * sizeof *keys);
  if (!keys)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i)
    keys[i] = (TrainingKey){values[i], i, 0};
  qsort(keys, count, sizeof *keys, compare_training_keys);
  size_t n = 0;
  for (size_t i = 0; i < count;) {
    size_t j = i;
    do {
      keys[keys[j].index].first = keys[i].index;
      ++j;
    } while (j < count && !compare_keys(keys[i].key, keys[j].key));
    ++n;
    i = j;
  }
  if (n > (size_t)INT_MAX) {
    datamunge_free(keys);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: too many levels");
  }
  int next = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t first = keys[i].first;
    codes[i]           = first == i ? next++ : codes[first];
  }
  datamunge_free(keys);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_id3_encode_levels(
    const Level*    levels,
    size_t          level_count,
    const Category* values,
    size_t          count,
    int*            codes) {
  if ((level_count && !levels) || (count && (!values || !codes)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: missing category storage");
  for (size_t i = 0; i < level_count; ++i)
    if (!valid_key(levels[i].category) || levels[i].code < 0 ||
        (i && compare_keys(levels[i - 1].category, levels[i].category) >= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3: invalid frozen category dictionary");
  for (size_t i = 0; i < count; ++i)
    if (!valid_key(values[i]))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "id3: complete finite categorical predictors required");
  for (size_t i = 0; i < count; ++i) {
    size_t first = 0, end = level_count;
    while (first < end) {
      const size_t mid = first + (end - first) / 2;
      if (compare_keys(levels[mid].category, values[i]) < 0)
        first = mid + 1;
      else
        end = mid;
    }
    codes[i] = first < level_count && !compare_keys(levels[first].category, values[i])
                   ? levels[first].code
                   : -1;
  }
  return DATAMUNGE_OK;
}
