/** @file tree_plots.c
 *  @brief Native tree decision paths, rule tables and node diagrams.
 */
#include <datamunge/stats/tree_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/table_figure.h>

#include <fenv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Checks child and predictor indices before using the fitted tree. */
static datamunge_status check_tree(datamunge_stats_TreePlotView tree) {
  if (!tree.count || !tree.nodes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree plot: empty tree");
  if ((tree.feature_count && !tree.names) || (tree.class_count && !tree.classes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree plot: missing names");
  for (size_t i = 0; i < tree.count; ++i) {
    const datamunge_stats_BinaryTreeNode* node = &tree.nodes[i];
    if (!node->leaf && (node->left >= tree.count || node->right >= tree.count || node->feature >= tree.feature_count))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree plot: malformed node");
  }
  return DATAMUNGE_OK;
}

/** @brief Transfers a growable label to a length-aware result. */
static datamunge_status take_text(datamunge_text_buffer* buffer, datamunge_text* out) {
  char* bytes = NULL;
  const size_t length = buffer->size;
  DATAMUNGE_TRY(datamunge_text_take(buffer, &bytes));
  *out = datamunge_text_n(bytes, length);
  return DATAMUNGE_OK;
}

/** @brief Copies the bytes of an owned output label. */
static datamunge_status copy_text(datamunge_text text, datamunge_text* out) {
  char* bytes;
  DATAMUNGE_TRY(datamunge_text_dup(text, &bytes));
  *out = datamunge_text_n(bytes, text.size);
  return DATAMUNGE_OK;
}

/** @brief Formats a number with the tree diagram's established significant-digit rules. */
static datamunge_status append_number(datamunge_text_buffer* buffer, double value, int digits) {
  char* text;
  DATAMUNGE_TRY(datamunge_plot_tree_diagram_number(value, digits, &text));
  datamunge_text_append(buffer, datamunge_text_of(text));
  datamunge_free(text);
  return DATAMUNGE_OK;
}

/** @brief Converts the stored numeric class, with the original truncation toward zero. */
static datamunge_status numeric_index(double value, size_t* out) {
  const double integral = trunc(value);
  if (!isfinite(integral) || integral < 0 || (long double)integral >= (long double)SIZE_MAX + 1.L)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "tree plot: class index out of range");
  *out = (size_t)integral;
  return DATAMUNGE_OK;
}

/** @brief Maps a numeric leaf prediction to the corresponding class when available. */
static datamunge_status class_index(datamunge_stats_TreePlotView tree, double value, int wrap, size_t* out) {
  size_t index = 0;
  DATAMUNGE_TRY(numeric_index(value, &index));
  if (!wrap && index >= tree.class_count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE,
        "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", index, tree.class_count);
  *out = wrap ? index % tree.class_count : index;
  return DATAMUNGE_OK;
}

/** @brief Appends the numeric or labeled outcome of a leaf. */
static datamunge_status append_outcome(datamunge_text_buffer* text, datamunge_stats_TreePlotView tree,
    double value, int wrap) {
  if (!tree.class_count) return append_number(text, value, 4);
  size_t index = 0;
  DATAMUNGE_TRY(class_index(tree, value, wrap, &index));
  datamunge_text_append(text, tree.classes[index]);
  return DATAMUNGE_OK;
}

/** @brief Lower and upper bounds of a feature, with a marker for first occurrence. */
typedef struct FeatureBounds {
  double lower; /**< Exclusive lower bound. */
  double upper; /**< Inclusive upper bound. */
  int used;     /**< Whether the feature has occurred on the path. */
} FeatureBounds;

/** @brief Stores live feature bounds and traversal order. */
typedef struct Bounds {
  FeatureBounds* features; /**< Bounds in predictor order. */
  size_t* order;            /**< Feature indices in order of first use. */
  size_t count;             /**< Number of features encountered so far. */
} Bounds;

/** @brief Allocates reusable storage for the path to a leaf. */
static datamunge_status init_bounds(Bounds* bounds, size_t features) {
  bounds->features = datamunge_calloc(features, sizeof(*bounds->features));
  bounds->order = datamunge_calloc(features, sizeof(*bounds->order));
  if (!bounds->features || !bounds->order)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "tree plot: bound allocation failed");
  return DATAMUNGE_OK;
}

/** @brief Applies a split bound while preserving the order of first use. */
static void apply_bound(Bounds* bounds, size_t feature, double threshold, int left) {
  FeatureBounds* range = &bounds->features[feature];
  if (!range->used) {
    bounds->order[bounds->count++] = feature;
    *range = (FeatureBounds){-INFINITY, INFINITY, 1};
  }
  if (left && threshold < range->upper) range->upper = threshold;
  if (!left && threshold > range->lower) range->lower = threshold;
}

/** @brief Emits interval conditions in feature traversal order. */
static datamunge_status append_bounds(datamunge_text_buffer* text, const Bounds* bounds, const datamunge_text* names) {
  if (!bounds->count) datamunge_text_append(text, datamunge_text_of("always"));
  for (size_t i = 0; i < bounds->count; ++i) {
    const size_t feature = bounds->order[i];
    const FeatureBounds range = bounds->features[feature];
    const int lower = isfinite(range.lower), upper = isfinite(range.upper);
    if (i) datamunge_text_append(text, datamunge_text_of(" and "));
    if (lower && upper) {
      DATAMUNGE_TRY(append_number(text, range.lower, 4));
      datamunge_text_append(text, datamunge_text_of(" < "));
    }
    datamunge_text_append(text, names[feature]);
    datamunge_text_append(text, datamunge_text_of(upper || !lower ? " ≤ " : " > "));
    DATAMUNGE_TRY(append_number(text, upper || !lower ? range.upper : range.lower, 4));
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_TreeDecisionPath_clear(datamunge_stats_TreeDecisionPath* path) {
  if (!path) return;
  for (size_t i = 0; i < path->condition_count; ++i) datamunge_free((void*)path->conditions[i].data);
  datamunge_free(path->conditions);
  datamunge_free(path->nodes);
  datamunge_free((void*)path->rule.data);
  *path = (datamunge_stats_TreeDecisionPath){0};
}

/** @brief Formats a single split as it was followed by the observation. */
static datamunge_status split_condition(datamunge_text name, const char* separator, double cut, datamunge_text* out) {
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, name);
  datamunge_text_append(&text, datamunge_text_of(separator));
  datamunge_status status = append_number(&text, cut, 4);
  if (status == DATAMUNGE_OK) status = take_text(&text, out);
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Evaluates one row and assembles the merged rule and its displayed outcome. */
static datamunge_status follow_path(datamunge_stats_TreePlotView tree, datamunge_cvec_f64 observation,
    Bounds* bounds, datamunge_stats_TreeDecisionPath* path) {
  size_t index = 0;
  while (path->count < tree.count) {
    path->nodes[path->count++] = index;
    const datamunge_stats_BinaryTreeNode* node = &tree.nodes[index];
    if (node->leaf) {
      path->leaf = index;
      path->prediction = node->value;
      datamunge_text_buffer text = {0};
      datamunge_status status = append_bounds(&text, bounds, tree.names);
      if (status == DATAMUNGE_OK) {
        datamunge_text_append(&text, datamunge_text_of(" → "));
        status = append_outcome(&text, tree, node->value, 0);
      }
      if (status == DATAMUNGE_OK) status = take_text(&text, &path->rule);
      datamunge_text_buffer_free(&text);
      return status;
    }
    const size_t f = node->feature;
    const double value = datamunge_cvec_f64_get(observation, f);
    if (!isfinite(value)) {
      datamunge_text_buffer message = {0};
      datamunge_text_append(&message, datamunge_text_of("tree_decision_path: missing value of "));
      datamunge_text_append(&message, tree.names[f]);
      char* bytes;
      DATAMUNGE_TRY(datamunge_text_take(&message, &bytes));
      const datamunge_status status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", bytes);
      datamunge_free(bytes);
      return status;
    }
    const int left = value <= node->threshold;
    DATAMUNGE_TRY(split_condition(tree.names[f], left ? " ≤ " : " > ", node->threshold, &path->conditions[path->condition_count]));
    ++path->condition_count;
    apply_bound(bounds, f, node->threshold, left);
    index = left ? node->left : node->right;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_decision_path: tree has a cycle");
}

datamunge_status datamunge_stats_tree_decision_path(datamunge_stats_TreePlotView tree,
    datamunge_cvec_f64 observation, datamunge_stats_TreeDecisionPath* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_decision_path: missing output");
  *out = (datamunge_stats_TreeDecisionPath){0};
  DATAMUNGE_TRY(check_tree(tree));
  if (observation.size != tree.feature_count || (observation.size && !observation.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_decision_path: one value per predictor");
  Bounds bounds = {0};
  datamunge_stats_TreeDecisionPath path = {0};
  datamunge_status status = init_bounds(&bounds, tree.feature_count);
  if (status == DATAMUNGE_OK) {
    path.nodes = datamunge_calloc(tree.count, sizeof(*path.nodes));
    path.conditions = datamunge_calloc(tree.count, sizeof(*path.conditions));
    if (!path.nodes || !path.conditions)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "tree_decision_path: path allocation failed");
    else
      status = follow_path(tree, observation, &bounds, &path);
  }
  datamunge_free(bounds.order);
  datamunge_free(bounds.features);
  if (status == DATAMUNGE_OK) *out = path;
  else datamunge_stats_TreeDecisionPath_clear(&path);
  return status;
}

void datamunge_stats_TreeRules_clear(datamunge_stats_TreeRules* rules) {
  if (!rules) return;
  for (size_t i = 0; i < rules->count; ++i) {
    datamunge_free((void*)rules->rows[i].condition.data);
    datamunge_free((void*)rules->rows[i].outcome.data);
  }
  datamunge_free(rules->rows);
  *rules = (datamunge_stats_TreeRules){0};
}

/** @brief Growable rule output and the bound state shared by the traversal. */
typedef struct RulesWalk {
  datamunge_stats_TreePlotView tree; /**< Borrowed tree and labels. */
  Bounds bounds;                    /**< Reused split bounds and feature order. */
  datamunge_stats_TreeRules rules;   /**< Owned output in traversal order. */
  size_t capacity;                  /**< Number of rule slots currently allocated. */
} RulesWalk;

/** @brief Computes one leaf's condition, outcome and dispersion or purity. */
static datamunge_status add_rule(RulesWalk* walk, size_t index) {
  const datamunge_stats_BinaryTreeNode* node = &walk->tree.nodes[index];
  if (walk->rules.count == walk->capacity) {
    const size_t limit = SIZE_MAX / sizeof(*walk->rules.rows);
    if (walk->capacity > limit / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, "tree_rules: too many rules");
    const size_t capacity = walk->capacity ? 2 * walk->capacity : 8;
    void* memory = datamunge_realloc(walk->rules.rows, capacity * sizeof(*walk->rules.rows));
    if (!memory) return datamunge_error(DATAMUNGE_NO_MEMORY, "tree_rules: rule allocation failed");
    walk->rules.rows = memory;
    walk->capacity = capacity;
  }
  datamunge_stats_TreeRule* rule = &walk->rules.rows[walk->rules.count++];
  *rule = (datamunge_stats_TreeRule){.leaf = index, .prediction = node->value, .samples = node->samples};
  datamunge_text_buffer condition = {0};
  datamunge_status status = append_bounds(&condition, &walk->bounds, walk->tree.names);
  if (status == DATAMUNGE_OK) status = take_text(&condition, &rule->condition);
  datamunge_text_buffer_free(&condition);
  DATAMUNGE_TRY(status);
  if (!walk->tree.class_count) {
    char* prediction;
    DATAMUNGE_TRY(datamunge_plot_tree_diagram_number(node->value, 4, &prediction));
    rule->outcome = datamunge_text_of(prediction);
    rule->spread = sqrt(node->impurity > 0 ? node->impurity : 0.);
    return DATAMUNGE_OK;
  }
  size_t cls = 0;
  DATAMUNGE_TRY(class_index(walk->tree, node->value, 0, &cls));
  DATAMUNGE_TRY(copy_text(walk->tree.classes[cls], &rule->outcome));
  if (node->class_count && !node->class_counts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_rules: missing class counts");
  double total = 0;
  for (size_t i = 0; i < node->class_count; ++i) total += node->class_counts[i];
  rule->spread = total > 0 && cls < node->class_count ? node->class_counts[cls] / total : fabs(NAN);
  return DATAMUNGE_OK;
}

/** @brief Visits branches left first and restores live bounds before returning. */
static datamunge_status walk_rules(RulesWalk* walk, size_t index, size_t depth) {
  if (depth == walk->tree.count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_rules: tree has a cycle");
  const datamunge_stats_BinaryTreeNode* node = &walk->tree.nodes[index];
  if (node->leaf) return add_rule(walk, index);
  const FeatureBounds original = walk->bounds.features[node->feature];
  const size_t count = walk->bounds.count;
  apply_bound(&walk->bounds, node->feature, node->threshold, 1);
  DATAMUNGE_TRY(walk_rules(walk, node->left, depth + 1));
  walk->bounds.features[node->feature] = original;
  walk->bounds.count = count;
  apply_bound(&walk->bounds, node->feature, node->threshold, 0);
  DATAMUNGE_TRY(walk_rules(walk, node->right, depth + 1));
  walk->bounds.features[node->feature] = original;
  walk->bounds.count = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_tree_rules(datamunge_stats_TreePlotView tree, datamunge_stats_TreeRules* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_rules: missing output");
  *out = (datamunge_stats_TreeRules){0};
  DATAMUNGE_TRY(check_tree(tree));
  RulesWalk walk = {.tree = tree};
  datamunge_status status = init_bounds(&walk.bounds, tree.feature_count);
  if (status == DATAMUNGE_OK) status = walk_rules(&walk, 0, 0);
  datamunge_free(walk.bounds.order);
  datamunge_free(walk.bounds.features);
  if (status == DATAMUNGE_OK) *out = walk.rules;
  else datamunge_stats_TreeRules_clear(&walk.rules);
  return status;
}

void datamunge_stats_stump_tree_nodes(size_t feature, double threshold, int polarity,
    datamunge_stats_BinaryTreeNode out[3]) {
  const double left = polarity > 0 ? 1. : 0.;
  out[0] = (datamunge_stats_BinaryTreeNode){.feature = feature, .threshold = threshold, .left = 1, .right = 2};
  out[1] = (datamunge_stats_BinaryTreeNode){.leaf = 1, .depth = 1, .value = left};
  out[2] = (datamunge_stats_BinaryTreeNode){.leaf = 1, .depth = 1, .value = 1. - left};
}

/** @brief Rule and original index used to retain stable ordering on ties. */
typedef struct OrderedRule {
  const datamunge_stats_TreeRule* rule; /**< Borrowed rule. */
  size_t order;                         /**< Position before sorting. */
  int classify;                        /**< Sort by class and count when set. */
} OrderedRule;

/** @brief Sorts by class and size, or descending numeric prediction. */
static int compare_rules(const void* first, const void* second) {
  const OrderedRule* a = first;
  const OrderedRule* b = second;
  if (a->rule->prediction != b->rule->prediction) {
    const int order = a->rule->prediction > b->rule->prediction ? 1 : -1;
    return a->classify ? order : -order;
  }
  if (a->classify && a->rule->samples != b->rule->samples) return a->rule->samples > b->rule->samples ? -1 : 1;
  return (a->order > b->order) - (a->order < b->order);
}

/** @brief Appends fixed precision display text with the rounding used by std::format. */
static void append_fixed(datamunge_text_buffer* text, double value, int digits) {
  const int previous = fegetround();
  const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_appendf(text, "%.*f", digits, value);
  if (changed) (void)fesetround(previous);
}

/** @brief Draws the ordered rules as a four-column table. */
static datamunge_status draw_rules(datamunge_plot_PlotBuilder* plot, const datamunge_stats_TreeRules* rules,
    datamunge_text title, int classify, OrderedRule* ordered, datamunge_text* cells, size_t* sizes) {
  for (size_t i = 0; i < rules->count; ++i) ordered[i] = (OrderedRule){&rules->rows[i], i, classify};
  qsort(ordered, rules->count, sizeof(*ordered), compare_rules);
  size_t total = 0;
  for (size_t i = 0; i < rules->count; ++i) {
    const datamunge_stats_TreeRule* rule = ordered[i].rule;
    sizes[i] = 4;
    cells[4 * i] = rule->condition;
    cells[4 * i + 1] = rule->outcome;
    datamunge_text_buffer text = {0};
    datamunge_text_appendf(&text, "%zu", rule->samples);
    DATAMUNGE_TRY(take_text(&text, &cells[4 * i + 2]));
    if (classify) {
      append_fixed(&text, 100 * rule->spread, 0);
      datamunge_text_append(&text, datamunge_text_of("%"));
      DATAMUNGE_TRY(take_text(&text, &cells[4 * i + 3]));
    } else {
      char* spread;
      DATAMUNGE_TRY(datamunge_plot_tree_diagram_number(rule->spread, 3, &spread));
      cells[4 * i + 3] = datamunge_text_of(spread);
    }
    total += rule->samples;
  }

  datamunge_text_buffer text = {0};
  datamunge_text_appendf(&text, "%zu leaves covering %zu training rows", rules->count, total);
  datamunge_text subtitle = {0};
  DATAMUNGE_TRY(take_text(&text, &subtitle));
  const datamunge_text header[] = {datamunge_text_of("Rule"), datamunge_text_of(classify ? "Class" : "Prediction"),
      datamunge_text_of("n"), datamunge_text_of(classify ? "Purity" : "SD")};
  const char align[] = {0, (char)!classify, 1, 1};
  datamunge_plot_TableFigureOptions options = datamunge_plot_TableFigureOptions_default();
  options.title = title.size ? title : datamunge_text_of("Tree rules");
  options.subtitle = subtitle;
  options.right_align = align;
  options.n_right_align = 4;
  const datamunge_status status = datamunge_plot_table_figure(plot, header, 4, cells, sizes, rules->count, &options);
  datamunge_free((void*)subtitle.data);
  return status;
}

datamunge_status datamunge_stats_plot_tree_rules(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_TreePlotView tree, datamunge_text title) {
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_rules: missing plot");
  datamunge_stats_TreeRules rules = {0};
  DATAMUNGE_TRY(datamunge_stats_tree_rules(tree, &rules));
  OrderedRule* ordered = datamunge_calloc(rules.count, sizeof(*ordered));
  datamunge_text* cells = datamunge_calloc(rules.count, 4 * sizeof(*cells));
  size_t* sizes = datamunge_calloc(rules.count, sizeof(*sizes));
  datamunge_status status;
  if (!ordered || !cells || !sizes)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tree_rules: table allocation failed");
  else
    status = draw_rules(plot, &rules, title, tree.class_count != 0, ordered, cells, sizes);
  if (cells)
    for (size_t i = 0; i < rules.count; ++i) {
      datamunge_free((void*)cells[4 * i + 2].data);
      datamunge_free((void*)cells[4 * i + 3].data);
    }
  datamunge_free(sizes);
  datamunge_free(cells);
  datamunge_free(ordered);
  datamunge_stats_TreeRules_clear(&rules);
  return status;
}

/** @brief Owns the links and formatted labels for one node before layout. */
typedef struct DiagramLabels {
  size_t children[2];        /**< Child indices, left then right. */
  datamunge_text branch[2];  /**< Owned split labels. */
} DiagramLabels;

/** @brief Inputs shared by the tree and decision path renderers. */
typedef struct Picture {
  datamunge_stats_TreePlotView tree;         /**< Borrowed fitted tree. */
  datamunge_cvec_f64 observation;            /**< Query values for a decision path. */
  const unsigned char* marked;               /**< Path highlights, or NULL for an ordinary tree. */
  datamunge_text value_name;                 /**< Prefix on regression leaves. */
  double low;                                /**< Minimum leaf value for the regression tint. */
  double high;                               /**< Maximum leaf value for the regression tint. */
  int show_gain;                             /**< Whether to display each split gain. */
} Picture;

/** @brief Sets a leaf heading and, for a regular tree, its tint. */
static datamunge_status picture_leaf(const Picture* picture, double value, datamunge_plot_TreeDiagramNode* out) {
  datamunge_text_buffer text = {0};
  const int classify = picture->tree.class_count != 0;
  if (!classify) {
    datamunge_text_append(&text, picture->value_name);
    datamunge_text_append(&text, datamunge_text_of(" "));
  }
  datamunge_status status = append_outcome(&text, picture->tree, value, 1);
  if (status == DATAMUNGE_OK) status = take_text(&text, &out->heading);
  datamunge_text_buffer_free(&text);
  DATAMUNGE_TRY(status);
  if (picture->marked) return DATAMUNGE_OK;
  if (classify) {
    const datamunge_plot_RGB* palette;
    const size_t count = datamunge_plot_tree_diagram_palette(&palette);
    size_t index = 0;
    DATAMUNGE_TRY(class_index(picture->tree, value, 1, &index));
    out->fill = datamunge_plot_tint(palette[index % count], 0.7);
  } else {
    const double intensity = picture->high > picture->low
        ? (value - picture->low) / (picture->high - picture->low) : 0.5;
    out->fill = datamunge_plot_tint((datamunge_plot_RGB){37, 99, 235, 1}, 0.92 - 0.6 * intensity);
  }
  return DATAMUNGE_OK;
}

/** @brief Assembles the split heading, branch labels and optional gain and sample count. */
static datamunge_status picture_split(const Picture* picture, size_t i, DiagramLabels* links,
    datamunge_plot_TreeDiagramNode* out) {
  const datamunge_stats_BinaryTreeNode* node = &picture->tree.nodes[i];
  const datamunge_text name = picture->tree.names[node->feature];
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, name);
  datamunge_status status = DATAMUNGE_OK;
  if (picture->marked && picture->marked[i]) {
    datamunge_text_append(&text, datamunge_text_of(" = "));
    status = append_number(&text, datamunge_cvec_f64_get(picture->observation, node->feature), 4);
  }
  if (status == DATAMUNGE_OK) status = take_text(&text, &out->heading);
  datamunge_text_buffer_free(&text);
  DATAMUNGE_TRY(status);

  DATAMUNGE_TRY(split_condition(datamunge_text_of(""), "≤ ", node->threshold, &links->branch[0]));
  DATAMUNGE_TRY(split_condition(datamunge_text_of(""), "> ", node->threshold, &links->branch[1]));
  links->children[0] = node->left;
  links->children[1] = node->right;
  out->children = links->children;
  out->n_children = 2;
  out->branch_labels = links->branch;
  out->n_branch_labels = 2;

  if (picture->show_gain) {
    datamunge_text_append(&text, datamunge_text_of("gain "));
    status = append_number(&text, node->impurity, 3);
    if (status == DATAMUNGE_OK && node->samples)
      datamunge_text_appendf(&text, "\nn = %zu", node->samples);
    if (status == DATAMUNGE_OK) status = take_text(&text, &out->detail);
    datamunge_text_buffer_free(&text);
  }
  return status;
}

/** @brief Formats one node and applies the path or normal tree style. */
static datamunge_status picture_node(const Picture* picture, size_t i, DiagramLabels* links,
    datamunge_plot_TreeDiagramNode* out) {
  const datamunge_stats_BinaryTreeNode* node = &picture->tree.nodes[i];
  *out = (datamunge_plot_TreeDiagramNode)DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT;
  out->heading = (datamunge_text){0};
  out->detail = (datamunge_text){0};
  if (picture->marked) {
    out->fill = picture->marked[i] ? (datamunge_plot_RGB){255, 237, 213, 1} : (datamunge_plot_RGB){248, 250, 252, 1};
    out->border = picture->marked[i] ? (datamunge_plot_RGB){234, 88, 12, 1} : (datamunge_plot_RGB){203, 213, 225, 1};
  }
  if (node->leaf) DATAMUNGE_TRY(picture_leaf(picture, node->value, out));
  else DATAMUNGE_TRY(picture_split(picture, i, links, out));
  if (!out->detail.size && (picture->marked || node->samples)) {
    datamunge_text_buffer text = {0};
    datamunge_text_appendf(&text, "n = %zu", node->samples);
    return take_text(&text, &out->detail);
  }
  return DATAMUNGE_OK;
}

/** @brief Builds diagram input and releases all temporary node records after layout. */
static datamunge_status draw_picture(const Picture* picture, const datamunge_plot_TreeDiagramOptions* options,
    datamunge_plot_Diagram** out) {
  const size_t count = picture->tree.count;
  datamunge_plot_TreeDiagramNode* nodes = datamunge_calloc(count, sizeof(*nodes));
  DiagramLabels* links = datamunge_calloc(count, sizeof(*links));
  datamunge_status status = DATAMUNGE_OK;
  if (!nodes || !links)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "tree plot: diagram allocation failed");
  else {
    for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i)
      status = picture_node(picture, i, &links[i], &nodes[i]);
    if (status == DATAMUNGE_OK) status = datamunge_plot_tree_diagram(nodes, count, options, out);
    for (size_t i = 0; i < count; ++i) {
      datamunge_free((void*)nodes[i].heading.data);
      datamunge_free((void*)nodes[i].detail.data);
      datamunge_free((void*)links[i].branch[0].data);
      datamunge_free((void*)links[i].branch[1].data);
    }
  }
  datamunge_free(links);
  datamunge_free(nodes);
  return status;
}

datamunge_status datamunge_stats_plot_tree_path(datamunge_stats_TreePlotView tree, datamunge_cvec_f64 observation,
    datamunge_text title, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_path: missing output");
  *out = NULL;
  datamunge_stats_TreeDecisionPath path = {0};
  DATAMUNGE_TRY(datamunge_stats_tree_decision_path(tree, observation, &path));
  unsigned char* marked = datamunge_calloc(tree.count, sizeof(*marked));
  datamunge_status status;
  if (!marked) status = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tree_path: highlight allocation failed");
  else {
    for (size_t j = 0; j < path.count; ++j) marked[path.nodes[j]] = 1;
    const Picture picture = {.tree = tree, .observation = observation, .marked = marked,
        .value_name = datamunge_text_of("predict")};
    datamunge_plot_TreeDiagramOptions options = datamunge_plot_TreeDiagramOptions_default();
    options.title = title.size ? title : datamunge_text_of("Decision path");
    options.subtitle = path.rule;
    options.max_nodes = 0;
    status = draw_picture(&picture, &options, out);
  }
  datamunge_free(marked);
  datamunge_stats_TreeDecisionPath_clear(&path);
  return status;
}

datamunge_status datamunge_stats_plot_tree_nodes(datamunge_stats_TreePlotView tree, datamunge_text title,
    datamunge_text value_name, int show_gain, size_t max_nodes, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_nodes: missing output");
  *out = NULL;
  DATAMUNGE_TRY(check_tree(tree));
  Picture picture = {.tree = tree, .value_name = value_name, .low = 1e300, .high = -1e300, .show_gain = show_gain};
  size_t leaves = 0, depth = 0;
  for (size_t i = 0; i < tree.count; ++i) {
    const datamunge_stats_BinaryTreeNode* node = &tree.nodes[i];
    if (!node->leaf) continue;
    ++leaves;
    if (node->depth > depth) depth = node->depth;
    if (node->value < picture.low) picture.low = node->value;
    if (node->value > picture.high) picture.high = node->value;
  }
  datamunge_text_buffer text = {0};
  datamunge_text_appendf(&text, "%zu leaves, depth %zu", leaves, depth);
  datamunge_text subtitle = {0};
  DATAMUNGE_TRY(take_text(&text, &subtitle));
  datamunge_plot_TreeDiagramOptions options = datamunge_plot_TreeDiagramOptions_default();
  options.title = title;
  options.subtitle = subtitle;
  options.max_nodes = max_nodes;
  const datamunge_status status = draw_picture(&picture, &options, out);
  datamunge_free((void*)subtitle.data);
  return status;
}

/** @brief One visible leaf rectangle or step interval. */
typedef struct TreeBox {
  double x0;   /**< Left extent. */
  double x1;   /**< Right extent. */
  double y0;   /**< Lower extent. */
  double y1;   /**< Upper extent. */
  size_t leaf; /**< Index of the leaf predicting this region. */
} TreeBox;

/** @brief Slice traversal settings and its visible leaf regions. */
typedef struct Slice {
  datamunge_stats_TreePlotView tree; /**< Borrowed fitted tree. */
  datamunge_cvec_f64 fixed;          /**< Values of predictors outside the slice. */
  size_t x_feature;                 /**< Horizontal predictor index. */
  size_t y_feature;                 /**< Vertical predictor index. */
  int steps;                         /**< True for a one-dimensional slice. */
  TreeBox* boxes;                    /**< Visible regions in traversal order. */
  size_t count;                      /**< Number of visible regions. */
  size_t capacity;                   /**< Number of region slots allocated. */
} Slice;

/** @brief Stores one reachable leaf in the slice. */
static datamunge_status add_box(Slice* slice, TreeBox box, size_t leaf) {
  if (slice->count == slice->capacity) {
    if (slice->capacity > SIZE_MAX / sizeof(*slice->boxes) / 2)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "tree plot: too many visible regions");
    const size_t capacity = slice->capacity ? 2 * slice->capacity : 8;
    void* storage = datamunge_realloc(slice->boxes, capacity * sizeof(*slice->boxes));
    if (!storage) return datamunge_error(DATAMUNGE_NO_MEMORY, "tree plot: region allocation failed");
    slice->boxes = storage;
    slice->capacity = capacity;
  }
  box.leaf = leaf;
  slice->boxes[slice->count++] = box;
  return DATAMUNGE_OK;
}

/** @brief Reports which required fixed predictor was omitted. */
static datamunge_status missing_fixed(const Slice* slice, size_t feature) {
  if (slice->steps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "plot_tree_steps: the tree splits on another predictor; give its value in fixed");
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, datamunge_text_of("plot_tree_partition: the tree splits on "));
  datamunge_text_append(&text, slice->tree.names[feature]);
  datamunge_text_append(&text, datamunge_text_of("; give its value in options.fixed"));
  char* message;
  DATAMUNGE_TRY(datamunge_text_take(&text, &message));
  const datamunge_status status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  datamunge_free(message);
  return status;
}

/** @brief Clips split children to the visible slice and follows other features at fixed values. */
static datamunge_status walk_slice(Slice* slice, size_t index, TreeBox box, size_t depth) {
  if (depth > slice->tree.count || index >= slice->tree.count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, slice->steps ? "plot_tree_steps: malformed tree"
        : "plot_tree_partition: tree has a cycle");
  const datamunge_stats_BinaryTreeNode* node = &slice->tree.nodes[index];
  if (node->leaf) return add_box(slice, box, index);
  const int horizontal = node->feature == slice->x_feature;
  if (!horizontal && (slice->steps || node->feature != slice->y_feature)) {
    if (!slice->fixed.data || node->feature >= slice->fixed.size)
      return missing_fixed(slice, node->feature);
    const double value = datamunge_cvec_f64_get(slice->fixed, node->feature);
    if (!isfinite(value)) return missing_fixed(slice, node->feature);
    return walk_slice(slice, value <= node->threshold ? node->left : node->right, box, depth + 1);
  }
  const double low = horizontal ? box.x0 : box.y0, high = horizontal ? box.x1 : box.y1;
  double cut = node->threshold;
  if (cut < low) cut = low;
  if (cut > high) cut = high;
  TreeBox left = box, right = box;
  if (horizontal) left.x1 = right.x0 = cut;
  else left.y1 = right.y0 = cut;
  if (cut > low) DATAMUNGE_TRY(walk_slice(slice, node->left, left, depth + 1));
  if (cut < high) DATAMUNGE_TRY(walk_slice(slice, node->right, right, depth + 1));
  return DATAMUNGE_OK;
}

/** @brief Finds first minimum and maximum, matching the original comparison order. */
static void extent(datamunge_cvec_f64 x, double* low, double* high) {
  *low = *high = datamunge_cvec_f64_get(x, 0);
  for (size_t i = 1; i < x.size; ++i) {
    const double value = datamunge_cvec_f64_get(x, i);
    if (value < *low) *low = value;
    if (value > *high) *high = value;
  }
}

/** @brief Writes a pair of borrowed point vectors as a native scatter layer. */
static datamunge_status plot_pairs(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    datamunge_plot_RGB color, double size) {
  if (x.stride == 1 && y.stride == 1)
    return datamunge_plot_points(plot, x.data, x.size, y.data, y.size, datamunge_text_of(""), color, size);
  double* points = datamunge_calloc(x.size, 2 * sizeof(*points));
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "tree plot: point allocation failed");
  double* py = points + x.size;
  for (size_t i = 0; i < x.size; ++i) {
    points[i] = datamunge_cvec_f64_get(x, i);
    py[i] = datamunge_cvec_f64_get(y, i);
  }
  const datamunge_status status =
      datamunge_plot_points(plot, points, x.size, py, x.size, datamunge_text_of(""), color, size);
  datamunge_free(points);
  return status;
}

/** @brief Plots a point layer for each observed class, retaining observation order within a class. */
static datamunge_status class_points(datamunge_plot_PlotBuilder* plot, datamunge_stats_TreePlotView tree,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 response) {
  const datamunge_plot_RGB* palette;
  const size_t colors = datamunge_plot_tree_diagram_palette(&palette);
  double* points = datamunge_calloc(x.size, 2 * sizeof(*points));
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tree_partition: point allocation failed");
  double* py = points + x.size;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t c = 0; c < tree.class_count && status == DATAMUNGE_OK; ++c) {
    size_t n = 0;
    for (size_t i = 0; i < x.size; ++i) {
      if ((size_t)datamunge_cvec_f64_get(response, i) != c) continue;
      points[n] = datamunge_cvec_f64_get(x, i);
      py[n++] = datamunge_cvec_f64_get(y, i);
    }
    if (n) status = datamunge_plot_points(plot, points, n, py, n, tree.classes[c], palette[c % colors], 4);
  }
  datamunge_free(points);
  return status;
}

/** @brief Writes the compact fixed-point display of a leaf estimate. */
static void short_number(datamunge_text_buffer* text, double value) {
  const double magnitude = fabs(value);
  append_fixed(text, value, magnitude >= 100 ? 0 : (magnitude >= 10 ? 1 : 2));
}

/** @brief Places the label at the candidate position farthest from observed points. */
static datamunge_status box_label(datamunge_plot_PlotBuilder* plot, datamunge_stats_TreePlotView tree,
    TreeBox box, TreeBox limits, datamunge_cvec_f64 x, datamunge_cvec_f64 y) {
  const double width = limits.x1 - limits.x0, height = limits.y1 - limits.y0;
  if (box.x1 - box.x0 < 0.07 * width || box.y1 - box.y0 < 0.06 * height) return DATAMUNGE_OK;
  double bx = 0.5 * (box.x0 + box.x1), by = 0.5 * (box.y0 + box.y1), best = -1;
  for (int i = 2; i <= 6; ++i)
    for (int j = 2; j <= 6; ++j) {
      const double cx = box.x0 + (box.x1 - box.x0) * i / 8.0, cy = box.y0 + (box.y1 - box.y0) * j / 8.0;
      if (tree.class_count && cx > limits.x0 + 0.7 * width && cy > limits.y0 + 0.78 * height) continue;
      double nearest = 1e300;
      for (size_t k = 0; k < x.size; ++k) {
        const double distance = hypot((datamunge_cvec_f64_get(x, k) - cx) / width,
            1.6 * (datamunge_cvec_f64_get(y, k) - cy) / height);
        if (distance < nearest) nearest = distance;
      }
      if (nearest > best + 1e-12) {
        best = nearest;
        bx = cx;
        by = cy;
      }
    }
  const double value = tree.nodes[box.leaf].value;
  const datamunge_plot_RGB ink = {17, 24, 39, 1};
  if (tree.class_count) {
    size_t index = 0;
    DATAMUNGE_TRY(class_index(tree, value, 1, &index));
    return datamunge_plot_text(plot, bx, by, tree.classes[index], ink, 12, 0.5);
  }
  datamunge_text_buffer text = {0};
  short_number(&text, value);
  datamunge_text label = {0};
  DATAMUNGE_TRY(take_text(&text, &label));
  const datamunge_status status = datamunge_plot_text(plot, bx, by, label, ink, 12, 0.5);
  datamunge_free((void*)label.data);
  return status;
}

/** @brief Counts samples whose first covering rectangle predicts a different class. */
static size_t errors_in_boxes(const Slice* slice, datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    datamunge_cvec_f64 response) {
  size_t wrong = 0;
  for (size_t i = 0; i < x.size; ++i) {
    const double px = datamunge_cvec_f64_get(x, i), py = datamunge_cvec_f64_get(y, i);
    for (size_t j = 0; j < slice->count; ++j) {
      const TreeBox box = slice->boxes[j];
      if (px >= box.x0 && px <= box.x1 && py >= box.y0 && py <= box.y1) {
        wrong += trunc(slice->tree.nodes[box.leaf].value) != datamunge_cvec_f64_get(response, i);
        break;
      }
    }
  }
  return wrong;
}

/** @brief Writes the partition subtitle and explicit axis labels and limits. */
static datamunge_status partition_axes(datamunge_plot_PlotBuilder* plot, const Slice* slice,
    const datamunge_stats_TreePartitionOptions* options, TreeBox limits, double low, double high,
    size_t wrong, size_t observations) {
  datamunge_text_buffer text = {0};
  datamunge_text_appendf(&text, "%zu leaves; ", slice->count);
  if (slice->tree.class_count) {
    datamunge_text_appendf(&text, "%zu of %zu points in a rectangle of another class", wrong, observations);
  } else {
    datamunge_text_append(&text, options->response_label);
    datamunge_text_append(&text, datamunge_text_of(" from "));
    short_number(&text, low);
    datamunge_text_append(&text, datamunge_text_of(" to "));
    short_number(&text, high);
    datamunge_text_append(&text, datamunge_text_of("; darker: larger"));
  }
  datamunge_text subtitle = {0};
  DATAMUNGE_TRY(take_text(&text, &subtitle));
  const datamunge_status status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, subtitle);
  datamunge_free((void*)subtitle.data);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE,
      options->title.size ? options->title : datamunge_text_of("Tree partition")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, slice->tree.names[options->x_feature]));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, slice->tree.names[options->y_feature]));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, limits.x0, limits.x1));
  return datamunge_plot_PlotSettings_set_y_limits(settings, limits.y0, limits.y1);
}

/** @brief Draws leaf fills, their outlines, observed points and fitted labels, in that order. */
static datamunge_status draw_partition(datamunge_plot_PlotBuilder* plot, const Slice* slice,
    const datamunge_stats_TreePartitionOptions* options, TreeBox limits,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 response) {
  const datamunge_stats_TreePlotView tree = slice->tree;
  double low = 1e300, high = -1e300;
  for (size_t i = 0; i < slice->count; ++i) {
    const double value = tree.nodes[slice->boxes[i].leaf].value;
    if (value < low) low = value;
    if (value > high) high = value;
  }
  const datamunge_plot_RGB* palette;
  const size_t colors = datamunge_plot_tree_diagram_palette(&palette);
  for (size_t i = 0; i < slice->count; ++i) {
    const TreeBox b = slice->boxes[i];
    const double value = tree.nodes[b.leaf].value;
    datamunge_plot_RGB fill;
    if (tree.class_count) {
      size_t index = 0;
      DATAMUNGE_TRY(numeric_index(value, &index));
      /* The original palette wraps the raw class value, independently of label count. */
      fill = datamunge_plot_tint(palette[index % colors], 0.72);
    } else {
      const double intensity = high > low ? (value - low) / (high - low) : 0.5;
      fill = datamunge_plot_tint((datamunge_plot_RGB){37, 99, 235, 1}, 0.92 - 0.62 * intensity);
    }
    const double px[] = {b.x0, b.x1, b.x1, b.x0}, py[] = {b.y0, b.y0, b.y1, b.y1};
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, px, 4, py, 4, fill, true));
  }
  for (size_t i = 0; i < slice->count; ++i) {
    const TreeBox b = slice->boxes[i];
    const double px[] = {b.x0, b.x1, b.x1, b.x0, b.x0}, py[] = {b.y0, b.y0, b.y1, b.y1, b.y0};
    DATAMUNGE_TRY(datamunge_plot_line(plot, px, 5, py, 5, datamunge_text_of(""),
        (datamunge_plot_RGB){71, 85, 105, 1}, 1.0));
  }
  size_t wrong = 0;
  if (tree.class_count) {
    DATAMUNGE_TRY(class_points(plot, tree, x, y, response));
    wrong = errors_in_boxes(slice, x, y, response);
  } else DATAMUNGE_TRY(plot_pairs(plot, x, y, (datamunge_plot_RGB){51, 65, 85, 0.55}, 3.2));
  for (size_t i = 0; i < slice->count; ++i) DATAMUNGE_TRY(box_label(plot, tree, slice->boxes[i], limits, x, y));
  return partition_axes(plot, slice, options, limits, low, high, wrong, x.size);
}

datamunge_status datamunge_stats_plot_tree_partition(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_TreePlotView tree, datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 response,
    const datamunge_stats_TreePartitionOptions* options) {
  DATAMUNGE_TRY(check_tree(tree));
  const datamunge_stats_TreePartitionOptions defaults = {.y_feature = 1, .response_label = {"prediction", 10}};
  if (!options) options = &defaults;
  if (options->x_feature >= tree.feature_count || options->y_feature >= tree.feature_count ||
      options->x_feature == options->y_feature)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_partition: need two distinct plotted predictors");
  if (!x.size || x.size != y.size || x.size != response.size || !x.data || !y.data || !response.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_partition: x, y and response must have the same non-zero length");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_partition: missing plot");
  if (tree.class_count)
    for (size_t i = 0; i < response.size; ++i) {
      const double value = datamunge_cvec_f64_get(response, i);
      if (!(value >= 0) || value >= (double)tree.class_count || value != floor(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_partition: class index out of range");
    }

  TreeBox limits = {0};
  extent(x, &limits.x0, &limits.x1);
  extent(y, &limits.y0, &limits.y1);
  const double dx = limits.x1 - limits.x0, dy = limits.y1 - limits.y0;
  const double px = 0.05 * (dx < 1e-9 ? 1e-9 : dx), py = 0.05 * (dy < 1e-9 ? 1e-9 : dy);
  limits.x0 -= px;
  limits.x1 += px;
  limits.y0 -= py;
  limits.y1 += py;
  if (tree.class_count) limits.y1 += 0.22 * (limits.y1 - limits.y0);
  Slice slice = {.tree = tree, .fixed = options->fixed, .x_feature = options->x_feature, .y_feature = options->y_feature};
  datamunge_status status = walk_slice(&slice, 0, limits, 0);
  if (status == DATAMUNGE_OK) status = draw_partition(plot, &slice, options, limits, x, y, response);
  datamunge_free(slice.boxes);
  return status;
}

/** @brief Sortable interval, ordered by left bound, right bound, then prediction. */
typedef struct Step {
  double left;  /**< Left horizontal limit. */
  double right; /**< Right horizontal limit. */
  double value; /**< Height of the step. */
} Step;

/** @brief Compares two step intervals lexicographically. */
static int compare_steps(const void* first, const void* second) {
  const Step* a = first;
  const Step* b = second;
  if (a->left != b->left) return (a->left > b->left) - (a->left < b->left);
  if (a->right != b->right) return (a->right > b->right) - (a->right < b->right);
  return (a->value > b->value) - (a->value < b->value);
}

/** @brief Draws one sequence of steps and appends the corresponding subtitle. */
static datamunge_status draw_steps(datamunge_plot_PlotBuilder* plot, const Slice* slice, datamunge_text label,
    datamunge_plot_RGB color, int single, datamunge_text_buffer* subtitle) {
  if (!slice->count)
    return datamunge_plot_line(plot, NULL, 0, NULL, 0, label, color, 2.4);
  Step* steps = datamunge_calloc(slice->count, sizeof(*steps));
  double* points = datamunge_calloc(slice->count, 4 * sizeof(*points));
  if (!steps || !points) {
    datamunge_free(points);
    datamunge_free(steps);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_tree_steps: point allocation failed");
  }
  for (size_t j = 0; j < slice->count; ++j) {
    const TreeBox b = slice->boxes[j];
    steps[j] = (Step){b.x0, b.x1, slice->tree.nodes[b.leaf].value};
  }
  qsort(steps, slice->count, sizeof(*steps), compare_steps);
  const size_t points_count = 2 * slice->count;
  double* py = points + points_count;
  for (size_t j = 0; j < slice->count; ++j) {
    points[2 * j] = steps[j].left;
    points[2 * j + 1] = steps[j].right;
    py[2 * j] = py[2 * j + 1] = steps[j].value;
  }
  const datamunge_status status = datamunge_plot_line(plot, points, points_count, py, points_count, label, color, 2.4);
  if (status == DATAMUNGE_OK) {
    datamunge_text_append(subtitle, label);
    datamunge_text_appendf(subtitle, ": %zu steps", slice->count);
    if (single && slice->count > 1 && slice->count <= 4) {
      datamunge_text_append(subtitle, datamunge_text_of(slice->count == 2 ? ", jump at " : ", jumps at "));
      const int previous = fegetround();
      const int changed = previous >= 0 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
      for (size_t j = 1; j < slice->count; ++j) datamunge_text_appendf(subtitle, "%s%.4g", j == 1 ? "" : ", ", steps[j].left);
      if (changed) (void)fesetround(previous);
    }
  }
  datamunge_free(points);
  datamunge_free(steps);
  return status;
}

/** @brief Slices all requested trees and adds their step layers in legend order. */
static datamunge_status step_layers(datamunge_plot_PlotBuilder* plot, const datamunge_stats_TreePlotView* trees,
    size_t count, const datamunge_text* labels, size_t feature, datamunge_cvec_f64 fixed, TreeBox limits,
    datamunge_text_buffer* subtitle) {
  static const datamunge_plot_RGB colors[] = {
      {37, 99, 235, 1}, {220, 38, 38, 1}, {22, 163, 74, 1}, {217, 119, 6, 1}, {124, 58, 237, 1}, {8, 145, 178, 1}};
  for (size_t i = 0; i < count; ++i) {
    if (!trees[i].count || !trees[i].nodes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_steps: empty tree");
    Slice slice = {.tree = trees[i], .fixed = fixed, .x_feature = feature, .steps = 1};
    datamunge_status status = walk_slice(&slice, 0, limits, 0);
    if (status == DATAMUNGE_OK) {
      if (i) datamunge_text_append(subtitle, datamunge_text_of("; "));
      status = draw_steps(plot, &slice, labels[i], colors[i % (sizeof(colors) / sizeof(colors[0]))], count == 1, subtitle);
    }
    datamunge_free(slice.boxes);
    DATAMUNGE_TRY(status);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_tree_steps(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_TreePlotView* trees, size_t count, const datamunge_text* labels, size_t feature,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 fixed, datamunge_text x_label, datamunge_text y_label) {
  if (!trees || !count || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_steps: need one label per tree");
  if (!x.size || x.size != y.size || !x.data || !y.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_steps: x and y must have the same non-zero length");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tree_steps: missing plot");
  TreeBox limits = {0};
  extent(x, &limits.x0, &limits.x1);
  const double width = limits.x1 - limits.x0;
  const double pad = 0.03 * (width < 1e-9 ? 1e-9 : width);
  limits.x0 -= pad;
  limits.x1 += pad;
  DATAMUNGE_TRY(plot_pairs(plot, x, y, (datamunge_plot_RGB){100, 116, 139, 0.55}, 3.2));
  datamunge_text_buffer text = {0};
  datamunge_text subtitle = {0};
  datamunge_status status = step_layers(plot, trees, count, labels, feature, fixed, limits, &text);
  if (status == DATAMUNGE_OK) status = take_text(&text, &subtitle);
  datamunge_text_buffer_free(&text);
  if (status == DATAMUNGE_OK) status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, subtitle);
  datamunge_free((void*)subtitle.data);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Regression tree as a step function")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y_label));
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), limits.x0, limits.x1);
}
