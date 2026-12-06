/** @file iterative_deepening_analysis.c
 *  @brief Complete IDDFS tree controls and chronological diagrams of actual passes. */
#include <datamunge/algorithms/iterative_deepening_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_DeepeningPass Pass;
typedef datamunge_algorithms_DeepeningTree Tree;

/** @brief Count the entire tree before allocating any edges. */
static datamunge_status count_tree(size_t branching, size_t depth, size_t cap, size_t* out) {
  if (!branching)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS positive branching required");
  size_t count = 1;
  if (branching == 1) {
    if (depth == SIZE_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS tree count");
    count = depth + 1;
  } else {
    size_t level = 1;
    for (size_t d = 0; d < depth; ++d) {
      if (level > SIZE_MAX / branching)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS tree level count");
      level *= branching;
      if (count > SIZE_MAX - level)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS tree total count");
      count += level;
      if (cap && count > cap)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS complete tree cap");
    }
  }
  if (cap && count > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS complete tree cap");
  *out = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_deepening_tree(
    size_t branching,
    size_t depth,
    size_t max_vertices,
    Tree*  out) {
  size_t count = 0;
  DATAMUNGE_TRY(count_tree(branching, depth, max_vertices, &count));
  if (count - 1 > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS tree edge capacity");
  Tree tree = {.n = count, .goal = count - 1, .depth = depth};
  if (count > 1) {
    tree.edges = datamunge_alloc((count - 1) * 2 * sizeof *tree.edges);
    if (!tree.edges)
      return DATAMUNGE_NO_MEMORY;
    for (size_t child = 1; child < count; ++child) {
      const size_t index    = 2 * (child - 1);
      tree.edges[index]     = (child - 1) / branching;
      tree.edges[index + 1] = child;
    }
  }
  *out = tree;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DeepeningTree_free(Tree* tree) {
  if (tree) {
    datamunge_free(tree->edges);
    *tree = (Tree){0};
  }
}

/** @brief Check complete display admission and actual pass/result consistency. */
static datamunge_status validate(
    const Pass* passes,
    size_t      count,
    size_t      expanded,
    bool        found,
    size_t      path_count,
    size_t      cap) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS empty pass diagram");
  if (cap && count > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS complete pass display cap");
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    const Pass p = passes[i];
    if (p.limit != i || !p.entered || !p.maximum_stack || p.cutoffs > p.entered ||
        p.cycle_skips > p.edges_examined || (p.found && i + 1 != count))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS inconsistent pass diagram");
    if (total > SIZE_MAX - p.entered)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS diagram entry count");
    total += p.entered;
  }
  if (total != expanded || passes[count - 1].found != found || found != (path_count != 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS inconsistent result diagram");
  return DATAMUNGE_OK;
}

/** @brief Build exact pass labels and link successive pass boxes. */
static datamunge_status draw(const Pass* passes, size_t count, datamunge_plot_Diagram* diagram) {
  char previous[sizeof(size_t) * CHAR_BIT + 1] = "";
  for (size_t i = 0; i < count; ++i) {
    const Pass p = passes[i];
    char       id[sizeof(size_t) * CHAR_BIT + 1], label[3 * sizeof(size_t) * CHAR_BIT + 50];
    if (datamunge_text_snprintf(id, sizeof id, "%zu", i) < 0 ||
        datamunge_text_snprintf(
            label,
            sizeof label,
            "limit %zu\nentries %zu\ncutoffs %zu\n%s",
            p.limit,
            p.entered,
            p.cutoffs,
            p.found ? "goal found" : "no goal") < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "IDDFS diagram label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of(id),
        (datamunge_plot_DiagramPoint){6. * (double)i, 0},
        datamunge_text_of(label),
        NULL));
    if (i)
      DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
          diagram,
          datamunge_text_of(previous),
          datamunge_text_of(id),
          datamunge_text_n("", 0),
          NULL));
    memcpy(previous, id, strlen(id) + 1);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_deepening_pass_diagram(
    const Pass*              passes,
    size_t                   count,
    size_t                   expanded,
    bool                     found,
    size_t                   path_count,
    size_t                   max_passes,
    datamunge_plot_Diagram** out) {
  DATAMUNGE_TRY(validate(passes, count, expanded, found, path_count, max_passes));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw(passes, count, diagram);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
