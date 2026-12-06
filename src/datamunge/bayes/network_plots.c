/** @file network_plots.c
 *  @brief Node-table diagrams and exact marginal comparison plots.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/network_plots.h>

#include "../stats/detail/model_plot_helpers.h"

#include <fenv.h>
#include <stdio.h>

/** @brief Numeric identifier storage including a terminator. */
enum {
  INDEX_TEXT_SIZE = 3 * sizeof(size_t) + 1 /**< Maximum bytes needed for a decimal size_t and its terminator. */
};

/** @brief Reports an allocation failure in figure scratch storage. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Bayesian network plot: out of memory");
}

/** @brief Reports a node or state count too large for figure scratch storage. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Bayesian network plot: too many nodes or states");
}

/** @brief Number of states of a node in the native table. */
static size_t cardinality(const datamunge_bayes_DiscreteBayesianNetwork* network, size_t node) {
  size_t count = 0;
  datamunge_bayes_DiscreteBayesianNetwork_table(network, node, &count);
  return count;
}

/** @brief Tests whether every nonempty label has a byte buffer. */
static bool has_labels(const datamunge_text* names, size_t count) {
  if (count && !names) return false;
  for (size_t i = 0; i < count; ++i)
    if (names[i].size && !names[i].data) return false;
  return true;
}

/** @brief Validates optional state labels in node order, retaining the existing error messages. */
static datamunge_status check_states(const datamunge_bayes_DiscreteBayesianNetwork* network, size_t nodes,
    const datamunge_bayes_StateNames* lists, size_t count, const char* who) {
  if (!count) return DATAMUNGE_OK;
  if (count != nodes || !lists)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one list of state names per node", who);
  for (size_t i = 0; i < count; ++i)
    if (lists[i].count != cardinality(network, i) || !has_labels(lists[i].names, lists[i].count))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one name per state", who);
  return DATAMUNGE_OK;
}

/** @brief Formats a node or state index as a decimal integer. */
static datamunge_text index_text(size_t index, char out[INDEX_TEXT_SIZE]) {
  const int n = snprintf(out, INDEX_TEXT_SIZE, "%zu", index);
  return n >= 0 && n < INDEX_TEXT_SIZE ? datamunge_text_n(out, (size_t)n) : datamunge_text_of("");
}

/** @brief Appends a string literal or other zero-terminated text. */
static void append(datamunge_text_buffer* out, const char* text) {
  datamunge_text_append(out, datamunge_text_of(text));
}

/** @brief Appends a supplied state name or its numeric index. */
static void append_state(datamunge_text_buffer* out, const datamunge_bayes_StateNames* labels,
                         size_t node, size_t state) {
  char index[INDEX_TEXT_SIZE];
  datamunge_text_append(out, labels ? labels[node].names[state] : index_text(state, index));
}

/** @brief Formats a probability like the C++ fixed format, using round-to-nearest and a decimal point. */
static datamunge_text probability_text(double p, int digits, char out[32]) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int n = datamunge_text_snprintf(out, 32, "%.*f", digits, p);
  if (restore) (void)fesetround(rounding);
  return n >= 0 && n < 32 ? datamunge_text_n(out, (size_t)n) : datamunge_text_of(NULL);
}

/** @brief Builds the multiline label with header and table rows for one vertex. */
static datamunge_status diagram_label(datamunge_text_buffer* label, size_t v, datamunge_cvec_sz parents,
    datamunge_cvec_f64 table, const size_t* counts, size_t* states, const datamunge_text* names,
    const datamunge_bayes_StateNames* labels, int digits) {
  datamunge_text_append(label, names[v]);
  append(label, "\n");
  for (size_t s = 0; s < counts[v]; ++s) {
    append(label, s ? "  P(=" : "P(=");
    append_state(label, labels, v, s);
    append(label, ")");
  }
  for (size_t r = 0; r < table.size / counts[v]; ++r) {
    append(label, "\n");
    size_t rem = r;
    for (size_t k = parents.size; k > 0; --k) {
      const size_t p = datamunge_cvec_sz_get(parents, k - 1);
      states[k - 1] = rem % counts[p];
      rem /= counts[p];
    }
    for (size_t k = 0; k < parents.size; ++k) {
      const size_t p = datamunge_cvec_sz_get(parents, k);
      if (k) append(label, ", ");
      datamunge_text_append(label, names[p]);
      append(label, "=");
      append_state(label, labels, p, states[k]);
    }
    if (parents.size) append(label, ": ");
    for (size_t s = 0; s < counts[v]; ++s) {
      if (s) append(label, "  ");
      char number[32];
      const datamunge_text text = probability_text(datamunge_cvec_f64_get(table, r * counts[v] + s), digits, number);
      if (!text.data) return no_memory();
      datamunge_text_append(label, text);
    }
    if (label->failed) return no_memory();
  }
  return label->failed ? no_memory() : DATAMUNGE_OK;
}

/** @brief Adds all boxes before adding the arrows that connect them. */
static datamunge_status diagram_items(datamunge_plot_Diagram* diagram, const datamunge_causal_DAG* graph,
    const datamunge_bayes_DiscreteBayesianNetwork* network, size_t nodes, const datamunge_plot_DiagramPoint* positions,
    const datamunge_text* names, const datamunge_bayes_StateNames* labels, int digits, size_t* counts, size_t* states) {
  for (size_t v = 0; v < nodes; ++v) counts[v] = cardinality(network, v);
  datamunge_text_buffer label = {0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t v = 0; v < nodes && status == DATAMUNGE_OK; ++v) {
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, v);
    const datamunge_cvec_f64 table = datamunge_bayes_DiscreteBayesianNetwork_table(network, v, NULL);
    label.size = 0;
    status = diagram_label(&label, v, parents, table, counts, states, names, labels, digits);
    if (status != DATAMUNGE_OK) break;
    datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
    style.width = 4.6;
    style.font_size = 15;
    if (!parents.size) style.fill = (datamunge_plot_RGB){240, 253, 244, 1};
    char id[INDEX_TEXT_SIZE];
    status = datamunge_plot_Diagram_node(diagram, index_text(v, id), positions[v],
        datamunge_text_n(label.data, label.size), &style);
  }
  datamunge_text_buffer_free(&label);
  if (status != DATAMUNGE_OK) return status;
  for (size_t v = 0; v < nodes; ++v) {
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, v);
    char to[INDEX_TEXT_SIZE];
    const datamunge_text target = index_text(v, to);
    for (size_t k = 0; k < parents.size; ++k) {
      char from[INDEX_TEXT_SIZE];
      DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, index_text(datamunge_cvec_sz_get(parents, k), from),
          target, datamunge_text_of(""), NULL));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_network_diagram(const datamunge_bayes_DiscreteBayesianNetwork* network,
    const datamunge_plot_DiagramPoint* positions, size_t position_count, const datamunge_text* names, size_t name_count,
    const datamunge_bayes_StateNames* state_names, size_t state_name_count, int digits, datamunge_plot_Diagram** out) {
  const datamunge_causal_DAG* graph = datamunge_bayes_DiscreteBayesianNetwork_graph(network);
  const size_t nodes = datamunge_causal_DAG_size(graph);
  if (position_count != nodes || name_count != nodes || (nodes && !positions) || !has_labels(names, nodes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_diagram: one position and name per node");
  DATAMUNGE_TRY(check_states(network, nodes, state_names, state_name_count, "network_diagram"));
  if (digits < 0 || digits > 6)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_diagram: digits must be in [0, 6]");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_diagram: missing output");
  if (nodes > SIZE_MAX / (2 * sizeof(size_t))) return too_large();
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  datamunge_status status = DATAMUNGE_OK;
  if (nodes) {
    size_t* work = datamunge_alloc(2 * nodes * sizeof *work);
    status = work ? diagram_items(diagram, graph, network, nodes, positions, names,
        state_name_count ? state_names : NULL, digits, work, work + nodes) : no_memory();
    datamunge_free(work);
  }
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Input assignments grouped for internal use. */
typedef struct Conditions {
  const datamunge_bayes_DiscreteAssignment* evidence;     /**< Observed states. */
  size_t evidence_count;                                 /**< Count of observed states. */
  const datamunge_bayes_DiscreteAssignment* intervention; /**< Assigned mechanisms. */
  size_t intervention_count;                             /**< Count of assigned mechanisms. */
} Conditions;

/** @brief Coordinates, probabilities and backing text for all state rows. */
typedef struct MarginalRows {
  double* zero;                    /**< Bar starts at zero. */
  double* y_prior;                 /**< Prior bar row positions. */
  double* prior;                   /**< Prior bar endpoints. */
  double* y_post;                  /**< Updated bar row positions. */
  double* post;                    /**< Updated bar endpoints. */
  datamunge_text* labels;          /**< Tick views in ascending y order. */
  size_t* offsets;                 /**< Tick string offsets into the growable text buffer. */
  datamunge_text_buffer storage;   /**< Text of all tick labels. */
} MarginalRows;

/** @brief Validates each assignment through native inference and writes one node's bar rows. */
static datamunge_status marginal_rows(MarginalRows* rows, const datamunge_bayes_DiscreteBayesianNetwork* network,
    size_t node, size_t count, size_t total, size_t* row, datamunge_text name,
    const datamunge_bayes_StateNames* labels, const Conditions* conditions) {
  /** @brief Original enumeration limit used by both marginal queries for each node. */
  const size_t budget = 1000000;
  double* prior = NULL;
  double* updated = NULL;
  DATAMUNGE_TRY(datamunge_bayes_DiscreteBayesianNetwork_marginal(network, node, NULL, 0, NULL, 0, budget, &prior));
  datamunge_status status = DATAMUNGE_OK;
  if (conditions->evidence_count || conditions->intervention_count)
    status = datamunge_bayes_DiscreteBayesianNetwork_marginal(network, node, conditions->evidence,
        conditions->evidence_count, conditions->intervention, conditions->intervention_count, budget, &updated);
  if (status == DATAMUNGE_OK) {
    const double* post = updated ? updated : prior;
    for (size_t s = 0; s < count; ++s) {
      --*row;
      const size_t i = total - 1 - *row;
      const double y = (double)*row;
      rows->offsets[*row] = rows->storage.size;
      datamunge_text_append(&rows->storage, name);
      append(&rows->storage, " = ");
      append_state(&rows->storage, labels, node, s);
      rows->labels[*row].size = rows->storage.size - rows->offsets[*row];
      rows->y_prior[i] = y + 0.18;
      rows->y_post[i] = y - 0.18;
      rows->prior[i] = prior[s];
      rows->post[i] = post[s];
    }
    if (rows->storage.failed) status = no_memory();
  }
  datamunge_free(updated);
  datamunge_free(prior);
  return status;
}

/** @brief Writes the assignments in caller order. Inference has already validated their indices. */
static void append_assignments(datamunge_text_buffer* text, const datamunge_bayes_DiscreteAssignment* values,
    size_t count, const datamunge_text* names, const datamunge_bayes_StateNames* labels) {
  for (size_t i = 0; i < count; ++i) {
    if (i) append(text, ", ");
    datamunge_text_append(text, names[values[i].node]);
    append(text, " = ");
    append_state(text, labels, values[i].node, values[i].state);
  }
}

/** @brief Labels the plot and applies its fixed probability domain. */
static datamunge_status marginal_captions(datamunge_plot_PlotBuilder* plot, size_t total,
    const Conditions* conditions, const datamunge_text* names, const datamunge_bayes_StateNames* labels) {
  datamunge_text_buffer subtitle = {0};
  append(&subtitle, "grey: no evidence; blue: ");
  if (conditions->evidence_count) {
    append(&subtitle, "given ");
    append_assignments(&subtitle, conditions->evidence, conditions->evidence_count, names, labels);
  }
  if (conditions->intervention_count) {
    append(&subtitle, conditions->evidence_count ? "; setting " : "setting ");
    append_assignments(&subtitle, conditions->intervention, conditions->intervention_count, names, labels);
  }
  if (!conditions->evidence_count && !conditions->intervention_count) append(&subtitle, "no evidence");
  datamunge_status status = subtitle.failed ? no_memory()
      : datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Marginal distributions"));
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(subtitle.data, subtitle.size));
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Probability")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1.12));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -0.7, (double)total + 0.2);
}

/** @brief Draws ordered bar layers, probability annotations and node separators. */
static datamunge_status draw_marginals(datamunge_plot_PlotBuilder* plot, const MarginalRows* rows, size_t total,
    size_t nodes, const datamunge_bayes_DiscreteBayesianNetwork* network) {
  DATAMUNGE_TRY(datamunge_plot_segments(plot, rows->zero, total, rows->y_prior, total,
      rows->prior, total, rows->y_prior, total, (datamunge_plot_RGB){156, 163, 175, 1}, 9));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, rows->zero, total, rows->y_post, total,
      rows->post, total, rows->y_post, total, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 9));
  for (size_t k = 0; k < total; ++k) {
    char number[32];
    const datamunge_text label = probability_text(rows->post[k], 2, number);
    if (!label.data) return no_memory();
    DATAMUNGE_TRY(datamunge_plot_text(plot, rows->post[k] + 0.03, rows->y_post[k], label,
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 11, 0.5));
  }
  size_t row = total;
  for (size_t v = 1; v < nodes; ++v) {
    row -= cardinality(network, v - 1);
    DATAMUNGE_TRY(datamunge_plot_abline(plot, (double)row - 0.5, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT, 1));
  }
  for (size_t k = 0; k < total; ++k) rows->labels[k].data = rows->storage.data + rows->offsets[k];
  return datamunge_plot_y_tick_labels(plot, rows->labels, total);
}

datamunge_status datamunge_bayes_plot_network_marginals(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_DiscreteBayesianNetwork* network, const datamunge_text* names, size_t name_count,
    const datamunge_bayes_DiscreteAssignment* evidence, size_t evidence_count,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count,
    const datamunge_bayes_StateNames* state_names, size_t state_name_count) {
  const size_t nodes = datamunge_causal_DAG_size(datamunge_bayes_DiscreteBayesianNetwork_graph(network));
  if (name_count != nodes || !has_labels(names, nodes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_marginals: one name per node");
  DATAMUNGE_TRY(check_states(network, nodes, state_names, state_name_count, "plot_network_marginals"));
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_network_marginals: missing plot builder");
  size_t total = 0;
  for (size_t v = 0; v < nodes; ++v) {
    const size_t count = cardinality(network, v);
    if (count > SIZE_MAX - total) return too_large();
    total += count;
  }
  if (!total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::segments: must not be empty");
  if (total > SIZE_MAX / (5 * sizeof(double)) || total > SIZE_MAX / sizeof(datamunge_text)
      || total > SIZE_MAX / sizeof(size_t)) return too_large();
  double* values = datamunge_calloc(total, 5 * sizeof *values);
  datamunge_text* labels = datamunge_calloc(total, sizeof *labels);
  size_t* offsets = datamunge_calloc(total, sizeof *offsets);
  datamunge_status status = DATAMUNGE_OK;
  if (!values || !labels || !offsets) {
    status = no_memory();
    goto done;
  }
  MarginalRows rows = {values, values + total, values + 2 * total, values + 3 * total, values + 4 * total,
                       labels, offsets, {0}};
  const Conditions conditions = {evidence, evidence_count, intervention, intervention_count};
  const datamunge_bayes_StateNames* state_labels = state_name_count ? state_names : NULL;
  size_t row = total;
  for (size_t v = 0; v < nodes && status == DATAMUNGE_OK; ++v)
    status = marginal_rows(&rows, network, v, cardinality(network, v), total, &row, names[v], state_labels, &conditions);
  if (status == DATAMUNGE_OK) status = draw_marginals(plot, &rows, total, nodes, network);
  if (status == DATAMUNGE_OK) status = marginal_captions(plot, total, &conditions, names, state_labels);
  datamunge_text_buffer_free(&rows.storage);
done:
  datamunge_free(offsets);
  datamunge_free(labels);
  datamunge_free(values);
  return status;
}
