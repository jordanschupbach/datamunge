/** @file discrete_network.c
 *  @brief Shared implementation of categorical Bayesian networks and exact inference.
 */
#include <datamunge/bayes/discrete_network.h>
#include <datamunge/base/alloc.h>

#include "../random/random_impl.h"

#include <math.h>

/** @brief Conditional probabilities and row dimensions for one vertex. */
typedef struct DiscreteNode {
  size_t states;         /**< Number of child states per probability row. */
  size_t size;           /**< Total table length including every parent configuration. */
  double* probabilities; /**< Owned flat conditional probability table. */
  datamunge_cvec_sz parents; /**< Borrowed sorted parents from the owned graph. */
} DiscreteNode;

/** @brief Owned immutable network data. */
struct datamunge_bayes_DiscreteBayesianNetwork {
  datamunge_causal_DAG* graph; /**< Owned structure. */
  DiscreteNode* nodes;         /**< Tables in vertex order. */
  size_t size;                 /**< Number of vertices. */
};

/** @brief Records a failure to allocate model or query storage. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Discrete network: out of memory");
}

/** @brief Records a joint size or inference budget overflow. */
static datamunge_status size_error(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Discrete network size or inference budget exceeded");
}

/** @brief Allocates an array, keeping zero-element scratch allocations valid. */
static void* array(size_t n, size_t element) {
  return n <= SIZE_MAX / element ? datamunge_alloc((n ? n : 1) * element) : NULL;
}

/** @brief Checks that every vertex has a positive state count. */
static datamunge_status check_cardinalities(size_t n, datamunge_cvec_sz counts) {
  if (counts.size == n && (!n || counts.data)) {
    size_t node = 0;
    while (node < n && datamunge_cvec_sz_get(counts, node)) ++node;
    if (node == n) return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete network needs one positive cardinality per node");
}

/** @brief Validates complete observations, including strided input. */
static datamunge_status check_cases(datamunge_cmat_sz data, datamunge_cvec_sz counts) {
  datamunge_status status = check_cardinalities(data.cols, counts);
  if (status != DATAMUNGE_OK) return status;
  if (!data.cols || !data.rows) return DATAMUNGE_OK;
  if (data.data) {
    for (size_t r = 0; r < data.rows; ++r)
      for (size_t j = 0; j < data.cols; ++j)
        if (datamunge_cmat_sz_get(data, r, j) >= datamunge_cvec_sz_get(counts, j))
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete state exceeds its cardinality");
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete observations need a data buffer");
}

/** @brief Copies an immutable graph through its sorted parent views. */
static datamunge_status copy_graph(const datamunge_causal_DAG* graph, datamunge_causal_DAG** out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (!n) return DATAMUNGE_OK;
  size_t count = 0;
  for (size_t node = 0; node < n; ++node) count += datamunge_causal_DAG_parents(graph, node).size;
  datamunge_causal_DagEdge* edges = array(count, sizeof *edges);
  if (!edges) return no_memory();
  size_t k = 0;
  for (size_t node = 0; node < n; ++node) {
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, node);
    for (size_t p = 0; p < parents.size; ++p)
      edges[k++] = (datamunge_causal_DagEdge){datamunge_cvec_sz_get(parents, p), node};
  }
  const datamunge_status status = datamunge_causal_DAG_create(n, edges, count, out);
  datamunge_free(edges);
  return status;
}

/** @brief Takes ownership of the graph and caches parent views for row lookups. */
static void attach_graph(datamunge_bayes_DiscreteBayesianNetwork* model, datamunge_causal_DAG* graph) {
  model->graph = graph;
  for (size_t node = 0; node < model->size; ++node)
    model->nodes[node].parents = datamunge_causal_DAG_parents(graph, node);
}

/** @brief Creates an empty model cache with storage for each vertex record. */
static datamunge_status new_model(size_t n, datamunge_cvec_sz counts,
                                  datamunge_bayes_DiscreteBayesianNetwork** out) {
  if (n > SIZE_MAX / sizeof(DiscreteNode)) return size_error();
  datamunge_bayes_DiscreteBayesianNetwork* model = datamunge_calloc(1, sizeof *model);
  if (!model) return no_memory();
  if (n) {
    model->nodes = datamunge_calloc(n, sizeof *model->nodes);
    if (!model->nodes) {
      datamunge_free(model);
      return no_memory();
    }
    model->size = n;
    for (size_t node = 0; node < n; ++node) model->nodes[node].states = datamunge_cvec_sz_get(counts, node);
  }
  *out = model;
  return DATAMUNGE_OK;
}

/** @brief Calculates a table size, including the number of joint parent states. */
static datamunge_status table_size(const datamunge_causal_DAG* graph, const DiscreteNode* nodes,
                                   size_t node, size_t* size) {
  size_t length = nodes[node].states;
  const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, node);
  for (size_t p = 0; p < parents.size; ++p) {
    const size_t count = nodes[datamunge_cvec_sz_get(parents, p)].states;
    if (length > (size_t)PTRDIFF_MAX / sizeof(double) / count) return size_error();
    length *= count;
  }
  *size = length;
  return DATAMUNGE_OK;
}

/** @brief Traverses one conditional table row and retains validation and arithmetic order. */
static datamunge_status normalize(DiscreteNode* node) {
  for (size_t offset = 0; offset < node->size; offset += node->states) {
    double* row = node->probabilities + offset;
    double sum = 0.0;
    for (size_t j = 0; j < node->states; ++j) {
      const double p = row[j];
      if (!(p >= 0.0 && p <= 1.0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid conditional probability");
      sum += p;
    }
    if (fabs(sum - 1.0) > 1e-10)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Conditional probabilities must sum to one");
    for (size_t j = 0; j < node->states; ++j) row[j] /= sum;
  }
  return DATAMUNGE_OK;
}

void datamunge_bayes_DiscreteBayesianNetwork_free(datamunge_bayes_DiscreteBayesianNetwork* model) {
  if (!model) return;
  for (size_t node = 0; node < model->size; ++node) datamunge_free(model->nodes[node].probabilities);
  datamunge_free(model->nodes);
  datamunge_causal_DAG_free(model->graph);
  datamunge_free(model);
}

const datamunge_causal_DAG* datamunge_bayes_DiscreteBayesianNetwork_graph(
    const datamunge_bayes_DiscreteBayesianNetwork* model) {
  return model ? model->graph : NULL;
}

datamunge_cvec_f64 datamunge_bayes_DiscreteBayesianNetwork_table(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t node, size_t* cardinality) {
  const DiscreteNode* table = model && node < model->size ? model->nodes + node : NULL;
  if (cardinality) *cardinality = table ? table->states : 0;
  return table ? datamunge_cvec_f64_of(table->probabilities, table->size) : datamunge_cvec_f64_of(NULL, 0);
}

datamunge_status datamunge_bayes_DiscreteBayesianNetwork_create(const datamunge_causal_DAG* graph,
    datamunge_cvec_sz counts, const datamunge_cvec_f64* tables, size_t table_count,
    datamunge_bayes_DiscreteBayesianNetwork** out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  datamunge_status status = check_cardinalities(n, counts);
  if (status != DATAMUNGE_OK) return status;
  if (!out || table_count != n || (n && !tables))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete network needs one table per node");
  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
  status = new_model(n, counts, &model);
  if (status != DATAMUNGE_OK) return status;
  for (size_t node = 0; node < n && status == DATAMUNGE_OK; ++node) {
    DiscreteNode* table = model->nodes + node;
    status = table_size(graph, model->nodes, node, &table->size);
    if (status != DATAMUNGE_OK) break;
    if (tables[node].size != table->size || !tables[node].data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete network conditional table size mismatch");
      break;
    }
    if (table->size > (size_t)PTRDIFF_MAX / sizeof(double)) {
      status = size_error();
      break;
    }
    table->probabilities = array(table->size, sizeof *table->probabilities);
    if (!table->probabilities) {
      status = no_memory();
      break;
    }
    for (size_t j = 0; j < table->size; ++j) table->probabilities[j] = datamunge_cvec_f64_get(tables[node], j);
    status = normalize(table);
  }
  datamunge_causal_DAG* owned = NULL;
  if (status == DATAMUNGE_OK) status = copy_graph(graph, &owned);
  if (status != DATAMUNGE_OK) datamunge_bayes_DiscreteBayesianNetwork_free(model);
  else {
    attach_graph(model, owned);
    *out = model;
  }
  return status;
}

/** @brief Flattens mixed-radix parent states to a table row offset. */
static size_t row_offset(const DiscreteNode* nodes, datamunge_cvec_sz parents, size_t node,
                          datamunge_cvec_sz state) {
  size_t offset = 0;
  for (size_t p = 0; p < parents.size; ++p) {
    const size_t parent = datamunge_cvec_sz_get(parents, p);
    offset = offset * nodes[parent].states + datamunge_cvec_sz_get(state, parent);
  }
  return offset * nodes[node].states;
}

/** @brief Indexes sparse assignments with SIZE_MAX marking unfixed states. */
static datamunge_status assign_states(const datamunge_bayes_DiscreteBayesianNetwork* model,
    const datamunge_bayes_DiscreteAssignment* input, size_t count, size_t* assigned) {
  for (size_t i = 0; i < model->size; ++i) assigned[i] = SIZE_MAX;
  if (input || count == 0) {
    size_t i = 0;
    for (; i < count; ++i) {
      const size_t node = input[i].node, state = input[i].state;
      if (node >= model->size || assigned[node] != SIZE_MAX || state >= model->nodes[node].states) break;
      assigned[node] = state;
    }
    if (i == count) return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete assignments need distinct nodes and valid states");
}

/** @brief Adds probabilities in logarithmic space, including zero mass. */
static double log_add(double a, double b) {
  const double largest = a < b ? b : a;
  if (!isfinite(largest)) return largest;
  const double smallest = b < a ? b : a;
  return largest + log1p(exp(smallest - largest));
}

/** @brief Enumerates the joint assignments in the original mixed-radix traversal order. */
static datamunge_status enumerate(const datamunge_bayes_DiscreteBayesianNetwork* model, size_t query,
    const size_t* factors, size_t n_factors, const size_t* free_nodes, size_t n_free, size_t assignments,
    size_t* states, double* masses) {
  const size_t n = model->nodes[query].states;
  const datamunge_cvec_sz state = datamunge_cvec_sz_of(states, model->size);
  for (size_t j = 0; j < n; ++j) masses[j] = -INFINITY;
  for (size_t i = 0; i < assignments; ++i) {
    double mass = 0.0;
    for (size_t f = 0; f < n_factors; ++f) {
      const size_t node = factors[f];
      const DiscreteNode* table = model->nodes + node;
      const double p = table->probabilities[row_offset(model->nodes, table->parents, node, state) + states[node]];
      if (p == 0.0) {
        mass = -INFINITY;
        break;
      }
      mass += log(p);
    }
    masses[states[query]] = log_add(masses[states[query]], mass);
    for (size_t j = 0; j < n_free; ++j) {
      const size_t node = free_nodes[j];
      if (++states[node] < model->nodes[node].states) break;
      states[node] = 0;
    }
  }
  double total = -INFINITY;
  for (size_t j = 0; j < n; ++j) total = log_add(total, masses[j]);
  if (!isfinite(total)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Evidence has zero probability");
  for (size_t j = 0; j < n; ++j) masses[j] = exp(masses[j] - total);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_DiscreteBayesianNetwork_marginal(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t query,
    const datamunge_bayes_DiscreteAssignment* evidence, size_t evidence_count,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count,
    size_t max_assignments, double** out) {
  if (!model || query >= model->size || !max_assignments || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete inference needs a valid query and a positive budget");
  const size_t n = model->size;
  size_t* observed = array(n, 5 * sizeof *observed);
  bool* active = datamunge_calloc(n, sizeof *active);
  if (!observed || !active) {
    datamunge_free(observed);
    datamunge_free(active);
    return no_memory();
  }
  size_t* fixed = observed + n;
  size_t* states = fixed + n;
  size_t* factors = states + n;
  size_t* free_nodes = factors + n;
  datamunge_status status = assign_states(model, evidence, evidence_count, observed);
  if (status == DATAMUNGE_OK) status = assign_states(model, intervention, intervention_count, fixed);
  if (status != DATAMUNGE_OK) goto done;
  active[query] = true;
  for (size_t i = 0; i < evidence_count; ++i) {
    const size_t node = evidence[i].node;
    if (fixed[node] != SIZE_MAX && evidence[i].state != fixed[node]) {
      status = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Evidence contradicts intervention");
      goto done;
    }
    active[node] = true;
  }
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  for (size_t i = n; i > 0; --i) {
    const size_t node = datamunge_cvec_sz_get(order, i - 1);
    if (!active[node] || fixed[node] != SIZE_MAX) continue;
    const datamunge_cvec_sz parents = model->nodes[node].parents;
    for (size_t p = 0; p < parents.size; ++p) active[datamunge_cvec_sz_get(parents, p)] = true;
  }
  size_t assignments = 1, n_factors = 0, n_free = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t node = datamunge_cvec_sz_get(order, i);
    if (!active[node]) continue;
    if (fixed[node] != SIZE_MAX) {
      states[node] = fixed[node];
      continue;
    }
    factors[n_factors++] = node;
    if (observed[node] != SIZE_MAX) {
      states[node] = observed[node];
      continue;
    }
    const size_t count = model->nodes[node].states;
    if (assignments > max_assignments / count) {
      status = size_error();
      goto done;
    }
    assignments *= count;
    states[node] = 0;
    free_nodes[n_free++] = node;
  }
  double* masses = array(model->nodes[query].states, sizeof *masses);
  if (!masses) {
    status = no_memory();
    goto done;
  }
  status = enumerate(model, query, factors, n_factors, free_nodes, n_free, assignments, states, masses);
  if (status == DATAMUNGE_OK) *out = masses;
  else datamunge_free(masses);
done:
  datamunge_free(active);
  datamunge_free(observed);
  return status;
}

/** @brief Draws from a probability row using its normalized cumulative masses. */
static size_t categorical(datamunge_random_MersenneTwister64* rng, const double* probabilities, size_t n) {
  if (n == 1) return 0;
  double total = 0.0;
  for (size_t j = 0; j < n; ++j) total += probabilities[j];
  const double u = datamunge_random_uniform_full_word(datamunge_random_MersenneTwister64_next(rng));
  double cumulative = 0.0;
  for (size_t j = 0; j < n - 1; ++j) {
    cumulative += probabilities[j] / total;
    if (u <= cumulative) return j;
  }
  return n - 1;
}

datamunge_status datamunge_bayes_DiscreteBayesianNetwork_sample(
    const datamunge_bayes_DiscreteBayesianNetwork* model, size_t rows, uint64_t seed,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count, size_t** out) {
  if (!model || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Discrete sampling needs a network and output");
  const size_t n = model->size;
  size_t* fixed = array(n, sizeof *fixed);
  if (!fixed) return no_memory();
  datamunge_status status = assign_states(model, intervention, intervention_count, fixed);
  if (status != DATAMUNGE_OK) goto done;
  if (!n || !rows) {
    *out = NULL;
    goto done;
  }
  if (rows > (size_t)PTRDIFF_MAX / sizeof(size_t) / n) {
    status = size_error();
    goto done;
  }
  size_t* result = array(rows * n, sizeof *result);
  if (!result) {
    status = no_memory();
    goto done;
  }
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(model->graph);
  for (size_t i = 0; i < rows; ++i) {
    size_t* states = result + i * n;
    const datamunge_cvec_sz state = datamunge_cvec_sz_of(states, n);
    for (size_t j = 0; j < n; ++j) {
      const size_t node = datamunge_cvec_sz_get(order, j);
      if (fixed[node] != SIZE_MAX) {
        states[node] = fixed[node];
      } else {
        const DiscreteNode* table = model->nodes + node;
        const size_t offset = row_offset(model->nodes, table->parents, node, state);
        states[node] = categorical(&rng, table->probabilities + offset, table->states);
      }
    }
  }
  *out = result;
done:
  datamunge_free(fixed);
  return status;
}

/** @brief Fits all tables after validation, leaving structure ownership to the caller. */
static datamunge_status fit(const datamunge_causal_DAG* graph, datamunge_cvec_sz counts,
    datamunge_cmat_sz data, double alpha, datamunge_bayes_DiscreteBayesianNetwork** out) {
  const size_t n = data.cols;
  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
  datamunge_status status = new_model(n, counts, &model);
  if (status != DATAMUNGE_OK) return status;
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(graph);
  const double scale = alpha > 1.0 ? alpha : 1.0;
  const double prior = alpha / scale;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    const size_t node = datamunge_cvec_sz_get(order, i);
    DiscreteNode* table = model->nodes + node;
    status = table_size(graph, model->nodes, node, &table->size);
    if (status != DATAMUNGE_OK) break;
    if (table->size > (size_t)PTRDIFF_MAX / sizeof(double)) {
      status = size_error();
      break;
    }
    table->probabilities = datamunge_calloc(table->size, sizeof *table->probabilities);
    if (!table->probabilities) {
      status = no_memory();
      break;
    }
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, node);
    for (size_t r = 0; r < data.rows; ++r) {
      const datamunge_cvec_sz state = {data.data + (ptrdiff_t)r * data.row_stride, n, data.col_stride};
      const size_t offset = row_offset(model->nodes, parents, node, state);
      ++table->probabilities[offset + datamunge_cvec_sz_get(state, node)];
    }
    for (size_t offset = 0; offset < table->size; offset += table->states) {
      double* row = table->probabilities + offset;
      double sum = 0.0;
      for (size_t j = 0; j < table->states; ++j) sum += row[j];
      const double total = sum / scale + prior * (double)table->states;
      for (size_t j = 0; j < table->states; ++j) row[j] = (row[j] / scale + prior) / total;
    }
  }
  /* The former fit passed all fitted tables back through the constructor. */
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) status = normalize(model->nodes + i);
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_bayes_DiscreteBayesianNetwork_free(model);
  return status;
}

datamunge_status datamunge_bayes_fit_discrete_network(const datamunge_causal_DAG* graph,
    datamunge_cvec_sz counts, datamunge_cmat_sz data, double alpha, datamunge_bayes_DiscreteBayesianNetwork** out) {
  if (!out || data.cols != datamunge_causal_DAG_size(graph) || !(alpha > 0.0) || !isfinite(alpha))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Discrete network fit needs matching data columns and a finite positive alpha");
  datamunge_status status = check_cases(data, counts);
  if (status != DATAMUNGE_OK) return status;
  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
  status = fit(graph, counts, data, alpha, &model);
  datamunge_causal_DAG* owned = NULL;
  if (status == DATAMUNGE_OK) status = copy_graph(graph, &owned);
  if (status == DATAMUNGE_OK) {
    attach_graph(model, owned);
    *out = model;
  } else datamunge_bayes_DiscreteBayesianNetwork_free(model);
  return status;
}

/** @brief Measures empirical unsmoothed pairwise mutual information. */
static datamunge_status mutual_information(datamunge_cmat_sz data, datamunge_cvec_sz counts,
    size_t a, size_t b, double* out) {
  const size_t nx = datamunge_cvec_sz_get(counts, a), ny = datamunge_cvec_sz_get(counts, b);
  if (nx > (size_t)PTRDIFF_MAX / sizeof(double) / ny) return size_error();
  size_t* joint = datamunge_calloc(nx * ny, sizeof *joint);
  size_t* left = datamunge_calloc(nx, sizeof *left);
  size_t* right = datamunge_calloc(ny, sizeof *right);
  datamunge_status status = DATAMUNGE_OK;
  if (!joint || !left || !right) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < data.rows; ++i) {
    const size_t x = datamunge_cmat_sz_get(data, i, a), y = datamunge_cmat_sz_get(data, i, b);
    ++joint[x * ny + y];
    ++left[x];
    ++right[y];
  }
  const double n = (double)data.rows;
  double information = 0.0;
  for (size_t x = 0; x < nx; ++x)
    for (size_t y = 0; y < ny; ++y) {
      const size_t count = joint[x * ny + y];
      if (count == 0) continue;
      const double p = (double)count / n;
      information += p * log(p / (((double)left[x] / n) * ((double)right[y] / n)));
    }
  *out = information;
done:
  datamunge_free(right);
  datamunge_free(left);
  datamunge_free(joint);
  return status;
}

datamunge_status datamunge_bayes_fit_chow_liu(datamunge_cmat_sz data, datamunge_cvec_sz counts,
    size_t root, double alpha, datamunge_bayes_DiscreteBayesianNetwork** out) {
  const size_t n = data.cols;
  if (!out || root >= n || !data.rows || !(alpha > 0.0) || !isfinite(alpha))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Chow-Liu needs observations, a valid root and a finite positive alpha");
  datamunge_status status = check_cases(data, counts);
  if (status != DATAMUNGE_OK) return status;
  double* best = array(n, sizeof *best);
  size_t* parent = array(n, sizeof *parent);
  bool* added = datamunge_calloc(n, sizeof *added);
  datamunge_causal_DagEdge* edges = array(n - 1, sizeof *edges);
  if (!best || !parent || !added || !edges) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    best[i] = -INFINITY;
    parent[i] = root;
  }
  size_t next = root;
  for (size_t i = 0; i < n; ++i) {
    const size_t node = next;
    added[node] = true;
    if (i) edges[i - 1] = (datamunge_causal_DagEdge){parent[node], node};
    next = n;
    for (size_t peer = 0; peer < n; ++peer) {
      if (added[peer]) continue;
      double information = 0.0;
      status = mutual_information(data, counts, node, peer, &information);
      if (status != DATAMUNGE_OK) goto done;
      if (information > best[peer]) {
        best[peer] = information;
        parent[peer] = node;
      }
      if (next == n || best[peer] > best[next]) next = peer;
    }
  }
  datamunge_causal_DAG* graph = NULL;
  status = datamunge_causal_DAG_create(n, edges, n - 1, &graph);
  if (status == DATAMUNGE_OK) status = fit(graph, counts, data, alpha, out);
  if (status == DATAMUNGE_OK) attach_graph(*out, graph);
  else datamunge_causal_DAG_free(graph);
done:
  datamunge_free(edges);
  datamunge_free(added);
  datamunge_free(parent);
  datamunge_free(best);
  return status;
}
