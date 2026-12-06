/** @file graph_walks.c
 *  @brief Native DeepWalk and node2vec sampling and pair generation. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/graph_walks.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/shape.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/** @brief Native graph structure with a dense binary lookup and packed neighbor lists. */
typedef struct WalkGraph {
  uint8_t* edges;     /**< [nodes,nodes] binary directed adjacency. */
  size_t*  offsets;   /**< Opening offsets into the ordered lists and the final sentinel. */
  int32_t* neighbors; /**< Ascending outgoing neighbor IDs, grouped by source. */
  double*  weights;   /**< Temporary weights for one transition. */
  size_t   nodes;     /**< Number of nodes. */
} WalkGraph;

void datamunge_nn_node_walk_corpus_clear(datamunge_nn_NodeWalkCorpus* corpus) {
  if (corpus) {
    datamunge_free(corpus->walks);
    datamunge_free(corpus->draws);
    datamunge_free(corpus->pairs);
    *corpus = (datamunge_nn_NodeWalkCorpus){0};
  }
}

/** @brief Release the graph and sampling workspaces on any exit path. */
static void clear_graph(WalkGraph* graph) {
  datamunge_free(graph->edges);
  datamunge_free(graph->offsets);
  datamunge_free(graph->neighbors);
  datamunge_free(graph->weights);
}

/** @brief Read signed adjacency exactly, then build ordered neighbor lists. */
static datamunge_status
read_graph(const void* storage, datamunge_nn_TensorLayout layout, WalkGraph* graph) {
  const int64_t                 nodes = layout.shape[0];
  const size_t                  width = datamunge_nn_dtype_size(layout.dtype);
  const datamunge_nn_HostLayout host  = {layout.storage_bytes, layout.strides, layout.offset};
  size_t                        begin, end;
  DATAMUNGE_TRY(datamunge_nn_view_interval(host, width, layout.shape, 2, &begin, &end));
  if (!storage)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "node_walk_corpus: missing CPU adjacency storage");

  graph->nodes   = (size_t)nodes;
  const size_t n = graph->nodes;
  if (n > SIZE_MAX / n || n >= SIZE_MAX / sizeof *graph->offsets)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "node_walk_corpus: adjacency dimensions overflow");
  graph->edges   = datamunge_alloc(n * n);
  graph->offsets = datamunge_alloc((n + 1) * sizeof *graph->offsets);
  if (!graph->edges || !graph->offsets)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "node_walk_corpus: adjacency workspace");

  const int64_t        row_stride    = layout.strides ? layout.strides[0] : nodes;
  const int64_t        column_stride = layout.strides ? layout.strides[1] : 1;
  const size_t         column_bytes  = (size_t)column_stride * width;
  const unsigned char* base          = storage;
  size_t               count = 0, max_degree = 0;
  for (size_t a = 0; a < n; ++a) {
    graph->offsets[a]   = count;
    const size_t row    = a * n;
    size_t       offset = (size_t)(layout.offset + (int64_t)a * row_stride) * width;
    for (size_t b = 0; b < n; ++b, offset += column_bytes) {
      int64_t value;
      if (width == sizeof(int32_t)) {
        int32_t narrow;
        memcpy(&narrow, base + offset, sizeof narrow);
        value = narrow;
      } else {
        memcpy(&value, base + offset, sizeof value);
      }
      if (value < 0 || value > 1)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "node_walk_corpus: adjacency must be binary");
      graph->edges[row + b] = (uint8_t)value;
      count += (size_t)value;
    }
    const size_t degree = count - graph->offsets[a];
    if (!degree)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "node_walk_corpus: a node has no outgoing edges");
    if (degree > max_degree)
      max_degree = degree;
  }
  graph->offsets[n] = count;
  if (count > SIZE_MAX / sizeof *graph->neighbors || max_degree > SIZE_MAX / sizeof *graph->weights)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "node_walk_corpus: neighbor dimensions overflow");
  graph->neighbors = datamunge_alloc(count * sizeof *graph->neighbors);
  graph->weights   = datamunge_alloc(max_degree * sizeof *graph->weights);
  if (!graph->neighbors || !graph->weights)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "node_walk_corpus: neighbor workspace");
  size_t cursor = 0;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = 0; b < n; ++b)
      if (graph->edges[a * n + b])
        graph->neighbors[cursor++] = (int32_t)b;
  return DATAMUNGE_OK;
}

/** @brief Compute corpus extents and allocate all results before drawing random words. */
static datamunge_status allocate_corpus(
    int64_t                      nodes,
    datamunge_nn_NodeWalkOptions o,
    datamunge_nn_NodeWalkCorpus* corpus) {
  const int64_t rounds   = nodes * o.per_node;
  const int64_t length   = o.length;
  const int64_t radius   = o.window < length ? o.window : length - 1;
  const int64_t contexts = radius * (2 * length - radius - 1);
  if (rounds > INT64_MAX / length || rounds > (INT64_MAX / 2) / contexts)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "node_walk_corpus: corpus tensor dimensions overflow");

  const int64_t pairs         = rounds * contexts;
  const int64_t walk_elements = rounds * length, draw_elements = rounds * (length - 1);
  if ((uint64_t)walk_elements > SIZE_MAX / sizeof *corpus->walks ||
      (uint64_t)draw_elements > SIZE_MAX / sizeof *corpus->draws ||
      (uint64_t)(pairs * 2) > SIZE_MAX / sizeof *corpus->pairs)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "node_walk_corpus: corpus storage dimensions overflow");
  corpus->walk_rows = rounds;
  corpus->pair_rows = pairs;
  corpus->walks     = datamunge_alloc((size_t)walk_elements * sizeof *corpus->walks);
  corpus->draws     = datamunge_alloc((size_t)draw_elements * sizeof *corpus->draws);
  corpus->pairs     = datamunge_alloc((size_t)pairs * 2 * sizeof *corpus->pairs);
  if (!corpus->walks || !corpus->draws || !corpus->pairs)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "node_walk_corpus: corpus storage");
  return DATAMUNGE_OK;
}

/** @brief Sample in round and node order, then emit the within-walk pairs in center order. */
static datamunge_status generate(
    const WalkGraph*             graph,
    datamunge_nn_NodeWalkOptions o,
    double                       back,
    double                       outward,
    datamunge_nn_NodeWalkNext    next,
    void*                        user,
    datamunge_nn_NodeWalkCorpus* out) {
  const int64_t length = o.length;
  int32_t*      walk   = out->walks;
  double*       draws  = out->draws;
  int32_t*      pairs  = out->pairs;
  for (int repeat = 0; repeat < o.per_node; ++repeat) {
    for (size_t start = 0; start < graph->nodes; ++start, walk += length) {
      walk[0] = (int32_t)start;
      for (int64_t i = 1; i < length; ++i) {
        const size_t   node  = (size_t)walk[i - 1];
        const size_t   first = graph->offsets[node], last = graph->offsets[node + 1];
        const int32_t  previous = i > 1 ? walk[i - 2] : -1;
        const uint8_t* previous_edges =
            previous >= 0 ? graph->edges + (size_t)previous * graph->nodes : NULL;
        double total = 0;
        for (size_t j = first; j < last; ++j) {
          const int32_t candidate   = graph->neighbors[j];
          const double  weight      = !previous_edges             ? 1.
                                      : candidate == previous     ? back
                                      : previous_edges[candidate] ? 1.
                                                                  : outward;
          graph->weights[j - first] = weight;
          total += weight;
        }
        uint32_t word;
        DATAMUNGE_TRY(next(user, &word));
        const double uniform = ((double)word + 0.5) / 4294967296.0;
        *draws++             = uniform;
        double remaining     = uniform * total;
        walk[i]              = graph->neighbors[last - 1];
        for (size_t j = first; j < last; ++j) {
          remaining -= graph->weights[j - first];
          if (remaining < 0) {
            walk[i] = graph->neighbors[j];
            break;
          }
        }
      }
      for (int64_t center = 0; center < length; ++center) {
        const int64_t begin = center >= o.window ? center - o.window : 0;
        const int64_t end   = center + o.window < length ? center + o.window + 1 : length;
        for (int64_t context = begin; context < end; ++context)
          if (context != center) {
            *pairs++ = walk[center];
            *pairs++ = walk[context];
          }
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_node_walk_corpus(
    const void*                  storage,
    datamunge_nn_TensorLayout    adjacency,
    bool                         host,
    datamunge_nn_NodeWalkOptions options,
    datamunge_nn_NodeWalkNext    next,
    void*                        user,
    datamunge_nn_NodeWalkCorpus* out) {
  if (adjacency.rank == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
  if (adjacency.rank != 2 || !adjacency.shape || adjacency.shape[0] <= 0 ||
      adjacency.shape[0] != adjacency.shape[1] || adjacency.shape[0] > INT_MAX ||
      adjacency.shape[0] > INT32_MAX ||
      (adjacency.dtype != DATAMUNGE_NN_INT32 && adjacency.dtype != DATAMUNGE_NN_INT64) ||
      options.per_node <= 0 || options.length < 2 || options.window <= 0 || !isfinite(options.p) ||
      !isfinite(options.q) || options.p <= 0 || options.q <= 0 || !next || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "node_walk_corpus: invalid adjacency or walk parameters");
  if (!host)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "to_vector: transfer GPU tensors to an explicit CPU context first");
  WalkGraph                   graph  = {0};
  datamunge_nn_NodeWalkCorpus corpus = {0};
  datamunge_status            status = read_graph(storage, adjacency, &graph);
  if (status == DATAMUNGE_OK) {
    const double back = 1.0 / options.p, outward = 1.0 / options.q;
    if (!isfinite((back + outward + 1.) * (double)graph.nodes))
      status = datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "node_walk_corpus: transition weights can overflow");
    if (status == DATAMUNGE_OK)
      status = allocate_corpus((int64_t)graph.nodes, options, &corpus);
    if (status == DATAMUNGE_OK)
      status = generate(&graph, options, back, outward, next, user, &corpus);
  }
  clear_graph(&graph);
  if (status == DATAMUNGE_OK)
    *out = corpus;
  else
    datamunge_nn_node_walk_corpus_clear(&corpus);
  return status;
}
