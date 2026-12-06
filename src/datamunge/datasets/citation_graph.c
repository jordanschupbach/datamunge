/** @file citation_graph.c
 *  @brief Native parsing, normalization and splitting for the pinned Cora graph. */
#include "citation_graph_impl.h"

#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <ctype.h>
#include <math.h>
#include <stdbool.h>

/** @brief Fixed geometry of the original Cora fixture. */
enum {
  CORA_NODES = 2708,       /**< Content rows. */
  CORA_WORDS = 1433,       /**< Binary word indicators per row. */
  CORA_CLASSES = 7,        /**< Classes in first-occurrence order. */
  CORA_TRAIN_PER_CLASS = 20, /**< Training quota in each class. */
  CORA_ID_SLOTS = 8192,    /**< Power-of-two hash table with spare slots. */
  CORA_EDGE_WORDS = (CORA_NODES + 63) / 64, /**< Adjacency bitset words per receiver. */
};

/** @brief Owned vectors underlying the borrowed Cora view. */
struct datamunge_datasets_CoraGraph {
  float* features;             /**< Packed normalized features. */
  int64_t* coordinates;        /**< Packed native endpoints. */
  float* weights;               /**< Graph normalization weights. */
  size_t edge_count;            /**< Number of entries in coordinates and weights. */
  int32_t labels[CORA_NODES];   /**< Class ID per input row. */
  int32_t training[CORA_CLASSES * CORA_TRAIN_PER_CLASS]; /**< Class-ordered training indices. */
  int32_t test[CORA_NODES - CORA_CLASSES * CORA_TRAIN_PER_CLASS]; /**< Class-ordered test indices. */
};

/** @brief A borrowed source ID and its native input row. */
typedef struct NodeId {
  datamunge_text text; /**< Empty data pointer denotes an unused slot. */
  int32_t row;         /**< Native row number, zero-based. */
} NodeId;

/** @brief Adjacency bits and degree counts used to build the sparse result. */
typedef struct Adjacency {
  uint64_t* bits;          /**< One contiguous bitset row per receiver. */
  size_t degree[CORA_NODES]; /**< Distinct neighbors per receiver. */
  size_t edges;             /**< Sum of receiver degrees. */
} Adjacency;

/** @brief Consume any leading whitespace in a bounded table view. */
static void whitespace(datamunge_text* source) {
  while (source->size && isspace((unsigned char)*source->data)) {
    ++source->data;
    --source->size;
  }
}

/** @brief Consume a whitespace-delimited field. */
static datamunge_text token(datamunge_text* source) {
  whitespace(source);
  size_t used = 0;
  while (used < source->size && !isspace((unsigned char)source->data[used])) ++used;
  const datamunge_text field = datamunge_text_n(source->data, used);
  if (used) {
    source->data += used;
    source->size -= used;
  }
  return field;
}

/** @brief Consume a physical content row without crossing to the next one. */
static bool line(datamunge_text* source, datamunge_text* row) {
  if (!source->size) return false;
  const char* end = (const char*)memchr(source->data, '\n', source->size);
  const size_t size = end ? (size_t)(end - source->data) : source->size;
  *row = datamunge_text_n(source->data, size);
  const size_t used = size + (end != NULL);
  source->data += used;
  source->size -= used;
  return true;
}

/** @brief Compare two present tokens byte for byte. */
static bool equal_text(datamunge_text left, datamunge_text right) {
  return left.size == right.size && memcmp(left.data, right.data, left.size) == 0;
}

/** @brief Locate a matching or empty ID slot by linear probing. */
static size_t node_slot(const NodeId* index, datamunge_text id) {
  size_t slot = datamunge_algorithms_fnv1a_32(id) & (CORA_ID_SLOTS - 1);
  while (index[slot].text.data && !equal_text(index[slot].text, id))
    slot = (slot + 1) & (CORA_ID_SLOTS - 1);
  return slot;
}

/** @brief Consume a decimal indicator, allowing a sign and leading zeroes. */
static bool bit(datamunge_text* row, unsigned* out) {
  whitespace(row);
  size_t at = 0;
  bool minus = false;
  if (row->size && (*row->data == '+' || *row->data == '-')) {
    minus = *row->data == '-';
    ++at;
  }
  const size_t first = at;
  unsigned value = 0;
  while (at < row->size && row->data[at] >= '0' && row->data[at] <= '9') {
    value = value * 10 + (unsigned)(row->data[at++] - '0');
    if (value > 1) return false;
  }
  if (at == first || (minus && value)) return false;
  row->data += at;
  row->size -= at;
  *out = value;
  return true;
}

/** @brief Parse features and assign class IDs in input order. */
static datamunge_status read_features(
    datamunge_text content, NodeId* index, datamunge_datasets_CoraGraph* graph) {
  datamunge_text categories[CORA_CLASSES];
  size_t classes = 0;
  for (int32_t row = 0; row < CORA_NODES; ++row) {
    datamunge_text fields;
    if (!line(&content, &fields))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "missing Cora content row");
    const datamunge_text id = token(&fields);
    if (!id.size) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora node ID");
    const size_t slot = node_slot(index, id);
    if (index[slot].text.data) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora node ID");
    index[slot] = (NodeId){id, row};

    float* values = graph->features + (size_t)row * CORA_WORDS;
    unsigned total = 0;
    for (size_t col = 0; col < CORA_WORDS; ++col) {
      unsigned indicator = 0;
      if (!bit(&fields, &indicator))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora word indicator");
      values[col] = (float)indicator;
      total += indicator;
    }
    if (total) {
      const float unit = 1.f / (float)total;
      for (size_t col = 0; col < CORA_WORDS; ++col) values[col] *= unit;
    }

    const datamunge_text category = token(&fields);
    if (!category.size || token(&fields).size)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora class label");
    size_t label = 0;
    while (label < classes && !equal_text(categories[label], category)) ++label;
    if (label == classes) {
      if (classes == CORA_CLASSES)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unexpected Cora class label");
      categories[classes++] = category;
    }
    graph->labels[row] = (int32_t)label;
  }
  if (token(&content).size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unexpected extra Cora content row");
  return DATAMUNGE_OK;
}

/** @brief Insert one directed position and count it once. */
static void add_edge(Adjacency* graph, size_t receiver, size_t sender) {
  uint64_t* word = &graph->bits[receiver * CORA_EDGE_WORDS + sender / 64];
  const uint64_t mask = UINT64_C(1) << (sender % 64);
  if (*word & mask) return;
  *word |= mask;
  ++graph->degree[receiver];
  ++graph->edges;
}

/** @brief Resolve citations and populate symmetric adjacency with self-loops. */
static datamunge_status read_edges(datamunge_text citations, const NodeId* index, Adjacency* graph) {
  for (size_t row = 0; row < CORA_NODES; ++row) add_edge(graph, row, row);
  datamunge_text source;
  while ((source = token(&citations)).size) {
    const datamunge_text receiver = token(&citations);
    if (!receiver.size) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora citation");
    const NodeId a = index[node_slot(index, source)], b = index[node_slot(index, receiver)];
    if (!a.text.data || !b.text.data)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid Cora citation");
    add_edge(graph, (size_t)a.row, (size_t)b.row);
    add_edge(graph, (size_t)b.row, (size_t)a.row);
  }
  return DATAMUNGE_OK;
}

/** @brief Emit the sparse pairs in ascending receiver and sender order. */
static datamunge_status sparse_graph(const Adjacency* adjacency, datamunge_datasets_CoraGraph* out) {
  const size_t count = adjacency->edges;
  out->coordinates = (int64_t*)datamunge_alloc(count * 2 * sizeof *out->coordinates);
  out->weights = (float*)datamunge_alloc(count * sizeof *out->weights);
  if (!out->coordinates || !out->weights)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate Cora graph edges");
  size_t emitted = 0;
  for (size_t receiver = 0; receiver < CORA_NODES; ++receiver) {
    const uint64_t* row = adjacency->bits + receiver * CORA_EDGE_WORDS;
    for (size_t block = 0; block < CORA_EDGE_WORDS; ++block) {
      uint64_t bits = row[block];
      for (size_t sender = block * 64; bits; ++sender, bits >>= 1) {
        if (!(bits & 1)) continue;
        out->coordinates[2 * emitted] = (int64_t)receiver;
        out->coordinates[2 * emitted + 1] = (int64_t)sender;
        const float degree_product = (float)(adjacency->degree[receiver] * adjacency->degree[sender]);
        const float root = sqrtf(degree_product);
        out->weights[emitted++] = 1.f / root;
      }
    }
  }
  out->edge_count = emitted;
  return DATAMUNGE_OK;
}

/** @brief Draw an unbiased 32-bit value in [0, bound) using multiply-high rejection. */
static uint32_t bounded(datamunge_random_MersenneTwister32* rng, uint32_t bound) {
  const uint32_t threshold = (UINT32_C(0) - bound) % bound;
  uint64_t product;
  do product = (uint64_t)datamunge_random_MersenneTwister32_next(rng) * bound;
  while ((uint32_t)product < threshold);
  return (uint32_t)(product >> 32);
}

/** @brief Exchange two entries in a class order. */
static void swap_rows(int32_t* rows, size_t a, size_t b) {
  const int32_t row = rows[a];
  rows[a] = rows[b];
  rows[b] = row;
}

/** @brief Draw the native Fisher-Yates permutation with paired samples for the historical split. */
static void native_shuffle(int32_t* rows, size_t count, datamunge_random_MersenneTwister32* rng) {
  size_t i = 1;
  if (!(count & 1)) {
    swap_rows(rows, 1, bounded(rng, 2));
    i = 2;
  }
  for (; i < count; i += 2) {
    const uint32_t right = (uint32_t)(i + 2);
    const uint32_t draw = bounded(rng, (uint32_t)(i + 1) * right);
    swap_rows(rows, i, draw / right);
    swap_rows(rows, i + 1, draw % right);
  }
}

/** @brief Partition the shuffled class groups using the original 20-per-class policy. */
static datamunge_status split_labels(
    datamunge_datasets_CoraGraph* graph, datamunge_datasets_CoraShuffle shuffle, void* context) {
  size_t counts[CORA_CLASSES] = {0};
  size_t offsets[CORA_CLASSES] = {0};
  for (size_t row = 0; row < CORA_NODES; ++row) ++counts[graph->labels[row]];
  for (size_t label = 1; label < CORA_CLASSES; ++label)
    offsets[label] = offsets[label - 1] + counts[label - 1];
  size_t cursor[CORA_CLASSES];
  memcpy(cursor, offsets, sizeof cursor);
  int32_t order[CORA_NODES];
  for (int32_t row = 0; row < CORA_NODES; ++row) order[cursor[graph->labels[row]]++] = row;
  datamunge_random_MersenneTwister32 rng;
  if (!shuffle) datamunge_random_MersenneTwister32_seed(&rng, DATAMUNGE_DATASETS_CORA_SEED);
  size_t held_out = 0;
  for (size_t label = 0; label < CORA_CLASSES; ++label) {
    const size_t count = counts[label];
    if (count <= CORA_TRAIN_PER_CLASS)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "insufficient Cora class members");
    int32_t* group = order + offsets[label];
    if (shuffle) {
      DATAMUNGE_TRY(shuffle(group, count, context));
    } else {
      native_shuffle(group, count, &rng);
    }
    memcpy(graph->training + label * CORA_TRAIN_PER_CLASS, group, CORA_TRAIN_PER_CLASS * sizeof *group);
    const size_t extras = count - CORA_TRAIN_PER_CLASS;
    memcpy(graph->test + held_out, group + CORA_TRAIN_PER_CLASS, extras * sizeof *group);
    held_out += extras;
  }
  return DATAMUNGE_OK;
}

/** @brief Build a result and publish it only after all input and the split have succeeded. */
static datamunge_status parse(
    datamunge_text content, datamunge_text citations, datamunge_datasets_CoraShuffle shuffle,
    void* context, datamunge_datasets_CoraGraph** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Cora graph output");
  *out = NULL;
  if ((content.size && !content.data) || (citations.size && !citations.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Cora table bytes");
  datamunge_datasets_CoraGraph* graph = (datamunge_datasets_CoraGraph*)datamunge_calloc(1, sizeof *graph);
  if (!graph) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate Cora graph");

  NodeId* index = (NodeId*)datamunge_calloc(CORA_ID_SLOTS, sizeof *index);
  graph->features = (float*)datamunge_alloc((size_t)CORA_NODES * CORA_WORDS * sizeof *graph->features);
  datamunge_status status = index && graph->features
      ? read_features(content, index, graph)
      : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate Cora feature table");
  Adjacency adjacency = {0};
  if (status == DATAMUNGE_OK) {
    adjacency.bits = (uint64_t*)datamunge_calloc((size_t)CORA_NODES * CORA_EDGE_WORDS, sizeof *adjacency.bits);
    status = adjacency.bits ? read_edges(citations, index, &adjacency)
                            : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate Cora adjacency");
  }
  datamunge_free(index);
  if (status == DATAMUNGE_OK) status = sparse_graph(&adjacency, graph);
  datamunge_free(adjacency.bits);
  if (status == DATAMUNGE_OK) status = split_labels(graph, shuffle, context);
  if (status == DATAMUNGE_OK) *out = graph;
  else datamunge_datasets_CoraGraph_free(graph);
  return status;
}

datamunge_status datamunge_datasets_CoraGraph_parse(
    datamunge_text content, datamunge_text citations, datamunge_datasets_CoraGraph** out) {
  return parse(content, citations, NULL, NULL, out);
}

datamunge_status datamunge_datasets_cora_read(
    const datamunge_nn_PathChar* content, const datamunge_nn_PathChar* citations,
    datamunge_datasets_CoraShuffle shuffle, void* context, datamunge_datasets_CoraGraph** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Cora graph output");
  *out = NULL;
  uint8_t* body = NULL;
  uint8_t* links = NULL;
  size_t body_size = 0, link_size = 0;
  datamunge_status status = datamunge_nn_binary_read_stream(content, SIZE_MAX, &body, &body_size);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_binary_read_stream(citations, SIZE_MAX, &links, &link_size);
  if (status == DATAMUNGE_OK)
    status = parse(datamunge_text_n((const char*)body, body_size), datamunge_text_n((const char*)links, link_size),
                   shuffle, context, out);
  else if (status == DATAMUNGE_IO_ERROR)
    status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot open verified Cora tables");
  datamunge_free(body);
  datamunge_free(links);
  return status;
}

datamunge_status datamunge_datasets_CoraGraph_read(
    const datamunge_nn_PathChar* content, const datamunge_nn_PathChar* citations,
    datamunge_datasets_CoraGraph** out) {
  return datamunge_datasets_cora_read(content, citations, NULL, NULL, out);
}

datamunge_datasets_CoraView datamunge_datasets_CoraGraph_view(const datamunge_datasets_CoraGraph* graph) {
  return graph ? (datamunge_datasets_CoraView){
                     CORA_NODES, CORA_WORDS, graph->edge_count,
                     CORA_CLASSES * CORA_TRAIN_PER_CLASS, CORA_NODES - CORA_CLASSES * CORA_TRAIN_PER_CLASS,
                     graph->features, graph->labels, graph->coordinates, graph->weights, graph->training, graph->test}
               : (datamunge_datasets_CoraView){0};
}

void datamunge_datasets_CoraGraph_free(datamunge_datasets_CoraGraph* graph) {
  if (!graph) return;
  datamunge_free(graph->features);
  datamunge_free(graph->coordinates);
  datamunge_free(graph->weights);
  datamunge_free(graph);
}

/** @brief The immutable revision path shared by both pinned tables. */
#define CORA_BASE "https://raw.githubusercontent.com/tkipf/pygcn/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora/"

datamunge_datasets_CoraSource const* datamunge_datasets_cora_sources(void) {
  /** @brief Fingerprints of the exact original content and citations. */
  static const datamunge_datasets_CoraSource sources[] = {
      {"cora.content", CORA_BASE "cora.content",
       "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee", 7823427},
      {"cora.cites", CORA_BASE "cora.cites",
       "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e", 69928},
  };
  return sources;
}
