/** @file citation_graph.h
 *  @brief Native Cora table reader, graph normalization and label split.
 *
 *  C++: datamunge::datasets::load_cora() verifies the cache and copies the arrays to tensors. */
#ifndef DATAMUNGE_DATASETS_CITATION_GRAPH_H
#define DATAMUNGE_DATASETS_CITATION_GRAPH_H

#include <datamunge/base/text.h>
#include <datamunge/nn/binary.h>

DATAMUNGE_C_BEGIN

/** @brief An owning Cora topology, normalized feature matrix and stratified label split. */
typedef struct datamunge_datasets_CoraGraph datamunge_datasets_CoraGraph;

/** @brief Borrowed arrays of an owning Cora graph. */
typedef struct datamunge_datasets_CoraView {
  size_t nodes;                /**< Number of vertices (2708), in source content order. */
  size_t words;                /**< Number of features per vertex (1433). */
  size_t edges;                /**< Number of directed edge entries after symmetrization. */
  size_t training_count;       /**< Number of training vertices (140). */
  size_t test_count;           /**< Number of held-out vertices (2568). */
  const float* features;       /**< Row-major node features, normalized by each nonzero row sum. */
  const int32_t* labels;        /**< Class indices, numbered in first-occurrence order. */
  const int64_t* coordinates;   /**< Interleaved receiver/source indices in ascending pair order. */
  const float* weights;        /**< One inverse square-root degree product per pair. */
  const int32_t* training;      /**< Training node indices, grouped by class. */
  const int32_t* test;          /**< Held-out indices in the same class order. */
} datamunge_datasets_CoraView;

/** @brief Decode the original Cora content and citation tables.
 *
 *  Expects 2708 content rows with 1433 binary indicators each. Citations are
 *  symmetrized and deduplicated, and one self-loop is added per vertex.
 *  The fixed MT19937 seed 49301 selects 20 training vertices from each class.
 *  All output is independent of the input buffers.
 *  @param content Borrowed contents of cora.content.
 *  @param citations Borrowed contents of cora.cites.
 *  @param out Receives the owning graph on success, NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid views,
 *          DATAMUNGE_RUNTIME_ERROR for malformed tables, or DATAMUNGE_NO_MEMORY.
 *  @see datamunge_datasets_CoraGraph_read() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CoraGraph_parse(
    datamunge_text content, datamunge_text citations, datamunge_datasets_CoraGraph** out);

/** @brief Load local Cora tables. Verify their fingerprints before use with the original dataset.
 *  @param content Native path to cora.content.
 *  @param citations Native path to cora.cites.
 *  @param out Receives the owning graph on success, NULL on failure.
 *  @return The statuses of datamunge_datasets_CoraGraph_parse(), or DATAMUNGE_IO_ERROR.
 *  @par Example
 *  @code
 *  datamunge_datasets_CoraGraph* graph = NULL;
 *  if (datamunge_datasets_CoraGraph_read(content_path, citation_path, &graph) == DATAMUNGE_OK) {
 *    const datamunge_datasets_CoraView view = datamunge_datasets_CoraGraph_view(graph);
 *    // view.nodes == 2708, view.training_count == 140
 *    datamunge_datasets_CoraGraph_free(graph);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CoraGraph_read(
    const datamunge_nn_PathChar* content, const datamunge_nn_PathChar* citations,
    datamunge_datasets_CoraGraph** out);

/** @brief Borrow graph arrays until the owner is freed.
 *  @param graph Graph to inspect, or NULL.
 *  @return Borrowed arrays or an empty view for NULL. */
DATAMUNGE_C_API datamunge_datasets_CoraView datamunge_datasets_CoraGraph_view(
    const datamunge_datasets_CoraGraph* graph);

/** @brief Release a Cora graph and all of its arrays.
 *  @param graph Owned graph, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_CoraGraph_free(datamunge_datasets_CoraGraph* graph);

DATAMUNGE_C_END
#endif
