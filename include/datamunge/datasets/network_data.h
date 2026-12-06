/** @file network_data.h
 *  @brief Bounded GML topology reader and pinned karate-club data.
 *
 *  C++: datamunge::datasets::read_gml_graph() and karate_club() return owning vectors. */
#ifndef DATAMUNGE_DATASETS_NETWORK_DATA_H
#define DATAMUNGE_DATASETS_NETWORK_DATA_H

#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief An owning topology with original signed node IDs. */
typedef struct datamunge_datasets_GMLGraph datamunge_datasets_GMLGraph;

/** @brief Native endpoints of one GML edge. */
typedef struct datamunge_datasets_GMLEdge {
  size_t source; /**< Zero-based index into the sorted node IDs. */
  size_t target; /**< Zero-based index into the sorted node IDs. */
} datamunge_datasets_GMLEdge;

/** @brief Optional GML ingress limits. */
typedef struct datamunge_datasets_GMLLimits {
  size_t bytes;    /**< Input byte limit, zero for no limit. */
  size_t vertices; /**< Complete node limit, zero for no limit. */
  size_t edges;    /**< Complete edge limit, zero for no limit. */
} datamunge_datasets_GMLLimits;

/** @brief Borrowed arrays of a decoded GML topology. */
typedef struct datamunge_datasets_GMLView {
  const int64_t* node_ids;               /**< Ascending unique original IDs. */
  const datamunge_datasets_GMLEdge* edges; /**< Edges in source order, including duplicates and loops. */
  size_t vertex_count;                  /**< Number of node IDs. */
  size_t edge_count;                    /**< Number of edges. */
  bool directed;                        /**< Directed flag from the file, false when absent. */
} datamunge_datasets_GMLView;

/** @brief Decode one GML graph and map its signed 64-bit node IDs to native indices.
 *
 *  Labels, weights and other attributes are skipped. Supports comments,
 *  quoted scalars, and nested attribute lists. Rejects duplicate nodes or
 *  required attributes, missing endpoints, and malformed syntax or integers.
 *  Quotas apply before appending each complete record.
 *  @param text Original bytes borrowed during this call.
 *  @param limits Input byte, node and edge quotas.
 *  @param out Receives an owning result on success, NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed data,
 *          DATAMUNGE_LENGTH_ERROR for quotas or overflowing integers, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_datasets_GMLGraph* graph = NULL;
 *  if (datamunge_datasets_GMLGraph_parse(datamunge_text_of("graph [ node [ id 9 ] ]"),
 *                                        (datamunge_datasets_GMLLimits){0}, &graph) == DATAMUNGE_OK) {
 *    // datamunge_datasets_GMLGraph_view(graph).node_ids[0] == 9
 *    datamunge_datasets_GMLGraph_free(graph);
 *  }
 *  @endcode
 *  @see datamunge_datasets_GMLGraph_read() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_GMLGraph_parse(
    datamunge_text text, datamunge_datasets_GMLLimits limits, datamunge_datasets_GMLGraph** out);

/** @brief Read and decode a bounded GML file. See datamunge_datasets_GMLGraph_parse().
 *  @param path NUL-terminated path in the platform's narrow encoding.
 *  @param limits Input byte, node and edge quotas, enforced while reading.
 *  @param out Receives an owning result on success, NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or DATAMUNGE_IO_ERROR.
 *  @see datamunge_datasets_GMLGraph_parse() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_GMLGraph_read(
    const char* path, datamunge_datasets_GMLLimits limits, datamunge_datasets_GMLGraph** out);

/** @brief Read the topology from an already verified original karate-club GML member.
 *  @param path Path to the cached karate.gml. Verify the original archive and members before reading.
 *  @param out Receives the owned 34-node, 78-edge undirected graph on success, NULL on failure.
 *  @return The same statuses as datamunge_datasets_GMLGraph_read(), or DATAMUNGE_RUNTIME_ERROR
 *          for an unexpected source mapping or topology.
 *  @see datamunge_datasets_GMLGraph_read() */
DATAMUNGE_C_API datamunge_status datamunge_datasets_read_karate_gml(
    const char* path, datamunge_datasets_GMLGraph** out);

/** @brief Borrow the topology arrays for the lifetime of the graph.
 *  @param graph Graph to inspect, or NULL.
 *  @return Borrowed arrays or an empty view for NULL. */
DATAMUNGE_C_API datamunge_datasets_GMLView datamunge_datasets_GMLGraph_view(
    const datamunge_datasets_GMLGraph* graph);

/** @brief Release the owned graph and all arrays.
 *  @param graph Graph to free, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_GMLGraph_free(datamunge_datasets_GMLGraph* graph);

DATAMUNGE_C_END
#endif
