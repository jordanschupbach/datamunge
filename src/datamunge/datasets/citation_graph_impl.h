/** @file citation_graph_impl.h
 *  @brief Private Cora manifest and compatibility entry point for the C++ facade. */
#ifndef DATAMUNGE_DATASETS_CITATION_GRAPH_IMPL_H
#define DATAMUNGE_DATASETS_CITATION_GRAPH_IMPL_H

#include <datamunge/datasets/citation_graph.h>

DATAMUNGE_C_BEGIN

/** @brief Original MT19937 seed for the Cora training/test split. */
enum { DATAMUNGE_DATASETS_CORA_SEED = 49301 /**< Shared by the C and C++ split. */ };

/** @brief One pinned table in the original Cora fixture. */
typedef struct datamunge_datasets_CoraSource {
  const char* filename; /**< Cache member name. */
  const char* url;      /**< Pinned original fixture URL. */
  const char* sha256;   /**< Exact lowercase SHA-256 digest. */
  size_t bytes;        /**< Expected byte count. */
} datamunge_datasets_CoraSource;

/** @brief Borrow the two pinned sources in content, citations order.
 *  @return Immutable manifest with two entries, valid for the library's lifetime. */
DATAMUNGE_C_API const datamunge_datasets_CoraSource* datamunge_datasets_cora_sources(void);

/** @brief Shuffle the original row indices for one class in place.
 *  @param rows Rows belonging to the class, in original input order.
 *  @param count Number of rows.
 *  @param context State shared across the seven class shuffles.
 *  @return DATAMUNGE_OK or a caller error. */
typedef datamunge_status (*datamunge_datasets_CoraShuffle)(int32_t* rows, size_t count, void* context);

/** @brief Read Cora tables with the caller's historical shuffle implementation.
 *  @param content Native path to cora.content.
 *  @param citations Native path to cora.cites.
 *  @param shuffle Compatibility shuffle, or NULL for the canonical native split.
 *  @param context State passed to the callback.
 *  @param out Receives the owning graph on success, NULL on failure.
 *  @return The statuses of datamunge_datasets_CoraGraph_read() or an error from the shuffle callback. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_cora_read(
    const datamunge_nn_PathChar* content, const datamunge_nn_PathChar* citations,
    datamunge_datasets_CoraShuffle shuffle, void* context, datamunge_datasets_CoraGraph** out);

DATAMUNGE_C_END
#endif
