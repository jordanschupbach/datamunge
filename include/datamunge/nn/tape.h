/** @file tape.h
 *  @brief Snapshots and representations of an autograd tape. C++: tape.hpp. */
#ifndef DATAMUNGE_NN_TAPE_H
#define DATAMUNGE_NN_TAPE_H

#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One operation or leaf in an indexed tape. */
typedef struct datamunge_nn_TapeNode {
  size_t         id;          /**< Position used for rendering the node. */
  uint64_t       sequence_nr; /**< Recording sequence, increasing for newer operations. */
  bool           leaf;        /**< Whether this is a gradient accumulator. */
  datamunge_text op;          /**< Operation name or "Leaf". */
  datamunge_text label;       /**< Display label. */
  const int64_t* shape;       /**< Dimensions of the first output or leaf. */
  size_t         rank;        /**< Number of shape dimensions. */
  const size_t*  inputs; /**< Input indices into the node array, with SIZE_MAX for a constant. */
  size_t         input_count; /**< Number of input indices. */
  size_t         depth;       /**< Longest edge distance from an output. */
} datamunge_nn_TapeNode;

/** @brief Snapshot of a graph, without retained tensor references. */
typedef struct datamunge_nn_Tape {
  const datamunge_nn_TapeNode* nodes; /**< Owned node array in reverse recording order. */
  size_t                       count; /**< Number of nodes. */
} datamunge_nn_Tape;

/** @brief Metadata borrowed from one discovered node. */
typedef struct datamunge_nn_TapeInfo {
  bool           leaf;      /**< Whether the node is a gradient accumulator. */
  datamunge_text op;        /**< Name of an operation, ignored for a leaf. */
  datamunge_text leaf_name; /**< Optional leaf name. */
  bool           named;     /**< Whether a leaf name was supplied, including an empty name. */
  const int64_t* shape;     /**< First-output or leaf dimensions. */
  size_t         rank;      /**< Number of dimensions. */
} datamunge_nn_TapeInfo;

/** @brief Read an immutable graph during the synchronous snapshot.
 *
 *  Roots and edges may be NULL. Node identities must remain valid throughout
 *  collection. Metadata only has to remain valid until the next info call. */
typedef struct datamunge_nn_TapeReader {
  void* user;                              /**< Caller state supplied to every callback. */
  void* (*root)(void* user, size_t index); /**< Output at the given index or NULL. */
  size_t (*input_count)(void* user, const void* node); /**< Number of ordered inputs. */
  void* (*input)(
      void*       user,
      const void* node,
      size_t      index);                                  /**< Input node or NULL for a constant. */
  uint64_t (*sequence)(void* user, const void* node); /**< Sequence used for ordering. */
  datamunge_status (*info)(void* user, const void* node, datamunge_nn_TapeInfo* out);
  /**< Population of one node's borrowed metadata. */
} datamunge_nn_TapeReader;

/** @brief Destination for graph collection when an application owns the record storage. */
typedef struct datamunge_nn_TapeWriter {
  void* user; /**< Caller state supplied to both callbacks. */
  datamunge_status (*begin)(void* user, size_t count, size_t edges);
  /**< Prepare for the given number of nodes and input indices, including constants. */
  datamunge_status (*node)(void* user, const datamunge_nn_TapeNode* node, datamunge_text suffix);
  /**< Consume one node, appending suffix to node->label. Data is borrowed during the call. */
} datamunge_nn_TapeWriter;

/** @brief Visit collected nodes in reverse recording order, using caller-owned output storage.
 *  @param reader Immutable graph to traverse.
 *  @param root_count Number of outputs.
 *  @param writer Receives the record extents, then each node and its label suffix.
 *  @return DATAMUNGE_OK or an argument, cycle, extent, allocation or callback error.
 *  @note On error the caller is responsible for discarding any partially emitted results. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tape_write(
    const datamunge_nn_TapeReader* reader,
    size_t                         root_count,
    const datamunge_nn_TapeWriter* writer);

/** @brief Traverse outputs and inputs from last to first, then sort by descending sequence.
 *
 *  Equal sequences retain discovery order. Leaves receive their explicit labels
 *  or sequential leaf_N labels. The resulting tape does not hold graph references.
 *  @param reader Borrowed callback table.
 *  @param root_count Number of outputs.
 *  @param out Receives the owned tape on success.
 *  @return DATAMUNGE_OK or an argument, cycle, extent, allocation or callback error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tape_collect(
    const datamunge_nn_TapeReader* reader,
    size_t                         root_count,
    datamunge_nn_Tape*             out);

/** @brief Release a collected tape and reset it. NULL is ignored.
 *  @param tape Tape produced by datamunge_nn_tape_collect(). */
DATAMUNGE_C_API void datamunge_nn_Tape_free(datamunge_nn_Tape* tape);

/** @brief Display format for a node array. */
typedef enum datamunge_nn_TapeFormat {
  DATAMUNGE_NN_TAPE_TEXT,     /**< One operation and its input labels per line. */
  DATAMUNGE_NN_TAPE_MARKDOWN, /**< A table with Markdown and HTML delimiters escaped. */
  DATAMUNGE_NN_TAPE_DOT       /**< Graphviz edges pointing from input to consumer. */
} datamunge_nn_TapeFormat;

/** @brief Format borrowed tape nodes as a newly allocated byte string.
 *  @param nodes Nodes, either collected or supplied manually.
 *  @param count Number of nodes.
 *  @param format Text, Markdown or DOT.
 *  @param out Receives owned text, including its length. Free the data with datamunge_free().
 *  @return DATAMUNGE_OK or an argument, input-index or allocation error.
 *  @par Example
 *  @code{.c}
 *  #include <datamunge/base/alloc.h>
 *  #include <datamunge/nn/tape.h>
 *  datamunge_text markdown = {0};
 *  const datamunge_nn_TapeNode node = {.leaf = true, .label = {"x", 1}, .op = {"Leaf", 4}};
 *  datamunge_nn_tape_format(&node, 1, DATAMUNGE_NN_TAPE_MARKDOWN, &markdown);
 *  datamunge_free((void*)markdown.data);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_tape_format(
    const datamunge_nn_TapeNode* nodes,
    size_t                       count,
    datamunge_nn_TapeFormat      format,
    datamunge_text*              out);

/** @brief Node coordinates after barycentre sweeps reorder each depth row. */
typedef struct datamunge_nn_TapeLayout {
  const double* x;     /**< Owned array of horizontal coordinates by node ID. */
  const double* y;     /**< Vertical coordinates sharing the allocation of x. */
  size_t        depth; /**< Maximum graph depth. */
  size_t        width; /**< Maximum number of nodes on a row. */
} datamunge_nn_TapeLayout;

/** @brief Lay out a nonempty tape using four stable downward and upward sweeps.
 *  @param nodes Borrowed nodes with IDs and inputs in range.
 *  @param count Number of nodes.
 *  @param out Receives owned coordinates indexed by node ID.
 *  @return DATAMUNGE_OK or an argument, index, extent or allocation error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_tape_layout(
    const datamunge_nn_TapeNode* nodes,
    size_t                       count,
    datamunge_nn_TapeLayout*     out);

/** @brief Release the coordinates and reset the layout.
 *  @param layout Owned layout or NULL. */
DATAMUNGE_C_API void datamunge_nn_TapeLayout_free(datamunge_nn_TapeLayout* layout);

DATAMUNGE_C_END
#endif
