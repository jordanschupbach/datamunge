/** @file graph_walks.h
 *  @brief Seeded graph walks and skip-gram context pairs. */
#ifndef DATAMUNGE_NN_GRAPH_WALKS_H
#define DATAMUNGE_NN_GRAPH_WALKS_H

#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Parameters of a node walk corpus. */
typedef struct datamunge_nn_NodeWalkOptions {
  int    per_node; /**< Positive number of walks starting at every node. */
  int    length;   /**< Walk length, including the start, at least two. */
  int    window;   /**< Positive radius of the context window. */
  double p;        /**< Positive finite return parameter. */
  double q;        /**< Positive finite outward parameter. */
} datamunge_nn_NodeWalkOptions;

/** @brief Owned corpus buffers, packed in row-major order. */
typedef struct datamunge_nn_NodeWalkCorpus {
  int64_t  walk_rows; /**< Number of rows in walks and draws. */
  int64_t  pair_rows; /**< Number of ordered context pairs. */
  int32_t* walks;     /**< [walk_rows,length] node IDs. */
  double*  draws;     /**< [walk_rows,length-1] open-interval uniforms. */
  int32_t* pairs;     /**< [pair_rows,2] center and context IDs. */
} datamunge_nn_NodeWalkCorpus;

/** @brief Read the next 32-bit word from a caller-owned random stream. */
typedef datamunge_status (*datamunge_nn_NodeWalkNext)(void* user, uint32_t* word);

/** @brief Generate one walk per node per round and ordered skip-gram pairs within each walk.
 *  First hops are uniform. Later hops weigh a return by 1/p, a neighbor of the previous
 *  node by one, and an outward edge by 1/q. Validate the graph and allocate the corpus
 *  before drawing. Success transfers ownership to out.
 *  @param storage Borrowed CPU adjacency storage origin.
 *  @param adjacency Square Int32/64 binary adjacency layout, in source/destination order.
 *                   A rank of SIZE_MAX represents an undefined operand.
 *  @param host Whether adjacency resides on the CPU.
 *  @param options Walk and transition parameters.
 *  @param next Provider of one uniform 32-bit word per transition.
 *  @param user Opaque pointer passed to next.
 *  @param out Receives a new corpus on success. Release it with
 * datamunge_nn_node_walk_corpus_clear().
 *  @return DATAMUNGE_OK, a validation or allocation error, or a callback failure.
 *  @par Example
 *  @code{.c}
 *  const int32_t edges[] = {0, 1, 1, 0};
 *  const int64_t shape[] = {2, 2};
 *  datamunge_nn_TensorLayout adjacency = {shape, NULL, 2, 0, sizeof edges, DATAMUNGE_NN_INT32};
 *  datamunge_nn_NodeWalkCorpus corpus = {0};
 *  // next_word is the caller's random provider.
 *  datamunge_nn_node_walk_corpus(edges, adjacency, true, (datamunge_nn_NodeWalkOptions){1, 3, 1, 1,
 * 1}, next_word, user, &corpus);
 *  // The walks are {0,1,0} and {1,0,1}.
 *  datamunge_nn_node_walk_corpus_clear(&corpus);
 *  @endcode
 *  @par References
 *  - Perozzi, Al-Rfou, and Skiena (2014), DeepWalk. https://arxiv.org/abs/1403.6652
 *  - Grover and Leskovec (2016), node2vec. https://arxiv.org/abs/1607.00653
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_node_walk_corpus(
    const void*                  storage,
    datamunge_nn_TensorLayout    adjacency,
    bool                         host,
    datamunge_nn_NodeWalkOptions options,
    datamunge_nn_NodeWalkNext    next,
    void*                        user,
    datamunge_nn_NodeWalkCorpus* out);

/** @brief Release all corpus buffers and reset the descriptor to zero.
 *  @param corpus Owned descriptor, a zero-initialized descriptor, or NULL.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_NodeWalkCorpus corpus = {0};
 *  datamunge_nn_node_walk_corpus_clear(&corpus);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_nn_node_walk_corpus_clear(datamunge_nn_NodeWalkCorpus* corpus);

DATAMUNGE_C_END
#endif
