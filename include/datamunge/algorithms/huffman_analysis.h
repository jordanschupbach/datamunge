/** @file huffman_analysis.h
 *  @brief Huffman fixtures, entropy/length diagnostics, and diagrams of actual count trees. */
#ifndef DATAMUNGE_ALGORITHMS_HUFFMAN_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HUFFMAN_ANALYSIS_H

#include <datamunge/algorithms/huffman_coding.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Borrow the original 89-byte fixture.
 *  @return Static ASCII text including both sentences and their joining space. */
DATAMUNGE_C_API datamunge_text datamunge_algorithms_huffman_example_text(void);

/** @brief Computed numerical diagnostics for complete count/length vectors. */
typedef struct datamunge_algorithms_HuffmanSummary {
  size_t active_symbols; /**< Number of positive-count symbols. */
  double entropy_bits;   /**< Empirical Shannon entropy in bits. */
  double mean_bits;      /**< Count-weighted mean code length. */
  double kraft_sum;      /**< Sum of powers 2^(-length) over positive counts. */
} datamunge_algorithms_HuffmanSummary;

/** @brief Summarize supplied count and length rows without reconstructing a code.
 *  @param counts Borrowed complete original-index frequencies.
 *  @param count Number of counts.
 *  @param lengths Borrowed lengths, zero exactly for absent symbols.
 *  @param length_count Number of lengths.
 *  @param out Receives the numerical summary.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_summary(
    const uint64_t*                      counts,
    size_t                               count,
    const int*                           lengths,
    size_t                               length_count,
    datamunge_algorithms_HuffmanSummary* out);

/** @brief One actual merge's topology and exact decimal parent weight for display. */
typedef struct datamunge_algorithms_HuffmanDiagramMerge {
  size_t         left;   /**< Original left-child index. */
  size_t         right;  /**< Original right-child index. */
  size_t         parent; /**< Original parent index. */
  datamunge_text weight; /**< Nonempty decimal parent weight. */
} datamunge_algorithms_HuffmanDiagramMerge;

/** @brief Validate and render original count-tree topology without rebuilding the code.
 *  @param counts Borrowed complete original-index frequencies.
 *  @param count Number of frequencies.
 *  @param lengths Borrowed actual lengths.
 *  @param length_count Number of lengths, must equal count.
 *  @param nodes Borrowed original-index construction-tree nodes.
 *  @param node_count Number of nodes.
 *  @param root Actual root index, or no-node sentinel for an empty tree.
 *  @param active_symbols Recorded positive-count support size.
 *  @param merges Borrowed actual merge topology and parent weight labels.
 *  @param merge_count Number of merge records.
 *  @param max_leaves Complete display cap, or zero to disable.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_tree_diagram(
    const uint64_t*                                 counts,
    size_t                                          count,
    const int*                                      lengths,
    size_t                                          length_count,
    const datamunge_algorithms_HuffmanCountNode*    nodes,
    size_t                                          node_count,
    size_t                                          root,
    size_t                                          active_symbols,
    const datamunge_algorithms_HuffmanDiagramMerge* merges,
    size_t                                          merge_count,
    size_t                                          max_leaves,
    datamunge_plot_Diagram**                        out);

DATAMUNGE_C_END
#endif
