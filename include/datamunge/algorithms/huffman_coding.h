/** @file huffman_coding.h
 *  @brief Huffman construction over byte strings or count vectors with exact 256-bit weights,
 *         recorded merges, and checked byte encode/decode against a decoding tree.
 *
 *  Construction pops the two smallest (weight, creation id) items from a min-heap; the first popped
 *  child takes bit 0. Weights, costs and totals are exact nonnegative 256-bit integers
 *  (datamunge_algorithms_HuffmanWeight), printable with datamunge_algorithms_huffman_weight_text().
 *
 *  C++: datamunge/algorithms/huffman_coding.hpp wraps this API.
 *
 *  Reference: D. A. Huffman (1952), A method for the construction of minimum-redundancy codes,
 *  Proceedings of the IRE 40(9).
 */
#ifndef DATAMUNGE_ALGORITHMS_HUFFMAN_CODING_H
#define DATAMUNGE_ALGORITHMS_HUFFMAN_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief "No node" sentinel for count-tree indices ((size_t)-1). */
#define DATAMUNGE_ALGORITHMS_HUFFMAN_NO_NODE ((size_t)-1)

/** @brief Exact nonnegative 256-bit integer, little-endian base 2^32 limbs. */
typedef struct datamunge_algorithms_HuffmanWeight {
  uint32_t words[8]; /**< Limbs, least significant first. */
} datamunge_algorithms_HuffmanWeight;

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_HuffmanOptions {
  size_t max_input_entries; /**< Input element cap (source bytes or count positions). */
  size_t max_merge_records; /**< Merge-record cap; checked only when merges are recorded. */
} datamunge_algorithms_HuffmanOptions;

/** @brief Construction-tree node. */
typedef struct datamunge_algorithms_HuffmanCountNode {
  size_t symbol; /**< Count index at a leaf, 0 otherwise. */
  int leaf;      /**< Nonzero for a positive-count symbol. */
  size_t left;   /**< First popped child (bit 0), or the no-node sentinel. */
  size_t right;  /**< Second popped child (bit 1), or the no-node sentinel. */
} datamunge_algorithms_HuffmanCountNode;

/** @brief Work counters. */
typedef struct datamunge_algorithms_HuffmanWork {
  size_t histogram_bytes; /**< Byte-histogram visits (0 for count input). */
  size_t counts_visited;  /**< Count entries scanned, zeros included. */
  size_t heap_pushes;     /**< Leaf and parent insertions. */
  size_t heap_pops;       /**< Child removals (excluding the final root peek). */
  size_t tree_visits;     /**< Nodes visited assigning lengths. */
} datamunge_algorithms_HuffmanWork;

/** @brief Count-vector construction. Release with datamunge_algorithms_HuffmanCountsRun_free(). */
typedef struct datamunge_algorithms_HuffmanCountsRun {
  int* lengths;                                  /**< Code length per count index (0 when absent). */
  size_t length_count;                           /**< Number of counts. */
  datamunge_algorithms_HuffmanCountNode* nodes;  /**< Construction tree. */
  size_t node_count;                             /**< Number of nodes (0 for empty support). */
  size_t root;                                   /**< Root index or the no-node sentinel. */
  size_t active_symbols;                         /**< Positive-count symbols. */
  datamunge_algorithms_HuffmanWeight total_weight;  /**< Sum of counts. */
  datamunge_algorithms_HuffmanWeight weighted_bits; /**< Sum of count * length. */
  datamunge_algorithms_HuffmanWeight merge_cost;    /**< Sum of parent weights. */
  datamunge_algorithms_HuffmanWork work;         /**< Work counters. */
} datamunge_algorithms_HuffmanCountsRun;

/** @brief One merge (two pops and a parent push). */
typedef struct datamunge_algorithms_HuffmanMerge {
  size_t left;                                      /**< First popped id (bit 0). */
  size_t right;                                     /**< Second popped id (bit 1). */
  size_t parent;                                    /**< New parent id. */
  datamunge_algorithms_HuffmanWeight left_weight;   /**< Weight of the first. */
  datamunge_algorithms_HuffmanWeight right_weight;  /**< Weight of the second. */
  datamunge_algorithms_HuffmanWeight parent_weight; /**< Their sum. */
} datamunge_algorithms_HuffmanMerge;

/** @brief Count construction with merges. Release with datamunge_algorithms_HuffmanCountsTrace_free(). */
typedef struct datamunge_algorithms_HuffmanCountsTrace {
  datamunge_algorithms_HuffmanCountsRun run; /**< The construction. */
  datamunge_algorithms_HuffmanMerge* merges; /**< Merges in order. */
  size_t merge_count;                        /**< Number of merges. */
} datamunge_algorithms_HuffmanCountsTrace;

/** @brief Byte decoding-tree node (the historical C++ layout). */
typedef struct datamunge_algorithms_HuffmanCodeNode {
  char symbol; /**< Byte at a leaf. */
  int leaf;    /**< Nonzero at a leaf. */
  int left;    /**< Child for bit 0, -1 at a leaf. */
  int right;   /**< Child for bit 1, -1 at a leaf. */
} datamunge_algorithms_HuffmanCodeNode;

/** @brief Byte code: decoding tree plus codeword table.
 *
 *  Produced by the build functions (owned; release with the build free functions), or filled by
 *  a caller as a borrowed view for validate/encode/decode/average (then `order` and `storage` are
 *  ignored). */
typedef struct datamunge_algorithms_HuffmanCode {
  datamunge_algorithms_HuffmanCodeNode* tree; /**< Nodes. */
  size_t tree_size;                           /**< Number of nodes. */
  int root;                                   /**< Root, or -1 for the empty code. */
  const char* codes[256];                     /**< Codeword ('0'/'1' text) per unsigned byte; NULL if absent. */
  size_t code_sizes[256];                     /**< Codeword lengths. */
  size_t code_count;                          /**< Number of present codewords. */
  unsigned char order[256];                   /**< Built codes: symbols in leaf-visit order. */
  char* storage;                              /**< Built codes: owned codeword text. */
} datamunge_algorithms_HuffmanCode;

/** @brief Byte construction. Release with datamunge_algorithms_HuffmanBuildRun_free(). */
typedef struct datamunge_algorithms_HuffmanBuildRun {
  datamunge_algorithms_HuffmanCode code;              /**< Projected byte code. */
  datamunge_algorithms_HuffmanCountsRun construction; /**< 256-position construction. */
} datamunge_algorithms_HuffmanBuildRun;

/** @brief Byte construction with merges. Release with datamunge_algorithms_HuffmanBuildTrace_free(). */
typedef struct datamunge_algorithms_HuffmanBuildTrace {
  datamunge_algorithms_HuffmanBuildRun run;  /**< The construction. */
  uint64_t frequencies[256];                 /**< Byte histogram. */
  datamunge_algorithms_HuffmanMerge* merges; /**< Merges in order. */
  size_t merge_count;                        /**< Number of merges. */
} datamunge_algorithms_HuffmanBuildTrace;

/** @brief Writes a weight in decimal.
 *  @param weight The value.
 *  @param out At least 80 bytes; receives NUL-terminated digits ("0" for zero).
 *  @return Number of digits. */
DATAMUNGE_C_API size_t datamunge_algorithms_huffman_weight_text(const datamunge_algorithms_HuffmanWeight* weight,
                                                                char* out);

/** @brief Builds from counts.
 *  @param counts Counts.
 *  @param n Number of counts.
 *  @param options Caps.
 *  @param out Receives the construction (zeroed first).
 *  @return DATAMUNGE_LENGTH_ERROR ("Huffman policy limit", "Huffman container size", ...);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_counts_run(const uint64_t* counts, size_t n,
                                                                         datamunge_algorithms_HuffmanOptions options,
                                                                         datamunge_algorithms_HuffmanCountsRun* out);

/** @brief datamunge_algorithms_huffman_counts_run() recording merges (merge cap applies).
 *  @param counts Counts.
 *  @param n Number of counts.
 *  @param options Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_huffman_counts_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_counts_trace(const uint64_t* counts, size_t n,
                                                                           datamunge_algorithms_HuffmanOptions options,
                                                                           datamunge_algorithms_HuffmanCountsTrace* out);

/** @brief Builds a byte code from text.
 *  @param text Bytes.
 *  @param size Number of bytes.
 *  @param options Caps (the input cap applies to @p size).
 *  @param out Receives the code and construction.
 *  @return As datamunge_algorithms_huffman_counts_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_build_run(const char* text, size_t size,
                                                                        datamunge_algorithms_HuffmanOptions options,
                                                                        datamunge_algorithms_HuffmanBuildRun* out);

/** @brief datamunge_algorithms_huffman_build_run() recording merges and the histogram.
 *  @param text Bytes.
 *  @param size Number of bytes.
 *  @param options Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_huffman_counts_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_build_trace(const char* text, size_t size,
                                                                          datamunge_algorithms_HuffmanOptions options,
                                                                          datamunge_algorithms_HuffmanBuildTrace* out);

/** @brief Checks a code: connected full tree of at most 511 nodes, unique leaves, and codewords
 *         equal to the root-to-leaf paths ("0" for a lone leaf). The empty code (root -1, no
 *         nodes, no codewords) is valid.
 *  @param code The code (borrowed).
 *  @return DATAMUNGE_INVALID_ARGUMENT naming the broken invariant. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_validate(const datamunge_algorithms_HuffmanCode* code);

/** @brief Encodes bytes.
 *  @param code A valid code.
 *  @param text Bytes.
 *  @param size Number of bytes.
 *  @param out Receives a library-allocated NUL-terminated bit string (free with datamunge_free()).
 *  @param out_size Receives its length.
 *  @return As datamunge_algorithms_huffman_validate(); DATAMUNGE_OUT_OF_RANGE for a byte without
 *          a codeword; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_encode(const datamunge_algorithms_HuffmanCode* code,
                                                                     const char* text, size_t size, char** out,
                                                                     size_t* out_size);

/** @brief Decodes a '0'/'1' string.
 *  @param code A valid code.
 *  @param bits Bit characters.
 *  @param size Number of characters.
 *  @param out Receives library-allocated NUL-terminated bytes (free with datamunge_free()).
 *  @param out_size Receives the byte count.
 *  @return As datamunge_algorithms_huffman_validate(); DATAMUNGE_INVALID_ARGUMENT for nonbinary,
 *          unmatched or incomplete payloads; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_decode(const datamunge_algorithms_HuffmanCode* code,
                                                                     const char* bits, size_t size, char** out,
                                                                     size_t* out_size);

/** @brief Mean codeword length over the bytes of a text (0 for empty text).
 *  @param code A valid code.
 *  @param text Bytes.
 *  @param size Number of bytes.
 *  @param out Receives the mean.
 *  @return As datamunge_algorithms_huffman_encode(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_huffman_average_bits(const datamunge_algorithms_HuffmanCode* code,
                                                                           const char* text, size_t size, double* out);

/** @brief Releases a counts run (accepts NULL) and zeroes it. @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HuffmanCountsRun_free(datamunge_algorithms_HuffmanCountsRun* run);
/** @brief Releases a counts trace (accepts NULL) and zeroes it. @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HuffmanCountsTrace_free(datamunge_algorithms_HuffmanCountsTrace* trace);
/** @brief Releases a build run (accepts NULL) and zeroes it. @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HuffmanBuildRun_free(datamunge_algorithms_HuffmanBuildRun* run);
/** @brief Releases a build trace (accepts NULL) and zeroes it. @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HuffmanBuildTrace_free(datamunge_algorithms_HuffmanBuildTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HUFFMAN_CODING_H */
