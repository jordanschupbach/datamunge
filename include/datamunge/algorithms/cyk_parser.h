/** @file cyk_parser.h
 *  @brief Byte-oriented Cocke-Younger-Kasami recognition for binary normal-form grammars, with
 *         complete charts, first witnesses, exact work counts and first-parse recovery.
 *
 *  C++: datamunge/algorithms/cyk_parser.hpp wraps this API (datamunge::algorithms::cyk_shape,
 *  cyk_analyze, cyk_cell, cyk_first_parse, cyk_recognize).
 *
 *  Reference: Younger (1967), Recognition and parsing of context-free languages in time n^3,
 *  Information and Control 10(2), 189-208.
 */
#ifndef DATAMUNGE_ALGORITHMS_CYK_PARSER_H
#define DATAMUNGE_ALGORITHMS_CYK_PARSER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A terminal production nonterminal -> byte. */
typedef struct datamunge_algorithms_CykTerminalRule {
  char terminal;   /**< The byte. */
  int nonterminal; /**< Left-hand id. */
} datamunge_algorithms_CykTerminalRule;

/** @brief A binary normal-form grammar with arbitrary integer ids (read-only view). */
typedef struct datamunge_algorithms_CNFGrammar {
  int start;                                         /**< Start id. */
  const datamunge_algorithms_CykTerminalRule* unary; /**< Terminal productions; per byte, in order. */
  size_t unary_count;                                /**< Number of terminal productions. */
  const int (*binary)[3];                            /**< Ordered {lhs, left, right} productions. */
  size_t binary_count;                               /**< Number of binary productions. */
} datamunge_algorithms_CNFGrammar;

/** @brief CYK geometry and worst-case sizes. */
typedef struct datamunge_algorithms_CykShape {
  size_t input_size;        /**< n. */
  size_t nonterminal_count; /**< m. */
  size_t binary_rule_count; /**< r. */
  size_t cells;             /**< n(n+1)/2. */
  size_t splits;            /**< (n-1)n(n+1)/6. */
  size_t state_slots;       /**< cells*m. */
  size_t max_rule_tests;    /**< splits*r. */
} datamunge_algorithms_CykShape;

/** @brief Actual operations of one run. */
typedef struct datamunge_algorithms_CykWork {
  size_t terminal_lookups;     /**< One per input byte. */
  size_t terminal_rule_tests;  /**< Terminal candidates examined. */
  size_t split_points;         /**< Splits visited. */
  size_t skipped_empty_splits; /**< Splits with an empty child cell. */
  size_t binary_rule_tests;    /**< Rules tested at nonempty splits. */
  size_t matching_rules;       /**< Rules whose children both hold. */
  size_t new_states;           /**< Distinct memberships inserted. */
} datamunge_algorithms_CykWork;

/** @brief First witness of one nonterminal in a cell. */
typedef struct datamunge_algorithms_CykEntry {
  int nonterminal;    /**< Original id. */
  size_t left_length; /**< Split for binary witnesses; 0 for a terminal. */
  int left;           /**< Left child id (binary). */
  int right;          /**< Right child id (binary). */
  size_t binary_rule; /**< Rule index, or SIZE_MAX for a terminal. */
  char terminal;      /**< Byte (terminal witnesses). */
} datamunge_algorithms_CykEntry;

/** @brief One chart cell. */
typedef struct datamunge_algorithms_CykCell {
  size_t begin;                           /**< Start offset. */
  size_t length;                          /**< Positive span length. */
  const datamunge_algorithms_CykEntry* entries; /**< Memberships sorted by original id. */
  size_t entry_count;                     /**< Number of memberships. */
} datamunge_algorithms_CykCell;

/** @brief Complete chart. Library-built analyses are released with datamunge_algorithms_CykAnalysis_free();
 *  datamunge_algorithms_cyk_first_parse() also accepts caller-built views. */
typedef struct datamunge_algorithms_CykAnalysis {
  const char* input;                   /**< Input bytes. */
  size_t input_size;                   /**< n. */
  int start_symbol;                    /**< Start id. */
  bool accepted;                       /**< Whether the start derives the input. */
  const int* nonterminals;             /**< Sorted distinct ids. */
  size_t nonterminal_count;            /**< Number of ids. */
  datamunge_algorithms_CykShape shape; /**< Geometry. */
  datamunge_algorithms_CykWork work;   /**< Work. */
  const datamunge_algorithms_CykCell* cells; /**< Triangle in (length, begin) order. */
  size_t cell_count;                   /**< Number of cells. */
} datamunge_algorithms_CykAnalysis;

/** @brief One preorder parse node. */
typedef struct datamunge_algorithms_CykParseNode {
  int nonterminal;    /**< Original id. */
  size_t begin;       /**< Start offset. */
  size_t length;      /**< Yield length. */
  size_t left_child;  /**< Child index, or SIZE_MAX for a leaf. */
  size_t right_child; /**< Child index, or SIZE_MAX for a leaf. */
  char terminal;      /**< Leaf byte. */
} datamunge_algorithms_CykParseNode;

/** @brief Exact geometry without allocating.
 *  @param input_size n.
 *  @param nonterminal_count m (positive).
 *  @param binary_rule_count r.
 *  @param out Receives the shape.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CYK: nonterminal count must include start");
 *          DATAMUNGE_LENGTH_ERROR ("CYK: size sum overflow", "CYK: size product overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_shape(size_t input_size, size_t nonterminal_count,
                                                                size_t binary_rule_count,
                                                                datamunge_algorithms_CykShape* out);

/** @brief Whether @p grammar derives @p input (false for empty input).
 *  @param grammar The grammar.
 *  @param input Bytes.
 *  @param input_size Number of bytes.
 *  @param out Receives the answer.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_recognize(const datamunge_algorithms_CNFGrammar* grammar,
                                                                    const char* input, size_t input_size, bool* out);

/** @brief Complete chart and work of one run.
 *  @param grammar The grammar.
 *  @param input Bytes.
 *  @param input_size Number of bytes.
 *  @param max_states Budget on shape.state_slots; zero disables it.
 *  @param max_rule_tests Budget on shape.max_rule_tests; zero disables it.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("CYK: complete potential capacity cap exceeded",
 *          "CYK: chart capacity exceeded", ...); DATAMUNGE_OVERFLOW ("CYK: work count overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_analyze(const datamunge_algorithms_CNFGrammar* grammar,
                                                                  const char* input, size_t input_size,
                                                                  size_t max_states, size_t max_rule_tests,
                                                                  datamunge_algorithms_CykAnalysis* out);

/** @brief Releases a library-built analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_CykAnalysis_free(datamunge_algorithms_CykAnalysis* analysis);

/** @brief Index of cell (@p begin, @p length) in a chart of @p cell_count cells over @p input_size bytes.
 *  @param input_size n.
 *  @param cell_count Number of cells in the chart.
 *  @param begin Start offset.
 *  @param length Positive length.
 *  @param out Receives the index.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("CYK: invalid cell span"); DATAMUNGE_INVALID_ARGUMENT
 *          ("CYK: malformed chart size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_cell_index(size_t input_size, size_t cell_count,
                                                                     size_t begin, size_t length, size_t* out);

/** @brief Checks that a stored cell has the requested coordinates.
 *  @param cell_begin Stored start.
 *  @param cell_length Stored length.
 *  @param begin Requested start.
 *  @param length Requested length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CYK: malformed cell coordinates"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_check_cell(size_t cell_begin, size_t cell_length,
                                                                     size_t begin, size_t length);

/** @brief Recovers the first-witness parse in preorder (empty when not accepted).
 *  @param analysis A chart (library-built or caller-edited).
 *  @param max_nodes Budget on the 2n-1 nodes; zero disables it.
 *  @param out Receives the nodes (library-allocated, release with datamunge_free()).
 *  @param count Receives the node count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CYK: malformed chart size", "CYK: duplicate
 *          witness", "CYK: missing child witness", ...); DATAMUNGE_OUT_OF_RANGE; DATAMUNGE_LENGTH_ERROR
 *          ("CYK: complete parse-node cap exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cyk_first_parse(const datamunge_algorithms_CykAnalysis* analysis,
                                                                      size_t max_nodes,
                                                                      datamunge_algorithms_CykParseNode** out,
                                                                      size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CYK_PARSER_H */
