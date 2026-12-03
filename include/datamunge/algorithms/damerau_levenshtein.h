/** @file damerau_levenshtein.h
 *  @brief Unrestricted (Lowrance-Wagner) Damerau-Levenshtein distance with complete tables, cell
 *         candidates and executable byte edit scripts, plus the optimal string alignment distance.
 *
 *  C++: datamunge/algorithms/damerau_levenshtein.hpp wraps this API (datamunge::algorithms::
 *  damerau_shape, damerau_levenshtein_distance, damerau_levenshtein_trace, damerau_prefix_distance,
 *  damerau_edit_script, apply_byte_edits, optimal_string_alignment_distance).
 *
 *  Reference: Lowrance and Wagner (1975), An extension of the string-to-string correction problem,
 *  JACM 22(2), 177-183.
 */
#ifndef DATAMUNGE_ALGORITHMS_DAMERAU_LEVENSHTEIN_H
#define DATAMUNGE_ALGORITHMS_DAMERAU_LEVENSHTEIN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Edit move. */
typedef enum datamunge_algorithms_DamerauMove {
  DATAMUNGE_ALGORITHMS_DAMERAU_MATCH = 0,      /**< Equal-byte diagonal. */
  DATAMUNGE_ALGORITHMS_DAMERAU_SUBSTITUTE = 1, /**< Replace one byte. */
  DATAMUNGE_ALGORITHMS_DAMERAU_INSERT = 2,     /**< Insert one byte. */
  DATAMUNGE_ALGORITHMS_DAMERAU_ERASE = 3,      /**< Delete one byte. */
  DATAMUNGE_ALGORITHMS_DAMERAU_TRANSPOSE = 4   /**< Transposition bridge / adjacent swap. */
} datamunge_algorithms_DamerauMove;

/** @brief Table geometry. */
typedef struct datamunge_algorithms_DamerauShape {
  size_t rows;           /**< n+2. */
  size_t columns;        /**< m+2. */
  size_t cells;          /**< rows*columns. */
  size_t interior_cells; /**< n*m. */
  size_t bound;          /**< n+m (infinity marker). */
} datamunge_algorithms_DamerauShape;

/** @brief Actual kernel operations. */
typedef struct datamunge_algorithms_DamerauWork {
  size_t cells_evaluated;         /**< n*m. */
  size_t byte_comparisons;        /**< One per interior cell. */
  size_t byte_matches;            /**< Equal bytes. */
  size_t last_row_updates;        /**< Completed source rows. */
  size_t eligible_transpositions; /**< Cells with a crossed earlier match. */
  size_t selected_transpositions; /**< Cells choosing the bridge. */
} datamunge_algorithms_DamerauWork;

/** @brief Candidates and choice of one interior cell. */
typedef struct datamunge_algorithms_DamerauCell {
  size_t source_prefix;  /**< i. */
  size_t target_prefix;  /**< j. */
  size_t last_source;    /**< Earlier cross-matching source position (0 if none). */
  size_t last_target;    /**< Earlier cross-matching target position (0 if none). */
  size_t diagonal;       /**< Match/substitution candidate. */
  size_t insertion;      /**< Insertion candidate. */
  size_t deletion;       /**< Deletion candidate. */
  size_t transposition;  /**< Bridge candidate (bound when unavailable). */
  size_t value;          /**< Stored minimum. */
  datamunge_algorithms_DamerauMove choice; /**< First minimum in tie order. */
} datamunge_algorithms_DamerauCell;

/** @brief Complete trace. Library-built traces are released with datamunge_algorithms_DamerauTrace_free();
 *  the prefix and script functions also accept caller-built views. */
typedef struct datamunge_algorithms_DamerauTrace {
  const char* source;                     /**< Source bytes. */
  size_t source_size;                     /**< n. */
  const char* target;                     /**< Target bytes. */
  size_t target_size;                     /**< m. */
  datamunge_algorithms_DamerauShape shape; /**< Geometry. */
  size_t distance;                        /**< Distance. */
  const size_t* table;                    /**< Row-major sentinel table. */
  size_t table_size;                      /**< Number of table entries. */
  const datamunge_algorithms_DamerauCell* cells; /**< Interior cells, row-major. */
  size_t cell_count;                      /**< Number of cells. */
  datamunge_algorithms_DamerauWork work;  /**< Work. */
} datamunge_algorithms_DamerauTrace;

/** @brief One literal single-byte edit (a transpose swaps two adjacent bytes). */
typedef struct datamunge_algorithms_ByteEdit {
  datamunge_algorithms_DamerauMove kind; /**< Operation. */
  size_t position;                       /**< Offset in the current string. */
  datamunge_text before;                 /**< Expected bytes. */
  datamunge_text after;                  /**< Replacement bytes. */
} datamunge_algorithms_ByteEdit;

/** @brief Edit script. Release with datamunge_algorithms_ByteEditScript_free(). */
typedef struct datamunge_algorithms_ByteEditScript {
  datamunge_algorithms_ByteEdit* edits; /**< Edits in execution order. */
  size_t count;                         /**< Number of edits. */
  char* bytes;                          /**< Storage behind the edit texts. */
} datamunge_algorithms_ByteEditScript;

/** @brief Table geometry for @p source_bytes and @p target_bytes.
 *  @param source_bytes n.
 *  @param target_bytes m.
 *  @param out Receives the shape.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Damerau: size sum overflow", "Damerau: cell product overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_damerau_shape(size_t source_bytes, size_t target_bytes,
                                                                    datamunge_algorithms_DamerauShape* out);

/** @brief Unrestricted unit-cost Damerau-Levenshtein distance.
 *  @param a Source.
 *  @param b Target.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_damerau_levenshtein_distance(datamunge_text a, datamunge_text b,
                                                                                   size_t* out);

/** @brief Complete table, cells and work.
 *  @param a Source.
 *  @param b Target.
 *  @param max_cells Budget on shape.cells; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Damerau: complete cell cap exceeded", ...);
 *          DATAMUNGE_OVERFLOW ("Damerau: work overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_damerau_levenshtein_trace(datamunge_text a, datamunge_text b,
                                                                                size_t max_cells,
                                                                                datamunge_algorithms_DamerauTrace* out);

/** @brief Releases a library-built trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DamerauTrace_free(datamunge_algorithms_DamerauTrace* trace);

/** @brief Stored distance between prefixes of lengths @p source_prefix and @p target_prefix
 *  (reads only the sizes and the table).
 *  @param trace The trace.
 *  @param source_prefix i.
 *  @param target_prefix j.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("Damerau: prefix outside input"); DATAMUNGE_INVALID_ARGUMENT
 *          ("Damerau: malformed table size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_damerau_prefix_distance(
    const datamunge_algorithms_DamerauTrace* trace, size_t source_prefix, size_t target_prefix, size_t* out);

/** @brief Validated traceback expanded into literal single-byte edits.
 *  @param trace The trace.
 *  @param max_edits Budget on the distance; zero disables it.
 *  @param out Receives the script (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Damerau: malformed trace shape/distance", ...);
 *          DATAMUNGE_LENGTH_ERROR ("Damerau: complete edit cap exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_damerau_edit_script(const datamunge_algorithms_DamerauTrace* trace,
                                                                          size_t max_edits,
                                                                          datamunge_algorithms_ByteEditScript* out);

/** @brief Releases a script and zeroes it (NULL is ignored).
 *  @param script The script. */
DATAMUNGE_C_API void datamunge_algorithms_ByteEditScript_free(datamunge_algorithms_ByteEditScript* script);

/** @brief Applies validated edits in order to a copy of @p source.
 *  @param source Bytes.
 *  @param edits Edits.
 *  @param count Number of edits.
 *  @param out Receives the result (library-allocated and NUL-terminated, release with datamunge_free()).
 *  @param out_size Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ByteEdit: invalid kind/payload", "ByteEdit: expected
 *          bytes differ"); DATAMUNGE_OUT_OF_RANGE ("ByteEdit: current position/span outside string");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_apply_byte_edits(datamunge_text source,
                                                                       const datamunge_algorithms_ByteEdit* edits,
                                                                       size_t count, char** out, size_t* out_size);

/** @brief Optimal string alignment (restricted edit) distance.
 *  @param a Source.
 *  @param b Target.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_optimal_string_alignment_distance(datamunge_text a,
                                                                                       datamunge_text b, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DAMERAU_LEVENSHTEIN_H */
