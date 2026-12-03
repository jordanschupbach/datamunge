/** @file needleman_wunsch.h
 *  @brief Needleman-Wunsch global alignment with the full score table, work counters and
 *         optional fill/traceback records.
 *
 *  Bytes are compared exactly; '-' is reserved for inserted gaps. Recurrence ties keep the
 *  first maximum in diagonal, up, left order, and the traceback prefers diagonal, then up,
 *  then left. Scores are admitted conservatively so that no int arithmetic can overflow.
 *
 *  C++: datamunge/algorithms/needleman_wunsch.hpp wraps this API.
 *
 *  Reference: S. B. Needleman and C. D. Wunsch (1970), A general method applicable to the
 *  search for similarities in the amino acid sequence of two proteins, Journal of Molecular
 *  Biology 48(3), 443-453.
 */
#ifndef DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_H
#define DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_H

#include <datamunge/algorithms/alignment_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Recurrence/traceback direction. */
typedef enum datamunge_algorithms_NeedlemanWunschMove {
  DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_DIAGONAL = 0, /**< Consume one byte of each input. */
  DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_UP = 1,       /**< Consume a first-input byte. */
  DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_LEFT = 2      /**< Consume a second-input byte. */
} datamunge_algorithms_NeedlemanWunschMove;

/** @brief Caps (zero disables each); the C++ defaults are 1e6 and 1e6. */
typedef struct datamunge_algorithms_NeedlemanWunschOptions {
  size_t max_cells;         /**< Cap on (n+1)(m+1) table values. */
  size_t max_trace_entries; /**< Cap on captured trace units. */
} datamunge_algorithms_NeedlemanWunschOptions;

/** @brief Library-owned alignment, score table and work. Release with
 *         datamunge_algorithms_NeedlemanWunschRun_free(). */
typedef struct datamunge_algorithms_NeedlemanWunschRun {
  datamunge_algorithms_Alignment alignment; /**< Optimal alignment, diagonal-first traceback. */
  int* scores;                 /**< rows x columns row-major score table. */
  size_t rows;                 /**< n + 1. */
  size_t columns;              /**< m + 1. */
  size_t cells;                /**< rows * columns. */
  size_t boundary_assignments; /**< Border writes, n + m + 2. */
  size_t interior_cells;       /**< Recurrence cells, n * m. */
  size_t traceback_steps;      /**< Emitted alignment columns. */
  size_t diagonal_steps;       /**< Traceback diagonal moves. */
  size_t up_steps;             /**< Traceback up moves. */
  size_t left_steps;           /**< Traceback left moves. */
} datamunge_algorithms_NeedlemanWunschRun;

/** @brief One interior recurrence cell. */
typedef struct datamunge_algorithms_NeedlemanWunschCell {
  size_t i;                                        /**< First-prefix length. */
  size_t j;                                        /**< Second-prefix length. */
  int diagonal;                                    /**< Diagonal candidate. */
  int up;                                          /**< Up candidate. */
  int left;                                        /**< Left candidate. */
  int score;                                       /**< Committed first maximum. */
  datamunge_algorithms_NeedlemanWunschMove chosen; /**< Its direction. */
} datamunge_algorithms_NeedlemanWunschCell;

/** @brief One traceback move (emitted from the bottom-right corner). */
typedef struct datamunge_algorithms_NeedlemanWunschTraceback {
  size_t i_before;                               /**< First coordinate before the move. */
  size_t j_before;                               /**< Second coordinate before the move. */
  size_t i_after;                                /**< First coordinate after the move. */
  size_t j_after;                                /**< Second coordinate after the move. */
  datamunge_algorithms_NeedlemanWunschMove move; /**< Selected branch. */
  char a;                                        /**< First output byte. */
  char b;                                        /**< Second output byte. */
} datamunge_algorithms_NeedlemanWunschTraceback;

/** @brief Library-owned inputs, run and records. Release with
 *         datamunge_algorithms_NeedlemanWunschTrace_free(). */
typedef struct datamunge_algorithms_NeedlemanWunschTrace {
  char* a;                                        /**< Copy of the first input (NUL-terminated). */
  size_t a_size;                                  /**< Its length. */
  char* b;                                        /**< Copy of the second input (NUL-terminated). */
  size_t b_size;                                  /**< Its length. */
  datamunge_algorithms_AlignmentScoring scoring;  /**< Scores used. */
  datamunge_algorithms_NeedlemanWunschRun run;    /**< Result, table and work. */
  datamunge_algorithms_NeedlemanWunschCell* cells; /**< Interior records in row-major order. */
  size_t cell_count;                              /**< Number of cells. */
  datamunge_algorithms_NeedlemanWunschTraceback* traceback; /**< Traceback moves in order. */
  size_t traceback_count;                         /**< Number of moves. */
  size_t captured_entries;                        /**< Admitted logical history units. */
} datamunge_algorithms_NeedlemanWunschTrace;

/** @brief Lower-case name of a move ("diagonal", "up", "left"; "unknown" otherwise).
 *  @param move A datamunge_algorithms_NeedlemanWunschMove value.
 *  @return Static NUL-terminated name. */
DATAMUNGE_C_API const char* datamunge_algorithms_needleman_wunsch_move_name(int move);

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_NeedlemanWunschRun_free(datamunge_algorithms_NeedlemanWunschRun* r);
/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NeedlemanWunschTrace_free(datamunge_algorithms_NeedlemanWunschTrace* t);

/** @brief Optimal global alignment without caps.
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param out Receives the alignment.
 *  @return As datamunge_algorithms_needleman_wunsch_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_needleman_wunsch(const char* a, size_t a_size, const char* b,
                                                                       size_t b_size,
                                                                       datamunge_algorithms_AlignmentScoring scoring,
                                                                       datamunge_algorithms_Alignment* out);

/** @brief Optimal global alignment with the table and work counters.
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Needleman-Wunsch: input '-' reserved for
 *          inserted gaps"); DATAMUNGE_LENGTH_ERROR ("Needleman-Wunsch: input/output length
 *          limit", "Needleman-Wunsch: count overflow", "Needleman-Wunsch: geometry overflow",
 *          "Needleman-Wunsch: table byte geometry overflow", "Needleman-Wunsch: complete cell
 *          cap exceeded"); DATAMUNGE_OVERFLOW ("Needleman-Wunsch: conservative int score
 *          domain"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_needleman_wunsch_run(
    const char* a, size_t a_size, const char* b, size_t b_size, datamunge_algorithms_AlignmentScoring scoring,
    datamunge_algorithms_NeedlemanWunschOptions options, datamunge_algorithms_NeedlemanWunschRun* out);

/** @brief The run with every fill cell and traceback move recorded.
 *  @param a First bytes.
 *  @param a_size Its length.
 *  @param b Second bytes.
 *  @param b_size Its length.
 *  @param scoring Integer linear scores.
 *  @param options Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_needleman_wunsch_run(), plus DATAMUNGE_LENGTH_ERROR
 *          ("Needleman-Wunsch: capture quota exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_needleman_wunsch_trace(
    const char* a, size_t a_size, const char* b, size_t b_size, datamunge_algorithms_AlignmentScoring scoring,
    datamunge_algorithms_NeedlemanWunschOptions options, datamunge_algorithms_NeedlemanWunschTrace* out);

/** @brief Built-in demonstration input pairs.
 *  @param first Receives a static array of first strings (may be NULL).
 *  @param second Receives a static array of second strings (may be NULL).
 *  @return The number of pairs. */
DATAMUNGE_C_API size_t datamunge_algorithms_needleman_wunsch_demo_pairs(const char* const** first,
                                                                        const char* const** second);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_H */
