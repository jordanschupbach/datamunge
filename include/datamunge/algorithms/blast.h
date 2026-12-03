/** @file blast.h
 *  @brief BLAST-style exact-byte word seeding and ungapped X-drop extension, with traces.
 *
 *  Seeds are exact word_size-byte matches, emitted by query offset and then database offset.
 *  Each seed is extended right and then left; a direction stops when its running score falls
 *  more than xdrop below its best prefix score, and keeps its best prefix. The search keeps
 *  HSPs scoring at least min_score, the strictly best (earliest on ties) per diagonal, sorted
 *  by score descending, then query start, database start and length.
 *
 *  C++: datamunge/algorithms/blast.hpp wraps this API.
 *
 *  Reference: Altschul, Gish, Miller, Myers and Lipman (1990), Basic local alignment search
 *  tool, J. Mol. Biol. 215(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_BLAST_H
#define DATAMUNGE_ALGORITHMS_BLAST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A high-scoring segment pair. */
typedef struct datamunge_algorithms_HSP {
  int query_start; /**< Inclusive query offset. */
  int db_start;    /**< Inclusive database offset. */
  int length;      /**< Aligned bytes. */
  int score;       /**< Raw score. */
} datamunge_algorithms_HSP;

/** @brief An exact word match. */
typedef struct datamunge_algorithms_BlastSeed {
  int query_start; /**< Query word offset. */
  int db_start;    /**< Database word offset. */
} datamunge_algorithms_BlastSeed;

/** @brief One inspected pair during extension. */
typedef struct datamunge_algorithms_BlastExtensionStep {
  bool left;             /**< Walking left (right events come first). */
  int query_position;    /**< Query index. */
  int db_position;       /**< Database index. */
  int delta;             /**< Match reward or mismatch penalty. */
  int64_t running_score; /**< Direction-local prefix score. */
  int64_t best_score;    /**< Best direction-local prefix score (empty prefix counts). */
  bool stopped;          /**< Whether this pair crossed the X-drop threshold. */
} datamunge_algorithms_BlastExtensionStep;

/** @brief One seed's extension. Release with datamunge_algorithms_BlastExtensionTrace_free(). */
typedef struct datamunge_algorithms_BlastExtensionTrace {
  datamunge_algorithms_BlastSeed seed;            /**< The seed. */
  datamunge_algorithms_HSP hsp;                   /**< Best seed-containing segment. */
  datamunge_algorithms_BlastExtensionStep* steps; /**< Inspections, right then left. */
  size_t step_count;                              /**< Number of steps. */
} datamunge_algorithms_BlastExtensionTrace;

/** @brief All exact word matches.
 *  @param query Query bytes.
 *  @param query_size Query length.
 *  @param db Database bytes.
 *  @param db_size Database length.
 *  @param word_size Positive word length.
 *  @param out Receives the seeds (datamunge_alloc; release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BLAST word_size must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("BLAST byte coordinates exceed INT_MAX"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_blast_seeds(const char* query, size_t query_size,
                                                                  const char* db, size_t db_size, int word_size,
                                                                  datamunge_algorithms_BlastSeed** out,
                                                                  size_t* count);

/** @brief Extends one exact seed, recording every inspected pair.
 *  @param query Query bytes.
 *  @param query_size Query length.
 *  @param db Database bytes.
 *  @param db_size Database length.
 *  @param seed An in-range exact seed.
 *  @param word_size Positive word length.
 *  @param match Positive reward.
 *  @param mismatch Negative penalty.
 *  @param xdrop Nonnegative drop allowance.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_blast_seeds(), plus DATAMUNGE_INVALID_ARGUMENT ("BLAST
 *          requires match>0, mismatch<0 and xdrop>=0", "BLAST trace requires an in-range exact
 *          seed") and DATAMUNGE_OVERFLOW ("BLAST HSP score exceeds INT_MAX"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_blast_extend_trace(
    const char* query, size_t query_size, const char* db, size_t db_size, datamunge_algorithms_BlastSeed seed,
    int word_size, int match, int mismatch, int xdrop, datamunge_algorithms_BlastExtensionTrace* out);

/** @brief Releases a trace's steps and zeroes them (NULL is accepted).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BlastExtensionTrace_free(datamunge_algorithms_BlastExtensionTrace* trace);

/** @brief Seeds, extends, thresholds and keeps the best HSP per diagonal.
 *  @param query Query bytes.
 *  @param query_size Query length.
 *  @param db Database bytes.
 *  @param db_size Database length.
 *  @param word_size Positive word length.
 *  @param match Positive reward.
 *  @param mismatch Negative penalty.
 *  @param xdrop Nonnegative drop allowance.
 *  @param min_score Smallest reported score.
 *  @param out Receives the HSPs (datamunge_alloc; release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return As datamunge_algorithms_blast_extend_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_blast_search(const char* query, size_t query_size,
                                                                   const char* db, size_t db_size, int word_size,
                                                                   int match, int mismatch, int xdrop, int min_score,
                                                                   datamunge_algorithms_HSP** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BLAST_H */
