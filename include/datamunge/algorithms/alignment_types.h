/** @file alignment_types.h
 *  @brief Shared byte-alignment scoring and gapped-row result types.
 *
 *  C++: datamunge/algorithms/alignment_types.hpp (AlignmentScoring, Alignment) holds the same
 *  fields; the C pairwise aligners (needleman_wunsch, hirschberg, smith_waterman) use these.
 */
#ifndef DATAMUNGE_ALGORITHMS_ALIGNMENT_TYPES_H
#define DATAMUNGE_ALGORITHMS_ALIGNMENT_TYPES_H

#include <datamunge/base/alloc.h>
#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Symmetric linear-gap integer scores (C++ defaults: match 2, mismatch -1, gap -2). */
typedef struct datamunge_algorithms_AlignmentScoring {
  int match;    /**< Score for equal aligned bytes. */
  int mismatch; /**< Score for unequal aligned bytes. */
  int gap;      /**< Score for one byte aligned against an inserted gap. */
} datamunge_algorithms_AlignmentScoring;

/** @brief The default scoring {2, -1, -2}.
 *  @return The scoring. */
DATAMUNGE_C_INLINE datamunge_algorithms_AlignmentScoring datamunge_algorithms_AlignmentScoring_default(void) {
  datamunge_algorithms_AlignmentScoring s;
  s.match = 2;
  s.mismatch = -1;
  s.gap = -2;
  return s;
}

/** @brief Score and equal-length gapped rows ('-' marks a gap). The rows are NUL-terminated,
 *         library-allocated; release them with datamunge_algorithms_Alignment_free(). */
typedef struct datamunge_algorithms_Alignment {
  int score;         /**< The producing algorithm's optimal score. */
  char* a_aligned;   /**< First row with '-' for gaps. */
  size_t a_size;     /**< Length of a_aligned. */
  char* b_aligned;   /**< Second row with '-' for gaps. */
  size_t b_size;     /**< Length of b_aligned. */
} datamunge_algorithms_Alignment;

/** @brief Releases an alignment's rows and zeroes it (NULL is accepted).
 *  @param alignment The alignment. */
DATAMUNGE_C_INLINE void datamunge_algorithms_Alignment_free(datamunge_algorithms_Alignment* alignment) {
  if (!alignment) return;
  datamunge_free(alignment->a_aligned);
  datamunge_free(alignment->b_aligned);
  alignment->score = 0;
  alignment->a_aligned = NULL;
  alignment->a_size = 0;
  alignment->b_aligned = NULL;
  alignment->b_size = 0;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ALIGNMENT_TYPES_H */
