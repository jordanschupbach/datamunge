/** @file trigram_search.h
 *  @brief Padded, ASCII-case-folded byte trigram sets, Jaccard similarity and stable rankings.
 *
 *  C++: datamunge/algorithms/trigram_search.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRIGRAM_SEARCH_H
#define DATAMUNGE_ALGORITHMS_TRIGRAM_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One ranked candidate. */
typedef struct datamunge_algorithms_TrigramScore {
  double score; /**< Jaccard similarity to the query. */
  size_t index; /**< Candidate index. */
} datamunge_algorithms_TrigramScore;

/** @brief Distinct trigrams of "  " + fold(s) + " " in byte-lexicographic order.
 *
 *  Only ASCII A-Z are folded; empty input yields the single trigram "   ".
 *  @param s Bytes (embedded NUL allowed).
 *  @param out Receives @p count packed 3-byte trigrams (not NUL-terminated); release with
 *         datamunge_free().
 *  @param count Receives the number of trigrams.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trigrams(datamunge_text s, char** out, size_t* count);

/** @brief Jaccard similarity of the two trigram sets (1 when both are empty).
 *  @param a First string.  @param b Second string.  @param out Receives the similarity.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trigram_similarity(datamunge_text a, datamunge_text b, double* out);

/** @brief Ranks candidates by descending similarity to @p query; ties keep input order.
 *  @param candidates Candidate strings (may be NULL when @p n is 0).  @param n Candidate count.
 *  @param query The query.  @param out Caller buffer of @p n entries.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trigram_search(const datamunge_text* candidates, size_t n,
                                                                     datamunge_text query,
                                                                     datamunge_algorithms_TrigramScore* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRIGRAM_SEARCH_H */
