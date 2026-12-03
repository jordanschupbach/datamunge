/** @file hamming_distance.h
 *  @brief Byte/bit Hamming comparisons, finite-code geometry and Hamming shells.
 *
 *  C++: datamunge/algorithms/hamming_distance.hpp wraps this API (hamming_bit_distance,
 *  hamming_comparison, plot_hamming_comparison, hamming_distance_matrix, hamming_code_summary,
 *  hamming_nearest, hamming_shells). The C++ functions build DataFrame/DenseMatrix results
 *  from the arrays returned here.
 *
 *  Reference: R. W. Hamming (1950), Error Detecting and Error Correcting Codes.
 */
#ifndef DATAMUNGE_ALGORITHMS_HAMMING_DISTANCE_H
#define DATAMUNGE_ALGORITHMS_HAMMING_DISTANCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Per-byte comparison columns (one row per position). Release with
 *         datamunge_algorithms_HammingComparison_free(). */
typedef struct datamunge_algorithms_HammingComparison {
  double* position;            /**< Zero-based positions. */
  double* a_byte;              /**< Unsigned byte of the first string. */
  double* b_byte;              /**< Unsigned byte of the second string. */
  double* mismatch;            /**< 1 where the bytes differ, else 0. */
  double* cumulative_distance; /**< Running mismatch count. */
  size_t rows;                 /**< Number of rows (string length). */
} datamunge_algorithms_HammingComparison;

/** @brief Minimum separation and detection/correction radii of a code (one row). */
typedef struct datamunge_algorithms_HammingCodeSummary {
  double words;              /**< Number of codewords. */
  double width;              /**< Common byte width. */
  double minimum_distance;   /**< Minimum pairwise Hamming distance. */
  double detectable_errors;  /**< minimum_distance - 1. */
  double correctable_errors; /**< (minimum_distance - 1) / 2 (integer division). */
} datamunge_algorithms_HammingCodeSummary;

/** @brief Hamming shell table (length + 1 rows). Release with datamunge_algorithms_HammingShells_free(). */
typedef struct datamunge_algorithms_HammingShells {
  double* distance;               /**< Shell radius k. */
  double* shell_size;             /**< binomial(n,k) (q-1)^k. */
  double* ball_volume;            /**< Cumulative shell sizes. */
  double* probability;            /**< Shell size / q^n. */
  double* cumulative_probability; /**< min(1, ball volume / q^n). */
  size_t rows;                    /**< Number of rows. */
} datamunge_algorithms_HammingShells;

/** @brief Number of differing bits of two 64-bit words (popcount of a XOR b). */
DATAMUNGE_C_API size_t datamunge_algorithms_hamming_bit_distance(uint64_t a, uint64_t b);

/** @brief Per-byte positional comparison and cumulative mismatch counts.
 *  @param a First byte string.  @param b Second byte string.
 *  @param out Receives the columns (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamming_distance: strings must have equal
 *          length"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_comparison(datamunge_text a, datamunge_text b,
                                                                         datamunge_algorithms_HammingComparison* out);

/** @brief Releases the columns of a comparison and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_HammingComparison_free(datamunge_algorithms_HammingComparison* c);

/** @brief Draws aligned byte labels and agreement markers for a short comparison.
 *  @param p Builder (normally an empty plot).
 *  @param a First string (1..64 bytes).  @param b Equal-length second string.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_hamming_comparison: use 1..64 byte
 *          positions", "hamming_distance: strings must have equal length"); DATAMUNGE_NO_MEMORY;
 *          or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_hamming_comparison(datamunge_plot_PlotBuilder* p,
                                                                              datamunge_text a, datamunge_text b);

/** @brief Symmetric byte-Hamming distance matrix of equal-width words.
 *  @param words The words.  @param m Their number.
 *  @param out Receives m * m row-major distances (datamunge_alloc(); NULL when m is zero;
 *         release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamming_distance_matrix: unequal widths");
 *          DATAMUNGE_LENGTH_ERROR ("hamming_distance_matrix: too many words") when m * m
 *          overflows; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_distance_matrix(const datamunge_text* words, size_t m,
                                                                              double** out);

/** @brief Minimum separation and universal detection/correction radii of a finite code.
 *  @param words At least two distinct equal-width words.  @param m Their number.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamming: too few codewords", "hamming:
 *          distinct equal-width codewords required"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_code_summary(
    const datamunge_text* words, size_t m, datamunge_algorithms_HammingCodeSummary* out);

/** @brief Every codeword's distance to a query, with all nearest ties flagged.
 *  @param words Nonempty distinct equal-width codebook.  @param m Its size.
 *  @param query Query word.
 *  @param distance Receives m distances.  @param nearest Receives m flags (1 at every minimum).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamming: too few codewords", "hamming:
 *          distinct equal-width codewords required", "hamming_distance: strings must have equal
 *          length"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_nearest(const datamunge_text* words, size_t m,
                                                                      datamunge_text query, double* distance,
                                                                      double* nearest);

/** @brief Sizes of q-ary Hamming shells/balls and uniform-word probabilities.
 *  @param length Word width n.  @param alphabet_size q (at least 2).
 *  @param out Receives n + 1 rows (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hamming_shells: alphabet_size must be at
 *          least two"); DATAMUNGE_OVERFLOW ("hamming_shells: word-space size exceeds double
 *          range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hamming_shells(size_t length, size_t alphabet_size,
                                                                     datamunge_algorithms_HammingShells* out);

/** @brief Releases a shell table and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_HammingShells_free(datamunge_algorithms_HammingShells* s);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HAMMING_DISTANCE_H */
