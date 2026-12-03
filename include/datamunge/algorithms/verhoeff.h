/** @file verhoeff.h
 *  @brief Verhoeff dihedral-group (D5) check digits over ASCII decimal text, with transitions and
 *         exhaustive error-detection counts.
 *
 *  C++: datamunge/algorithms/verhoeff.hpp wraps this API.
 *
 *  Reference: Verhoeff, Error Detecting Decimal Codes, Mathematical Centre Tract 29 (1969).
 */
#ifndef DATAMUNGE_ALGORITHMS_VERHOEFF_H
#define DATAMUNGE_ALGORITHMS_VERHOEFF_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One right-to-left table transition. */
typedef struct datamunge_algorithms_VerhoeffStep {
  size_t position; /**< Right-to-left offset. */
  int digit;       /**< Input digit. */
  int permuted;    /**< Permutation lookup result. */
  int before;      /**< Accumulator before multiplication. */
  int after;       /**< Accumulator after multiplication. */
} datamunge_algorithms_VerhoeffStep;

/** @brief Transitions and result. Release with datamunge_algorithms_VerhoeffWork_free(). */
typedef struct datamunge_algorithms_VerhoeffWork {
  datamunge_algorithms_VerhoeffStep* steps; /**< One transition per digit (NULL for empty text). */
  size_t step_count;                        /**< Number of transitions. */
  int residue;                              /**< Final accumulator. */
  int check_digit;                          /**< Inverse of the residue. */
  int valid;                                /**< Validation mode only: nonempty text with residue 0. */
} datamunge_algorithms_VerhoeffWork;

/** @brief Exhaustive single-substitution and adjacent-swap detection counts.
 *  Release with datamunge_algorithms_VerhoeffDetection_free(). */
typedef struct datamunge_algorithms_VerhoeffDetection {
  char* full;                   /**< NUL-terminated payload plus check digit. */
  size_t full_size;             /**< Its length. */
  size_t substitutions;         /**< Single-digit mutations tested. */
  size_t substitutions_caught;  /**< Rejected mutations. */
  size_t transpositions;        /**< Unequal adjacent swaps tested. */
  size_t transpositions_caught; /**< Rejected swaps. */
} datamunge_algorithms_VerhoeffDetection;

/** @brief Runs the table producer right to left.
 *  @param text ASCII decimal digits.  @param validation Nonzero for a full number (permutation
 *         offset 0), zero for a payload (offset 1).
 *  @param out Receives the work; release with datamunge_algorithms_VerhoeffWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Verhoeff size", over 1000000 bytes);
 *          DATAMUNGE_INVALID_ARGUMENT ("Verhoeff decimal text"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_verhoeff_trace(datamunge_text text, int validation,
                                                                     datamunge_algorithms_VerhoeffWork* out);

/** @brief Releases the steps (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_VerhoeffWork_free(datamunge_algorithms_VerhoeffWork* work);

/** @brief Check digit for a payload.
 *  @param payload ASCII decimal digits.  @param out Receives the digit 0..9.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Verhoeff size"); DATAMUNGE_INVALID_ARGUMENT
 *          ("Verhoeff decimal text"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_verhoeff_check_digit(datamunge_text payload, int* out);

/** @brief Validates a full number; empty or nondecimal text is simply invalid.
 *  @param full Text.  @param out Receives 1 when valid, else 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Verhoeff size", decimal text over 1000000 bytes). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_verhoeff_validate(datamunge_text full, int* out);

/** @brief Appends the check digit and counts which single substitutions and adjacent swaps fail validation.
 *  @param payload ASCII decimal digits, at most 10000.
 *  @param out Receives the counts; release with datamunge_algorithms_VerhoeffDetection_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("detection cohort"); DATAMUNGE_INVALID_ARGUMENT
 *          ("Verhoeff decimal text"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_verhoeff_detection(datamunge_text payload,
                                                                         datamunge_algorithms_VerhoeffDetection* out);

/** @brief Releases the full number (NULL is accepted) and zeroes the record.
 *  @param detection The record. */
DATAMUNGE_C_API void datamunge_algorithms_VerhoeffDetection_free(datamunge_algorithms_VerhoeffDetection* detection);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VERHOEFF_H */
