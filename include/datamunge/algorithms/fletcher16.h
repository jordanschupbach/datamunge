/** @file fletcher16.h
 *  @brief Canonical raw Fletcher-16 residues (modulo 255), byte folds and corruption scans.
 *
 *  Each byte updates A = (A + byte) mod 255 and B = (B + A) mod 255 from A = B = 0; the raw tag
 *  packs (B << 8) | A. No complements or protocol check bytes are produced.
 *
 *  C++: datamunge/algorithms/fletcher16.hpp wraps this API.
 *
 *  Reference: Fletcher (1982), An Arithmetic Checksum for Serial Transmissions, IEEE Trans.
 *  Commun. 30(1); RFC 1146.
 */
#ifndef DATAMUNGE_ALGORITHMS_FLETCHER16_H
#define DATAMUNGE_ALGORITHMS_FLETCHER16_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One byte fold. */
typedef struct datamunge_algorithms_Fletcher16ByteStep {
  size_t index;      /**< Byte position. */
  uint8_t byte;      /**< Input octet. */
  uint16_t before_a; /**< A before the byte. */
  uint16_t before_b; /**< B before the byte. */
  uint16_t after_a;  /**< A after the byte. */
  uint16_t after_b;  /**< B after the byte. */
} datamunge_algorithms_Fletcher16ByteStep;

/** @brief Every byte fold of one checksum. Release with datamunge_algorithms_Fletcher16Trace_free(). */
typedef struct datamunge_algorithms_Fletcher16Trace {
  uint16_t checksum;                             /**< Raw tag (B << 8) | A. */
  uint16_t sum1;                                 /**< Final A. */
  uint16_t sum2;                                 /**< Final B. */
  datamunge_algorithms_Fletcher16ByteStep* steps; /**< Folds in input order (library-allocated). */
  size_t step_count;                             /**< Number of folds. */
} datamunge_algorithms_Fletcher16Trace;

/** @brief One single-bit corruption. */
typedef struct datamunge_algorithms_Fletcher16Flip {
  size_t bit;        /**< Flipped bit (byte-major, least-significant bit first). */
  uint16_t checksum; /**< Recomputed tag. */
  uint16_t delta_a;  /**< (changed A - original A) mod 255. */
  uint16_t delta_b;  /**< (changed B - original B) mod 255. */
  bool detected;     /**< Whether the tag changed. */
} datamunge_algorithms_Fletcher16Flip;

/** @brief Census of every single-bit flip. Release with datamunge_algorithms_Fletcher16FlipScan_free(). */
typedef struct datamunge_algorithms_Fletcher16FlipScan {
  uint16_t checksum;                         /**< Original tag. */
  size_t bytes_processed;                    /**< N * (8N + 1) byte folds. */
  size_t detected;                           /**< Number of changed tags. */
  datamunge_algorithms_Fletcher16Flip* flips; /**< Records in bit order (library-allocated). */
  size_t flip_count;                         /**< Number of records (8N). */
} datamunge_algorithms_Fletcher16FlipScan;

/** @brief One replacement candidate at a fixed position. */
typedef struct datamunge_algorithms_Fletcher16Replacement {
  uint8_t replacement; /**< Candidate octet. */
  uint16_t checksum;   /**< Recomputed tag. */
  bool changed;        /**< Candidate differs from the original byte. */
  bool detected;       /**< Tag differs from the baseline. */
} datamunge_algorithms_Fletcher16Replacement;

/** @brief All 256 replacements at one position (no heap storage). */
typedef struct datamunge_algorithms_Fletcher16ReplacementScan {
  uint16_t checksum;      /**< Original tag. */
  size_t index;           /**< Target position. */
  uint8_t original;       /**< Original octet. */
  size_t bytes_processed; /**< 257 * N byte folds. */
  size_t changed;         /**< Candidates differing from the original (255). */
  size_t detected;        /**< Candidates whose tag differs. */
  size_t missed;          /**< Changed candidates with an unchanged tag. */
  datamunge_algorithms_Fletcher16Replacement replacements[256]; /**< Candidates 0..255. */
} datamunge_algorithms_Fletcher16ReplacementScan;

/** @brief Releases the steps of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_Fletcher16Trace_free(datamunge_algorithms_Fletcher16Trace* trace);
/** @brief Releases the flips of @p scan and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_Fletcher16FlipScan_free(datamunge_algorithms_Fletcher16FlipScan* scan);

/** @brief Raw Fletcher-16 tag of @p data. */
DATAMUNGE_C_API uint16_t datamunge_algorithms_fletcher16(datamunge_text data);
/** @brief Continues raw tag @p checksum over @p data.
 *  @return DATAMUNGE_INVALID_ARGUMENT if a lane of checksum equals 255. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fletcher16_update(uint16_t checksum, datamunge_text data,
                                                                        uint16_t* out);
/** @brief Tag of the concatenation from the tags of both parts and the right length.
 *  @return DATAMUNGE_INVALID_ARGUMENT if a lane of either tag equals 255. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fletcher16_combine(uint16_t left, uint16_t right,
                                                                         uint64_t right_length, uint16_t* out);
/** @brief Records every byte fold (max_bytes 0 disables the cap).
 *  @return DATAMUNGE_LENGTH_ERROR over the cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fletcher16_trace(datamunge_text data, size_t max_bytes,
                                                                       datamunge_algorithms_Fletcher16Trace* out);
/** @brief Recomputes the tag for every single-bit flip (cap on byte folds; 0 disables).
 *  @return DATAMUNGE_LENGTH_ERROR on work overflow or over the cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fletcher16_flip_scan(
    datamunge_text data, size_t max_bytes_processed, datamunge_algorithms_Fletcher16FlipScan* out);
/** @brief Recomputes the tag for all 256 octets at @p index (cap on byte folds; 0 disables).
 *  @return DATAMUNGE_INVALID_ARGUMENT if index is outside data; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fletcher16_replacement_scan(
    datamunge_text data, size_t index, size_t max_bytes_processed, datamunge_algorithms_Fletcher16ReplacementScan* out);
/** @brief B change (mod 255) from exchanging bytes @p left and @p right at @p distance. */
DATAMUNGE_C_API uint16_t datamunge_algorithms_fletcher16_transposition_delta(uint64_t distance, uint8_t left,
                                                                             uint8_t right);
/** @brief Plain byte sum modulo 2^32. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_byte_sum32(datamunge_text data);
/** @brief Copies @p data into @p out (data.size bytes) with bytes @p first and @p second exchanged.
 *  @return DATAMUNGE_INVALID_ARGUMENT if either index is outside data. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_checksum_swap_bytes(datamunge_text data, size_t first,
                                                                          size_t second, char* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FLETCHER16_H */
