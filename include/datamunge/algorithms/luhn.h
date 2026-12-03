/** @file luhn.h
 *  @brief Luhn (mod 10) check digits and validation with a bounded residue, optional per-digit
 *         capture, and an exhaustive single-substitution / adjacent-swap error study.
 *
 *  C++: datamunge/algorithms/luhn.hpp wraps this API (datamunge::algorithms::luhn_check_digit,
 *  luhn_validate, luhn_analyze, luhn_trace, luhn_error_study).
 *
 *  Inputs are byte strings of ASCII decimal digits; anything else is DATAMUNGE_INVALID_ARGUMENT
 *  ("Luhn: only ASCII decimal bytes are accepted").
 */
#ifndef DATAMUNGE_ALGORITHMS_LUHN_H
#define DATAMUNGE_ALGORITHMS_LUHN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Parity convention (C++: LuhnMode). */
typedef enum datamunge_algorithms_LuhnMode {
  DATAMUNGE_ALGORITHMS_LUHN_FULL = 0,   /**< Rightmost digit is the check digit (not doubled). */
  DATAMUNGE_ALGORITHMS_LUHN_PAYLOAD = 1 /**< Rightmost payload digit is doubled. */
} datamunge_algorithms_LuhnMode;

/** @brief Checksum result (C++: LuhnAnalysis). */
typedef struct datamunge_algorithms_LuhnAnalysis {
  int mode;          /**< datamunge_algorithms_LuhnMode used. */
  size_t digits;     /**< Input length. */
  size_t doubled;    /**< Doubled positions. */
  size_t reductions; /**< Doubled contributions reduced by 9. */
  int remainder;     /**< Weighted sum modulo 10. */
  int check_digit;   /**< Payload mode: check digit 0..9; full mode: -1. */
  bool valid;        /**< Full mode: nonempty and remainder 0. */
} datamunge_algorithms_LuhnAnalysis;

/** @brief One right-to-left digit transformation (C++: LuhnStep). */
typedef struct datamunge_algorithms_LuhnStep {
  size_t index;     /**< Digit index. */
  int digit;        /**< Digit value 0..9. */
  bool doubled;     /**< Whether doubled. */
  int raw;          /**< Digit or doubled digit. */
  bool reduced;     /**< raw > 9 and 9 subtracted. */
  int contribution; /**< Contribution 0..9. */
  int before;       /**< Residue before. */
  int after;        /**< Residue after. */
} datamunge_algorithms_LuhnStep;

/** @brief Full per-digit record. Release with datamunge_algorithms_LuhnTrace_free(). */
typedef struct datamunge_algorithms_LuhnTrace {
  char* input;                          /**< Copy of the input (NUL-terminated). */
  size_t input_size;                    /**< Input length. */
  datamunge_algorithms_LuhnStep* steps; /**< Steps in visiting (right-to-left) order. */
  size_t step_count;                    /**< Number of steps. */
  datamunge_algorithms_LuhnAnalysis analysis; /**< Result. */
  size_t captured_entries;              /**< 2 * input_size. */
} datamunge_algorithms_LuhnTrace;

/** @brief Generated error kind (C++: LuhnErrorKind). */
typedef enum datamunge_algorithms_LuhnErrorKind {
  DATAMUNGE_ALGORITHMS_LUHN_SUBSTITUTION = 0, /**< One digit replaced by another. */
  DATAMUNGE_ALGORITHMS_LUHN_ADJACENT_SWAP = 1 /**< Two distinct adjacent digits exchanged. */
} datamunge_algorithms_LuhnErrorKind;

/** @brief One generated error (C++: LuhnErrorCase). */
typedef struct datamunge_algorithms_LuhnErrorCase {
  int kind;       /**< datamunge_algorithms_LuhnErrorKind. */
  size_t index;   /**< Substituted index or left swapped index. */
  char* changed;  /**< Erroneous string (NUL-terminated, length of the full string). */
  bool detected;  /**< Rejected by validation. */
  int remainder;  /**< Resulting residue. */
} datamunge_algorithms_LuhnErrorCase;

/** @brief Exhaustive error study. Release with datamunge_algorithms_LuhnErrorStudy_free(). */
typedef struct datamunge_algorithms_LuhnErrorStudy {
  char* payload;                             /**< Copy of the payload (NUL-terminated). */
  size_t payload_size;                       /**< Payload length. */
  char* full;                                /**< Payload plus check digit (NUL-terminated). */
  size_t full_size;                          /**< payload_size + 1. */
  datamunge_algorithms_LuhnErrorCase* cases; /**< Substitutions, then swaps. */
  size_t case_count;                         /**< Number of cases. */
  size_t substitutions;                      /**< Substitution count. */
  size_t substitutions_detected;             /**< Rejected substitutions. */
  size_t swaps;                              /**< Swap count. */
  size_t swaps_detected;                     /**< Rejected swaps. */
  size_t captured_entries;                   /**< Logical capture count. */
} datamunge_algorithms_LuhnErrorStudy;

/** @brief Analyzes @p digits under @p mode.
 *  @param digits Digit bytes.
 *  @param n Number of bytes.
 *  @param mode datamunge_algorithms_LuhnMode.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Luhn: invalid mode", non-digit bytes). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_luhn_analyze(const char* digits, size_t n, int mode,
                                                                   datamunge_algorithms_LuhnAnalysis* out);

/** @brief Check digit of a payload.
 *  @param payload Digit bytes.
 *  @param n Number of bytes.
 *  @param out Receives the check digit 0..9.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for non-digit bytes. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_luhn_check_digit(const char* payload, size_t n, int* out);

/** @brief Validates a full number (payload plus check digit).
 *  @param full Digit bytes.
 *  @param n Number of bytes.
 *  @param out Receives validity (false when empty).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for non-digit bytes. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_luhn_validate(const char* full, size_t n, bool* out);

/** @brief Analysis with per-digit capture.
 *  @param digits Digit bytes.
 *  @param n Number of bytes.
 *  @param mode datamunge_algorithms_LuhnMode.
 *  @param max_entries Quota on 2 * n, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("Luhn: trace quota",
 *          "Luhn: count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_luhn_trace(const char* digits, size_t n, int mode,
                                                                 size_t max_entries,
                                                                 datamunge_algorithms_LuhnTrace* out);

/** @brief Generates and checks every single substitution and distinct adjacent swap of the full number.
 *  @param payload Digit bytes.
 *  @param n Number of bytes.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the study (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("Luhn: complete
 *          error-study quota", "Luhn: count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_luhn_error_study(const char* payload, size_t n,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_LuhnErrorStudy* out);

/** @brief Releases a trace's members and zeroes it (NULL ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LuhnTrace_free(datamunge_algorithms_LuhnTrace* trace);

/** @brief Releases a study's members and zeroes it (NULL ignored).
 *  @param study The study. */
DATAMUNGE_C_API void datamunge_algorithms_LuhnErrorStudy_free(datamunge_algorithms_LuhnErrorStudy* study);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LUHN_H */
