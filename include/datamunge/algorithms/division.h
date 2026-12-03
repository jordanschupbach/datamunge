/** @file division.h
 *  @brief Exact 64-bit restoring, non-restoring and Newton-Raphson integer division with work
 *         analyses, step traces and 128-bit display helpers.
 *
 *  C++: datamunge/algorithms/division.hpp wraps this API (datamunge::algorithms::restoring_divide,
 *  non_restoring_divide, newton_raphson_divide, the *_analyze and *_trace functions,
 *  division_wide_approximation, division_wide_decimal and the demo fixtures).
 *  A zero divisor is a sentinel: the result is {0, 0, 0} with valid_divisor false.
 */
#ifndef DATAMUNGE_ALGORITHMS_DIVISION_H
#define DATAMUNGE_ALGORITHMS_DIVISION_H

#include <datamunge/algorithms/newton_reciprocal.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Buffer size for datamunge_algorithms_division_wide_decimal() (39 digits, sign, NUL). */
#define DATAMUNGE_ALGORITHMS_DIVISION_DECIMAL_SIZE 42

/** @brief Quotient, remainder and iteration count. */
typedef struct datamunge_algorithms_DivResultEx {
  uint64_t quotient;  /**< Exact quotient (0 for a zero divisor). */
  uint64_t remainder; /**< Exact remainder. */
  int iterations;     /**< 64 for bitwise methods, 5 for nontrivial Newton, else 0. */
} datamunge_algorithms_DivResultEx;

/** @brief A 128-bit magnitude with a sign. */
typedef struct datamunge_algorithms_DivisionWideValue {
  uint64_t high; /**< High 64 magnitude bits. */
  uint64_t low;  /**< Low 64 magnitude bits. */
  bool negative; /**< Sign. */
} datamunge_algorithms_DivisionWideValue;

/** @brief Result and logical work. */
typedef struct datamunge_algorithms_DivisionAnalysis {
  datamunge_algorithms_DivResultEx result; /**< Result. */
  bool valid_divisor;                      /**< False only for a zero divisor. */
  size_t bit_steps;                        /**< 64-bit register updates (bitwise methods). */
  size_t comparison_tests;                 /**< Magnitude/sign/correction tests. */
  size_t subtractions;                     /**< Subtractions. */
  size_t additions;                        /**< Additions (non-restoring). */
  size_t reciprocal_updates;               /**< Double reciprocal updates (Newton). */
  size_t decrements;                       /**< Newton downward corrections. */
  size_t increments;                       /**< Newton upward corrections. */
  size_t hypothetical_restores;            /**< Restoring failed comparisons. */
} datamunge_algorithms_DivisionAnalysis;

/** @brief One restoring bit step. */
typedef struct datamunge_algorithms_RestoringDivisionStep {
  int bit;                   /**< Dividend bit index, 63 down to 0. */
  uint64_t remainder_before; /**< Remainder before the bit. */
  uint64_t shifted;          /**< Shifted remainder plus the bit. */
  uint64_t remainder_after;  /**< Remainder after the conditional subtraction. */
  uint64_t quotient_before;  /**< Quotient before the bit. */
  uint64_t quotient_after;   /**< Quotient after the bit. */
  bool subtracted;           /**< shifted >= divisor. */
} datamunge_algorithms_RestoringDivisionStep;

/** @brief Restoring trace (no heap). */
typedef struct datamunge_algorithms_RestoringDivisionTrace {
  uint64_t dividend;                                   /**< Dividend. */
  uint64_t divisor;                                    /**< Divisor. */
  datamunge_algorithms_DivisionAnalysis analysis;      /**< Result and work. */
  datamunge_algorithms_RestoringDivisionStep steps[64]; /**< Bit steps. */
  size_t step_count;                                   /**< 64, or 0 for a zero divisor. */
  size_t captured_entries;                             /**< 5 + step_count. */
} datamunge_algorithms_RestoringDivisionTrace;

/** @brief One non-restoring bit step. */
typedef struct datamunge_algorithms_NonRestoringDivisionStep {
  int bit;                                        /**< Bit position, 63 down to 0. */
  uint64_t quotient_before;                       /**< Q before the shift. */
  uint64_t quotient_after;                        /**< Q after the shift and output bit. */
  bool incoming;                                  /**< Old Q top bit moved into A. */
  datamunge_algorithms_DivisionWideValue before;  /**< A before the shift. */
  datamunge_algorithms_DivisionWideValue shifted; /**< 2A + incoming. */
  datamunge_algorithms_DivisionWideValue after;   /**< A after the add/subtract. */
  bool subtracted;                                /**< Subtracted (A >= 0) or added. */
  bool output_bit;                                /**< New A >= 0. */
} datamunge_algorithms_NonRestoringDivisionStep;

/** @brief Non-restoring trace (no heap). */
typedef struct datamunge_algorithms_NonRestoringDivisionTrace {
  uint64_t dividend;                                      /**< Dividend. */
  uint64_t divisor;                                       /**< Divisor. */
  datamunge_algorithms_DivisionAnalysis analysis;         /**< Result and work. */
  datamunge_algorithms_NonRestoringDivisionStep steps[64]; /**< Bit steps. */
  size_t step_count;                                      /**< 64, or 0 for a zero divisor. */
  datamunge_algorithms_DivisionWideValue final_before;    /**< A before the final correction. */
  datamunge_algorithms_DivisionWideValue final_after;     /**< A after it. */
  bool final_corrected;                                   /**< Whether a final addition ran. */
  size_t captured_entries;                                /**< 6 + step_count. */
} datamunge_algorithms_NonRestoringDivisionTrace;

/** @brief One exact Newton correction test. */
typedef struct datamunge_algorithms_IntegerNewtonCheck {
  uint64_t quotient_before;                              /**< Candidate before. */
  datamunge_algorithms_DivisionWideValue tested_product; /**< q*D (downward) or (q+1)*D (upward). */
  bool downward;                                         /**< Downward (> N) or upward (<= N) test. */
  bool changed;                                          /**< Whether the candidate moved. */
  uint64_t quotient_after;                               /**< Candidate after. */
} datamunge_algorithms_IntegerNewtonCheck;

/** @brief Newton trace. Release with datamunge_algorithms_IntegerNewtonDivisionTrace_free(). */
typedef struct datamunge_algorithms_IntegerNewtonDivisionTrace {
  uint64_t dividend;                                   /**< Dividend. */
  uint64_t divisor;                                    /**< Divisor. */
  datamunge_algorithms_DivisionAnalysis analysis;      /**< Result and work. */
  double rounded_denominator;                          /**< double(divisor), 0 for shortcuts. */
  double seed;                                         /**< 1/rounded_denominator. */
  double reciprocal;                                   /**< After five updates. */
  double quotient_estimate;                            /**< double(dividend) * reciprocal. */
  uint64_t initial_quotient;                           /**< Clamped/truncated estimate. */
  bool estimate_clamped;                               /**< Estimate >= 2^64. */
  datamunge_algorithms_NewtonReciprocalStep steps[5];  /**< Reciprocal updates. */
  size_t step_count;                                   /**< 5, or 0 for shortcuts. */
  datamunge_algorithms_IntegerNewtonCheck* checks;     /**< Exact comparisons (library-allocated). */
  size_t check_count;                                  /**< Number of comparisons. */
  size_t captured_entries;                             /**< 10 + steps + checks. */
} datamunge_algorithms_IntegerNewtonDivisionTrace;

/** @brief A (dividend, divisor) fixture pair. */
typedef struct datamunge_algorithms_DivisionPair {
  uint64_t dividend; /**< Dividend. */
  uint64_t divisor;  /**< Divisor. */
} datamunge_algorithms_DivisionPair;

/** @brief Releases @p t's checks and zeroes it (NULL is allowed).  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_IntegerNewtonDivisionTrace_free(
    datamunge_algorithms_IntegerNewtonDivisionTrace* t);

/** @brief Correctly rounded double of the signed 128-bit value.
 *  @param value The value.
 *  @return The approximation. */
DATAMUNGE_C_API double datamunge_algorithms_division_wide_approximation(datamunge_algorithms_DivisionWideValue value);

/** @brief Exact decimal text ("0" for either zero; leading '-' when negative).
 *  @param value The value.
 *  @param out Buffer of DATAMUNGE_ALGORITHMS_DIVISION_DECIMAL_SIZE chars (NUL-terminated).
 *  @return Number of characters written (without the NUL). */
DATAMUNGE_C_API size_t datamunge_algorithms_division_wide_decimal(datamunge_algorithms_DivisionWideValue value,
                                                                  char* out);

/** @brief Restoring analysis (compare before subtract).
 *  @param dividend N.  @param divisor D (0 is the sentinel).
 *  @return The analysis. */
DATAMUNGE_C_API datamunge_algorithms_DivisionAnalysis datamunge_algorithms_restoring_division_analyze(uint64_t dividend,
                                                                                                      uint64_t divisor);
/** @brief Non-restoring analysis (signed 65-bit register).
 *  @param dividend N.  @param divisor D (0 is the sentinel).
 *  @return The analysis. */
DATAMUNGE_C_API datamunge_algorithms_DivisionAnalysis datamunge_algorithms_non_restoring_division_analyze(
    uint64_t dividend, uint64_t divisor);
/** @brief Newton analysis: five double reciprocal updates then exact corrections.
 *  @param dividend N.  @param divisor D (0 is the sentinel).
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("integer Newton: invalid quotient estimate") or a
 *          reciprocal-step error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_integer_newton_division_analyze(
    uint64_t dividend, uint64_t divisor, datamunge_algorithms_DivisionAnalysis* out);

/** @brief Restoring trace.
 *  @param dividend N.  @param divisor D.  @param max_entries Cap on 5 + 64 entries (0 disables).
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("integer division: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_restoring_division_trace(
    uint64_t dividend, uint64_t divisor, size_t max_entries, datamunge_algorithms_RestoringDivisionTrace* out);
/** @brief Non-restoring trace.
 *  @param dividend N.  @param divisor D.  @param max_entries Cap on 6 + 64 entries (0 disables).
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("integer division: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_non_restoring_division_trace(
    uint64_t dividend, uint64_t divisor, size_t max_entries, datamunge_algorithms_NonRestoringDivisionTrace* out);
/** @brief Newton trace.
 *  @param dividend N.  @param divisor D.  @param max_entries Cap on entries, admitted one by one (0 disables).
 *  @param out Receives the trace; release with datamunge_algorithms_IntegerNewtonDivisionTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("integer division: capture quota", "integer Newton:
 *          count overflow"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_integer_newton_division_trace(
    uint64_t dividend, uint64_t divisor, size_t max_entries, datamunge_algorithms_IntegerNewtonDivisionTrace* out);

/** @brief Fixed Newton demonstration pairs.  @param count Receives the count.  @return Static pairs. */
DATAMUNGE_C_API const datamunge_algorithms_DivisionPair* datamunge_algorithms_integer_newton_demo_pairs(size_t* count);
/** @brief Fixed non-restoring demonstration pairs.  @param count Receives the count.  @return Static pairs. */
DATAMUNGE_C_API const datamunge_algorithms_DivisionPair* datamunge_algorithms_nonrestoring_demo_pairs(size_t* count);
/** @brief Fixed dividends for work comparisons.  @param count Receives the count.  @return Static values. */
DATAMUNGE_C_API const uint64_t* datamunge_algorithms_division_work_dividends(size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DIVISION_H */
