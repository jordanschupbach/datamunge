/** @file srt_division.h
 *  @brief Radix-two SRT division: redundant quotient digits -1, 0, +1 from a normalized
 *         remainder recurrence, with optional per-step history.
 *
 *  C++: datamunge/algorithms/srt_division.hpp wraps this API (datamunge::algorithms::srt_division_run,
 *  srt_division_trace, srt_quotient_digits, srt_digits_to_value, srt_divide).
 *
 *  Reference: J. E. Robertson, A New Class of Digital Division Methods, IRE Trans. Electronic
 *  Computers EC-7(3), 1958.
 */
#ifndef DATAMUNGE_ALGORITHMS_SRT_DIVISION_H
#define DATAMUNGE_ALGORITHMS_SRT_DIVISION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Digit and capture limits (zero disables a limit). */
typedef struct datamunge_algorithms_SRTOptions {
  size_t max_bits;    /**< Largest requested digit count (default 4096). */
  size_t max_records; /**< Largest captured step history (default 1000000). */
} datamunge_algorithms_SRTOptions;

/** @brief One remainder transition. */
typedef struct datamunge_algorithms_SRTStep {
  size_t index;   /**< Zero-based fractional digit position. */
  double before;  /**< Partial remainder before shifting. */
  double shifted; /**< Two times the partial remainder. */
  int digit;      /**< Selected digit -1, 0 or +1. */
  double after;   /**< shifted - digit * normalized divisor. */
  double weight;  /**< 2^-(index+1) as a double. */
  double value;   /**< Accumulated quotient prefix. */
} datamunge_algorithms_SRTStep;

/** @brief Result of one division. Release with datamunge_algorithms_SRTRun_free(). */
typedef struct datamunge_algorithms_SRTRun {
  int normalization_exponent;  /**< Power-of-two scale applied to numerator and divisor. */
  double normalized_numerator; /**< ldexp(N, normalization_exponent). */
  double normalized_divisor;   /**< Divisor mantissa in [0.5, 1). */
  int* digits;                 /**< Redundant quotient digits (NULL when empty). */
  size_t digit_count;          /**< Number of digits. */
  double value;                /**< Reconstructed quotient prefix. */
  double remainder;            /**< Final partial remainder. */
  double nominal_tail_bound;   /**< ldexp(1, -bits). */
  size_t counts[3];            /**< Counts of digits -1, 0, +1. */
  datamunge_algorithms_SRTStep* steps; /**< Step history (trace only; NULL otherwise). */
  size_t step_count;           /**< Number of steps. */
} datamunge_algorithms_SRTRun;

/** @brief Returns the default options {4096, 1000000}. */
DATAMUNGE_C_API datamunge_algorithms_SRTOptions datamunge_algorithms_SRTOptions_default(void);

/** @brief Computes @p bits SRT quotient digits of N/D without history.
 *  @param N Finite numerator, 0 <= N < D.
 *  @param D Finite positive divisor.
 *  @param bits Nonnegative digit count.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("SRT: proper fraction/count");
 *          DATAMUNGE_LENGTH_ERROR ("SRT: complete digit/history geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_srt_division_run(double N, double D, int bits,
                                                                       const datamunge_algorithms_SRTOptions* options,
                                                                       datamunge_algorithms_SRTRun* out);

/** @brief As datamunge_algorithms_srt_division_run(), also capturing every step
 *         (the max_records limit applies). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_srt_division_trace(double N, double D, int bits,
                                                                         const datamunge_algorithms_SRTOptions* options,
                                                                         datamunge_algorithms_SRTRun* out);

/** @brief Releases the arrays of a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SRTRun_free(datamunge_algorithms_SRTRun* run);

/** @brief Weighted sum of a redundant digit stream (sum of d_j 2^-(j+1)).
 *  @param digits Digits, each -1, 0 or +1.
 *  @param n Number of digits (at most 4096).
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("SRT: digit policy");
 *          DATAMUNGE_INVALID_ARGUMENT ("SRT: redundant digit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_srt_digits_to_value(const int* digits, size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SRT_DIVISION_H */
