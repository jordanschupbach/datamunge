/** @file double_dabble.h
 *  @brief Double dabble (shift and add-3) conversion of the low bits of an unsigned integer to
 *         binary-coded decimal digits, with per-bit nibble traces and work counts.
 *
 *  C++: datamunge/algorithms/double_dabble.hpp wraps this API (datamunge::algorithms::
 *  double_dabble_capacity, double_dabble, double_dabble_string, double_dabble_trace, double_dabble_work,
 *  bcd_to_uint64).
 *
 *  Reference: H. Zheng, Modeling of Combinational Circuits, Shift and Add-3 (Double-Dabble),
 *  University of South Florida.
 */
#ifndef DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_H
#define DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Largest nibble capacity (decimal length of 2^64-1). */
#define DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS 20

/** @brief Logical work. */
typedef struct datamunge_algorithms_DoubleDabbleWork {
  size_t bits_processed;   /**< Input bits consumed. */
  size_t digit_checks;     /**< Comparisons against five. */
  size_t add3_corrections; /**< Nibbles receiving three. */
  size_t nibble_shifts;    /**< Nibble shifts. */
  size_t decimal_carries;  /**< Carry-out ones. */
} datamunge_algorithms_DoubleDabbleWork;

/** @brief One stage; the digit fields use the trace's capacity entries, most significant first. */
typedef struct datamunge_algorithms_DoubleDabbleStep {
  int bit_index;   /**< Bit visited (num_bits-1 down to 0). */
  int input_bit;   /**< Bit shifted in. */
  uint64_t prefix; /**< Binary prefix after this stage. */
  size_t corrections; /**< Add-three corrections in this stage. */
  int before[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS];    /**< Digits before correction. */
  int corrected[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS]; /**< After adding three. */
  int after[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS];     /**< After the shift. */
  int carry_out[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS]; /**< Carry from each nibble. */
} datamunge_algorithms_DoubleDabbleStep;

/** @brief Complete conversion. Release with datamunge_algorithms_DoubleDabbleTrace_free(). */
typedef struct datamunge_algorithms_DoubleDabbleTrace {
  uint64_t value;          /**< Original input. */
  int num_bits;            /**< Width in [0,64]. */
  uint64_t retained_value; /**< Low num_bits bits. */
  size_t capacity;         /**< Nibble capacity (1..20). */
  int digits[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS]; /**< Final digits without leading zeros. */
  size_t digit_count;      /**< Number of digits. */
  datamunge_algorithms_DoubleDabbleStep* steps; /**< Stages in execution order. */
  size_t step_count;       /**< Number of stages (num_bits). */
  datamunge_algorithms_DoubleDabbleWork work; /**< Work. */
} datamunge_algorithms_DoubleDabbleTrace;

/** @brief Decimal length of 2^num_bits - 1 (1 for width 0).
 *  @param num_bits Width.
 *  @param out Receives the capacity.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Double Dabble width must be in [0,64]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_double_dabble_capacity(int num_bits, size_t* out);

/** @brief Decimal digits of the low @p num_bits bits.
 *  @param value Input.
 *  @param num_bits Width in [0,64].
 *  @param digits Receives the digits (room for DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS).
 *  @param count Receives the number of digits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_double_dabble(uint64_t value, int num_bits, int* digits,
                                                                    size_t* count);

/** @brief The digits as NUL-terminated text.
 *  @param value Input.
 *  @param num_bits Width.
 *  @param text Receives the text (room for DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS + 1 bytes).
 *  @param size Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_double_dabble_string(uint64_t value, int num_bits, char* text,
                                                                           size_t* size);

/** @brief The conversion with every stage recorded.
 *  @param value Input.
 *  @param num_bits Width.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_double_dabble_trace(uint64_t value, int num_bits,
                                                                          datamunge_algorithms_DoubleDabbleTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DoubleDabbleTrace_free(datamunge_algorithms_DoubleDabbleTrace* trace);

/** @brief Work counts of one conversion.
 *  @param value Input.
 *  @param num_bits Width.
 *  @param out Receives the work.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_double_dabble_work(uint64_t value, int num_bits,
                                                                         datamunge_algorithms_DoubleDabbleWork* out);

/** @brief Value of decimal digits.
 *  @param digits Digits in [0,9], most significant first.
 *  @param count Number of digits (positive).
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BCD digits must not be empty", "BCD digit outside
 *          [0,9]"); DATAMUNGE_OVERFLOW ("BCD value exceeds uint64_t"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bcd_to_uint64(const int* digits, size_t count, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_H */
