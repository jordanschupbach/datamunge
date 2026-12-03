/** @file ntt_multiplication.h
 *  @brief Exact decimal multiplication by one fixed-prime number-theoretic transform convolution.
 *
 *  Prime 998244353, primitive root 3, transform length at most 2^23; optional phase and carry
 *  records.
 *
 *  C++: datamunge/algorithms/ntt_multiplication.hpp wraps this API (datamunge::algorithms::ntt_multiply_run,
 *  ntt_multiply_trace, ntt_mul).
 *
 *  Reference: Pollard (1971), The fast Fourier transform in a finite field, doi:10.1090/S0025-5718-1971-0301966-0.
 */
#ifndef DATAMUNGE_ALGORITHMS_NTT_MULTIPLICATION_H
#define DATAMUNGE_ALGORITHMS_NTT_MULTIPLICATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Policies (C++ NTTMultiplicationOptions; defaults 1000000, 8388608, 1000000; zero disables each). */
typedef struct datamunge_algorithms_NTTMultiplicationOptions {
  size_t max_digits;         /**< Original character count of either operand. */
  size_t max_transform_size; /**< Padded transform length. */
  size_t max_trace_entries;  /**< Captured scalars, stage states and carries. */
} datamunge_algorithms_NTTMultiplicationOptions;

/** @brief Transform stream (C++ NTTTransform). */
typedef enum datamunge_algorithms_NTTTransform {
  DATAMUNGE_ALGORITHMS_NTT_FIRST = 0,  /**< Forward transform of the first operand. */
  DATAMUNGE_ALGORITHMS_NTT_SECOND = 1, /**< Forward transform of the second operand. */
  DATAMUNGE_ALGORITHMS_NTT_INVERSE = 2 /**< Inverse transform of the pointwise product. */
} datamunge_algorithms_NTTTransform;

/** @brief Transform phase (C++ NTTPhase). */
typedef enum datamunge_algorithms_NTTPhase {
  DATAMUNGE_ALGORITHMS_NTT_BIT_REVERSE = 0, /**< Bit-reversal permutation. */
  DATAMUNGE_ALGORITHMS_NTT_BUTTERFLY = 1,   /**< One radix-two butterfly stage. */
  DATAMUNGE_ALGORITHMS_NTT_SCALE = 2        /**< Inverse-N scaling. */
} datamunge_algorithms_NTTPhase;

/** @brief One completed phase and the residues after it. */
typedef struct datamunge_algorithms_NTTStage {
  datamunge_algorithms_NTTTransform transform; /**< Stream. */
  datamunge_algorithms_NTTPhase phase;         /**< Phase. */
  size_t length;      /**< Butterfly block length, zero otherwise. */
  uint64_t root;      /**< Stage twiddle root, inverse N on Scale, zero on BitReverse. */
  size_t butterflies; /**< Butterflies in this phase. */
  uint64_t* values;   /**< Residues after the phase (owned by the run). */
  size_t value_count; /**< Number of residues (N). */
} datamunge_algorithms_NTTStage;

/** @brief One base-ten carry step. */
typedef struct datamunge_algorithms_NTTCarry {
  size_t index;         /**< Little-endian coefficient position. */
  uint64_t coefficient; /**< Convolution coefficient. */
  uint64_t before;      /**< Incoming carry. */
  unsigned digit;       /**< Emitted digit. */
  uint64_t after;       /**< Outgoing carry. */
} datamunge_algorithms_NTTCarry;

/** @brief Product, work counters and optional records (C++ NTTMultiplicationRun).
 *  Release with datamunge_algorithms_NTTMultiplicationRun_free(). Strings are NUL-terminated. */
typedef struct datamunge_algorithms_NTTMultiplicationRun {
  char* product;                 /**< Canonical decimal product. */
  size_t product_size;           /**< Product length. */
  char* first;                   /**< First operand without leading zeros. */
  size_t first_size;             /**< First operand length. */
  char* second;                  /**< Second operand without leading zeros. */
  size_t second_size;            /**< Second operand length. */
  size_t transform_size;         /**< Padded length N, zero for a zero product. */
  size_t bit_reversal_visits;    /**< Bit-reversal index visits. */
  size_t bit_reversal_swaps;     /**< Bit-reversal swaps. */
  size_t butterflies;            /**< Butterflies over three transforms. */
  size_t modular_products;       /**< All modular multiplications. */
  size_t root_products;          /**< Products inside root/inverse powering. */
  size_t pointwise_products;     /**< Spectral products. */
  size_t inverse_scale_products; /**< Inverse scaling products. */
  size_t carry_updates;          /**< Carry steps. */
  uint64_t* first_padded;        /**< Captured first digits, padded to N (trace only). */
  size_t first_padded_count;     /**< N or 0. */
  uint64_t* second_padded;       /**< Captured second digits (trace only). */
  size_t second_padded_count;    /**< N or 0. */
  uint64_t* pointwise;           /**< Captured pointwise spectra (trace only). */
  size_t pointwise_count;        /**< N or 0. */
  uint64_t* coefficients;        /**< Captured convolution coefficients (trace only). */
  size_t coefficient_count;      /**< N or 0. */
  datamunge_algorithms_NTTStage* stages; /**< Captured phases (trace only). */
  size_t stage_count;            /**< Number of phases. */
  datamunge_algorithms_NTTCarry* carries; /**< Captured carries (trace only). */
  size_t carry_count;            /**< Number of carries. */
} datamunge_algorithms_NTTMultiplicationRun;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_algorithms_NTTMultiplicationOptions datamunge_algorithms_ntt_default_options(void);

/** @brief Multiplies decimal strings @p a and @p b without records.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty or nondecimal operand, DATAMUNGE_LENGTH_ERROR when a digit,
 *          root, coefficient, transform or capture bound is exceeded, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ntt_multiply_run(
    const char* a, size_t a_size, const char* b, size_t b_size,
    const datamunge_algorithms_NTTMultiplicationOptions* options, datamunge_algorithms_NTTMultiplicationRun* out);

/** @brief As datamunge_algorithms_ntt_multiply_run() with phase and carry records. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ntt_multiply_trace(
    const char* a, size_t a_size, const char* b, size_t b_size,
    const datamunge_algorithms_NTTMultiplicationOptions* options, datamunge_algorithms_NTTMultiplicationRun* out);

/** @brief Product with default options; @p out receives a library-allocated string (datamunge_free()). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ntt_mul(const char* a, size_t a_size, const char* b,
                                                              size_t b_size, char** out, size_t* out_size);

/** @brief Releases every owned member of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_NTTMultiplicationRun_free(datamunge_algorithms_NTTMultiplicationRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NTT_MULTIPLICATION_H */
