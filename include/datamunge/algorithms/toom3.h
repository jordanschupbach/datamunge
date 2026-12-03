/** @file toom3.h
 *  @brief Toom-Cook 3-way multiplication of nonnegative decimal strings over exact (128-bit,
 *         overflow-checked) little-endian digit coefficients: Toom-3 above a crossover, then
 *         Karatsuba, then schoolbook convolution, followed by a decimal carry pass. Counts calls
 *         and coefficient arithmetic and optionally records every recursive return.
 *
 *  Toom-3 evaluates at 0, 1, -1, 2 and infinity and interpolates exactly.
 *
 *  C++: datamunge/algorithms/toom3.hpp wraps this API (datamunge::algorithms::toom3_run,
 *  toom3_trace, toom3_mul).
 *
 *  References: A. L. Toom (1963), The Complexity of a Scheme of Functional Elements Realizing the
 *  Multiplication of Integers, Soviet Math. Dokl. 3; S. A. Cook (1966), On the Minimum
 *  Computation Time of Functions, PhD thesis, Harvard.
 */
#ifndef DATAMUNGE_ALGORITHMS_TOOM3_H
#define DATAMUNGE_ALGORITHMS_TOOM3_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Crossover, work and history limits (zero disables a limit, except the positive crossovers). */
typedef struct datamunge_algorithms_ToomOptions {
  size_t max_digits;         /**< Bytes per operand (default 10000). */
  size_t toom_leaf;          /**< Largest width sent to Karatsuba (default 48). */
  size_t karatsuba_leaf;     /**< Largest width sent to schoolbook (default 32). */
  size_t max_operations;     /**< Coefficient arithmetic events (default 100000000). */
  size_t max_records;        /**< Captured returns (default 100000). */
  size_t max_history_values; /**< Records plus captured coefficients (default 1000000). */
} datamunge_algorithms_ToomOptions;

/** @brief A coefficient vector as signed decimal strings (little-endian). */
typedef struct datamunge_algorithms_ToomCoefficients {
  char** values; /**< NUL-terminated strings (storage owned by the run). */
  size_t count;  /**< Number of coefficients. */
} datamunge_algorithms_ToomCoefficients;

/** @brief One recursive return (postorder). */
typedef struct datamunge_algorithms_ToomStep {
  const char* kind;                              /**< Static "schoolbook", "karatsuba" or "toom3". */
  size_t depth;                                  /**< Recursion depth (root 0). */
  size_t split;                                  /**< Chunk width (0 for schoolbook). */
  datamunge_algorithms_ToomCoefficients left;    /**< First input. */
  datamunge_algorithms_ToomCoefficients right;   /**< Second input. */
  datamunge_algorithms_ToomCoefficients products[5];     /**< Toom products at 0, 1, -1, 2, infinity. */
  size_t product_count;                          /**< 5 for toom3, else 0. */
  datamunge_algorithms_ToomCoefficients interpolated[5]; /**< Toom c0..c4. */
  size_t interpolated_count;                     /**< 5 for toom3, else 0. */
  datamunge_algorithms_ToomCoefficients result;  /**< Returned convolution before carrying. */
} datamunge_algorithms_ToomStep;

/** @brief Product, counters and history. Release with datamunge_algorithms_ToomRun_free(). */
typedef struct datamunge_algorithms_ToomRun {
  char* value;             /**< Normalized decimal product (NUL-terminated). */
  size_t toom_calls;       /**< Toom-3 calls. */
  size_t karatsuba_calls;  /**< Karatsuba calls. */
  size_t schoolbook_calls; /**< Schoolbook calls. */
  size_t scalar_products;  /**< Schoolbook coefficient products. */
  size_t operations;       /**< Coefficient arithmetic events. */
  datamunge_algorithms_ToomStep* steps; /**< Returns (trace only). */
  size_t step_count;       /**< Number of steps. */
} datamunge_algorithms_ToomRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_ToomOptions datamunge_algorithms_ToomOptions_default(void);

/** @brief Multiplies the decimal strings @p a (a_len bytes) and @p b (b_len bytes); empty means 0.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Toom positive crossovers", "Toom decimal bytes");
 *          DATAMUNGE_LENGTH_ERROR ("Toom complete digits", "Toom arithmetic work", "Toom shifted geometry",
 *          "Toom leaf geometry"); DATAMUNGE_OVERFLOW ("Toom coefficient addition", "Toom coefficient
 *          subtraction", "Toom coefficient multiplication"); DATAMUNGE_LOGIC_ERROR ("Toom nonexact
 *          interpolation", "Toom negative final carry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_toom3_run(const char* a, size_t a_len, const char* b, size_t b_len,
                                                                const datamunge_algorithms_ToomOptions* options,
                                                                datamunge_algorithms_ToomRun* out);

/** @brief As datamunge_algorithms_toom3_run(), also recording every recursive return
 *         (additional DATAMUNGE_LENGTH_ERROR "Toom records", "Toom record units", "Toom captured coefficients"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_toom3_trace(const char* a, size_t a_len, const char* b,
                                                                  size_t b_len,
                                                                  const datamunge_algorithms_ToomOptions* options,
                                                                  datamunge_algorithms_ToomRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ToomRun_free(datamunge_algorithms_ToomRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TOOM3_H */
