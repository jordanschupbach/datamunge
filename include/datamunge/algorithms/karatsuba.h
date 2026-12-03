/** @file karatsuba.h
 *  @brief Decimal-string Karatsuba multiplication with checked recursion and call-tree capture.
 *
 *  C++: datamunge/algorithms/karatsuba.hpp wraps this API (datamunge::algorithms::
 *  karatsuba_multiply, karatsuba_trace).
 *
 *  Reference: A. Karatsuba and Yu. Ofman (1962), Multiplication of multidigit numbers on
 *  automata, Doklady Akademii Nauk SSSR 145(2), 293-294.
 */
#ifndef DATAMUNGE_ALGORITHMS_KARATSUBA_H
#define DATAMUNGE_ALGORITHMS_KARATSUBA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Input and recursion ceilings (zero disables each). */
typedef struct datamunge_algorithms_KaratsubaOptions {
  size_t max_input_digits; /**< Cap on a.size + b.size (C++ default 1000000). */
  size_t max_calls;        /**< Recursion-entry ceiling (C++ default 1000000). */
  size_t max_depth;        /**< Largest recursion depth (C++ default 1024). */
} datamunge_algorithms_KaratsubaOptions;

/** @brief Role of one multiplication in its parent. */
typedef enum datamunge_algorithms_KaratsubaRole {
  DATAMUNGE_ALGORITHMS_KARATSUBA_ROOT = 0, /**< Original invocation. */
  DATAMUNGE_ALGORITHMS_KARATSUBA_LOW = 1,  /**< Low-half product z0. */
  DATAMUNGE_ALGORITHMS_KARATSUBA_HIGH = 2, /**< High-half product z2. */
  DATAMUNGE_ALGORITHMS_KARATSUBA_SUM = 3   /**< Product of half sums. */
} datamunge_algorithms_KaratsubaRole;

/** @brief One recursion entry. */
typedef struct datamunge_algorithms_KaratsubaCall {
  size_t parent;                           /**< Parent entry id, SIZE_MAX on the root. */
  datamunge_algorithms_KaratsubaRole role; /**< Role in the parent. */
  size_t depth;                            /**< Depth, root 0. */
  size_t left_digits;                      /**< Left digit vector size. */
  size_t right_digits;                     /**< Right digit vector size. */
  size_t split;                            /**< Split exponent, zero for a leaf. */
  bool leaf;                               /**< Whether schoolbook multiplication ran. */
  size_t product_digits;                   /**< Normalized product length. */
} datamunge_algorithms_KaratsubaCall;

/** @brief Operation counts. */
typedef struct datamunge_algorithms_KaratsubaWork {
  size_t recursive_calls;   /**< Admitted invocations. */
  size_t schoolbook_leaves; /**< Base-case invocations. */
  size_t digit_products;    /**< Leaf digit-pair multiplications. */
  size_t max_depth;         /**< Maximum admitted depth. */
} datamunge_algorithms_KaratsubaWork;

/** @brief Product, work and preorder call records. Release with datamunge_algorithms_KaratsubaTrace_free(). */
typedef struct datamunge_algorithms_KaratsubaTrace {
  char* product;                             /**< Normalized decimal product (NUL-terminated). */
  size_t product_size;                       /**< Product length. */
  datamunge_algorithms_KaratsubaWork work;   /**< Operation counts. */
  datamunge_algorithms_KaratsubaCall* calls; /**< Preorder entries. */
  size_t call_count;                         /**< Number of entries. */
} datamunge_algorithms_KaratsubaTrace;

/** @brief Multiplies two unsigned decimal strings (empty means zero).
 *  @param a First operand bytes.
 *  @param b Second operand bytes.
 *  @param out Receives the normalized product (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Karatsuba decimal input"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_karatsuba_multiply(datamunge_text a, datamunge_text b,
                                                                         char** out);

/** @brief Multiplication with ceilings, work counts and the recursion tree.
 *  @param a First operand bytes.
 *  @param b Second operand bytes.
 *  @param options Ceilings.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Karatsuba decimal input"); DATAMUNGE_LENGTH_ERROR
 *          ("Karatsuba complete input ceiling", "Karatsuba actual recursion admission", ...);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_karatsuba_trace(datamunge_text a, datamunge_text b,
                                                                      datamunge_algorithms_KaratsubaOptions options,
                                                                      datamunge_algorithms_KaratsubaTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KaratsubaTrace_free(datamunge_algorithms_KaratsubaTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KARATSUBA_H */
