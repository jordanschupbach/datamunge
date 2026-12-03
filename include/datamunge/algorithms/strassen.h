/** @file strassen.h
 *  @brief Strassen's seven-product matrix multiplication on zero-padded power-of-two squares,
 *         with a schoolbook leaf, scalar work counters, an optional postorder record of returned
 *         blocks, a schoolbook reference run and a random example pair.
 *
 *  Matrices are dense row-major arrays of finite doubles.
 *
 *  C++: datamunge/algorithms/strassen.hpp wraps this API (datamunge::algorithms::strassen_run,
 *  strassen_trace, strassen_multiply, strassen_example_matrices, strassen_schoolbook_run).
 *
 *  Reference: V. Strassen (1969), Gaussian Elimination is not Optimal, Numer. Math. 13.
 */
#ifndef DATAMUNGE_ALGORITHMS_STRASSEN_H
#define DATAMUNGE_ALGORITHMS_STRASSEN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Crossover and work limits (zero disables a limit, except leaf_size which must be positive). */
typedef struct datamunge_algorithms_StrassenOptions {
  size_t leaf_size;           /**< Schoolbook crossover order (default 64). */
  size_t max_padded_cells;    /**< Padded square cells (default 4194304). */
  size_t max_scalar_products; /**< Leaf scalar products (default 100000000). */
  size_t max_block_additions; /**< Block sums/differences (default 1000000000). */
  size_t max_records;         /**< Captured blocks (default 100000). */
  size_t max_history_values;  /**< Captured matrix entries (default 1000000). */
} datamunge_algorithms_StrassenOptions;

/** @brief One returned block (postorder). */
typedef struct datamunge_algorithms_StrassenStep {
  char* path;             /**< "root" or "root/i/j/..." child product indices (NUL-terminated). */
  size_t depth;           /**< Recursion depth (root 0). */
  double* result;         /**< order x order block, row-major. */
  size_t order;           /**< Block order. */
  size_t scalar_products; /**< Cumulative leaf products at this return. */
  size_t block_additions; /**< Cumulative block additions at this return. */
} datamunge_algorithms_StrassenStep;

/** @brief Product and counters. Release with datamunge_algorithms_StrassenRun_free(). */
typedef struct datamunge_algorithms_StrassenRun {
  double* product;           /**< rows x cols product, row-major (NULL when empty). */
  size_t rows;               /**< Rows of the product. */
  size_t cols;               /**< Columns of the product. */
  size_t padded_order;       /**< Power-of-two order (0 for empty geometry or schoolbook). */
  size_t scalar_products;    /**< Leaf scalar multiplications. */
  size_t leaf_accumulations; /**< Leaf accumulator additions. */
  size_t block_additions;    /**< Block sums and differences. */
  size_t recursive_calls;    /**< Square multiplication calls, including leaves. */
  size_t leaf_calls;         /**< Schoolbook leaf calls. */
  datamunge_algorithms_StrassenStep* steps; /**< Returned blocks (trace only). */
  size_t step_count;         /**< Number of steps. */
} datamunge_algorithms_StrassenRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_StrassenOptions datamunge_algorithms_StrassenOptions_default(void);

/** @brief Multiplies a (a_rows x a_cols) by b (b_rows x b_cols).
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Strassen finite operands required",
 *          "Strassen dimensions/crossover"); DATAMUNGE_LENGTH_ERROR ("Strassen capacity",
 *          "Strassen padding", "Strassen square budget", "Strassen complete leaf work",
 *          "Strassen block work"); DATAMUNGE_OVERFLOW ("Strassen arithmetic overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_strassen_run(const double* a, size_t a_rows, size_t a_cols,
                                                                   const double* b, size_t b_rows, size_t b_cols,
                                                                   const datamunge_algorithms_StrassenOptions* options,
                                                                   datamunge_algorithms_StrassenRun* out);

/** @brief As datamunge_algorithms_strassen_run(), also recording every returned block
 *         (additional DATAMUNGE_LENGTH_ERROR "Strassen history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_strassen_trace(const double* a, size_t a_rows, size_t a_cols,
                                                                     const double* b, size_t b_rows, size_t b_cols,
                                                                     const datamunge_algorithms_StrassenOptions* options,
                                                                     datamunge_algorithms_StrassenRun* out);

/** @brief Schoolbook i-p-j product with the same counters (only max_scalar_products applies).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Strassen finite operands required",
 *          "schoolbook dimensions"); DATAMUNGE_LENGTH_ERROR ("Strassen capacity", "schoolbook work");
 *          DATAMUNGE_OVERFLOW ("Strassen arithmetic overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_strassen_schoolbook_run(
    const double* a, size_t a_rows, size_t a_cols, const double* b, size_t b_rows, size_t b_cols,
    const datamunge_algorithms_StrassenOptions* options, datamunge_algorithms_StrassenRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StrassenRun_free(datamunge_algorithms_StrassenRun* run);

/** @brief Two 100 x 100 matrices with entries uniform in [-1, 1) (library sampler over MT19937
 *         seeded 1), first matrix first.
 *  @param out Receives 2 * 100 * 100 values (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_strassen_example_matrices(double** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRASSEN_H */
