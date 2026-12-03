/** @file matrix_chain.h
 *  @brief Matrix-chain multiplication order by bottom-up dynamic programming, with costs
 *         saturated at 2^63, the first strict minimum per increasing split, optional capture of
 *         every trial and cell commit, and left/right-associative baseline costs.
 *
 *  C++: datamunge/algorithms/matrix_chain.hpp wraps this API (datamunge::algorithms::matrix_chain_order,
 *  matrix_chain_analyze, matrix_chain_trace, matrix_chain_left_cost, matrix_chain_right_cost,
 *  matrix_chain_demo_dimensions).
 */
#ifndef DATAMUNGE_ALGORITHMS_MATRIX_CHAIN_H
#define DATAMUNGE_ALGORITHMS_MATRIX_CHAIN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Operation counts (C++: MatrixChainWork). */
typedef struct datamunge_algorithms_MatrixChainWork {
  size_t trials;       /**< Split evaluations, n(n-1)(n+1)/6. */
  size_t improvements; /**< Initial selections and strict improvements. */
  size_t cells;        /**< Committed intervals, n(n-1)/2. */
} datamunge_algorithms_MatrixChainWork;

/** @brief Result and tables. Release with datamunge_algorithms_MatrixChainAnalysis_free(). */
typedef struct datamunge_algorithms_MatrixChainAnalysis {
  long long cost;                           /**< Optimal scalar multiplications. */
  char* parenthesization;                   /**< Expression such as "((A1A2)A3)" (library-allocated). */
  uint64_t* costs;                          /**< side x side one-based capped cost table, row-major. */
  size_t* splits;                           /**< side x side one-based split table, row-major. */
  size_t side;                              /**< n + 1 for n matrices. */
  datamunge_algorithms_MatrixChainWork work; /**< Operation counts. */
} datamunge_algorithms_MatrixChainAnalysis;

/** @brief One split evaluation (C++: MatrixChainTrial). */
typedef struct datamunge_algorithms_MatrixChainTrial {
  size_t i;         /**< First matrix. */
  size_t j;         /**< Last matrix. */
  size_t k;         /**< Split between k and k+1. */
  uint64_t left;    /**< Left cost. */
  uint64_t right;   /**< Right cost. */
  uint64_t product; /**< d[i-1]*d[k]*d[j], capped. */
  uint64_t cost;    /**< Capped candidate sum. */
  bool selected;    /**< Initialized or strictly improved the cell. */
} datamunge_algorithms_MatrixChainTrial;

/** @brief One cell commit (C++: MatrixChainCommit). */
typedef struct datamunge_algorithms_MatrixChainCommit {
  size_t i;      /**< First matrix. */
  size_t j;      /**< Last matrix. */
  size_t split;  /**< Selected split. */
  uint64_t cost; /**< Capped cell cost. */
} datamunge_algorithms_MatrixChainCommit;

/** @brief Complete record. Release with datamunge_algorithms_MatrixChainTrace_free(). */
typedef struct datamunge_algorithms_MatrixChainTrace {
  int* dimensions;                                  /**< Copy of the dimensions. */
  size_t dimension_count;                           /**< Number of dimensions. */
  datamunge_algorithms_MatrixChainAnalysis analysis; /**< Result and tables. */
  datamunge_algorithms_MatrixChainTrial* trials;    /**< Trials. */
  size_t trial_count;                               /**< Number of trials. */
  datamunge_algorithms_MatrixChainCommit* commits;  /**< Commits. */
  size_t commit_count;                              /**< Number of commits. */
  size_t captured_entries;                          /**< Logical capture count. */
} datamunge_algorithms_MatrixChainTrace;

/** @brief Optimal order for matrices of shapes dims[i-1] x dims[i].
 *  @param dims Dimensions.
 *  @param n Number of dimensions (matrices + 1; 0 or 1 means no matrices).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("matrix-chain dimensions must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("matrix-chain geometry"); DATAMUNGE_OVERFLOW ("matrix-chain full
 *          cost exceeds LLONG_MAX"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_matrix_chain_analyze(const int* dims, size_t n,
                                                                           datamunge_algorithms_MatrixChainAnalysis* out);

/** @brief The same run with complete capture.
 *  @param dims Dimensions.
 *  @param n Number of dimensions.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("matrix-chain complete capture exceeds quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_matrix_chain_trace(const int* dims, size_t n, size_t max_entries,
                                                                         datamunge_algorithms_MatrixChainTrace* out);

/** @brief Cost of the left-associative product ((A1A2)A3)...
 *  @param dims Dimensions.
 *  @param n Number of dimensions.
 *  @param out Receives the cost.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_matrix_chain_left_cost(const int* dims, size_t n, long long* out);

/** @brief Cost of the right-associative product A1(A2(A3...)).
 *  @param dims Dimensions.
 *  @param n Number of dimensions.
 *  @param out Receives the cost.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_matrix_chain_right_cost(const int* dims, size_t n, long long* out);

/** @brief The CLRS example dimensions {30, 35, 15, 5, 10, 20, 25}.
 *  @param count Receives 7.
 *  @return Static array. */
DATAMUNGE_C_API const int* datamunge_algorithms_matrix_chain_demo_dimensions(size_t* count);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MatrixChainAnalysis_free(datamunge_algorithms_MatrixChainAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MatrixChainTrace_free(datamunge_algorithms_MatrixChainTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MATRIX_CHAIN_H */
