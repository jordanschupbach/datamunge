/** @file lll.h
 *  @brief Lenstra-Lenstra-Lovasz lattice basis reduction with floating Gram-Schmidt decisions,
 *         checked exact 64-bit integer row operations, a unimodular transform, an outer-step
 *         budget and optional capture of every state and event.
 *
 *  C++: datamunge/algorithms/lll.hpp wraps this API (datamunge::algorithms::lll_reduce,
 *  lll_analyze, lll_trace). Matrices are row-major: a basis is rows x cols, transform and mu
 *  are rows x rows.
 */
#ifndef DATAMUNGE_ALGORITHMS_LLL_H
#define DATAMUNGE_ALGORITHMS_LLL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Stop reason (C++: LLLStop). */
typedef enum datamunge_algorithms_LLLStop {
  DATAMUNGE_ALGORITHMS_LLL_COMPLETED = 0, /**< Outer index reached the row count. */
  DATAMUNGE_ALGORITHMS_LLL_STEP_LIMIT = 1 /**< Outer-step budget exhausted (partial basis). */
} datamunge_algorithms_LLLStop;

/** @brief Event kind (C++: LLLEventKind). */
typedef enum datamunge_algorithms_LLLEventKind {
  DATAMUNGE_ALGORITHMS_LLL_SIZE_REDUCE = 0, /**< Integer row subtraction. */
  DATAMUNGE_ALGORITHMS_LLL_LOVASZ = 1,      /**< Lovasz condition test. */
  DATAMUNGE_ALGORITHMS_LLL_SWAP = 2         /**< Adjacent row exchange. */
} datamunge_algorithms_LLLEventKind;

/** @brief Work counters (C++: LLLWork). */
typedef struct datamunge_algorithms_LLLWork {
  size_t outer_steps;        /**< Outer iterations. */
  size_t gram_schmidt_runs;  /**< Full Gram-Schmidt evaluations. */
  size_t dot_terms;          /**< Dot-product coordinate products. */
  size_t orthogonal_updates; /**< Projection subtractions. */
  size_t size_reductions;    /**< Nonzero row reductions. */
  size_t basis_updates;      /**< Basis coordinate writes. */
  size_t transform_updates;  /**< Transform coordinate writes. */
  size_t lovasz_tests;       /**< Lovasz comparisons. */
  size_t swaps;              /**< Row swaps. */
  size_t row_norm_terms;     /**< Initial/final row-norm terms. */
} datamunge_algorithms_LLLWork;

/** @brief Result. Release with datamunge_algorithms_LLLAnalysis_free(). Arrays are library-allocated. */
typedef struct datamunge_algorithms_LLLAnalysis {
  size_t rows;                       /**< Basis rows n. */
  size_t cols;                       /**< Coordinates d. */
  long long* basis;                  /**< n x d reduced (or partial) basis. */
  long long* transform;              /**< n x n unimodular U with basis = U * original. */
  double* mu;                        /**< n x n final projection coefficients (NULL when n is 0). */
  double* orthogonal_squared_norms;  /**< n final orthogonal squared norms (NULL when n is 0). */
  long double* initial_squared_norms; /**< n original row squared norms. */
  long double* final_squared_norms;  /**< n returned row squared norms. */
  int stop;                          /**< datamunge_algorithms_LLLStop. */
  bool observed_size_reduced;        /**< Final |mu[i][j]| <= 0.5 for all j < i. */
  bool observed_lovasz;              /**< Final Lovasz inequalities hold. */
  datamunge_algorithms_LLLWork work; /**< Work. */
} datamunge_algorithms_LLLAnalysis;

/** @brief One Gram-Schmidt state (C++: LLLState). */
typedef struct datamunge_algorithms_LLLState {
  long long* basis;      /**< n x d. */
  long long* transform;  /**< n x n. */
  double* orthogonal;    /**< n x d orthogonal rows. */
  double* mu;            /**< n x n. */
  double* squared_norms; /**< n. */
} datamunge_algorithms_LLLState;

/** @brief One event (C++: LLLEvent). */
typedef struct datamunge_algorithms_LLLEvent {
  int kind;             /**< datamunge_algorithms_LLLEventKind. */
  size_t k;             /**< Target row. */
  size_t j;             /**< Source or predecessor row. */
  long long multiplier; /**< Reduction multiplier (0 otherwise). */
  double projection;    /**< mu[k][j] before the event (0 on swap). */
  double left;          /**< Lovasz left side (0 otherwise). */
  double right;         /**< Lovasz right side (0 otherwise). */
  bool passed;          /**< Lovasz outcome (false otherwise). */
  size_t state;         /**< Index of the current state. */
} datamunge_algorithms_LLLEvent;

/** @brief Complete record. Release with datamunge_algorithms_LLLTrace_free(). */
typedef struct datamunge_algorithms_LLLTrace {
  long long* original;                       /**< n x d copy of the input. */
  double delta;                              /**< Reduction parameter. */
  datamunge_algorithms_LLLState* states;     /**< States. */
  size_t state_count;                        /**< Number of states. */
  datamunge_algorithms_LLLEvent* events;     /**< Events. */
  size_t event_count;                        /**< Number of events. */
  datamunge_algorithms_LLLAnalysis analysis; /**< Result (holds rows/cols). */
  size_t captured_entries;                   /**< Logical capture count. */
} datamunge_algorithms_LLLTrace;

/** @brief Validates shape and parameters without reducing.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param delta Parameter in (0.25, 1).
 *  @param max_steps Outer-step budget.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LLL delta strictly in(.25,1)",
 *          "LLL nonempty independent-row shape required"); DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lll_validate(size_t rows, size_t cols, double delta,
                                                                   size_t max_steps);

/** @brief Reduces with the default budget (100000 outer steps).
 *  @param basis rows x cols input.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param delta Parameter.
 *  @param out Receives rows x cols reduced coordinates (caller buffer).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LLL default outer-step budget exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lll_reduce(const long long* basis, size_t rows, size_t cols,
                                                                 double delta, long long* out);

/** @brief Bounded LLL.
 *  @param basis rows x cols input.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param delta Parameter.
 *  @param max_steps Outer-step budget.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As validate(); DATAMUNGE_OVERFLOW (floating range, multiplier or coordinate range);
 *          DATAMUNGE_DOMAIN_ERROR (zero Gram-Schmidt norm); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lll_analyze(const long long* basis, size_t rows, size_t cols,
                                                                  double delta, size_t max_steps,
                                                                  datamunge_algorithms_LLLAnalysis* out);

/** @brief Bounded LLL with capture.
 *  @param basis rows x cols input.
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param delta Parameter.
 *  @param max_steps Outer-step budget.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("LLL actual capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lll_trace(const long long* basis, size_t rows, size_t cols,
                                                                double delta, size_t max_steps, size_t max_entries,
                                                                datamunge_algorithms_LLLTrace* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_LLLAnalysis_free(datamunge_algorithms_LLLAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LLLTrace_free(datamunge_algorithms_LLLTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LLL_H */
