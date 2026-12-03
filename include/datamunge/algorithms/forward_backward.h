/** @file forward_backward.h
 *  @brief Validated discrete HMM smoothing (scaled forward-backward) and bounded path enumeration.
 *
 *  A model is a borrowed view: initial (N), transition rows (N x N) and emission rows (N x M),
 *  each row with its width so malformed models are reported. Every row must be a probability
 *  vector summing to 1 within 1e-12. Result tables are T x N row-major, library-allocated.
 *
 *  Underflow of a positive mass is reported as DATAMUNGE_UNDERFLOW_ERROR (the C++ API throws
 *  std::underflow_error for it).
 *
 *  C++: datamunge/algorithms/forward_backward.hpp wraps this API.
 *
 *  Reference: Rabiner (1989), A tutorial on hidden Markov models and selected applications in
 *  speech recognition, Proc. IEEE 77(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_FORWARD_BACKWARD_H
#define DATAMUNGE_ALGORITHMS_FORWARD_BACKWARD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief States of the example model. */
#define DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_STATES 2
/** @brief Symbols of the example model. */
#define DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_SYMBOLS 3
/** @brief Length of the example observation stream. */
#define DATAMUNGE_ALGORITHMS_HMM_EXAMPLE_OBSERVATIONS 14

/** @brief Borrowed HMM parameters (rows with widths). */
typedef struct datamunge_algorithms_HiddenMarkovModel {
  const double* initial;               /**< Initial-state probabilities. */
  size_t states;                       /**< Length of initial (N). */
  const double* const* transition;     /**< Transition rows: A[i][j] = P(j | i). */
  const size_t* transition_widths;     /**< Width of each transition row. */
  size_t transition_rows;              /**< Number of transition rows. */
  const double* const* emission;       /**< Emission rows: B[i][k] = P(symbol k | state i). */
  const size_t* emission_widths;       /**< Width of each emission row (the first is M). */
  size_t emission_rows;                /**< Number of emission rows. */
} datamunge_algorithms_HiddenMarkovModel;

/** @brief Scaled tables, marginals and log likelihood. Release with datamunge_algorithms_ForwardBackwardResult_free(). */
typedef struct datamunge_algorithms_ForwardBackwardResult {
  size_t rows;           /**< T (0 when N or T is zero). */
  size_t cols;           /**< N. */
  double* alpha;         /**< Scaled forward rows. */
  double* beta;          /**< Scaled backward rows. */
  double* gamma;         /**< Smoothed marginals. */
  double* scale;         /**< Reciprocal predictive masses (rows entries). */
  double log_likelihood; /**< -sum log c[t]; -infinity if impossible; 0 when empty. */
} datamunge_algorithms_ForwardBackwardResult;

/** @brief Inference counts. */
typedef struct datamunge_algorithms_ForwardBackwardWork {
  size_t states;                    /**< N. */
  size_t symbols;                   /**< M. */
  size_t observations;              /**< T. */
  size_t initial_products;          /**< pi times emission products. */
  size_t forward_transition_terms;  /**< Forward pair terms. */
  size_t forward_emission_products; /**< Forward emission products after the first row. */
  size_t forward_scalings;          /**< alpha times c operations. */
  size_t backward_initializations;  /**< Terminal beta assignments. */
  size_t backward_transition_terms; /**< Backward pair terms. */
  size_t backward_scalings;         /**< Backward times c products. */
  size_t posterior_products;        /**< alpha times beta products. */
  size_t posterior_divisions;       /**< gamma normalizations. */
  size_t scale_logs;                /**< Logarithms of positive scale factors. */
  size_t completed_forward_steps;   /**< Forward rows completed. */
  size_t support_initial_tests;     /**< Initial visits of the zero-mass support probe. */
  size_t support_pair_visits;       /**< Pair visits of the zero-mass support probe. */
} datamunge_algorithms_ForwardBackwardWork;

/** @brief Enumeration of all hidden paths. Release with datamunge_algorithms_HmmPathEnumeration_free(). */
typedef struct datamunge_algorithms_HmmPathEnumeration {
  long double probability;      /**< Sum of all joint path masses. */
  long double log_likelihood;   /**< log(probability), -infinity for zero mass. */
  size_t rows;                  /**< T. */
  size_t cols;                  /**< N. */
  long double* gamma;           /**< T x N state marginals (row-major). */
  size_t* best_states;          /**< First maximum-weight path (best_count entries). */
  size_t best_count;            /**< T, or 0 for empty or impossible observations. */
  long double best_probability; /**< Largest joint path weight. */
  size_t paths;                 /**< Paths enumerated. */
} datamunge_algorithms_HmmPathEnumeration;

/** @brief Releases the tables of @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_ForwardBackwardResult_free(datamunge_algorithms_ForwardBackwardResult* r);
/** @brief Releases the arrays of @p e and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_HmmPathEnumeration_free(datamunge_algorithms_HmmPathEnumeration* e);

/** @brief Validates the model shape and rows, then the observations.
 *  @return DATAMUNGE_INVALID_ARGUMENT on the model; DATAMUNGE_OUT_OF_RANGE on a symbol >= M. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_validate(const datamunge_algorithms_HiddenMarkovModel* model,
                                                                   const size_t* observations, size_t count);

/** @brief Scaled forward-backward smoothing with work counts (@p work may be NULL; max_entries 0 disables the cap).
 *  @return Validation errors; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW on nonfinite arithmetic;
 *          DATAMUNGE_UNDERFLOW_ERROR on underflow; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_forward_backward_work(
    const datamunge_algorithms_HiddenMarkovModel* model, const size_t* observations, size_t count,
    size_t max_entries, datamunge_algorithms_ForwardBackwardResult* result,
    datamunge_algorithms_ForwardBackwardWork* work);

/** @brief Result entries 4T + 3TN (0 when N or T is zero).
 *  @return DATAMUNGE_LENGTH_ERROR on overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_forward_backward_entries(size_t states, size_t observations,
                                                                               size_t* out);

/** @brief N^T paths (1 for T = 0).
 *  @return DATAMUNGE_LENGTH_ERROR on overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_enumeration_paths(size_t states, size_t observations,
                                                                            size_t* out);

/** @brief Joint probability of one state path and the observations (long double products).
 *  @return Validation errors; DATAMUNGE_INVALID_ARGUMENT on a length mismatch; DATAMUNGE_OUT_OF_RANGE on a
 *          state >= N; DATAMUNGE_OVERFLOW; DATAMUNGE_UNDERFLOW_ERROR on underflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_path_probability(
    const datamunge_algorithms_HiddenMarkovModel* model, const size_t* observations, size_t count,
    const size_t* states, size_t state_count, long double* out);

/** @brief Enumerates all N^T paths (max_paths 0 disables the cap).
 *  @return Validation errors; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_RUNTIME_ERROR on
 *          underflow; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmm_enumerate_paths(
    const datamunge_algorithms_HiddenMarkovModel* model, const size_t* observations, size_t count, size_t max_paths,
    datamunge_algorithms_HmmPathEnumeration* out);

/** @brief Writes the two-state, three-symbol example model (initial 2, transition 2 x 2, emission 2 x 3, row-major). */
DATAMUNGE_C_API void datamunge_algorithms_forward_backward_example_model(double* initial, double* transition,
                                                                         double* emission);
/** @brief Writes the fourteen-symbol example observation stream. */
DATAMUNGE_C_API void datamunge_algorithms_forward_backward_example_observations(size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FORWARD_BACKWARD_H */
