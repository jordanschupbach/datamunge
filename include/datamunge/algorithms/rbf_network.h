/** @file rbf_network.h
 *  @brief Gaussian radial-basis-function regression: seeded Lloyd (k-means) center placement,
 *         automatic or explicit width, ridge normal-equation readout, prediction and a fixture.
 *
 *  Observations are passed as row pointers plus row widths so ragged input is reported exactly.
 *  Initial centers are drawn with MT19937-64 words through datamunge_random_uniform_u64.
 *  C++: datamunge/algorithms/rbf_network.hpp wraps this API (datamunge::algorithms::rbf_train_run,
 *  rbf_train_trace, rbf_train, rbf_fit_output, rbf_predict, rbf_example_data).
 *
 *  Reference: Moody and Darken (1989), Fast learning in networks of locally-tuned processing units.
 */
#ifndef DATAMUNGE_ALGORITHMS_RBF_NETWORK_H
#define DATAMUNGE_ALGORITHMS_RBF_NETWORK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 1000000, 256, 1024, 1000, 10000000, 1000000, 1000000; zero
 *         disables a cap). */
typedef struct datamunge_algorithms_RBFTrainingOptions {
  size_t max_points;         /**< Observations. */
  size_t max_centers;        /**< Centers. */
  size_t max_dimensions;     /**< Input dimension. */
  size_t max_iterations;     /**< Lloyd passes. */
  size_t max_distance_tests; /**< Squared-distance evaluations. */
  size_t max_matrix_entries; /**< Design plus normal-system entries. */
  size_t max_trace_entries;  /**< Retained history entries. */
} datamunge_algorithms_RBFTrainingOptions;

/** @brief A trained network. Release with datamunge_algorithms_RBFNetwork_free(). */
typedef struct datamunge_algorithms_RBFNetwork {
  double* centers;    /**< count x dimension centers, row-major. */
  size_t count;       /**< Number of centers K. */
  size_t dimension;   /**< Input dimension. */
  double width;       /**< Common Gaussian sigma. */
  double* weights;    /**< K output weights. */
  double bias;        /**< Intercept. */
} datamunge_algorithms_RBFNetwork;

/** @brief Training outcome; pass p's arrays start at p*K*d (before/after), p*n (assignments) and
 *         p*K (counts). Release with datamunge_algorithms_RBFTrainingRun_free(). */
typedef struct datamunge_algorithms_RBFTrainingRun {
  datamunge_algorithms_RBFNetwork model; /**< Trained model. */
  double* initial_centers;               /**< K x d sampled centers (trace only). */
  size_t pass_count;                     /**< Lloyd passes recorded (trace only). */
  double* pass_before;                   /**< Centers used for assignment. */
  size_t* pass_assignments;              /**< Nearest center per observation. */
  size_t* pass_counts;                   /**< Observations per center. */
  double* pass_after;                    /**< Updated centers. */
  double* design;                        /**< n x (K+1) features, bias column first (trace only). */
  double* normal_matrix;                 /**< (K+1) x (K+1) ridge normal system (trace only). */
  double* rhs;                           /**< Normal-system right side (trace only). */
  size_t observations;                   /**< n. */
  size_t distance_tests;                 /**< Squared-distance evaluations. */
} datamunge_algorithms_RBFTrainingRun;

/** @brief Trains an RBF network: min(num_centers, n) sampled centers, @p kmeans_iters Lloyd passes,
 *         Gaussian features, ridge readout.
 *  @param rows Observation rows.
 *  @param widths Row lengths (all equal and positive).
 *  @param n Number of observations.
 *  @param y Targets (n).
 *  @param num_centers Requested centers.
 *  @param ridge_lambda Finite nonnegative ridge (C++ default 1e-6).
 *  @param width Positive sigma, or <= 0 for automatic (C++ default 0).
 *  @param kmeans_iters Lloyd passes (C++ default 20).
 *  @param seed MT19937-64 seed (C++ default 0).
 *  @param options Caps.
 *  @param capture Whether to record histories.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RBF: shape/ridge/width", "RBF: row/target",
 *          "RBF: coordinate"); DATAMUNGE_LENGTH_ERROR ("RBF: input policy", "RBF: center/iteration
 *          policy", "RBF: distance policy", "RBF: matrix capacity", "RBF: matrix policy", "RBF:
 *          history policy", ...); DATAMUNGE_OVERFLOW ("RBF: finite scalar range", "RBF: distance
 *          range", "RBF: width underflow"); DATAMUNGE_DOMAIN_ERROR ("RBF: singular normal system");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rbf_train(
    const double* const* rows, const size_t* widths, size_t n, const double* y, size_t num_centers,
    double ridge_lambda, double width, size_t kmeans_iters, uint64_t seed,
    const datamunge_algorithms_RBFTrainingOptions* options, bool capture, datamunge_algorithms_RBFTrainingRun* out);

/** @brief Fits only the ridge readout for fixed @p centers and positive @p width.
 *  @param rows Observation rows.
 *  @param widths Row lengths.
 *  @param n Number of observations.
 *  @param y Targets.
 *  @param centers Center rows.
 *  @param center_widths Center lengths (must equal the input dimension).
 *  @param center_count Number of centers.
 *  @param width Positive sigma.
 *  @param ridge_lambda Ridge (C++ default 1e-6).
 *  @param options Caps.
 *  @param out Receives the model (zeroed on failure).
 *  @return As datamunge_algorithms_rbf_train(), plus DATAMUNGE_INVALID_ARGUMENT ("RBF fixed output:
 *          positive width required", "RBF fixed output: center dimension", "RBF fixed output:
 *          nonfinite center") and DATAMUNGE_LENGTH_ERROR ("RBF fixed output: center policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rbf_fit_output(
    const double* const* rows, const size_t* widths, size_t n, const double* y, const double* const* centers,
    const size_t* center_widths, size_t center_count, double width, double ridge_lambda,
    const datamunge_algorithms_RBFTrainingOptions* options, datamunge_algorithms_RBFNetwork* out);

/** @brief bias + sum_j weights[j] exp(-|x - c_j|^2 / (2 width^2)), validated.
 *  @param centers Center rows.
 *  @param center_widths Center lengths.
 *  @param center_count Number of centers.
 *  @param weights Output weights.
 *  @param weight_count Number of weights (must equal center_count).
 *  @param width Positive finite sigma.
 *  @param bias Finite intercept.
 *  @param x Input.
 *  @param d Input length (positive).
 *  @param out Receives the prediction.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RBF predict: model/input shape", "RBF predict:
 *          input", "RBF predict: center/weight shape", "RBF predict: center"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rbf_predict(const double* const* centers,
                                                                  const size_t* center_widths, size_t center_count,
                                                                  const double* weights, size_t weight_count,
                                                                  double width, double bias, const double* x,
                                                                  size_t d, double* out);

/** @brief Fixture: 61 inputs x = 2 pi i / 60 with targets sin x + sin(3x)/3 + N(0, 0.15) noise
 *         (MT19937-64 through the library normal sampler), and a 201-point noiseless grid.
 *  @param seed Seed (C++ default 11).
 *  @param input Caller buffer of 61 inputs.
 *  @param target Caller buffer of 61 targets.
 *  @param grid Caller buffer of 201 grid points.
 *  @param truth Caller buffer of 201 noiseless values.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rbf_example_data(uint64_t seed, double* input, double* target,
                                                                       double* grid, double* truth);

/** @brief Releases a network and zeroes it (NULL is ignored).
 *  @param model The network. */
DATAMUNGE_C_API void datamunge_algorithms_RBFNetwork_free(datamunge_algorithms_RBFNetwork* model);

/** @brief Releases a run and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RBFTrainingRun_free(datamunge_algorithms_RBFTrainingRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RBF_NETWORK_H */
