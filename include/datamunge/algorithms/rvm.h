/** @file rvm.h
 *  @brief Relevance vector machine regression with Gaussian RBF bases (Tipping's fixed-point updates).
 *
 *  C++: datamunge/algorithms/rvm.hpp (RVMModel, RVMOptions, RVMStep, RVMRun, RVMPrediction, RVMExample) wraps
 *  this API. Inputs and centers are passed as row pointers with per-row lengths so ragged data is reported
 *  exactly as the C++ API reports it. Errors: DATAMUNGE_INVALID_ARGUMENT (shapes, finiteness, controls),
 *  DATAMUNGE_LENGTH_ERROR (size and trace policies), DATAMUNGE_DOMAIN_ERROR (numerical range, non-SPD
 *  posterior) and DATAMUNGE_NO_MEMORY.
 */
#ifndef DATAMUNGE_ALGORITHMS_RVM_H
#define DATAMUNGE_ALGORITHMS_RVM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Training controls and size policies (C++ RVMOptions). */
typedef struct datamunge_algorithms_RVMOptions {
  double gamma;              /**< RBF scale exp(-gamma |x - c|^2) (default 1). */
  size_t max_iterations;     /**< Fixed-point update budget (default 200). */
  double prune_threshold;    /**< Active iff alpha below this (default 1e9). */
  double tolerance;          /**< Maximum log-alpha change stop (default 1e-4). */
  size_t max_samples;        /**< Training-row cap, 0 for none (default 256). */
  size_t max_matrix_entries; /**< Design / posterior entry cap, 0 for none (default 1000000). */
  size_t max_updates;        /**< Requested-update cap, 0 for none (default 1000). */
  size_t max_trace_entries;  /**< Trace entry cap, 0 for none (default 1000000). */
} datamunge_algorithms_RVMOptions;

/** @brief A borrowed mean model (C++ RVMModel) for prediction. */
typedef struct datamunge_algorithms_RVMModelView {
  const double* const* centers;  /**< center_count rows. */
  const size_t* center_sizes;    /**< Length of each center. */
  size_t center_count;           /**< Number of centers. */
  const double* weights;         /**< Bias followed by per-center weights. */
  size_t weight_count;           /**< Number of weights. */
  const char* relevant;          /**< Activity markers (0 or 1). */
  size_t relevant_count;         /**< Number of markers. */
  double gamma;                  /**< RBF scale. */
  double beta;                   /**< Noise precision. */
  size_t num_relevance_vectors;  /**< Active center count. */
} datamunge_algorithms_RVMModelView;

/** @brief One recorded update (C++ RVMStep); arrays hold basis_size values each. */
typedef struct datamunge_algorithms_RVMStep {
  size_t iteration;              /**< One-based update. */
  double* alpha_before;          /**< Precisions used for the solve. */
  double* alpha_after;           /**< Updated precisions. */
  double* mean;                  /**< Posterior means. */
  double* covariance_diagonal;   /**< Posterior variances. */
  double* effective_parameters;  /**< gamma_j = 1 - alpha_j Sigma_jj. */
  double beta_before;            /**< Noise precision used for the solve. */
  double beta_after;             /**< Updated noise precision. */
  double squared_error;          /**< Pre-update squared error. */
  double maximum_log_change;     /**< Largest log-alpha change. */
} datamunge_algorithms_RVMStep;

/** @brief A fitted run (C++ RVMRun with its RVMModel); library-allocated, released by _clear(). */
typedef struct datamunge_algorithms_RVMRun {
  size_t sample_count;           /**< Training rows n. */
  size_t dimension;              /**< Input dimension d. */
  size_t basis_size;             /**< n + 1. */
  double* centers;               /**< n x d row-major copies of the inputs. */
  double* weights;               /**< basis_size bias-first weights (inactive zero). */
  char* relevant;                /**< n activity markers. */
  double gamma;                  /**< RBF scale. */
  double beta;                   /**< Fitted noise precision. */
  size_t iterations;             /**< Completed updates. */
  size_t num_relevance_vectors;  /**< Active centers. */
  double* alpha;                 /**< basis_size final precisions. */
  double* covariance;            /**< basis_size x basis_size row-major expanded covariance. */
  size_t posterior_solves;       /**< Factorizations, including the final refit. */
  int converged;                 /**< Whether the stopping rule was met. */
  datamunge_algorithms_RVMStep* steps; /**< Recorded updates (trace only). */
  size_t step_count;             /**< Number of steps. */
} datamunge_algorithms_RVMRun;

/** @brief Predictive mean and variances (C++ RVMPrediction). */
typedef struct datamunge_algorithms_RVMPrediction {
  double mean;            /**< phi' w. */
  double latent_variance; /**< phi' Sigma phi. */
  double noise_variance;  /**< 1 / beta. */
  double variance;        /**< Their sum. */
} datamunge_algorithms_RVMPrediction;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_RVMOptions datamunge_algorithms_RVMOptions_default(void);

/** @brief Releases the run's storage and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_algorithms_RVMRun_clear(datamunge_algorithms_RVMRun* run);

/** @brief Trains an RVM.
 *  @param inputs n row pointers.  @param input_sizes Their lengths.  @param n Row count.
 *  @param targets Targets.  @param target_count Their count.  @param options Options (NULL for defaults).
 *  @param capture Nonzero records every update in run->steps.  @param run Receives the run (empty on failure).
 *  @return DATAMUNGE_OK or an error described in the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rvm_train(const double* const* inputs,
                                                                const size_t* input_sizes, size_t n,
                                                                const double* targets, size_t target_count,
                                                                const datamunge_algorithms_RVMOptions* options,
                                                                int capture, datamunge_algorithms_RVMRun* run);

/** @brief The mean prediction at @p x.  @return DATAMUNGE_OK or a model/input validation or range error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rvm_predict(const datamunge_algorithms_RVMModelView* model,
                                                                  const double* x, size_t x_size, double* out);

/** @brief The predictive distribution at @p x.
 *  @param covariance Row pointers of the expanded covariance.  @param covariance_sizes Row lengths.
 *  @param covariance_rows Row count.
 *  @return DATAMUNGE_OK, a validation error or DATAMUNGE_DOMAIN_ERROR ("RVM: negative variance"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rvm_predictive(const datamunge_algorithms_RVMModelView* model,
                                                                     const double* const* covariance,
                                                                     const size_t* covariance_sizes,
                                                                     size_t covariance_rows, const double* x,
                                                                     size_t x_size,
                                                                     datamunge_algorithms_RVMPrediction* out);

/** @brief The sine example: 41 training inputs/targets and a 201-point grid/truth on [0, 2 pi]. */
DATAMUNGE_C_API void datamunge_algorithms_rvm_sine_example(double inputs[41], double targets[41], double grid[201],
                                                           double truth[201]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RVM_H */
