/** @file almeida_pineda.h
 *  @brief Almeida-Pineda recurrent backpropagation: forward relaxation to a fixed point
 *         x_i = tanh(sum_j W_ij x_j), adjoint relaxation y_i = f'(a_i)(sum_j W_ji y_j + e_i), and
 *         the gradient dE/dW_ij = y_i x_j.
 *
 *  Weights are a row-major num_units x num_units matrix; row i feeds unit i. Units
 *  0..num_inputs-1 are clamped to the input.
 *
 *  C++: datamunge/algorithms/almeida_pineda.hpp wraps this API.
 *
 *  References: Almeida (1987), A learning rule for asynchronous perceptrons with feedback in a
 *  combinatorial environment; Pineda (1987), Generalization of back-propagation to recurrent
 *  neural networks.
 */
#ifndef DATAMUNGE_ALGORITHMS_ALMEIDA_PINEDA_H
#define DATAMUNGE_ALGORITHMS_ALMEIDA_PINEDA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A recurrent network. Library-allocated arrays; release with datamunge_algorithms_AlmeidaPinedaNetwork_free(). */
typedef struct datamunge_algorithms_AlmeidaPinedaNetwork {
  size_t num_units;     /**< Total units. */
  size_t num_inputs;    /**< Units 0..num_inputs-1 are clamped. */
  size_t* output_units; /**< Units carrying the targets. */
  size_t output_count;  /**< Number of output units. */
  double* W;            /**< num_units x num_units row-major weights. */
} datamunge_algorithms_AlmeidaPinedaNetwork;

/** @brief How the forward and adjoint relaxations are run. */
typedef struct datamunge_algorithms_AlmeidaPinedaSettleOptions {
  size_t max_iterations; /**< Upper limit on sweeps (C++ default 1000). */
  double tolerance;      /**< Stop when a sweep's largest change is below this; 0 runs all sweeps (default 1e-10). */
  double relax;          /**< Damping rho: x <- (1 - rho) x + rho f(Wx) (default 0.5). */
} datamunge_algorithms_AlmeidaPinedaSettleOptions;

/** @brief An equilibrium of the forward dynamics. Release with datamunge_algorithms_AlmeidaPinedaState_free(). */
typedef struct datamunge_algorithms_AlmeidaPinedaState {
  double* x;              /**< Activations (num_units, inputs clamped). */
  double* a;              /**< Net inputs at the final state (num_units; 0 on clamped units). */
  size_t num_units;       /**< Length of x and a. */
  size_t iterations;      /**< Sweeps performed (= length of residuals). */
  double* residuals;      /**< Largest change in each sweep. */
  bool converged;         /**< Whether the last change was below the tolerance. */
} datamunge_algorithms_AlmeidaPinedaState;

/** @brief One pattern's error and gradient. Release with datamunge_algorithms_AlmeidaPinedaGradient_free(). */
typedef struct datamunge_algorithms_AlmeidaPinedaGradient {
  double error;                                    /**< 0.5 sum_k (x_k - t_k)^2 over the output units. */
  double* dW;                                      /**< num_units x num_units row-major y_i x_j (zero on clamped rows and the diagonal). */
  datamunge_algorithms_AlmeidaPinedaState forward; /**< The forward equilibrium. */
  double* y;                                       /**< The adjoint equilibrium (num_units). */
  size_t adjoint_iterations;                       /**< Adjoint sweeps (= length of adjoint_residuals). */
  double* adjoint_residuals;                       /**< Largest change in each adjoint sweep. */
  bool converged;                                  /**< Both relaxations converged. */
} datamunge_algorithms_AlmeidaPinedaGradient;

/** @brief Result of datamunge_algorithms_almeida_pineda_train(). Release with datamunge_algorithms_AlmeidaPinedaResult_free(). */
typedef struct datamunge_algorithms_AlmeidaPinedaResult {
  datamunge_algorithms_AlmeidaPinedaNetwork net; /**< The trained network. */
  double* error_history;                          /**< Mean squared output error after each epoch. */
  size_t epochs;                                  /**< Length of error_history. */
} datamunge_algorithms_AlmeidaPinedaResult;

/** @brief A network with no self-loops and N(0, init_sd^2) weights into every free unit, drawn
 *         from MT19937-64(seed) with the library's Box-Muller normal sampler.
 *  @param num_units Total units.
 *  @param num_inputs Clamped input units.
 *  @param output_units Output unit indices.
 *  @param output_count Number of output units.
 *  @param init_sd Weight standard deviation.
 *  @param seed Random seed.
 *  @param out Receives the network.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("almeida_pineda_network: need at least one
 *          free unit", "almeida_pineda_network: output units must be free units"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_almeida_pineda_network(
    size_t num_units, size_t num_inputs, const size_t* output_units, size_t output_count, double init_sd,
    uint64_t seed, datamunge_algorithms_AlmeidaPinedaNetwork* out);

/** @brief Relaxes the free units to a fixed point with the inputs clamped (synchronous damped sweeps).
 *  @param net The network.
 *  @param input Clamped values (the first num_inputs are used).
 *  @param input_size Length of input.
 *  @param options Relaxation settings.
 *  @param out Receives the state.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("almeida_pineda_settle: input shorter than
 *          num_inputs", or num_inputs > num_units); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_almeida_pineda_settle(
    const datamunge_algorithms_AlmeidaPinedaNetwork* net, const double* input, size_t input_size,
    const datamunge_algorithms_AlmeidaPinedaSettleOptions* options, datamunge_algorithms_AlmeidaPinedaState* out);

/** @brief The output error and its gradient for one pattern (forward, then adjoint relaxation).
 *  @param net The network.
 *  @param input Clamped values.
 *  @param input_size Length of input.
 *  @param target Targets, one per output unit.
 *  @param target_size Length of target.
 *  @param options Relaxation settings for both passes.
 *  @param out Receives the gradient.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("almeida_pineda_gradient: one target per
 *          output unit is needed", an output unit outside the network, or settle's errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_almeida_pineda_gradient(
    const datamunge_algorithms_AlmeidaPinedaNetwork* net, const double* input, size_t input_size,
    const double* target, size_t target_size, const datamunge_algorithms_AlmeidaPinedaSettleOptions* options,
    datamunge_algorithms_AlmeidaPinedaGradient* out);

/** @brief Full-batch gradient-descent training (initial weights sd 0.3, tolerance 0).
 *  @param inputs Input pattern rows.
 *  @param input_sizes Length of each input row.
 *  @param pattern_count Number of input rows.
 *  @param targets Target rows, aligned with output_units.
 *  @param target_sizes Length of each target row.
 *  @param target_count Number of target rows (at least pattern_count when epochs > 0).
 *  @param num_units Total units.
 *  @param num_inputs Clamped input units.
 *  @param output_units Output unit indices.
 *  @param output_count Number of output units.
 *  @param epochs Training epochs.
 *  @param learning_rate Gradient step size.
 *  @param seed Weight-initialization seed.
 *  @param settle_iters Relaxation sweeps per fixed point.
 *  @param relax Relaxation damping.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, the errors of the network/gradient functions, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_almeida_pineda_train(
    const double* const* inputs, const size_t* input_sizes, size_t pattern_count, const double* const* targets,
    const size_t* target_sizes, size_t target_count, size_t num_units, size_t num_inputs,
    const size_t* output_units, size_t output_count, size_t epochs, double learning_rate, uint64_t seed,
    size_t settle_iters, double relax, datamunge_algorithms_AlmeidaPinedaResult* out);

/** @brief Settles the network on an input (tolerance 0) and reads the output-unit activations.
 *  @param net The network.
 *  @param input Clamped values.
 *  @param input_size Length of input.
 *  @param settle_iters Relaxation sweeps.
 *  @param relax Relaxation damping.
 *  @param out Receives output_count activations (caller buffer).
 *  @return DATAMUNGE_OK or settle's errors. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_almeida_pineda_predict(
    const datamunge_algorithms_AlmeidaPinedaNetwork* net, const double* input, size_t input_size,
    size_t settle_iters, double relax, double* out);

/** @brief Releases a network's arrays and zeroes it (NULL is accepted).  @param net The network. */
DATAMUNGE_C_API void datamunge_algorithms_AlmeidaPinedaNetwork_free(datamunge_algorithms_AlmeidaPinedaNetwork* net);
/** @brief Releases a state's arrays and zeroes it (NULL is accepted).  @param state The state. */
DATAMUNGE_C_API void datamunge_algorithms_AlmeidaPinedaState_free(datamunge_algorithms_AlmeidaPinedaState* state);
/** @brief Releases a gradient's arrays and zeroes it (NULL is accepted).  @param gradient The gradient. */
DATAMUNGE_C_API void datamunge_algorithms_AlmeidaPinedaGradient_free(datamunge_algorithms_AlmeidaPinedaGradient* gradient);
/** @brief Releases a training result and zeroes it (NULL is accepted).  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_AlmeidaPinedaResult_free(datamunge_algorithms_AlmeidaPinedaResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ALMEIDA_PINEDA_H */
