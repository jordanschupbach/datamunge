/** @file almeida_pineda_classifier.h
 *  @brief Numeric core of the Almeida-Pineda recurrent-network classifier: predictor
 *         standardisation, full-batch momentum training on +-target codes, settling with arg-max
 *         class selection, and confusion counts.
 *
 *  Classes are zero-based indices into the caller's sorted class list; an index of SIZE_MAX (or any
 *  index >= the class count) marks a label outside it. Input rows are [1, standardised predictors]
 *  (bias first), row-major. Networks come from datamunge_algorithms_almeida_pineda_network() with
 *  units = (1 + p) inputs, then the hidden units, then one output unit per class.
 *
 *  C++: datamunge/stats/almeida_pineda_classifier.hpp (AlmeidaPinedaClassifier) wraps this API; the
 *  formula and DataFrame handling stay in C++.
 */
#ifndef DATAMUNGE_STATS_ALMEIDA_PINEDA_CLASSIFIER_H
#define DATAMUNGE_STATS_ALMEIDA_PINEDA_CLASSIFIER_H

#include <datamunge/algorithms/almeida_pineda.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fitting options (C++ AlmeidaPinedaClassifierOptions). */
typedef struct datamunge_stats_AlmeidaPinedaClassifierOptions {
  size_t hidden;        /**< Hidden units. Default 5. */
  size_t epochs;        /**< Full-batch gradient steps (at least 1). Default 300. */
  double learning_rate; /**< Step size on the mean per-row error. Default 0.1. */
  double momentum;      /**< Heavy-ball momentum. Default 0.9. */
  double init_sd;       /**< Standard deviation of the initial weights. Default 0.1. */
  double target;        /**< Output target: +target for the true class, -target otherwise. Default 0.8. */
  uint64_t seed;        /**< Weight initialisation seed. Default 1. */
  datamunge_algorithms_AlmeidaPinedaSettleOptions settle; /**< Relaxation. Default {500, 1e-9, 0.5}. */
} datamunge_stats_AlmeidaPinedaClassifierOptions;

/** @brief Per-epoch training history (caller buffers of options->epochs values each). */
typedef struct datamunge_stats_AlmeidaPinedaClassifierHistory {
  double* epoch;           /**< Epoch numbers 1..epochs. */
  double* loss;            /**< Mean per-row error. */
  double* train_error;     /**< Training error rate. */
  double* mean_iterations; /**< Mean forward sweeps. */
  double* max_iterations;  /**< Largest forward sweeps. */
  double* unconverged;     /**< Rows whose relaxations did not converge. */
} datamunge_stats_AlmeidaPinedaClassifierHistory;

/** @brief The documented defaults. */
DATAMUNGE_C_API datamunge_stats_AlmeidaPinedaClassifierOptions datamunge_stats_AlmeidaPinedaClassifierOptions_default(void);

/** @brief Checks the options.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("AlmeidaPinedaClassifier: epochs must be at least 1"). */
DATAMUNGE_C_API datamunge_status
datamunge_stats_AlmeidaPinedaClassifierOptions_validate(const datamunge_stats_AlmeidaPinedaClassifierOptions* options);

/** @brief Training means and sample standard deviations of the predictor columns (an SD of zero
 *         becomes 1; one row divides by 1).
 *  @param raw Row-major n x p predictors.  @param n Rows.  @param p Predictors.
 *  @param mean Caller buffer of p values.  @param sd Caller buffer of p values. */
DATAMUNGE_C_API void datamunge_stats_almeida_pineda_classifier_scale(const double* raw, size_t n, size_t p,
                                                                     double* mean, double* sd);

/** @brief Network inputs [1, (raw - mean) / sd] of each row.
 *  @param raw Row-major n x p predictors.  @param n Rows.  @param p Predictors.
 *  @param mean Means.  @param sd Standard deviations.  @param out Caller buffer, row-major n x (1 + p). */
DATAMUNGE_C_API void datamunge_stats_almeida_pineda_classifier_inputs(const double* raw, size_t n, size_t p,
                                                                      const double* mean, const double* sd,
                                                                      double* out);

/** @brief Target codes: +target at each row's class, -target elsewhere (all -target for an unknown label).
 *  @param labels Class index per row.  @param n Rows.  @param classes Class count.  @param target Code.
 *  @param out Caller buffer, row-major n x classes. */
DATAMUNGE_C_API void datamunge_stats_almeida_pineda_classifier_targets(const size_t* labels, size_t n, size_t classes,
                                                                       double target, double* out);

/** @brief Builds the network and trains it with full-batch momentum gradient descent.
 *  @param inputs Row-major n x (1 + p) inputs (see datamunge_stats_almeida_pineda_classifier_inputs()).
 *  @param labels Class index (< classes) per row.  @param n Rows.  @param p Predictors.
 *  @param classes Class count.  @param options Options.
 *  @param net Receives the trained network (release with datamunge_algorithms_AlmeidaPinedaNetwork_free()).
 *  @param history Receives the per-epoch history.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("AlmeidaPinedaClassifier: epochs must be at least 1",
 *          "AlmeidaPinedaClassifier: the response needs at least 2 classes", a label out of range, and the
 *          network/gradient errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_almeida_pineda_classifier_train(
    const double* inputs, const size_t* labels, size_t n, size_t p, size_t classes,
    const datamunge_stats_AlmeidaPinedaClassifierOptions* options, datamunge_algorithms_AlmeidaPinedaNetwork* net,
    const datamunge_stats_AlmeidaPinedaClassifierHistory* history);

/** @brief Settles the network on one input row and picks the class with the largest output (first on ties).
 *  @param net The network.  @param input Input row.  @param input_size Its length.
 *  @param settle Relaxation.  @param outputs Caller buffer of net->output_count activations, or NULL.
 *  @param best Receives the class index.  @param iterations Receives the forward sweeps.
 *  @return DATAMUNGE_OK; the errors of datamunge_algorithms_almeida_pineda_settle(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_almeida_pineda_classifier_settle(
    const datamunge_algorithms_AlmeidaPinedaNetwork* net, const double* input, size_t input_size,
    const datamunge_algorithms_AlmeidaPinedaSettleOptions* settle, double* outputs, size_t* best,
    size_t* iterations);

/** @brief Confusion counts: counts[a * classes + k] is the number of rows of actual class a predicted as k
 *         (rows with an unknown actual label are skipped).
 *  @param actual Actual class indices.  @param predicted Predicted class indices (< classes).
 *  @param n Rows.  @param classes Class count.  @param counts Caller buffer of classes * classes values. */
DATAMUNGE_C_API void datamunge_stats_almeida_pineda_classifier_confusion(const size_t* actual, const size_t* predicted,
                                                                         size_t n, size_t classes, double* counts);

/** @brief Fraction of rows whose predicted class differs from the actual one (0 for no rows).
 *  @param actual Actual class indices.  @param predicted Predicted class indices.  @param n Rows. */
DATAMUNGE_C_API double datamunge_stats_almeida_pineda_classifier_error(const size_t* actual, const size_t* predicted,
                                                                       size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ALMEIDA_PINEDA_CLASSIFIER_H */
