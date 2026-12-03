/** @file structured_svm.h
 *  @brief Multiclass (Crammer-Singer style) structured linear SVM trained by Pegasos-type
 *         stochastic subgradient steps with loss-augmented inference, plus objective
 *         diagnostics, prediction and an optional per-step weight history.
 *
 *  Inputs are row views (one pointer and one length per row) so that malformed rows are reported
 *  exactly as the C++ API reports them. Fitted models are returned as flat row-major
 *  num_classes x (dim + 1) weights, the last coefficient of each row being the bias.
 *
 *  C++: datamunge/algorithms/structured_svm.hpp wraps this API (datamunge::algorithms::structured_svm_run,
 *  structured_svm_trace, structured_svm_train, structured_svm_predict, structured_svm_objective,
 *  StructuredSVMModel::score).
 *
 *  References: Crammer and Singer (2001), On the Algorithmic Implementation of Multiclass
 *  Kernel-based Vector Machines, JMLR 2; Shalev-Shwartz et al. (2011), Pegasos, Math. Program. 127.
 */
#ifndef DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_H
#define DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed list of rows (rows[i] has sizes[i] values). */
typedef struct datamunge_algorithms_StructuredSVMRows {
  const double* const* rows; /**< Row pointers. */
  const size_t* sizes;       /**< Row lengths. */
  size_t count;              /**< Number of rows. */
} datamunge_algorithms_StructuredSVMRows;

/** @brief A borrowed model: weight rows plus the declared class count and feature width. */
typedef struct datamunge_algorithms_StructuredSVMModelView {
  datamunge_algorithms_StructuredSVMRows weights; /**< Class rows of dim + 1 coefficients. */
  size_t num_classes;                             /**< Declared class count. */
  size_t dim;                                     /**< Declared feature width. */
} datamunge_algorithms_StructuredSVMModelView;

/** @brief Training controls. */
typedef struct datamunge_algorithms_StructuredSVMParameters {
  double lambda; /**< Positive regularization strength (default 0.01). */
  size_t epochs; /**< Epochs of n sampled updates each (default 50). */
  uint64_t seed; /**< MT19937-64 seed (default 0). */
} datamunge_algorithms_StructuredSVMParameters;

/** @brief Geometry, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_StructuredSVMOptions {
  size_t max_model_values;        /**< K * (dim + 1) (default 1000000). */
  size_t max_updates;             /**< Sampled updates (default 20000000). */
  size_t max_selected_operations; /**< Score, shrink, hinge and norm terms (default 200000000). */
  size_t max_history_values;      /**< Epoch/step records plus copied weights (default 1000000). */
} datamunge_algorithms_StructuredSVMOptions;

/** @brief Full-data objective and accuracy. */
typedef struct datamunge_algorithms_StructuredSVMObjective {
  double regularizer; /**< lambda/2 * squared norm of all coefficients. */
  double mean_hinge;  /**< Mean multiclass hinge (0 for no rows). */
  double value;       /**< regularizer + mean_hinge. */
  size_t correct;     /**< Rows whose highest score (lowest index on ties) is the label. */
  size_t violations;  /**< Rows with a positive hinge. */
} datamunge_algorithms_StructuredSVMObjective;

/** @brief Diagnostics after an epoch (epoch 0 is the zero model). */
typedef struct datamunge_algorithms_StructuredSVMEpoch {
  size_t epoch;   /**< Completed epochs. */
  size_t updates; /**< Completed updates. */
  datamunge_algorithms_StructuredSVMObjective objective; /**< Objective at this point. */
} datamunge_algorithms_StructuredSVMEpoch;

/** @brief One sampled subgradient step. */
typedef struct datamunge_algorithms_StructuredSVMStep {
  size_t iteration;    /**< One-based step t. */
  size_t example;      /**< Sampled row. */
  size_t truth;        /**< Its label. */
  size_t violator;     /**< Loss-augmented maximizer (lowest index on ties). */
  double rate;         /**< 1 / (lambda t). */
  double shrink;       /**< 1 - rate * lambda. */
  double hinge_before; /**< Hinge before the update. */
  double* after;       /**< K x (dim + 1) weights after the step (owned by the run). */
} datamunge_algorithms_StructuredSVMStep;

/** @brief Fit, counters and history. Release with datamunge_algorithms_StructuredSVMRun_free(). */
typedef struct datamunge_algorithms_StructuredSVMRun {
  double* weights;              /**< num_classes x (dim + 1) final weights (NULL for empty input). */
  size_t num_classes;           /**< Classes (0 for empty input). */
  size_t dim;                   /**< Feature width. */
  size_t updates;               /**< Steps completed. */
  size_t score_terms;           /**< Bias starts and feature products. */
  size_t shrink_assignments;    /**< Coefficient shrinks. */
  size_t hinge_assignments;     /**< Subgradient additions. */
  size_t objective_norm_terms;  /**< Squared-coefficient terms in diagnostics. */
  datamunge_algorithms_StructuredSVMEpoch* epochs; /**< Initial and post-epoch diagnostics. */
  size_t epoch_count;           /**< Number of epoch records. */
  datamunge_algorithms_StructuredSVMStep* steps;   /**< Steps (trace only). */
  size_t step_count;            /**< Number of steps. */
  double* step_weights;         /**< Storage behind steps[k].after. */
} datamunge_algorithms_StructuredSVMRun;

/** @brief Returns the default parameters. */
DATAMUNGE_C_API datamunge_algorithms_StructuredSVMParameters datamunge_algorithms_StructuredSVMParameters_default(void);
/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_StructuredSVMOptions datamunge_algorithms_StructuredSVMOptions_default(void);

/** @brief Trains on labelled rows (labels in [0, num_classes)), sampling rows with replacement
 *         with the library's bounded sampler over MT19937-64.
 *  @param features Rows, all of the first row's width.
 *  @param labels Class of each row.
 *  @param label_count Number of labels.
 *  @param num_classes Class count (positive, at most INT_MAX) unless there are no rows.
 *  @param params Controls (NULL means the defaults).
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multiclass SVM: lambda/data shape",
 *          "multiclass SVM: classes", "multiclass SVM: row/label shape", "multiclass SVM: feature/label shape",
 *          "multiclass SVM: finite features"); DATAMUNGE_LENGTH_ERROR ("multiclass SVM: complete geometry",
 *          "multiclass SVM: model/update policies", "multiclass SVM: actual work", "multiclass SVM: history");
 *          DATAMUNGE_OVERFLOW ("multiclass SVM: arithmetic", "multiclass SVM: lost learning rate");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_run(
    datamunge_algorithms_StructuredSVMRows features, const int* labels, size_t label_count, size_t num_classes,
    const datamunge_algorithms_StructuredSVMParameters* params, const datamunge_algorithms_StructuredSVMOptions* options,
    datamunge_algorithms_StructuredSVMRun* out);

/** @brief As datamunge_algorithms_structured_svm_run(), also recording every step's weights. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_trace(
    datamunge_algorithms_StructuredSVMRows features, const int* labels, size_t label_count, size_t num_classes,
    const datamunge_algorithms_StructuredSVMParameters* params, const datamunge_algorithms_StructuredSVMOptions* options,
    datamunge_algorithms_StructuredSVMRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StructuredSVMRun_free(datamunge_algorithms_StructuredSVMRun* run);

/** @brief Score bias + w_c . x of class @p c.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("multiclass SVM: fitted model", "multiclass SVM: weight shape",
 *          "multiclass SVM: finite weights", "multiclass SVM: class/features", "multiclass SVM: finite features");
 *          DATAMUNGE_OVERFLOW ("multiclass SVM: arithmetic"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_StructuredSVMModel_score(
    const datamunge_algorithms_StructuredSVMModelView* model, size_t c, const double* x, size_t x_size, double* out);

/** @brief Highest-scoring class (lowest index on ties).
 *  @return As datamunge_algorithms_StructuredSVMModel_score() ("multiclass SVM: feature width" for a wrong width). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_predict(
    const datamunge_algorithms_StructuredSVMModelView* model, const double* x, size_t x_size, size_t* out);

/** @brief Full-data objective of a model.
 *  @return DATAMUNGE_OK; the model and data errors above; DATAMUNGE_INVALID_ARGUMENT ("multiclass SVM: lambda");
 *          DATAMUNGE_LENGTH_ERROR ("multiclass SVM: actual work" beyond 200000000 terms);
 *          DATAMUNGE_OVERFLOW ("multiclass SVM: arithmetic"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_structured_svm_objective(
    const datamunge_algorithms_StructuredSVMModelView* model, datamunge_algorithms_StructuredSVMRows features,
    const int* labels, size_t label_count, double lambda, datamunge_algorithms_StructuredSVMObjective* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRUCTURED_SVM_H */
