/** @file cnn_classifier.h
 *  @brief A LeNet-style convolutional image classifier (conv -> ReLU -> max-pool -> dense ->
 *         ReLU -> softmax) trained by mini-batch SGD, with z+ layer-wise relevance propagation.
 *
 *  Images are read through datamunge_cmat_f64 views. Weights use He initialization: normal draws
 *  with standard deviation sqrt(2 / fan_in) from MT19937-64(seed) through the library samplers
 *  (a fresh normal cache per weight tensor), and every epoch reshuffles the image order with a
 *  Fisher-Yates pass (datamunge_random_uniform_u64) on the same engine.
 *
 *  C++: datamunge/stats/cnn_classifier.hpp wraps this API (class labels, accuracy, confusion
 *  matrix and summaries stay C++).
 *
 *  Reference: Y. LeCun, L. Bottou, Y. Bengio and P. Haffner (1998), Gradient-based learning
 *  applied to document recognition, Proceedings of the IEEE 86(11); S. Bach et al. (2015), On
 *  pixel-wise explanations for non-linear classifier decisions by layer-wise relevance
 *  propagation, PLoS ONE 10(7).
 */
#ifndef DATAMUNGE_STATS_CNN_CLASSIFIER_H
#define DATAMUNGE_STATS_CNN_CLASSIFIER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Architecture and training settings (CNNClassifierOptions). */
typedef struct datamunge_stats_CNNClassifierOptions {
  size_t n_filters;     /**< Convolution filters (default 8). */
  size_t kernel_size;   /**< Square kernel side (default 3). */
  size_t pool_size;     /**< Square non-overlapping pool side (default 2). */
  size_t dense_hidden;  /**< Hidden dense units (default 32). */
  double learning_rate; /**< SGD step (default 0.05). */
  size_t max_epochs;    /**< Training epochs (default 40). */
  size_t batch_size;    /**< Mini-batch size, 0 = full batch (default 16). */
  double l2;            /**< L2 penalty on weights (default 0). */
  uint64_t seed;        /**< MT19937-64 seed (default 42). */
} datamunge_stats_CNNClassifierOptions;

/** @brief Network shape and parameters (borrowed or library-owned row-major arrays). */
typedef struct datamunge_stats_CNNClassifierModel {
  size_t n_filters;    /**< F. */
  size_t kernel_size;  /**< k. */
  size_t pool_size;    /**< Pool side. */
  size_t height;       /**< Image rows. */
  size_t width;        /**< Image columns. */
  size_t conv_h;       /**< height - k + 1. */
  size_t conv_w;       /**< width - k + 1. */
  size_t pool_h;       /**< conv_h / pool. */
  size_t pool_w;       /**< conv_w / pool. */
  size_t flat_dim;     /**< F pool_h pool_w. */
  size_t dense_hidden; /**< Hidden units H. */
  size_t n_classes;    /**< Classes K. */
  double* filters;     /**< F x k x k filter weights. */
  double* conv_bias;   /**< F filter biases. */
  double* w1;          /**< H x flat_dim hidden weights. */
  double* b1;          /**< H hidden biases. */
  double* w2;          /**< K x H output weights. */
  double* b2;          /**< K output biases. */
} datamunge_stats_CNNClassifierModel;

/** @brief A trained network (release with datamunge_stats_CNNClassifierResult_free()). */
typedef struct datamunge_stats_CNNClassifierResult {
  datamunge_stats_CNNClassifierModel model; /**< Trained parameters. */
  double* loss_curve;                       /**< max_epochs mean training cross-entropies. */
  size_t epochs;                            /**< Length of loss_curve. */
  size_t* fitted;                           /**< Predicted class index of every training image. */
  size_t observations;                      /**< Training images. */
} datamunge_stats_CNNClassifierResult;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_CNNClassifierResult_free(datamunge_stats_CNNClassifierResult* result);

/** @brief Validates the training set sizes and settings (in the C++ constructor's order).
 *  @param n_images Images.  @param n_labels Labels.  @param options Settings.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no images, a length mismatch, a zero kernel, pool,
 *          hidden size or epoch count, or a nonpositive learning rate. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cnn_classifier_check(size_t n_images, size_t n_labels,
                                                                      const datamunge_stats_CNNClassifierOptions* options);

/** @brief Trains the network.
 *  @param images @p n image views of equal shape.
 *  @param n Images.
 *  @param target Class index (< @p n_classes) of every image.
 *  @param n_classes Distinct classes K.
 *  @param options Settings.
 *  @param out Receives the network.
 *  @return datamunge_stats_cnn_classifier_check() errors; DATAMUNGE_INVALID_ARGUMENT for
 *          unequal image shapes, a kernel or pool larger than its input, or fewer than two
 *          classes; sampler errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cnn_classifier_fit(const datamunge_cmat_f64* images, size_t n,
                                                                    const size_t* target, size_t n_classes,
                                                                    const datamunge_stats_CNNClassifierOptions* options,
                                                                    datamunge_stats_CNNClassifierResult* out);

/** @brief Softmax class probabilities of one image (read at the model's conv geometry).
 *  @param model Network.  @param image Image (at least height x width).
 *  @param probs Receives n_classes probabilities.
 *  @return DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cnn_classifier_forward(const datamunge_stats_CNNClassifierModel* model,
                                                                        datamunge_cmat_f64 image, double* probs);

/** @brief z+ relevance of every input pixel for a class.
 *  @param model Network.  @param image Image.
 *  @param target_class Class index, or out of range for the predicted class.
 *  @param out Receives height x width relevances.
 *  @return DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cnn_classifier_relevance(const datamunge_stats_CNNClassifierModel* model,
                                                                          datamunge_cmat_f64 image, int target_class,
                                                                          datamunge_mat_f64 out);

/** @brief Training loss per epoch (CNNClassifier::plot_loss_curve).
 *  @return DATAMUNGE_NO_MEMORY or builder errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cnn_classifier_plot_loss(datamunge_plot_PlotBuilder* p,
                                                                          const double* loss_curve, size_t epochs);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CNN_CLASSIFIER_H */
