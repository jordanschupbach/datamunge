/** @file image_explainers.h
 *  @brief Superpixel LIME and exact-SHAP explanations of a black-box image score.
 *
 *  The image is split into a patch_rows x patch_cols grid of superpixels; pixel (i, j) belongs to
 *  patch (i R / H, j C / W). A removed patch is filled with the baseline value.
 *
 *  C++: datamunge/stats/image_explainers.hpp wraps this API.
 *
 *  References: M. T. Ribeiro, S. Singh and C. Guestrin (2016), "Why should I trust you?", KDD;
 *  S. M. Lundberg and S.-I. Lee (2017), A unified approach to interpreting model predictions, NeurIPS.
 */
#ifndef DATAMUNGE_STATS_IMAGE_EXPLAINERS_H
#define DATAMUNGE_STATS_IMAGE_EXPLAINERS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Scores one (masked) image.
 *  @param ctx User context.
 *  @param image H x W row-major contiguous image (valid during the call only).
 *  @param out Receives the score.
 *  @return DATAMUNGE_OK, or a failure status that aborts the explanation. */
typedef datamunge_status (*datamunge_stats_ImagePredict)(void* ctx, datamunge_cmat_f64 image, double* out);

/** @brief Explanation settings (see datamunge_stats_image_explanation_defaults()). */
typedef struct datamunge_stats_ImageExplanationOptions {
  size_t patch_rows;        /**< Superpixel grid rows (default 4). */
  size_t patch_cols;        /**< Superpixel grid columns (default 4). */
  double baseline;          /**< Value of a removed patch (default 0). */
  size_t n_samples;         /**< LIME perturbations (default 800). */
  double lime_kernel_width; /**< LIME kernel width on the removed fraction (default 0.25). */
  double lime_l2;           /**< LIME ridge penalty on patch coefficients (default 1e-3). */
  uint64_t seed;            /**< LIME MT19937-64 seed (default 0). */
} datamunge_stats_ImageExplanationOptions;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_ImageExplanationOptions datamunge_stats_image_explanation_defaults(void);

/** @brief LIME: weighted ridge surrogate on random patch coalitions (one fair coin per patch).
 *  @param image The image.
 *  @param predict Scoring callback.
 *  @param ctx Passed to @p predict.
 *  @param options Settings.
 *  @param patch_weights Receives patch_rows x patch_cols row-major coefficients.
 *  @param intercept Receives the surrogate intercept.
 *  @param local_r_squared Receives the weighted R^2 of the surrogate.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty grid or n_samples <= patches,
 *          DATAMUNGE_NO_MEMORY, or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lime_image_explain(
    datamunge_cmat_f64 image, datamunge_stats_ImagePredict predict, void* ctx,
    const datamunge_stats_ImageExplanationOptions* options, double* patch_weights, double* intercept,
    double* local_r_squared);

/** @brief Exact SHAP over all 2^P patch coalitions (P = patch_rows * patch_cols <= 20).
 *  @param image The image.
 *  @param predict Scoring callback.
 *  @param ctx Passed to @p predict.
 *  @param options Settings (grid and baseline).
 *  @param patch_shapley Receives patch_rows x patch_cols row-major Shapley values.
 *  @param base_value Receives the score with every patch removed.
 *  @param full_value Receives the score of the full image.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty or too large grid, DATAMUNGE_NO_MEMORY,
 *          or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_shap_image_explain(
    datamunge_cmat_f64 image, datamunge_stats_ImagePredict predict, void* ctx,
    const datamunge_stats_ImageExplanationOptions* options, double* patch_shapley, double* base_value,
    double* full_value);

/** @brief Expands patch values to pixels (each pixel takes its superpixel's value).
 *  @param patch rows x cols row-major patch values (rows, cols positive).
 *  @param rows Patch grid rows.
 *  @param cols Patch grid columns.
 *  @param height Image height.
 *  @param width Image width.
 *  @param out Receives height x width row-major values. */
DATAMUNGE_C_API void datamunge_stats_image_expand_to_pixels(const double* patch, size_t rows, size_t cols,
                                                            size_t height, size_t width, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_IMAGE_EXPLAINERS_H */
