#ifndef DATAMUNGE_PLOT_VISION_OVERLAYS_H
#define DATAMUNGE_PLOT_VISION_OVERLAYS_H

/** @file vision_overlays.h
 *  @brief Object detection and segmentation comparisons. C++: vision_overlays.hpp.
 */
#include <datamunge/plot/image_sheet.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Axis-aligned detection box with a class and confidence. */
typedef struct datamunge_plot_DetectionBox {
  size_t image; /**< Index into the image collection. */
  int label;    /**< Class index. */
  double score; /**< Confidence. Ignored on ground-truth boxes. */
  double x0;    /**< Left edge in pixels. */
  double y0;    /**< Top edge in pixels. */
  double x1;    /**< Right edge in pixels. */
  double y1;    /**< Bottom edge in pixels. */
} datamunge_plot_DetectionBox;

/** @brief Summary counts after matching detections. */
typedef struct datamunge_plot_DetectionCounts {
  size_t true_positives;  /**< Predictions matched to a truth box. */
  size_t false_positives; /**< Unmatched predictions at or above the score threshold. */
  size_t missed;          /**< Unmatched truth boxes. */
} datamunge_plot_DetectionCounts;

/** @brief Detection overlay appearance and match thresholds. */
typedef struct datamunge_plot_DetectionOverlayOptions {
  const datamunge_text* class_names; /**< Borrowed names, or NULL to show numeric classes. */
  size_t n_classes;                   /**< Number of names. */
  double score_threshold;            /**< Minimum confidence. */
  double iou_threshold;              /**< Minimum intersection over union for a match. */
  size_t columns;                    /**< Number of image tiles per row. */
  double tile;                       /**< Tile size in diagram units. */
  datamunge_text title;              /**< Optional heading. */
  double low;                        /**< Value mapped to black. */
  double high;                       /**< Value mapped to white, greater than low. */
} datamunge_plot_DetectionOverlayOptions;

/** @brief A borrowed mask in row-major pixel order. */
typedef struct datamunge_plot_ClassMask {
  const int* values; /**< Nonnegative class indices. */
  size_t count;      /**< Number of pixels. */
} datamunge_plot_ClassMask;

/** @brief Segmentation overlay appearance. */
typedef struct datamunge_plot_SegmentationOverlayOptions {
  const datamunge_text* class_names;  /**< Borrowed class names, including class zero. */
  size_t n_classes;                   /**< Number of class names. */
  const datamunge_plot_RGB* colors;   /**< Borrowed optional mask colors. */
  size_t n_colors;                    /**< Number of custom colors. */
  double opacity;                     /**< Weight of a class color when blended with its image. */
  double tile;                        /**< Tile size in diagram units. */
  size_t max_side;                    /**< Longest displayed side after average pooling. */
  datamunge_text title;               /**< Optional heading. */
  double low;                         /**< Value mapped to black. */
  double high;                        /**< Value mapped to white, greater than low. */
} datamunge_plot_SegmentationOverlayOptions;

/** @brief Intersection area divided by union area of two axis-aligned boxes.
 *  @param a First box.
 *  @param b Second box.
 *  @return Intersection over union, zero when the union is empty.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_DetectionBox a = {0, 0, 1, 0, 0, 2, 2}, b = {0, 0, 1, 0, 0, 2, 1};
 *  double iou = datamunge_plot_box_iou(a, b); // 0.5
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_plot_box_iou(datamunge_plot_DetectionBox a, datamunge_plot_DetectionBox b);

/** @brief Greedily matches detections to unused truth boxes of the same image and class.
 *
 * Scores are ordered high to low, with NaNs last and input order resolving ties.
 * When multiple unused boxes have equal IoU, the last is selected.
 *  @param predictions Borrowed detection boxes.
 *  @param n_predictions Number of predictions.
 *  @param truth Borrowed ground-truth boxes.
 *  @param n_truth Number of truth boxes.
 *  @param iou_threshold Inclusive match threshold.
 *  @param score_threshold Predictions below this score are ignored.
 *  @param prediction_truth Receives one truth index per prediction, −1 if false or −2 if ignored.
 *  @param truth_found Receives one flag per truth box.
 *  @param counts Receives aggregate counts.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_DetectionBox a = {0, 0, 1, 0, 0, 2, 2};
 *  long match;
 *  bool found;
 *  datamunge_plot_DetectionCounts counts;
 *  datamunge_plot_match_detections(&a, 1, &a, 1, .5, .5, &match, &found, &counts); // match is 0
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_match_detections(const datamunge_plot_DetectionBox* predictions,
    size_t n_predictions, const datamunge_plot_DetectionBox* truth, size_t n_truth, double iou_threshold,
    double score_threshold, long* prediction_truth, bool* truth_found, datamunge_plot_DetectionCounts* counts);

/** @brief Draws detections, truth boxes and precision/recall captions over an image sheet.
 *  @param images Borrowed image array.
 *  @param count Number of images.
 *  @param predictions Borrowed detections.
 *  @param n_predictions Number of detections.
 *  @param truth Borrowed truth boxes.
 *  @param n_truth Number of truth boxes.
 *  @param options Appearance and match thresholds, or NULL for the defaults.
 *  @param out Receives the owned diagram on success. Free with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or a validation, allocation, or diagram error.
 *  @par Example
 *  @code{.c}
 *  const double pixel = .5;
 *  const datamunge_plot_SheetImage image = {1, 1, 1, &pixel, 1, {0}};
 *  datamunge_plot_Diagram* diagram;
 *  datamunge_plot_detections(&image, 1, NULL, 0, NULL, 0, NULL, &diagram);
 *  datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_detections(const datamunge_plot_SheetImage* images, size_t count,
    const datamunge_plot_DetectionBox* predictions, size_t n_predictions, const datamunge_plot_DetectionBox* truth,
    size_t n_truth, const datamunge_plot_DetectionOverlayOptions* options, datamunge_plot_Diagram** out);

/** @brief Computes per-class intersection over union of two aligned masks.
 *  @param truth Ground-truth mask.
 *  @param prediction Predicted mask.
 *  @param classes Number of class ids, from zero up.
 *  @param out Receives one IoU per class, NaN for a class absent in both masks.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const int a[] = {0, 1}, b[] = {1, 1};
 *  double iou[2];
 *  datamunge_plot_class_iou((datamunge_plot_ClassMask){a, 2}, (datamunge_plot_ClassMask){b, 2}, 2, iou);
 *  // iou is {0, .5}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_class_iou(datamunge_plot_ClassMask truth,
    datamunge_plot_ClassMask prediction, size_t classes, double* out);

/** @brief Draws IoU bars for present classes and a mean reference line.
 *  @param plot Destination builder.
 *  @param iou Borrowed IoU values.
 *  @param count Number of IoUs.
 *  @param class_names Borrowed names in class order.
 *  @param n_classes Number of names, equal to count.
 *  @param title Optional main heading.
 *  @return DATAMUNGE_OK or a validation, allocation, or plot builder error.
 *  @par Example
 *  @code{.c}
 *  const double iou = .5;
 *  const datamunge_text name = datamunge_text_of("foreground");
 *  datamunge_plot_class_iou_chart(&builder, &iou, 1, &name, 1, datamunge_text_of("IoU"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_class_iou_chart(datamunge_plot_PlotBuilder* plot, const double* iou,
    size_t count, const datamunge_text* class_names, size_t n_classes, datamunge_text title);

/** @brief Draws images, both mask overlays, error pixels, accuracy captions and a class legend.
 *  @param images Borrowed images.
 *  @param count Number of images.
 *  @param truth One borrowed truth mask per image.
 *  @param prediction One borrowed predicted mask per image.
 *  @param options Appearance and class names. Must contain at least one class name.
 *  @param out Receives the owned diagram on success. Free with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or a validation, allocation, or diagram error.
 *  @par Example
 *  @code{.c}
 *  const double pixel = .5;
 *  const datamunge_plot_SheetImage image = {1, 1, 1, &pixel, 1, {0}};
 *  const int background = 0;
 *  const datamunge_plot_ClassMask mask = {&background, 1};
 *  const datamunge_text name = datamunge_text_of("background");
 *  const datamunge_plot_SegmentationOverlayOptions options = {&name, 1, NULL, 0, .55, 1.6, 48, {0}, 0, 1};
 *  datamunge_plot_Diagram* diagram;
 *  datamunge_plot_segmentation_overlays(&image, 1, &mask, &mask, &options, &diagram);
 *  datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_segmentation_overlays(const datamunge_plot_SheetImage* images,
    size_t count, const datamunge_plot_ClassMask* truth, const datamunge_plot_ClassMask* prediction,
    const datamunge_plot_SegmentationOverlayOptions* options, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
