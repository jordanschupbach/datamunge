#pragma once
/// @file vision_overlays.hpp
/// @brief Detection boxes and segmentation masks drawn over their images against the ground
///        truth, with matching (true positives, false positives, misses) and per-class IoU, for
///        any detector or segmentation model.

#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/image_sheet.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief An axis-aligned box in pixel coordinates (x right, y down), half-open [x0, x1) × [y0, y1).
struct DetectionBox {
  std::size_t image{0};  ///< Index of the image the box belongs to.
  int label{0};          ///< Class index.
  double score{1};       ///< Confidence (ignored for ground truth).
  double x0{0};          ///< Left edge.
  double y0{0};          ///< Top edge.
  double x1{0};          ///< Right edge.
  double y1{0};          ///< Bottom edge.
};

/// @brief Intersection over union of two boxes (0 when either is empty).
/// @param a First box.
/// @param b Second box.
/// @return IoU in [0, 1].
/// @par Example
/// @code
/// std::println("{}", dm::graphics::box_iou({.x0 = 0, .y0 = 0, .x1 = 2, .y1 = 2}, {.x0 = 1, .y0 = 0, .x1 = 3, .y1 = 2})); // 0.3333333333333333
/// @endcode
/// @see match_detections()
[[nodiscard]] double box_iou(const DetectionBox& a, const DetectionBox& b);

/// @brief The outcome of matching predictions to ground truth.
struct DetectionMatch {
  /// Per prediction: the matched truth index, −1 for a false positive, −2 below the score threshold.
  std::vector<long> prediction_truth;
  std::vector<bool> truth_found;  ///< Per truth box: matched by some prediction.
  std::size_t true_positives{0};  ///< Matched predictions.
  std::size_t false_positives{0}; ///< Unmatched predictions at or above the threshold.
  std::size_t missed{0};          ///< Unmatched truth boxes.
};

/// @brief Greedy matching in decreasing score order, as in PASCAL VOC: a prediction at or above
///        @p score_threshold matches the unmatched truth box of the same image and class with the
///        highest IoU, if that IoU is at least @p iou_threshold.
/// @param predictions Predicted boxes with scores.
/// @param truth Ground-truth boxes.
/// @param iou_threshold Minimum IoU for a match.
/// @param score_threshold Predictions below it are ignored.
/// @return The match.
/// @par Example
/// @code
/// const auto m = dm::graphics::match_detections({{.score = 0.9, .x1 = 2, .y1 = 2}, {.score = 0.8, .x1 = 2, .y1 = 2}},
///                                               {{.x1 = 2, .y1 = 2}});
/// std::println("{} {} {}", m.true_positives, m.false_positives, m.missed); // 1 1 0
/// @endcode
/// @par References
/// - M. Everingham et al. (2010). The PASCAL Visual Object Classes (VOC) challenge. IJCV 88, 303–338.
/// @see plot_detections()
[[nodiscard]] DetectionMatch match_detections(const std::vector<DetectionBox>& predictions, const std::vector<DetectionBox>& truth,
                                              double iou_threshold = 0.5, double score_threshold = 0.0);

/// @brief Options for plot_detections().
struct DetectionOverlayOptions {
  std::vector<std::string> class_names;  ///< One name per class (empty: the index).
  double score_threshold{0.5};           ///< Predictions drawn and matched.
  double iou_threshold{0.5};             ///< Matching IoU.
  std::size_t columns{4};                ///< Images per line.
  double tile{2.6};                      ///< Image side in diagram units.
  std::string title;                     ///< Title.
  double low{0};                         ///< Pixel value drawn black.
  double high{1};                        ///< Pixel value drawn white.
};

/// @brief Draws each image with its ground truth (dashed; green if found, amber if missed) and the
///        predictions at or above the score threshold (solid; blue if matched, red if not), each
///        prediction tagged "class score". Captions give per-image counts, and a line under the
///        title gives precision and recall over all images.
/// @param images The images (any size; boxes are in their pixel coordinates).
/// @param predictions Predicted boxes (image indices into @p images).
/// @param truth Ground-truth boxes.
/// @param options Names, thresholds, layout.
/// @return The diagram.
/// @throws std::invalid_argument If a box refers to a missing image, or images or columns are empty.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_detections({{4, 4, 1, std::vector<double>(16, 0.0), ""}},
///     {{.score = 0.9, .x0 = 0, .y0 = 0, .x1 = 2, .y1 = 2}}, {{.x0 = 0, .y0 = 0, .x1 = 2, .y1 = 2}});
/// std::println("{}", d.to_svg().find("precision 100%, recall 100%") != std::string::npos); // true
/// @endcode
/// @see match_detections(), box_iou()
[[nodiscard]] Diagram plot_detections(const std::vector<SheetImage>& images, const std::vector<DetectionBox>& predictions,
                                      const std::vector<DetectionBox>& truth, const DetectionOverlayOptions& options = {});

/// @brief Intersection over union of each class over all pixels of all masks.
/// @param truth True class per pixel (all images concatenated).
/// @param prediction Predicted class per pixel.
/// @param classes Number of classes.
/// @return IoU per class; NaN for a class absent from both.
/// @throws std::invalid_argument If sizes differ or a class index is out of range.
/// @par Example
/// @code
/// const auto iou = dm::graphics::class_iou({0, 0, 1, 1}, {0, 1, 1, 1}, 2);
/// std::println("{} {}", iou[0], iou[1]); // 0.5 0.6666666666666666
/// @endcode
/// @see plot_class_iou(), plot_segmentation_overlays()
[[nodiscard]] std::vector<double> class_iou(const std::vector<int>& truth, const std::vector<int>& prediction, std::size_t classes);

/// @brief Horizontal bars of per-class IoU, with the mean over classes present.
///
/// Subtitle: "mean IoU m over K classes; lowest NAME v".
/// @param iou class_iou() output.
/// @param class_names One name per class.
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If sizes differ or no class is present.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::plot_class_iou({0.5, 1.0}, {"a", "b"}).subtitle_text()); // mean IoU 0.75 over 2 classes; lowest a 0.5
/// @endcode
/// @see class_iou()
[[nodiscard]] RPlot plot_class_iou(const std::vector<double>& iou, const std::vector<std::string>& class_names, const std::string& title = "Per-class IoU");

/// @brief Options for plot_segmentation_overlays().
struct SegmentationOverlayOptions {
  std::vector<std::string> class_names;  ///< One name per class; class 0 is drawn without colour (background).
  std::vector<RGB> colours;              ///< One colour per class (empty: a default palette).
  double opacity{0.55};                  ///< Mask opacity over the image.
  double tile{1.6};                      ///< Tile side in diagram units.
  std::size_t max_side{48};              ///< Larger images are pooled to this side (pixels averaged, masks by majority) to keep the SVG small.
  std::string title;                     ///< Title.
  double low{0};                         ///< Pixel value drawn black.
  double high{1};                        ///< Pixel value drawn white.
};

/// @brief Draws one row per image: the image, the true mask over it, the predicted mask over it,
///        and the errors (wrong pixels red over a dimmed image). The prediction is captioned with
///        that image's pixel accuracy at full resolution, and a legend row names the class colours.
///        Images larger than options.max_side are drawn pooled.
/// @param images The images.
/// @param truth One mask per image (class per pixel, height × width).
/// @param prediction One predicted mask per image.
/// @param options Names, colours, opacity, layout.
/// @return The diagram.
/// @throws std::invalid_argument For mismatched sizes or class indices without a name.
/// @par Example
/// @code
/// const auto d = dm::graphics::plot_segmentation_overlays({{1, 2, 1, {0, 1}, ""}}, {{0, 1}}, {{0, 0}}, {.class_names = {"bg", "x"}});
/// std::println("{}", d.to_svg().find("pixels right 50%") != std::string::npos); // true
/// @endcode
/// @see class_iou(), plot_class_iou()
[[nodiscard]] Diagram plot_segmentation_overlays(const std::vector<SheetImage>& images, const std::vector<std::vector<int>>& truth,
                                                 const std::vector<std::vector<int>>& prediction, const SegmentationOverlayOptions& options = {});

} // namespace datamunge::graphics
